import SHA
import Pkg

const SIMULATION_INTEGRITY_SCHEMA = "1"
const SI_METADATA_RUNTIME_KEYS = Set(["created_unix_time", "julia_threads", "blas_threads"])

function si_git_sha()
    return try
        root = realpath(ValidationPaths.PROJECT_ROOT)
        chomp(read(`git -c safe.directory=$root -C $root rev-parse HEAD`, String))
    catch
        "unknown"
    end
end

function si_git_dirty()
    return try
        root = realpath(ValidationPaths.PROJECT_ROOT)
        !isempty(chomp(read(`git -c safe.directory=$root -C $root status --porcelain`, String)))
    catch
        true
    end
end

function si_source_fingerprint()
    root = ValidationPaths.PROJECT_ROOT
    files = String[]
    for directory in (joinpath(root, "src"), joinpath(root, "docs", "validation"),
            ValidationPaths.VALIDATION_SCRIPTS_ROOT)
        for (path, _, names) in walkdir(directory)
            occursin(joinpath("docs", "validation", "output"), relpath(path, root)) && continue
            for name in names
                ext = splitext(name)[2]
                ext in (".jl", ".R", ".sh") && push!(files, joinpath(path, name))
            end
        end
    end
    sort!(files)
    context = SHA.SHA256_CTX()
    for file in files
        relative = relpath(file, root)
        SHA.update!(context, Vector{UInt8}(codeunits(relative)))
        SHA.update!(context, read(file))
    end
    return bytes2hex(SHA.digest!(context))
end

function si_file_hash(path)
    isfile(path) || return "missing"
    return open(path) do io
        bytes2hex(SHA.sha256(io))
    end
end

function si_common_config(extra = Dict{String, String}())
    dependencies = try
        join(sort(["$(info.name)=$(info.version)" for (_, info) in Pkg.dependencies()]), ";")
    catch
        "unavailable"
    end
    base = Dict{String, String}(
        "integrity_schema" => SIMULATION_INTEGRITY_SCHEMA,
        "git_sha" => si_git_sha(),
        "git_dirty" => string(si_git_dirty()),
        "source_fingerprint" => si_source_fingerprint(),
        "project_root" => realpath(ValidationPaths.PROJECT_ROOT),
        "active_project" => Base.active_project(),
        "dependencies" => dependencies,
        "julia" => string(VERSION),
        "julia_threads" => string(Threads.nthreads()),
        "blas_threads" => string(BLAS.get_num_threads()),
        "maxthreads_objective" => "1",
    )
    return merge(base, extra)
end

function si_metadata_frame(config)
    keys_sorted = sort(collect(keys(config)))
    return DataFrame(key = keys_sorted, value = [config[key] for key in keys_sorted])
end

function si_metadata_issues(path, config)
    isfile(path) || return ["missing run metadata: $path"]
    actual = CSV.read(path, DataFrame)
    issues = String[]
    for (key, value) in config
        key in SI_METADATA_RUNTIME_KEYS && continue
        index = findfirst(==(key), actual.key)
        if isnothing(index)
            push!(issues, "metadata missing key $key")
        elseif (ismissing(actual.value[index]) ? "" : string(actual.value[index])) != value
            push!(issues, "metadata mismatch $key: $(actual.value[index]) != $value")
        end
    end
    return issues
end

function si_prepare_metadata(path, config)
    if isfile(path)
        issues = si_metadata_issues(path, config)
        isempty(issues) || error("Incompatible saved run: " * join(issues, "; "))
        return CSV.read(path, DataFrame)
    end
    complete = copy(config)
    complete["created_unix_time"] = string(time())
    metadata = si_metadata_frame(complete)
    CSV.write(path, metadata)
    return metadata
end

function si_replicate_integrity(df, scenario, scenario_index, phase, candidates, contrasts,
        seed_function, maxreplicates; require_full = false)
    required = [:phase, :scenario, :scenario_index, :replicate, :seed, :candidate, :contrast]
    missing_columns = setdiff(required, propertynames(df))
    if !isempty(missing_columns)
        return Set{Int}(), df, ["raw data missing columns: $(join(missing_columns, ", "))"]
    end
    expected_keys = Set((candidate, contrast) for candidate in candidates for contrast in contrasts)
    complete = Set{Int}()
    issues = String[]
    for (key, group) in pairs(groupby(df, :replicate; sort = true))
        replicate = Int(key.replicate)
        expected_seed = replicate in 1:maxreplicates ?
            seed_function(phase, scenario_index, replicate) : -1
        row_identity = all(row -> string(row.phase) == phase &&
            string(row.scenario) == scenario && Int(row.scenario_index) == scenario_index &&
            Int(row.seed) == expected_seed, eachrow(group))
        keys_seen = Set((string(row.candidate), string(row.contrast)) for row in eachrow(group))
        valid = replicate in 1:maxreplicates && row_identity &&
            nrow(group) == length(expected_keys) && keys_seen == expected_keys
        if valid
            push!(complete, replicate)
        else
            push!(issues, "$scenario replicate $replicate has invalid identity, duplicate rows, or candidate×contrast set")
        end
    end
    if require_full
        expected_replicates = Set(1:maxreplicates)
        missing_replicates = setdiff(expected_replicates, complete)
        isempty(missing_replicates) || push!(issues,
            "$scenario has $(length(missing_replicates)) missing or invalid replicates")
    end
    cleaned = filter(:replicate => in(complete), df)
    return complete, cleaned, unique(issues)
end

function si_raw_integrity(raw, scenarios, reps, candidates, contrasts, phase, indices, seed_function)
    required = [:phase, :scenario, :scenario_index, :replicate, :seed, :candidate, :contrast]
    missing_columns = setdiff(required, propertynames(raw))
    isempty(missing_columns) || return ["raw data missing columns: $(join(missing_columns, ", "))"]
    issues = String[]
    known = Set(scenarios)
    for scenario in unique(string.(raw.scenario))
        scenario in known || push!(issues, "unexpected scenario $scenario")
    end
    for scenario in scenarios
        rows = filter(:scenario => ==(scenario), raw)
        maxreplicates = reps[scenario]
        _, _, current = si_replicate_integrity(rows, scenario, indices[scenario], phase,
            candidates, contrasts, seed_function, maxreplicates; require_full = true)
        append!(issues, current)
    end
    return unique(issues)
end

function si_enriched_issues(enriched, scenarios)
    issues = String[]
    isempty(enriched) && push!(issues, "boundary-enriched scenario set is empty")
    unknown = setdiff(enriched, Set(scenarios))
    isempty(unknown) || push!(issues, "unknown boundary-enriched scenarios: $(join(sort(collect(unknown)), ", "))")
    return issues
end

function si_resume_file(path, scenario, scenario_index, phase, candidates, contrasts,
        seed_function, maxreplicates)
    isfile(path) || return Set{Int}()
    original_hash = si_file_hash(path)
    df = CSV.read(path, DataFrame)
    isempty(df) && return Set{Int}()
    complete, cleaned, issues = si_replicate_integrity(df, scenario, scenario_index, phase,
        candidates, contrasts, seed_function, maxreplicates)
    if !isempty(issues)
        quarantine = joinpath(dirname(path), "quarantine")
        mkpath(quarantine)
        preserved = joinpath(quarantine, basename(path) * "." * original_hash[1:16])
        isfile(preserved) || cp(path, preserved)
        write(preserved * ".issues.txt", join(issues, "\n") * "\n")
        temporary = path * ".tmp"
        CSV.write(temporary, cleaned)
        mv(temporary, path; force = true)
    end
    return complete
end

function si_integrity_selftest()
    scenario = "s1"
    candidates = ["A", "B"]
    contrasts = ["x", "y"]
    seedfun = (phase, index, replicate) -> 1000index + replicate
    make_rows(replicates) = DataFrame((phase = "pilot", scenario = scenario,
        scenario_index = 1, replicate = replicate, seed = seedfun("pilot", 1, replicate),
        candidate = candidate, contrast = contrast, pvalue = 0.5)
        for replicate in replicates for candidate in candidates for contrast in contrasts)
    @testset "Simulation evidence integrity" begin
        rows = make_rows(1:2)
        complete, cleaned, issues = si_replicate_integrity(rows, scenario, 1, "pilot",
            candidates, contrasts, seedfun, 2; require_full = true)
        @test complete == Set([1, 2])
        @test cleaned == rows
        @test isempty(issues)

        duplicated = make_rows(1:1)
        duplicated = duplicated[[1, 1, 1, 1], :]
        complete, _, issues = si_replicate_integrity(duplicated, scenario, 1, "pilot",
            candidates, contrasts, seedfun, 1; require_full = true)
        @test isempty(complete)
        @test !isempty(issues)

        wrong_seed = copy(rows)
        wrong_seed.seed[1] += 1
        @test !isempty(last(si_replicate_integrity(wrong_seed, scenario, 1, "pilot",
            candidates, contrasts, seedfun, 2; require_full = true)))
        @test !isempty(si_enriched_issues(Set(["unknown"]), [scenario]))
        @test !isempty(si_enriched_issues(Set{String}(), [scenario]))

        dir = mktempdir()
        path = joinpath(dir, "raw.csv")
        CSV.write(path, duplicated)
        original_hash = si_file_hash(path)
        complete = si_resume_file(path, scenario, 1, "pilot", candidates, contrasts, seedfun, 1)
        @test isempty(complete)
        preserved = joinpath(dir, "quarantine", "raw.csv." * original_hash[1:16])
        @test isfile(preserved)
        @test si_file_hash(preserved) == original_hash
        @test nrow(CSV.read(path, DataFrame)) == 0

        CSV.write(path, make_rows(1:1))
        valid_hash = si_file_hash(path)
        @test si_resume_file(path, scenario, 1, "pilot", candidates, contrasts, seedfun, 2) == Set([1])
        @test si_file_hash(path) == valid_hash
        CSV.write(path, make_rows(2:2); append = true)
        resumed = CSV.read(path, DataFrame)
        @test resumed == rows

        metadata = joinpath(dir, "metadata.csv")
        config = Dict{String, String}("integrity_schema" => SIMULATION_INTEGRITY_SCHEMA,
            "phase" => "pilot", "source_fingerprint" => "abc", "run_tag" => "")
        si_prepare_metadata(metadata, config)
        @test isempty(si_metadata_issues(metadata, config))
        changed = copy(config)
        changed["source_fingerprint"] = "def"
        @test !isempty(si_metadata_issues(metadata, changed))
        @test occursin(r"^[0-9a-f]{40}$", si_git_sha())
    end
end
