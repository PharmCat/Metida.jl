const BI_ROOT = normpath(get(ENV, "METIDA_BOUNDARY_OUT",
    ValidationPaths.outpath("boundary_inference")))

function bi_scenarios()
    extra = [CIScenario("primary_n6_r$(replace(string(rho), "." => "p"))",
        6, rho, true, 1.0, true) for rho in CI_RHOS]
    return vcat(extra, ci_scenarios())
end

bi_seed(phase, scenario_index, replicate) =
    (phase == "confirm" ? 19_000_000_000 : 12_026_000_000) +
    scenario_index * 1_000_000 + replicate

function bi_prepare_replicate!(lmm, scenario, scenario_index, replicate, phase)
    seed = bi_seed(phase, scenario_index, replicate)
    y = Metida.rand(StableRNG(seed), lmm, ci_true_theta(scenario),
        zeros(Metida.rankx(lmm)))
    ci_set_response!(lmm, y)
    fit_ok = true
    try
        Metida.fit!(lmm; io = IOBuffer(), maxthreads = 1, rhotol = CI_TAU, hes = true)
    catch
        fit_ok = false
    end
    fit_ok = fit_ok && Metida.isfitted(lmm)
    estimated_rho = fit_ok ? Metida.theta(lmm)[3] : NaN
    boundary = fit_ok && 1 - abs(estimated_rho) < CI_TAU
    return seed, fit_ok, estimated_rho, boundary
end

function bi_metadata(method, phase, directory, reps_primary, reps_secondary)
    mkpath(directory)
    gitsha = try
        chomp(read(`git -c safe.directory=/home/dev/metida rev-parse HEAD`, String))
    catch
        "unknown"
    end
    rows = [(key = "method", value = method), (key = "phase", value = phase),
        (key = "git_sha", value = gitsha), (key = "julia", value = string(VERSION)),
        (key = "julia_threads", value = string(Threads.nthreads())),
        (key = "blas_threads", value = string(BLAS.get_num_threads())),
        (key = "rho_tolerance", value = string(CI_TAU)),
        (key = "replicates_primary", value = string(reps_primary)),
        (key = "replicates_secondary", value = string(reps_secondary))]
    CSV.write(joinpath(directory, "metadata.csv"), DataFrame(rows))
end

function bi_complete_replicates(path, expected_rows)
    isfile(path) || return Set{Int}()
    df = CSV.read(path, DataFrame)
    isempty(df) && return Set{Int}()
    counts = combine(groupby(df, :replicate), nrow => :nrows)
    complete = counts.replicate[counts.nrows .== expected_rows]
    cleaned = filter(:replicate => in(complete), df)
    if nrow(cleaned) != nrow(df)
        CSV.write(path, cleaned)
    end
    return Set(complete)
end

function bi_combine_raw(directory, scenarios)
    frames = DataFrame[]
    for scenario in scenarios
        path = joinpath(directory, "raw_$(scenario.name).csv")
        isfile(path) && push!(frames, CSV.read(path, DataFrame))
    end
    raw = isempty(frames) ? DataFrame() : vcat(frames...; cols = :union)
    CSV.write(joinpath(directory, "raw.csv"), raw)
    return raw
end

function bi_run(method, phase, replicate_function, candidates;
        reps_override = nothing, only_scenario = nothing, scenario_names = nothing, run_tag = "")
    scenarios = bi_scenarios()
    if scenario_names !== nothing
        scenarios = filter(s -> s.name in scenario_names, scenarios)
        length(scenarios) == length(scenario_names) || error("Unknown bootstrap scenario requested")
    end
    if only_scenario !== nothing
        scenarios = filter(s -> s.name == only_scenario, scenarios)
        isempty(scenarios) && error("Unknown scenario $only_scenario")
    end
    indices = Dict(s.name => i for (i, s) in enumerate(bi_scenarios()))
    reps_primary = reps_override === nothing ? (phase == "confirm" ? 10_000 : 500) : reps_override
    reps_secondary = reps_override === nothing ? (phase == "confirm" ? 2_000 : 500) : reps_override
    directory = joinpath(BI_ROOT, method, phase * run_tag)
    BLAS.set_num_threads(1)
    bi_metadata(method, phase, directory, reps_primary, reps_secondary)
    expected_rows = length(candidates) * length(CI_CONTRASTS)
    Threads.@threads for scenario in scenarios
        reps = scenario.primary ? reps_primary : reps_secondary
        path = joinpath(directory, "raw_$(scenario.name).csv")
        completed = bi_complete_replicates(path, expected_rows)
        lmm = ci_model(ci_design(scenario))
        started = time()
        for replicate in 1:reps
            replicate in completed && continue
            rows = replicate_function(lmm, scenario, indices[scenario.name], replicate, phase)
            nrow(rows) == expected_rows || error("Incomplete replicate output")
            CSV.write(path, rows; append = isfile(path))
            if replicate % 100 == 0 || replicate == reps
                println("$method $phase $(scenario.name): $replicate/$reps, elapsed=",
                    round(time() - started; digits = 1), "s")
                flush(stdout)
            end
        end
    end
    raw = bi_combine_raw(directory, scenarios)
    isempty(raw) || CSV.write(joinpath(directory, "summary.csv"), ci_summarize(raw))
    return raw
end

function bi_options(args)
    options = Dict{String, String}()
    i = 1
    while i <= length(args)
        startswith(args[i], "--") || error("Unknown option $(args[i])")
        key = args[i][3:end]
        i += 1
        i <= length(args) || error("Missing value for --$key")
        options[key] = args[i]
        i += 1
    end
    return options
end
