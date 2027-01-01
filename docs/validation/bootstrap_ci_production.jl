include(joinpath(@__DIR__, "validation_init.jl"))

const BCP_ROOT = normpath(get(ENV, "METIDA_BOOTSTRAP_CI_OUT",
    ValidationPaths.outpath("bootstrap_ci_production")))

struct BCPScenario
    name::String
    nsubj::Int
    m::Int
    icc::Float64
    distribution::Symbol
    balanced::Bool
    heteroskedastic::Bool
    zero_random::Bool
    primary::Bool
    double_confirm::Bool
end

const BCP_SCENARIOS = [
    BCPScenario("ri_n6_normal_i50", 6, 4, 0.5, :normal, true, false, false, true, true),
    BCPScenario("ri_n12_normal_i50", 12, 4, 0.5, :normal, true, false, false, true, true),
    BCPScenario("ri_n24_normal_i50", 24, 4, 0.5, :normal, true, false, false, true, true),
    BCPScenario("ri_n12_normal_i10", 12, 4, 0.1, :normal, true, false, false, true, false),
    BCPScenario("ri_n12_normal_i90", 12, 4, 0.9, :normal, true, false, false, true, false),
    BCPScenario("ri_n6_t5_i50", 6, 4, 0.5, :t5, true, false, false, true, false),
    BCPScenario("ri_n12_t5_i50", 12, 4, 0.5, :t5, true, false, false, true, false),
    BCPScenario("ri_n12_lognormal_i50", 12, 4, 0.5, :lognormal, true, false, false, true, false),
    BCPScenario("ri_n12_contaminated_i50", 12, 4, 0.5, :contaminated, true, false, false, true, false),
    BCPScenario("ri_n12_unbalanced_i50", 12, 4, 0.5, :normal, false, false, false, true, false),
    BCPScenario("ri_n12_heteroskedastic_i50", 12, 4, 0.5, :normal, true, true, false, true, false),
    BCPScenario("ri_n12_zero_random", 12, 4, 0.0, :normal, true, false, true, true, false),
    BCPScenario("ri_n48_normal_i50", 48, 4, 0.5, :normal, true, false, false, false, false),
    BCPScenario("ri_n12_m2_normal_i50", 12, 2, 0.5, :normal, true, false, false, false, false),
    BCPScenario("ri_n12_m8_normal_i50", 12, 8, 0.5, :normal, true, false, false, false, false),
]

const BCP_CANDIDATES = ["pb_t", "metida2s_t", "double_t", "indirect_t"]

function bcp_unit(rng, distribution)
    distribution == :normal && return randn(rng)
    distribution == :t5 && return rand(rng, TDist(5)) * sqrt(3 / 5)
    distribution == :lognormal && return (rand(rng, LogNormal(-0.5, 1.0)) - 1) / sqrt(exp(1) - 1)
    distribution == :contaminated && return (rand(rng) < 0.1 ? 5randn(rng) : randn(rng)) / sqrt(3.4)
    error("Unknown distribution $distribution")
end

function bcp_cluster_size(scenario, g)
    scenario.balanced && return scenario.m
    g % 4 == 0 && return max(2, scenario.m - 2)
    g % 3 == 0 && return max(2, scenario.m - 1)
    return scenario.m
end

function bcp_design(scenario, rng)
    subject = String[]
    treatment = Float64[]
    y = Float64[]
    sigma_u = scenario.zero_random ? 0.0 : sqrt(scenario.icc / (1 - scenario.icc))
    multipliers = Float64[]
    for g in 1:scenario.nsubj, j in 1:bcp_cluster_size(scenario, g)
        level = (isodd(g) ? 0.0 : 1.0) + (j - 1) % 2
        push!(multipliers, scenario.heteroskedastic ? 0.5 + level : 1.0)
    end
    multipliers ./= sqrt(sum(abs2, multipliers) / length(multipliers))
    index = 0
    for g in 1:scenario.nsubj
        ug = sigma_u * bcp_unit(rng, scenario.distribution)
        for j in 1:bcp_cluster_size(scenario, g)
            index += 1
            level = (isodd(g) ? 0.0 : 1.0) + (j - 1) % 2
            push!(subject, string(g))
            push!(treatment, level)
            push!(y, ug + multipliers[index] * bcp_unit(rng, scenario.distribution))
        end
    end
    return DataFrame(subject = subject, treatment = treatment, y = y)
end

function bcp_model(data)
    return Metida.LMM(@formula(y ~ treatment), data;
        random = Metida.VarEffect(Metida.@covstr(1 | subject), Metida.SI))
end

function bcp_seed(phase, scenario_index, replicate)
    offset = phase == "confirm" ? 41_000_000_000 : (phase == "pilot" ? 37_000_000_000 : 11_000_000_000)
    return offset + scenario_index * 1_000_000 + replicate
end

function bcp_row(phase, scenario, scenario_index, replicate, seed, candidate, lmm,
        lo, hi, status, failures, boundary, runtime_ms, b, b_inner)
    fit_ok = Metida.isfitted(lmm)
    estimate = fit_ok ? coef(lmm)[2] : NaN
    se = fit_ok ? stderror(lmm)[2] : NaN
    available = fit_ok && isfinite(lo) && isfinite(hi)
    covered = available ? Float64(lo <= 0.0 <= hi) : NaN
    lower_miss = available ? Float64(0.0 < lo) : NaN
    upper_miss = available ? Float64(0.0 > hi) : NaN
    return (phase = phase, scenario = scenario.name, scenario_index = scenario_index,
        replicate = replicate, seed = seed, candidate = candidate, truth = 0.0,
        estimate = estimate, se = se, ci_lo = available ? lo : NaN, ci_hi = available ? hi : NaN,
        covered = covered, lower_miss = lower_miss, upper_miss = upper_miss,
        width = available ? hi - lo : NaN, available = available, fit_ok = fit_ok,
        boundary = boundary, failures = failures, status = status, b = b, b_inner = b_inner,
        runtime_ms = runtime_ms, nsubj = scenario.nsubj, m = scenario.m,
        distribution = string(scenario.distribution), icc = scenario.icc,
        balanced = scenario.balanced, heteroskedastic = scenario.heteroskedastic)
end

function bcp_replicate(scenario, scenario_index, replicate, phase, b, outer, inner)
    seed = bcp_seed(phase, scenario_index, replicate)
    data = bcp_design(scenario, StableRNG(seed))
    lmm = bcp_model(data)
    fit_ok = try
        Metida.fit!(lmm; hes = false, io = IOBuffer(), maxthreads = 1)
        Metida.isfitted(lmm)
    catch
        false
    end
    boundary = fit_ok && Metida._covariance_boundary(lmm)
    rows = NamedTuple[]
    for candidate in BCP_CANDIDATES
        started = time_ns()
        lo = hi = NaN
        failures = 0
        status = "ok"
        if !fit_ok
            status = "fit_failure"
        elseif candidate == "double_t" && phase == "confirm" && !scenario.double_confirm
            status = "deferred"
        else
            try
                if candidate == "pb_t"
                    br = Metida.bootstrap(lmm; n = b, double = false, del = false,
                        verbose = false, rng = StableRNG(seed + 10_000))
                    lo, hi = Metida.confint(br, 2; method = :studentized)
                    failures = length(br.rml)
                elseif candidate == "metida2s_t"
                    br = Metida.bootstrap(lmm; n = b, double = true, del = false,
                        verbose = false, rng = StableRNG(seed + 20_000))
                    lo, hi = Metida.confint(br, 2; method = :studentized)
                    failures = length(br.rml)
                elseif candidate == "double_t"
                    result = calibrated_bootstrap(lmm; outer, inner,
                        verbose = false, rng = StableRNG(seed + 30_000))
                    lo, hi = Metida.confint(result, 2)
                    failures = result.outer_failures + result.inner_failures
                    status = string(result.status[2])
                elseif candidate == "indirect_t"
                    result = indirect_bootstrap(lmm; n = b, maxiter = 3,
                        verbose = false, rng = StableRNG(seed + 40_000))
                    lo, hi = Metida.confint(result, 2)
                    failures = result.failures
                    status = string(result.status[2])
                end
            catch err
                status = string(typeof(err))
            end
        end
        runtime_ms = (time_ns() - started) / 1e6
        push!(rows, bcp_row(phase, scenario, scenario_index, replicate, seed, candidate,
            lmm, lo, hi, status, failures, boundary, runtime_ms,
            candidate == "double_t" ? outer : b, candidate == "double_t" ? inner : 0))
    end
    return rows
end

function bcp_complete(path)
    isfile(path) || return Set{Int}()
    data = CSV.read(path, DataFrame)
    isempty(data) && return Set{Int}()
    counts = combine(groupby(data, :replicate), nrow => :nrows)
    complete = counts.replicate[counts.nrows .== length(BCP_CANDIDATES)]
    if any(counts.nrows .!= length(BCP_CANDIDATES))
        CSV.write(path, filter(:replicate => in(complete), data))
    end
    return Set(complete)
end

function bcp_metadata(directory, phase, b, outer, inner)
    mkpath(directory)
    gitsha = try
        chomp(read(`git -c safe.directory=/home/dev/metida rev-parse HEAD`, String))
    catch
        "unknown"
    end
    rows = [(key = "phase", value = phase), (key = "git_sha", value = gitsha),
        (key = "julia", value = string(VERSION)), (key = "threads", value = string(Threads.nthreads())),
        (key = "blas_threads", value = string(BLAS.get_num_threads())),
        (key = "b", value = string(b)), (key = "outer", value = string(outer)),
        (key = "inner", value = string(inner))]
    CSV.write(joinpath(directory, "metadata.csv"), DataFrame(rows))
end

function bcp_run(phase; reps = nothing, b = nothing, outer = nothing, inner = nothing,
        scenario_name = nothing)
    b = something(b, phase == "confirm" ? 999 : 199)
    outer = something(outer, phase == "confirm" ? 199 : 99)
    inner = something(inner, phase == "confirm" ? 99 : 49)
    scenarios = BCP_SCENARIOS
    if scenario_name !== nothing
        scenarios = filter(s -> s.name == scenario_name, scenarios)
        isempty(scenarios) && error("Unknown scenario $scenario_name")
    end
    indices = Dict(s.name => i for (i, s) in enumerate(BCP_SCENARIOS))
    directory = joinpath(BCP_ROOT, phase * "_B$(b)_DB$(outer)x$(inner)")
    BLAS.set_num_threads(1)
    bcp_metadata(directory, phase, b, outer, inner)
    for scenario in scenarios
        n = something(reps, phase == "confirm" ? (scenario.primary ? 10_000 : 2_000) : 500)
        path = joinpath(directory, "raw_$(scenario.name).csv")
        completed = bcp_complete(path)
        todo = [r for r in 1:n if !(r in completed)]
        started = time()
        for first in 1:25:length(todo)
            chunk = todo[first:min(first + 24, length(todo))]
            rows = Vector{Vector{NamedTuple}}(undef, length(chunk))
            Threads.@threads for k in eachindex(chunk)
                rows[k] = bcp_replicate(scenario, indices[scenario.name], chunk[k], phase,
                    b, outer, inner)
            end
            CSV.write(path, DataFrame(reduce(vcat, rows)); append = isfile(path))
            println("$phase $(scenario.name): $(last(chunk))/$n elapsed=$(round(time() - started; digits = 1))s")
            flush(stdout)
        end
    end
    return directory
end

function bcp_wilson(k, n)
    n == 0 && return NaN, NaN
    z = 1.959963984540054
    p = k / n
    den = 1 + z^2 / n
    center = (p + z^2 / (2n)) / den
    half = z * sqrt(p * (1 - p) / n + z^2 / (4n^2)) / den
    return max(0.0, center - half), min(1.0, center + half)
end

function bcp_summary(raw)
    rows = NamedTuple[]
    for (key, group) in pairs(groupby(raw, [:scenario, :candidate]))
        available = group.available .& isfinite.(group.covered)
        n = nrow(group)
        nvalid = count(available)
        coverage = nvalid == 0 ? NaN : mean(group.covered[available])
        cl, cu = bcp_wilson(count(==(1.0), group.covered[available]), nvalid)
        push!(rows, (scenario = key.scenario, candidate = key.candidate, n = n,
            n_available = nvalid, availability = nvalid / n, coverage = coverage,
            coverage_lower = cl, coverage_upper = cu, abs_error = abs(coverage - 0.95),
            lower_miss = nvalid == 0 ? NaN : mean(group.lower_miss[available]),
            upper_miss = nvalid == 0 ? NaN : mean(group.upper_miss[available]),
            mean_width = nvalid == 0 ? NaN : mean(group.width[available]),
            boundary_rate = mean(group.boundary), failures = sum(group.failures)))
    end
    return DataFrame(rows)
end

function bcp_raw(directory)
    files = filter(f -> startswith(f, "raw_") && endswith(f, ".csv"), readdir(directory))
    isempty(files) && error("No raw files in $directory")
    return vcat([CSV.read(joinpath(directory, f), DataFrame) for f in files]...; cols = :union)
end

function bcp_verify()
    directory = joinpath(BCP_ROOT, "confirm_B999_DB199x99")
    raw = bcp_raw(directory)
    summary = bcp_summary(raw)
    CSV.write(joinpath(directory, "summary.csv"), summary)
    gates = NamedTuple[]
    complete = true
    for scenario in BCP_SCENARIOS
        expected = scenario.primary ? 10_000 : 2_000
        for candidate in ["pb_t", "metida2s_t", "indirect_t"]
            n = nrow(filter(row -> row.scenario == scenario.name && row.candidate == candidate, raw))
            n == expected || (complete = false)
        end
        if scenario.double_confirm
            n = nrow(filter(row -> row.scenario == scenario.name && row.candidate == "double_t", raw))
            n == 2_000 || (complete = false)
        end
    end
    for scenario in filter(s -> s.primary, BCP_SCENARIOS)
        rows = filter(row -> row.scenario == scenario.name && row.candidate == "pb_t", summary)
        nrow(rows) == 1 || error("Missing pb_t summary for $(scenario.name)")
        row = rows[1, :]
        passed = row.availability >= 0.99 && 0.94 <= row.coverage <= 0.96 &&
            0.02 <= row.lower_miss <= 0.03 && 0.02 <= row.upper_miss <= 0.03
        push!(gates, (gate = "$(scenario.name)/pb_t/working_zone", status = complete && passed ? "PASS" : "FAIL",
            observed = row.coverage, threshold = "0.94-0.96; tails 0.02-0.03; availability>=0.99", n = row.n))
    end
    external_path = joinpath(BCP_ROOT, "external", "summary.csv")
    if isfile(external_path)
        external = CSV.read(external_path, DataFrame)
        for row in eachrow(external)
            push!(gates, (gate = "external/$(row.check)", status = row.status,
                observed = row.observed, threshold = row.threshold, n = row.n))
        end
    else
        push!(gates, (gate = "external/present", status = "INCOMPLETE", observed = "missing",
            threshold = "present", n = 0))
    end
    pb_decision = complete && all(row.status == "PASS" for row in gates) ?
        "ACCEPTED" : "REJECTED"
    decisions = DataFrame(candidate = BCP_CANDIDATES,
        decision = [pb_decision, "EXPERIMENTAL", "EXPERIMENTAL", "EXPERIMENTAL"])
    CSV.write(joinpath(directory, "verification_gates.csv"), DataFrame(gates))
    CSV.write(joinpath(directory, "decision.csv"), decisions)
    println(decisions)
    return decisions
end

function bcp_external()
    directory = joinpath(BCP_ROOT, "external")
    mkpath(directory)
    scenario = BCP_SCENARIOS[2]
    data = bcp_design(scenario, StableRNG(51))
    CSV.write(joinpath(directory, "data.csv"), data)
    lmm = bcp_model(data)
    Metida.fit!(lmm; hes = false, io = IOBuffer(), maxthreads = 1)
    br = Metida.bootstrap(lmm; n = 999, del = false, verbose = false, rng = StableRNG(52))
    rows = NamedTuple[]
    for i in 1:length(br.bv[2])
        push!(rows, (replicate = i, estimate = br.bv[2][i], se = br.vv[2][i]))
    end
    CSV.write(joinpath(directory, "julia_replicates.csv"), DataFrame(rows))
    script = joinpath(ValidationPaths.VALIDATION_SCRIPTS_ROOT, "bootstrap_ci_external.R")
    rscript = get(ENV, "METIDA_RSCRIPT", "/tmp/metida-r-env/bin/Rscript")
    isfile(rscript) || error("Rscript not found at $rscript; run devdocs/scripts/validation/install_r_oracles.sh first")
    rlib = get(ENV, "METIDA_R_LIBRARY", "/tmp/metida-r-library:/tmp/metida-r-env/lib/R/library")
    run(setenv(`$rscript $script $directory`, "R_LIBS" => rlib))
    r = CSV.read(joinpath(directory, "r_replicates.csv"), DataFrame)
    julia = CSV.read(joinpath(directory, "julia_replicates.csv"), DataFrame)
    valid_j = isfinite.(julia.estimate) .& isfinite.(julia.se) .& (julia.se .> 0)
    valid_r = isfinite.(r.estimate) .& isfinite.(r.se) .& (r.se .> 0)
    jm = mean(julia.estimate[valid_j])
    rm = mean(r.estimate[valid_r])
    mcse = sqrt(var(julia.estimate[valid_j]) / count(valid_j) + var(r.estimate[valid_r]) / count(valid_r))
    z = abs(jm - rm) / mcse
    ratio = std(julia.estimate[valid_j]) / std(r.estimate[valid_r])
    summary = DataFrame(check = ["parametric_mean", "parametric_sd"],
        status = [z <= 5 ? "PASS" : "FAIL", 0.95 <= ratio <= 1.05 ? "PASS" : "FAIL"],
        observed = [z, ratio], threshold = ["<=5", "0.95-1.05"], n = [count(valid_j), count(valid_r)])
    CSV.write(joinpath(directory, "summary.csv"), summary)
    println(summary)
    return summary
end

function bcp_selftest()
    directory = joinpath(BCP_ROOT, "selftest")
    mkpath(directory)
    rows = bcp_replicate(BCP_SCENARIOS[1], 1, 1, "selftest", 5, 3, 2)
    @assert length(rows) == length(BCP_CANDIDATES)
    CSV.write(joinpath(directory, "raw.csv"), DataFrame(rows))
    println("Bootstrap CI production selftest passed")
end

function bcp_options(args)
    options = Dict{String, String}()
    i = 1
    while i <= length(args)
        startswith(args[i], "--") || error("Unknown option $(args[i])")
        options[args[i][3:end]] = args[i + 1]
        i += 2
    end
    return options
end

if abspath(PROGRAM_FILE) == @__FILE__
    mode = ARGS[1]
    options = bcp_options(ARGS[2:end])
    reps = haskey(options, "reps") ? parse(Int, options["reps"]) : nothing
    b = haskey(options, "b") ? parse(Int, options["b"]) : nothing
    outer = haskey(options, "outer") ? parse(Int, options["outer"]) : nothing
    inner = haskey(options, "inner") ? parse(Int, options["inner"]) : nothing
    scenario = get(options, "scenario", nothing)
    if mode == "selftest"
        bcp_selftest()
    elseif mode == "external"
        bcp_external()
    elseif mode == "pilot" || mode == "confirm"
        bcp_run(mode; reps, b, outer, inner, scenario_name = scenario)
    elseif mode == "verify"
        bcp_verify()
    else
        error("Unknown mode $mode")
    end
end
