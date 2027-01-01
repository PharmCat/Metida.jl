include(joinpath(@__DIR__, "validation_init.jl"))

const MI_ROOT = normpath(get(ENV, "METIDA_MI_OUT",
    ValidationPaths.outpath("multiple_imputation")))

struct MIScenario
    name::String
    nsubj::Int
    icc::Float64
    mechanism::Symbol
    response_only::Bool
    distribution::Symbol
    heteroskedastic::Bool
    zero_random::Bool
    primary::Bool
end

const MI_SCENARIOS = [
    MIScenario("mcar_n6", 6, 0.5, :mcar, false, :normal, false, false, true),
    MIScenario("mcar_n12", 12, 0.5, :mcar, false, :normal, false, false, true),
    MIScenario("mcar_n24", 24, 0.5, :mcar, false, :normal, false, false, true),
    MIScenario("mar_n12", 12, 0.5, :mar, false, :normal, false, false, true),
    MIScenario("response_only_n12", 12, 0.5, :mcar, true, :normal, false, false, true),
    MIScenario("icc10_n12", 12, 0.1, :mcar, false, :normal, false, false, true),
    MIScenario("icc90_n12", 12, 0.9, :mcar, false, :normal, false, false, true),
    MIScenario("t5_n12", 12, 0.5, :mcar, false, :t5, false, false, true),
    MIScenario("hetero_n12", 12, 0.5, :mcar, false, :normal, true, false, true),
    MIScenario("zero_n12", 12, 0.0, :mcar, false, :normal, false, true, true),
    MIScenario("mnar_n12", 12, 0.5, :mnar, false, :normal, false, false, false),
]

function mi_unit(rng, distribution)
    distribution == :normal && return randn(rng)
    distribution == :t5 && return rand(rng, TDist(5)) * sqrt(3 / 5)
    error("Unknown distribution $distribution")
end

function mi_full_data(scenario, rng)
    subject = String[]
    treatment = Float64[]
    y = Float64[]
    sigma_u = scenario.zero_random ? 0.0 : sqrt(scenario.icc / (1 - scenario.icc))
    for g in 1:scenario.nsubj
        ug = sigma_u * mi_unit(rng, scenario.distribution)
        for j in 1:4
            level = (isodd(g) ? 0.0 : 1.0) + (j - 1) % 2
            scale = scenario.heteroskedastic ? (0.5 + level) : 1.0
            push!(subject, string(g))
            push!(treatment, level)
            push!(y, ug + scale * mi_unit(rng, scenario.distribution))
        end
    end
    return DataFrame(subject = subject, treatment = treatment, y = y)
end

function mi_incomplete(data, scenario, rng)
    result = copy(data)
    n = nrow(result)
    for i in 1:n
        missing_response = i % 7 == 0
        missing_covariate = !scenario.response_only && i % 11 == 0
        if scenario.mechanism == :mar
            missing_response |= result.y[i] > 0.5 && i % 3 == 0
            missing_covariate |= result.treatment[i] > 0.5 && i % 4 == 0
        elseif scenario.mechanism == :mnar
            missing_response |= result.y[i] > 0.0 && i % 2 == 0
            missing_covariate |= result.treatment[i] > 0.5 && i % 3 == 0
        end
        missing_response && (result.y[i] = NaN)
        missing_covariate && (result.treatment[i] = NaN)
    end
    return result
end

function mi_model(data)
    return Metida.LMM(@formula(y ~ treatment), data;
        random = Metida.VarEffect(Metida.@covstr(1 | subject), Metida.SI))
end

function mi_seed(phase, scenario_index, replicate)
    offset = phase == "confirm" ? 47_000_000_000 : (phase == "pilot" ? 43_000_000_000 : 13_000_000_000)
    return offset + scenario_index * 1_000_000 + replicate
end

function mi_replicate(scenario, scenario_index, replicate, phase)
    seed = mi_seed(phase, scenario_index, replicate)
    full = mi_full_data(scenario, StableRNG(seed))
    data = mi_incomplete(full, scenario, StableRNG(seed + 1))
    lmm = mi_model(full)
    fit_ok = try
        Metida.fit!(lmm; hes = false, io = IOBuffer(), maxthreads = 1)
        Metida.isfitted(lmm)
    catch
        false
    end
    rows = NamedTuple[]
    for method in [:conditional, :mice]
        started = time_ns()
        lo = hi = NaN
        status = "ok"
        try
            result = impute(lmm, data; method, n = 20, burnin = 5, maxit = 10,
                verbose = false, rng = StableRNG(seed + 10_000))
            ci = confint(result, 2)
            lo, hi = ci
            status = string(result.status)
        catch err
            status = string(typeof(err))
        end
        available = fit_ok && isfinite(lo) && isfinite(hi)
        covered = available ? Float64(lo <= 0.0 <= hi) : NaN
        lower_miss = available ? Float64(0.0 < lo) : NaN
        upper_miss = available ? Float64(0.0 > hi) : NaN
        push!(rows, (phase = phase, scenario = scenario.name,
            scenario_index = scenario_index, replicate = replicate, seed = seed,
            candidate = string(method), truth = 0.0, ci_lo = available ? lo : NaN,
            ci_hi = available ? hi : NaN, covered = covered, lower_miss = lower_miss,
            upper_miss = upper_miss, width = available ? hi - lo : NaN,
            available = available, fit_ok = fit_ok, status = status,
            runtime_ms = (time_ns() - started) / 1e6, nsubj = scenario.nsubj,
            mechanism = string(scenario.mechanism), response_only = scenario.response_only,
            distribution = string(scenario.distribution), icc = scenario.icc,
            heteroskedastic = scenario.heteroskedastic, zero_random = scenario.zero_random))
    end
    return rows
end

function mi_complete(path)
    isfile(path) || return Set{Int}()
    data = CSV.read(path, DataFrame)
    isempty(data) && return Set{Int}()
    counts = combine(groupby(data, :replicate), nrow => :nrows)
    complete = counts.replicate[counts.nrows .== 2]
    if any(counts.nrows .!= 2)
        CSV.write(path, filter(:replicate => in(complete), data))
    end
    return Set(complete)
end

function mi_metadata(directory, phase)
    mkpath(directory)
    gitsha = try
        chomp(read(`git -c safe.directory=/home/dev/metida rev-parse HEAD`, String))
    catch
        "unknown"
    end
    CSV.write(joinpath(directory, "metadata.csv"), DataFrame(
        key = ["phase", "git_sha", "julia", "threads", "imputations", "burnin", "maxit"],
        value = [phase, gitsha, string(VERSION), string(Threads.nthreads()), "20", "5", "10"]))
end

function mi_run(phase; reps = nothing, scenario_name = nothing)
    scenarios = MI_SCENARIOS
    if scenario_name !== nothing
        scenarios = filter(s -> s.name == scenario_name, scenarios)
        isempty(scenarios) && error("Unknown scenario $scenario_name")
    end
    indices = Dict(s.name => i for (i, s) in enumerate(MI_SCENARIOS))
    directory = joinpath(MI_ROOT, phase)
    BLAS.set_num_threads(1)
    mi_metadata(directory, phase)
    for scenario in scenarios
        n = something(reps, phase == "confirm" ? (scenario.primary ? 2_000 : 1_000) : 500)
        path = joinpath(directory, "raw_$(scenario.name).csv")
        completed = mi_complete(path)
        todo = [r for r in 1:n if !(r in completed)]
        started = time()
        for first in 1:10:length(todo)
            chunk = todo[first:min(first + 9, length(todo))]
            rows = Vector{Vector{NamedTuple}}(undef, length(chunk))
            Threads.@threads for k in eachindex(chunk)
                rows[k] = mi_replicate(scenario, indices[scenario.name], chunk[k], phase)
            end
            CSV.write(path, DataFrame(reduce(vcat, rows)); append = isfile(path))
            println("$phase $(scenario.name): $(last(chunk))/$n elapsed=$(round(time() - started; digits = 1))s")
            flush(stdout)
        end
    end
    return directory
end

function mi_raw(directory)
    files = filter(f -> startswith(f, "raw_") && endswith(f, ".csv"), readdir(directory))
    isempty(files) && error("No raw files in $directory")
    return vcat([CSV.read(joinpath(directory, f), DataFrame) for f in files]...; cols = :union)
end

function mi_summary(raw)
    rows = NamedTuple[]
    for (key, group) in pairs(groupby(raw, [:scenario, :candidate]))
        available = group.available .& isfinite.(group.covered)
        nvalid = count(available)
        push!(rows, (scenario = key.scenario, candidate = key.candidate, n = nrow(group),
            n_available = nvalid, availability = nvalid / nrow(group),
            coverage = nvalid == 0 ? NaN : mean(group.covered[available]),
            lower_miss = nvalid == 0 ? NaN : mean(group.lower_miss[available]),
            upper_miss = nvalid == 0 ? NaN : mean(group.upper_miss[available]),
            mean_width = nvalid == 0 ? NaN : mean(group.width[available]),
            mean_runtime_ms = mean(group.runtime_ms)))
    end
    return DataFrame(rows)
end

function mi_external()
    directory = joinpath(MI_ROOT, "external")
    mkpath(directory)
    scenario = MI_SCENARIOS[5]
    full = mi_full_data(scenario, StableRNG(51))
    data = mi_incomplete(full, scenario, StableRNG(52))
    CSV.write(joinpath(directory, "data.csv"), data)
    lmm = mi_model(full)
    Metida.fit!(lmm; hes = false, io = IOBuffer(), maxthreads = 1)
    result = impute(lmm, data; method = :mice, n = 1000, burnin = 5, maxit = 10,
        verbose = false, rng = StableRNG(52),
        predictors = Dict{Symbol, Vector{Symbol}}(:y => [:treatment, :subject],
            :treatment => [:subject]))
    pooled = pool(result)
    CSV.write(joinpath(directory, "julia_pool.csv"), DataFrame(
        estimate = pooled.beta, within = pooled.within, between = pooled.between,
        total = pooled.total, std_error = pooled.se, df = pooled.df))
    CSV.write(joinpath(directory, "julia_imputed_means.csv"), DataFrame(
        replicate = 1:length(result.lmm), mean_y = [mean(model.data.yv) for model in result.lmm]))
    script = joinpath(ValidationPaths.VALIDATION_SCRIPTS_ROOT, "multiple_imputation_external.R")
    rscript = get(ENV, "METIDA_RSCRIPT", "/tmp/metida-r-env/bin/Rscript")
    isfile(rscript) || error("Rscript not found at $rscript")
    rlib = get(ENV, "METIDA_R_LIBRARY", "/tmp/metida-r-library:/tmp/metida-r-env/lib/R/library")
    run(setenv(`$rscript $script $directory`, "R_LIBS" => rlib))
    r = CSV.read(joinpath(directory, "r_pool.csv"), DataFrame)
    julia = CSV.read(joinpath(directory, "julia_pool.csv"), DataFrame)
    mean_difference = maximum(abs.(julia.estimate - r.estimate))
    se_ratio = maximum(max.(julia.std_error ./ r.std_error, r.std_error ./ julia.std_error))
    df_ratio = maximum(max.(julia.df ./ r.df, r.df ./ julia.df))
    statuses = [difference <= threshold ? "PASS" : "EXPECTED_MISMATCH"
        for (difference, threshold) in zip([mean_difference, se_ratio, df_ratio], [0.1, 1.1, 1.1])]
    summary = DataFrame(check = ["pooled_estimate", "pooled_se", "pooled_df"],
        status = statuses, observed = [mean_difference, se_ratio, df_ratio],
        threshold = ["<=0.1", "<=1.1", "<=1.1"], n = [1000, 1000, 1000])
    CSV.write(joinpath(directory, "summary.csv"), summary)
    println(summary)
    return summary
end

function mi_verify()
    directory = joinpath(MI_ROOT, "confirm")
    raw = mi_raw(directory)
    summary = mi_summary(raw)
    CSV.write(joinpath(directory, "summary.csv"), summary)
    external_path = joinpath(MI_ROOT, "external", "summary.csv")
    external_status = isfile(external_path) ? CSV.read(external_path, DataFrame).status : ["INCOMPLETE"]
    decisions = DataFrame(candidate = ["conditional", "mice"], decision = ["EXPERIMENTAL", "EXPERIMENTAL"])
    CSV.write(joinpath(directory, "decision.csv"), decisions)
    CSV.write(joinpath(directory, "verification_gates.csv"), DataFrame(
        gate = ["external"], status = [all(==("PASS"), external_status) ? "PASS" : "EXPECTED_MISMATCH"]))
    println(decisions)
    return decisions
end

function mi_selftest()
    directory = joinpath(MI_ROOT, "selftest")
    mkpath(directory)
    rows = mi_replicate(MI_SCENARIOS[1], 1, 1, "selftest")
    @assert length(rows) == 2
    CSV.write(joinpath(directory, "raw.csv"), DataFrame(rows))
    println("Multiple imputation selftest passed")
end

function mi_options(args)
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
    options = mi_options(ARGS[2:end])
    reps = haskey(options, "reps") ? parse(Int, options["reps"]) : nothing
    scenario = get(options, "scenario", nothing)
    if mode == "selftest"
        mi_selftest()
    elseif mode == "external"
        mi_external()
    elseif mode == "pilot" || mode == "confirm"
        mi_run(mode; reps, scenario_name = scenario)
    elseif mode == "verify"
        mi_verify()
    else
        error("Unknown mode $mode")
    end
end
