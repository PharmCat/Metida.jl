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

function bi_run_config(method, phase, reps_primary, reps_secondary; candidates,
        scenarios, run_tag = "", nsim = 0, enriched_path = nothing)
    all_scenarios = bi_scenarios()
    indices = Dict(s.name => i for (i, s) in enumerate(all_scenarios))
    return si_common_config(Dict{String, String}(
        "method" => method,
        "phase" => phase,
        "run_tag" => run_tag,
        "nsim" => string(nsim),
        "seed_algorithm" => "bi_seed_v1",
        "candidates" => join(candidates, ";"),
        "contrasts" => join(CI_CONTRASTS, ";"),
        "scenarios" => join(getproperty.(scenarios, :name), ";"),
        "scenario_indices" => join(["$(s.name)=$(indices[s.name])" for s in scenarios], ";"),
        "rho_tolerance" => string(CI_TAU),
        "replicates_primary" => string(reps_primary),
        "replicates_secondary" => string(reps_secondary),
        "boundary_enriched_sha256" => isnothing(enriched_path) ? "not_applicable" : si_file_hash(enriched_path),
    ))
end

function bi_metadata(method, phase, directory, reps_primary, reps_secondary; candidates,
        scenarios, run_tag = "", nsim = 0, enriched_path = nothing)
    mkpath(directory)
    config = bi_run_config(method, phase, reps_primary, reps_secondary; candidates,
        scenarios, run_tag, nsim, enriched_path)
    return si_prepare_metadata(joinpath(directory, "metadata.csv"), config)
end

function bi_complete_replicates(path, scenario, scenario_index, phase, candidates, reps)
    return si_resume_file(path, scenario, scenario_index, phase, candidates, CI_CONTRASTS,
        bi_seed, reps)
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
        reps_override = nothing, only_scenario = nothing, scenario_names = nothing, run_tag = "", nsim = 0)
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
    enriched_path = nothing
    if phase == "confirm" && method in ("analytic", "bootstrap")
        pilot_tag = method == "bootstrap" ? "_B199" : ""
        enriched_path = joinpath(BI_ROOT, method, "pilot" * pilot_tag, "boundary_enriched.csv")
        isfile(enriched_path) || error("Run pilot before confirm: missing $enriched_path")
        frozen = joinpath(directory, "boundary_enriched_frozen.csv")
        mkpath(directory)
        if isfile(frozen)
            si_file_hash(frozen) == si_file_hash(enriched_path) ||
                error("Frozen boundary-enriched scenarios differ from the pilot source")
        else
            cp(enriched_path, frozen)
        end
    end
    bi_metadata(method, phase, directory, reps_primary, reps_secondary; candidates,
        scenarios, run_tag, nsim, enriched_path)
    expected_rows = length(candidates) * length(CI_CONTRASTS)
    Threads.@threads for scenario in scenarios
        reps = scenario.primary ? reps_primary : reps_secondary
        path = joinpath(directory, "raw_$(scenario.name).csv")
        completed = bi_complete_replicates(path, scenario.name, indices[scenario.name], phase,
            candidates, reps)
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
    if phase == "pilot" && method in ("analytic", "bootstrap") && !isempty(raw)
        CSV.write(joinpath(directory, "boundary_enriched.csv"), bv_enriched(raw))
    end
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
