include(joinpath(@__DIR__, "constrained_inference.jl"))
include(joinpath(@__DIR__, "boundary_inference_common.jl"))
include(joinpath(@__DIR__, "boundary_information.jl"))
include(joinpath(@__DIR__, "boundary_cr2.jl"))
include(joinpath(@__DIR__, "boundary_bootstrap.jl"))
include(joinpath(@__DIR__, "boundary_verify.jl"))

function bi_analytic_replicate(lmm, scenario, scenario_index, replicate, phase)
    seed, fit_ok, estimated_rho, boundary = bi_prepare_replicate!(lmm, scenario,
        scenario_index, replicate, phase)
    base = fit_ok ? ci_unconstrained_state(lmm) : CIState()
    info_states = fit_ok ? bi_information_states(lmm, base) : Dict("OIM" => base,
        "EIM" => CIState(), "AI" => CIState())
    cr_fits = Dict(kind => bi_cr_fit(lmm, base, kind) for kind in ["CR0", "CR2", "CR3"])
    rows = NamedTuple[]
    for candidate in ["OIM", "EIM", "AI"]
        state = info_states[candidate]
        for (name, L, term) in ci_contrasts(lmm)
            inf = fit_ok && state.ok ? ci_inference(lmm, state, L, term) : ci_missing_inference()
            push!(rows, ci_row(phase, scenario, scenario_index, replicate, seed, candidate,
                name, boundary, estimated_rho, fit_ok, state, inf))
        end
    end
    for candidate in ["CR0", "CR2", "CR3"]
        fit = cr_fits[candidate]
        for (name, L, term) in ci_contrasts(lmm)
            inf = fit_ok ? bi_cr_inference(lmm, fit, L) : ci_missing_inference()
            push!(rows, ci_row(phase, scenario, scenario_index, replicate, seed, candidate,
                name, boundary, estimated_rho, fit_ok, fit.state, inf))
        end
    end
    return DataFrame(rows)
end

function bi_cr_external_check()
    directory = joinpath(BI_ROOT, "external-r")
    vc_oracle = CSV.read(joinpath(directory, "cr2_vcov.csv"), DataFrame)
    coef_oracle = CSV.read(joinpath(directory, "cr2_coef.csv"), DataFrame)
    data = CSV.read(joinpath(ValidationPaths.TEST_ROOT, "csv", "sleepstudy.csv"), DataFrame)
    data.Subject = string.(data.Subject)
    lmm = Metida.LMM(@formula(Reaction ~ Days), data;
        random = Metida.VarEffect(Metida.@covstr(1 | Subject), Metida.SI))
    Metida.fit!(lmm; io = IOBuffer(), maxthreads = 1)
    base = ci_unconstrained_state(lmm)
    fit = bi_cr_fit(lmm, base, "CR2")
    fit.state.ok || error("Julia CR2 fit failed")
    reference = [vc_oracle.value[findfirst(r -> r.i == i && r.j == j, eachrow(vc_oracle))]
        for i in 1:2, j in 1:2]
    isapprox(fit.state.c, reference; rtol = 1e-7, atol = 1e-7) ||
        error("CR2 covariance mismatch: $(fit.state.c) vs $reference")
    for i in 1:2
        l = zeros(2); l[i] = 1
        inf = bi_cr_inference(lmm, fit, reshape(l, 1, :))
        isapprox(inf.se, coef_oracle.SE[i]; rtol = 1e-7, atol = 1e-7) ||
            error("CR2 SE mismatch at $i")
        isapprox(inf.df, coef_oracle.df_Satt[i]; rtol = 1e-6, atol = 1e-6) ||
            error("CR2 DDF mismatch at $i: $(inf.df) vs $(coef_oracle.df_Satt[i])")
    end
    aht_oracle = CSV.read(joinpath(directory, "cr2_aht.csv"), DataFrame)
    aht = bi_cr_inference(lmm, fit, Matrix{Float64}(I, 2, 2))
    isapprox(aht.stat, aht_oracle.Fstat[1]; rtol = 1e-6, atol = 1e-6) ||
        error("AHT statistic mismatch: $(aht.stat) vs $(aht_oracle.Fstat[1])")
    isapprox(aht.df, aht_oracle.df_denom[1]; rtol = 1e-6, atol = 1e-6) ||
        error("AHT DDF mismatch: $(aht.df) vs $(aht_oracle.df_denom[1])")
    isapprox(aht.pvalue, aht_oracle.p_val[1]; rtol = 1e-6, atol = 1e-8) ||
        error("AHT p-value mismatch")
    println("R clubSandwich CR2 scalar checks passed")
end

function bi_bootstrap_external_check()
    numeric(x) = x isa Number ? Float64(x) : (x == "NA" ? NaN : parse(Float64, x))
    directory = joinpath(BI_ROOT, "external-r")
    test = CSV.read(joinpath(directory, "bootstrap_test.csv"), DataFrame)
    ref = CSV.read(joinpath(directory, "bootstrap_ref.csv"), DataFrame).reference
    observed = test.stat[findfirst(==("LRT"), test.method)]
    s = bi_pb_summaries(observed, 1, ref)
    pb_row = test[findfirst(==("PBtest"), test.method), :]
    isapprox(s.pb, numeric(pb_row[Symbol("p.value")]); atol = 1e-12) || error("PBtest formula mismatch")
    gamma_row = test[findfirst(==("Gamma"), test.method), :]
    isapprox(s.gamma, numeric(gamma_row[Symbol("p.value")]); atol = 1e-12, rtol = 1e-10) ||
        error("PB Gamma formula mismatch")
    bartlett_row = test[findfirst(==("Bartlett"), test.method), :]
    isapprox(s.bartlett, numeric(bartlett_row[Symbol("p.value")]); atol = 1e-12, rtol = 1e-10) ||
        error("PB Bartlett formula mismatch")
    f_row = test[findfirst(==("F"), test.method), :]
    fdf = numeric(f_row.ddf)
    if fdf > 0
        isapprox(s.df, fdf; atol = 1e-8, rtol = 1e-8) || error("PB F DDF mismatch")
        isapprox(s.pf, numeric(f_row[Symbol("p.value")]); atol = 1e-12, rtol = 1e-8) ||
            error("PB F p-value mismatch")
    else
        isnan(s.df) || error("PB F DDF existence guard mismatch")
    end
    println("R pbkrtest bootstrap summary checks passed")
end

const BI_BOOTSTRAP_SCENARIOS = [
    "primary_n6_r0p99", "primary_n6_r1p0",
    "primary_n12_r0p99", "primary_n12_r1p0",
    "primary_n24_r0p99", "primary_n24_r1p0",
    "unbalanced_n12_r1p0", "varscale2p0_n12_r1p0", "primary_n24_r0p8",
]

function bi_main()
    isempty(ARGS) && error("Mode required: selftest, profile, pilot, confirm, verify")
    mode = ARGS[1]
    options = bi_options(ARGS[2:end])
    method = get(options, "method", "information")
    reps = haskey(options, "reps") ? parse(Int, options["reps"]) : nothing
    scenario = get(options, "scenario", nothing)
    if mode == "selftest"
        bv_decision_selftest()
        ci_selftest()
        bi_information_selftest()
        bi_ml_selftest()
    elseif mode == "external-information"
        bi_information_external_check()
    elseif mode == "external-cr2"
        bi_cr_external_check()
    elseif mode == "ml-selftest"
        bi_ml_selftest()
    elseif mode == "external-bootstrap"
        bi_bootstrap_external_check()
    elseif mode == "verify"
        if method == "analytic" || method == "information"
            bv_verify_analytic()
        elseif method == "bootstrap"
            bv_verify_bootstrap()
        else
            error("Unknown verify method $method")
        end
    elseif mode == "profile"
        method == "information" || error("Only information profile is currently available")
        bi_information_profile()
    elseif mode == "pilot" || mode == "confirm"
        if method == "information"
            bi_run(method, mode, bi_information_replicate, ["OIM", "EIM", "AI"];
                reps_override = reps, only_scenario = scenario)
        elseif method == "cr2"
            bi_run(method, mode, bi_cr_replicate, ["CR0", "CR2", "CR3"];
                reps_override = reps, only_scenario = scenario)
        elseif method == "analytic"
            bi_run(method, mode, bi_analytic_replicate, ["OIM", "EIM", "AI", "CR0", "CR2", "CR3"];
                reps_override = reps, only_scenario = scenario)
        elseif method == "bootstrap"
            nsim = haskey(options, "nsim") ? parse(Int, options["nsim"]) : (mode == "confirm" ? 999 : 199)
            bootstrap_reps = reps === nothing ? (mode == "confirm" ? 2_000 : 200) : reps
            runner = (l, s, i, r, p) -> bi_bootstrap_replicate(l, s, i, r, p, nsim)
            bi_run(method, mode, runner, ["PBtest", "PB-F"];
                reps_override = bootstrap_reps, only_scenario = scenario,
                scenario_names = scenario === nothing ? BI_BOOTSTRAP_SCENARIOS : nothing,
                run_tag = "_B$nsim", nsim = nsim)
        else
            error("Unknown method $method")
        end
    else
        error("Unknown mode $mode")
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    bi_main()
end
