include(joinpath(@__DIR__, "validation_init.jl"))
include(joinpath(@__DIR__, "simulation_integrity.jl"))
import Optim
import ForwardDiff

const CI_TAU = 1e-8
const CI_RHOS = [0.8, 0.9, 0.95, 0.99, 0.995, 0.999, 1.0]
const CI_SUBJECTS = [12, 24, 48]
const CI_THETA = [0.4555842906225843, 0.3676561978014226, NaN,
    0.14368242865088823, 0.20565739028506547]
const CI_ROOT = normpath(get(ENV, "METIDA_CONSTRAINED_OUT",
    ValidationPaths.outpath("constrained_inference")))
const CI_CANDIDATES = ["U", "C-known", "C-est", "residual", "contain"]
const CI_CONTRASTS = ["sequence", "period", "formulation"]
const CI_ROWS_PER_REPLICATE = length(CI_CANDIDATES) * length(CI_CONTRASTS)

struct CIScenario
    name::String
    nsubj::Int
    rho::Float64
    balanced::Bool
    varscale::Float64
    primary::Bool
end

mutable struct CIState
    ok::Bool
    status::String
    theta::Vector{Float64}
    beta::Vector{Float64}
    c::Matrix{Float64}
    a::Matrix{Float64}
    grads::Vector{Matrix{Float64}}
    reml::Float64
    gradnorm::Float64
    hmin::Float64
    constrained::Bool
end

CIState() = CIState(false, "not computed", Float64[], Float64[], zeros(0, 0),
    zeros(0, 0), Matrix{Float64}[], NaN, NaN, NaN, false)

ci_mean(x) = isempty(x) ? NaN : sum(x) / length(x)

function ci_quantile(x::AbstractVector, p::Real)
    isempty(x) && return NaN
    v = sort!(collect(x))
    pos = 1 + (length(v) - 1) * p
    lo = floor(Int, pos)
    hi = ceil(Int, pos)
    lo == hi && return v[lo]
    return v[lo] + (pos - lo) * (v[hi] - v[lo])
end

function ci_sd(x::AbstractVector)
    n = length(x)
    n < 2 && return NaN
    m = ci_mean(x)
    return sqrt(sum((v - m)^2 for v in x) / (n - 1))
end

function ci_seed(phase::String, scenario_index::Int, replicate::Int)
    offset = phase == "confirm" ? 9_000_000_000 : 2_026_000_000
    return offset + scenario_index * 1_000_000 + replicate
end

function ci_scenarios()
    scenarios = CIScenario[]
    for n in CI_SUBJECTS, rho in CI_RHOS
        rname = replace(string(rho), "." => "p")
        push!(scenarios, CIScenario("primary_n$(n)_r$(rname)", n, rho, true, 1.0, true))
    end
    for n in [12, 24], rho in [0.95, 0.99, 1.0]
        rname = replace(string(rho), "." => "p")
        push!(scenarios, CIScenario("unbalanced_n$(n)_r$(rname)", n, rho, false, 1.0, false))
    end
    for n in [12, 24], rho in [0.99, 1.0], scale in [0.5, 2.0]
        rname = replace(string(rho), "." => "p")
        sname = replace(string(scale), "." => "p")
        push!(scenarios, CIScenario("varscale$(sname)_n$(n)_r$(rname)", n, rho, true, scale, false))
    end
    return scenarios
end

function ci_design(scenario::CIScenario)
    subject = String[]
    sequence = String[]
    period = String[]
    formulation = String[]
    for s in 1:scenario.nsubj
        seq = isodd(s) ? "1" : "2"
        forms = seq == "1" ? ["1", "2", "1", "2"] : ["2", "1", "2", "1"]
        for p in 1:4
            if !scenario.balanced && s % 8 == 0 && p == 4
                continue
            end
            push!(subject, string(s))
            push!(sequence, seq)
            push!(period, string(p))
            push!(formulation, forms[p])
        end
    end
    return DataFrame(subject = subject, sequence = sequence, period = period,
        formulation = formulation, var = zeros(length(subject)))
end

function ci_model(data::DataFrame)
    return Metida.LMM(@formula(var ~ sequence + period + formulation), data;
        random = Metida.VarEffect(Metida.@covstr(formulation | subject), Metida.CSH),
        repeated = Metida.VarEffect(Metida.@covstr(formulation | subject), Metida.DIAG))
end

function ci_true_theta(scenario::CIScenario)
    theta = copy(CI_THETA)
    theta[1] *= sqrt(scenario.varscale)
    theta[2] *= sqrt(scenario.varscale)
    theta[3] = scenario.rho
    return theta
end

function ci_contrasts(lmm)
    return [(CI_CONTRASTS[i], Metida.lcontrast(lmm, i + 1; contrasts = :typeiii), i + 1)
        for i in 1:3]
end

function ci_embed(template::AbstractVector, free, values)
    T = promote_type(eltype(template), eltype(values))
    theta = Vector{T}(template)
    for (j, i) in enumerate(free)
        theta[i] = values[j]
    end
    return theta
end

function ci_objective(lmm, template, free, values)
    theta = ci_embed(template, free, values)
    all(isfinite, theta) || return Inf
    any(i -> theta[i] <= 0, findall(==(Symbol(:var)), lmm.covstr.ct)) && return Inf
    value = Metida.reml_sweep_β(lmm, lmm.dv, theta; maxthreads = 1)[1]
    return isfinite(value) ? value : Inf
end

function ci_natural_hessian(lmm, template, free, theta_free)
    f(x) = ci_objective(lmm, template, free, x)
    n = length(theta_free)
    H = zeros(n, n)
    x = copy(theta_free)
    for j in 1:n
        h = max(abs(theta_free[j]), 1.0) * cbrt(eps(Float64))
        x[j] = theta_free[j] + h
        gp = ForwardDiff.gradient(f, x)
        x[j] = theta_free[j] - h
        gm = ForwardDiff.gradient(f, x)
        x[j] = theta_free[j]
        H[:, j] .= (gp .- gm) ./ (2h)
    end
    return Symmetric((H .+ H') ./ 2)
end

function ci_gradients(lmm, template, free, theta_free, beta, c)
    f(x) = Metida.sweep_β_cov(lmm, lmm.dv, ci_embed(template, free, x), beta;
        maxthreads = 1)
    jic = ForwardDiff.jacobian(f, theta_free)
    p = size(c, 1)
    grads = Matrix{Float64}[]
    for j in eachindex(free)
        gic = reshape(view(jic, :, j), p, p)
        push!(grads, -c * gic * c)
    end
    return grads
end

function ci_inverse_hessian(H; require_pd = false)
    all(isfinite, H) || return nothing, NaN, "non-finite Hessian"
    es = eigen(Symmetric((H .+ H') ./ 2))
    hmin = minimum(es.values)
    scale = maximum(abs, es.values)
    tol = scale * sqrt(eps(Float64)) * size(H, 1)
    keep = findall(x -> x > tol, es.values)
    if require_pd && length(keep) != size(H, 1)
        return nothing, hmin, "free Hessian is not positive definite"
    end
    isempty(keep) && return nothing, hmin, "Hessian has no usable directions"
    Q = view(es.vectors, :, keep)
    A = 2 .* (Q * Diagonal(1.0 ./ view(es.values, keep)) * Q')
    return Matrix(A), hmin, length(keep) == size(H, 1) ? "ok" : "reduced Hessian"
end

function ci_unconstrained_state(lmm)
    state = CIState()
    Metida.isfitted(lmm) || return state
    theta = Metida.theta(lmm)
    beta = copy(lmm.result.beta)
    c = copy(lmm.result.c)
    free = collect(eachindex(theta))
    A, hmin, status = ci_inverse_hessian(lmm.result.h)
    A === nothing && return CIState(false, status, theta, beta, c, zeros(0, 0),
        Matrix{Float64}[], lmm.result.reml, NaN, hmin, false)
    grads = ci_gradients(lmm, theta, free, theta, beta, c)
    return CIState(true, status, theta, beta, c, A, grads, lmm.result.reml,
        NaN, hmin, false)
end

function ci_constrained_state(lmm, start_theta::Vector{Float64}, fixed::Dict{Int, Float64})
    state = CIState()
    state.constrained = true
    free = [i for i in eachindex(start_theta) if !haskey(fixed, i)]
    isempty(free) && return CIState(false, "no free parameters", copy(start_theta), Float64[],
        zeros(0, 0), zeros(0, 0), Matrix{Float64}[], NaN, NaN, NaN, true)
    all(i -> lmm.covstr.ct[i] == :var, free) ||
        return CIState(false, "only variance parameters may remain free in this study",
            copy(start_theta), Float64[], zeros(0, 0), zeros(0, 0), Matrix{Float64}[],
            NaN, NaN, NaN, true)
    template = copy(start_theta)
    for (i, value) in fixed
        template[i] = value
    end
    theta0 = copy(start_theta[free])
    all(x -> x > 0 && isfinite(x), theta0) || (theta0 = copy(CI_THETA[free]))
    any(x -> !isfinite(x), theta0) && (theta0 = fill(0.3, length(free)))
    x0 = log.(theta0)
    f_log(x) = ci_objective(lmm, template, free, exp.(x))
    options = Optim.Options(g_abstol = 1e-8, x_abstol = 1e-10, f_abstol = 1e-10,
        iterations = 200, time_limit = 30, store_trace = false, show_trace = false)
    result = nothing
    status = "optimizer failed"
    try
        td = Optim.TwiceDifferentiable(f_log, x0; autodiff = :forward)
        result = Optim.optimize(td, x0, Metida.NEWTON_OM, options)
        status = Optim.converged(result) ? "ok" : "Newton did not converge"
    catch err
        status = "Newton error: $(typeof(err))"
    end
    if result === nothing || !Optim.converged(result) || !isfinite(Optim.minimum(result))
        try
            fallback = Optim.optimize(f_log, x0, Optim.BFGS(), options; autodiff = :forward)
            if result === nothing || (Optim.converged(fallback) && Optim.minimum(fallback) < Optim.minimum(result))
                result = fallback
            end
            status = Optim.converged(result) ? "ok (BFGS fallback)" : "optimizer did not converge"
        catch err
            status = "optimizer error: $(typeof(err))"
        end
    end
    result === nothing && return CIState(false, status, copy(template), Float64[], zeros(0, 0),
        zeros(0, 0), Matrix{Float64}[], NaN, NaN, NaN, true)
    xmin = Optim.minimizer(result)
    theta_free = exp.(xmin)
    theta = ci_embed(template, free, theta_free)
    reml, beta, iC, _, noerrors = Metida.reml_sweep_β(lmm, lmm.dv, theta; maxthreads = 1)
    if !noerrors || !isfinite(reml) || !all(isfinite, beta) || rank(iC) != size(iC, 1)
        return CIState(false, "invalid constrained REML solution", theta, beta, zeros(0, 0),
            zeros(0, 0), Matrix{Float64}[], reml, NaN, NaN, true)
    end
    c = inv(iC)
    if !all(isfinite, c) || any(x -> !(x > 0), diag(c))
        return CIState(false, "invalid fixed-effect covariance", theta, beta, c,
            zeros(0, 0), Matrix{Float64}[], reml, NaN, NaN, true)
    end
    H = ci_natural_hessian(lmm, template, free, theta_free)
    A, hmin, hstatus = ci_inverse_hessian(H; require_pd = true)
    gradnorm = try
        g = ForwardDiff.gradient(f_log, xmin)
        maximum(abs, g)
    catch
        NaN
    end
    ok = Optim.converged(result) && A !== nothing && isfinite(gradnorm) && gradnorm < 1e-5
    final_status = ok ? status : (!Optim.converged(result) ? status :
        (A === nothing ? hstatus : "free gradient norm $(gradnorm)"))
    A === nothing && return CIState(false, final_status, theta, beta, c, zeros(0, 0),
        Matrix{Float64}[], reml, gradnorm, hmin, true)
    grads = ci_gradients(lmm, template, free, theta_free, beta, c)
    return CIState(ok, final_status, theta, beta, c, A, grads, reml, gradnorm, hmin, true)
end

function ci_satter_df(state::CIState, l::AbstractVector, c, residual_df)
    return ci_satter_df(state, reshape(l, 1, :), c, residual_df)
end

function ci_clamp_df(raw, residual_df)
    !isfinite(raw) && return NaN
    raw <= 0 && return NaN
    return clamp(raw, 1.0, Float64(residual_df))
end

function ci_satter_df(state::CIState, L::AbstractMatrix, c, residual_df)
    state.ok || return NaN, NaN
    lcl = L * c * L'
    lclr = rank(lcl)
    lclr == 0 && return NaN, NaN
    lcls = Symmetric((lcl .+ lcl') ./ 2)
    es = eigen(lcls)
    pl = es.vectors' * L
    nl = size(lcls, 1)
    rng = (nl - lclr + 1):nl
    vm = zeros(lclr)
    em = 0.0
    g = zeros(length(state.grads))
    for (i, k) in enumerate(rng)
        plm = view(pl, k, :)
        for j in eachindex(g)
            g[j] = dot(plm, state.grads[j], plm)
        end
        d = dot(g, state.a, g)
        !(d > 0 && isfinite(d)) && return NaN, NaN
        vm[i] = 2 * es.values[k]^2 / d
        if vm[i] > 2.0
            em += vm[i] / (vm[i] - 2.0)
        end
    end
    raw = lclr == 1 ? vm[1] : 2em / (em - lclr)
    return raw, ci_clamp_df(raw, residual_df)
end

function ci_inference(lmm, state::CIState, L::AbstractMatrix, term::Int; ddf = :satter)
    reduced = Metida.rankx(lmm) == Metida.coefn(lmm) ? L : L[:, lmm.pivotvec]
    q = reduced * state.c * reduced'
    ndf = rank(q)
    estimate = reduced * state.beta
    stat = ndf > 0 && state.ok ? dot(estimate, inv(q), estimate) / ndf : NaN
    raw_df = NaN
    df = NaN
    if state.ok && ndf > 0
        if ddf == :satter
            raw_df, df = ci_satter_df(state, reduced, state.c, Metida.dof_residual(lmm))
        elseif ddf == :residual
            raw_df = Float64(Metida.dof_residual(lmm))
            df = raw_df
        elseif ddf == :contain
            raw_df = Float64(Metida.dof_contain_f(lmm, term))
            df = raw_df
        end
    end
    pvalue = ndf > 0 && isfinite(df) && df > 0 && isfinite(stat) ? ccdf(FDist(ndf, df), stat) : NaN
    est = length(estimate) == 1 ? estimate[1] : NaN
    se = size(q, 1) == 1 && q[1] > 0 ? sqrt(q[1]) : NaN
    lo = NaN
    hi = NaN
    if size(q, 1) == 1 && isfinite(df) && df > 0 && isfinite(se)
        width = se * quantile(TDist(df), 0.975)
        lo = est - width
        hi = est + width
    end
    return (estimate = est, se = se, stat = stat, ndf = ndf,
        raw_df = raw_df, df = df, pvalue = pvalue, lo = lo, hi = hi)
end

function ci_missing_inference()
    return (estimate = NaN, se = NaN, stat = NaN, ndf = 0,
        raw_df = NaN, df = NaN, pvalue = NaN, lo = NaN, hi = NaN)
end

function ci_row(phase, scenario, scenario_index, replicate, seed, candidate, contrast,
        boundary, estimated_rho, fit_ok, state, inf)
    covered = isfinite(inf.lo) && isfinite(inf.hi) ? (inf.lo <= 0.0 <= inf.hi) : NaN
    return (phase = phase, scenario = scenario.name, scenario_index = scenario_index,
        replicate = replicate, seed = seed, candidate = candidate, contrast = contrast,
        nsubj = scenario.nsubj, true_rho = scenario.rho, estimated_rho = estimated_rho,
        balanced = scenario.balanced, varscale = scenario.varscale, primary = scenario.primary,
        boundary = boundary, fit_ok = fit_ok, state_ok = state.ok, status = state.status,
        constrained = state.constrained, theta = join(state.theta, ";"), reml = state.reml,
        gradnorm = state.gradnorm, hmin = state.hmin, estimate = inf.estimate, se = inf.se,
        stat = inf.stat, ndf = inf.ndf, raw_df = inf.raw_df, df = inf.df,
        pvalue = inf.pvalue, ci_lo = inf.lo, ci_hi = inf.hi, covered = covered)
end

function ci_set_response!(lmm, y)
    copyto!(lmm.data.yv, y)
    for (i, block) in enumerate(lmm.covstr.vcovblock)
        copyto!(lmm.dv.yv[i], y[block])
    end
    return lmm
end

function ci_replicate_rows(lmm, scenario, scenario_index, replicate, phase)
    seed = ci_seed(phase, scenario_index, replicate)
    theta_true = ci_true_theta(scenario)
    beta_true = zeros(Metida.rankx(lmm))
    y = Metida.rand(StableRNG(seed), lmm, theta_true, beta_true)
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
    U = fit_ok ? ci_unconstrained_state(lmm) : CIState()
    C_known = fit_ok ? ci_constrained_state(lmm, Metida.theta(lmm), Dict(3 => scenario.rho)) : CIState()
    C_est = if !fit_ok
        CIState()
    elseif boundary
        ci_constrained_state(lmm, Metida.theta(lmm), Dict(3 => estimated_rho < 0 ? -1.0 : 1.0))
    else
        U
    end
    states = Dict("U" => U, "C-known" => C_known, "C-est" => C_est,
        "residual" => U, "contain" => U)
    rows = NamedTuple[]
    for candidate in CI_CANDIDATES
        state = states[candidate]
        for (name, L, term) in ci_contrasts(lmm)
            inf = if fit_ok && state.ok
                ddf = candidate in ("residual", "contain") ? Symbol(candidate) : :satter
                ci_inference(lmm, state, L, term; ddf = ddf)
            else
                ci_missing_inference()
            end
            push!(rows, ci_row(phase, scenario, scenario_index, replicate, seed, candidate,
                name, boundary, estimated_rho, fit_ok, state, inf))
        end
    end
    return DataFrame(rows)
end

function ci_complete_replicates(path, scenario, scenario_index, phase, reps)
    return si_resume_file(path, scenario, scenario_index, phase, CI_CANDIDATES, CI_CONTRASTS,
        ci_seed, reps)
end

function ci_run_config(phase, reps_primary, reps_secondary; scenarios = ci_scenarios(),
        enriched_path = nothing)
    all_scenarios = ci_scenarios()
    indices = Dict(s.name => i for (i, s) in enumerate(all_scenarios))
    return si_common_config(Dict{String, String}(
        "method" => "constrained",
        "phase" => phase,
        "seed_algorithm" => "ci_seed_v1",
        "candidates" => join(CI_CANDIDATES, ";"),
        "contrasts" => join(CI_CONTRASTS, ";"),
        "scenarios" => join(getproperty.(scenarios, :name), ";"),
        "scenario_indices" => join(["$(s.name)=$(indices[s.name])" for s in scenarios], ";"),
        "rho_tolerance" => string(CI_TAU),
        "replicates_primary" => string(reps_primary),
        "replicates_secondary" => string(reps_secondary),
        "boundary_enriched_sha256" => isnothing(enriched_path) ? "not_applicable" : si_file_hash(enriched_path),
    ))
end

function ci_metadata(phase, path, reps_primary, reps_secondary; scenarios = ci_scenarios(),
        enriched_path = nothing)
    config = ci_run_config(phase, reps_primary, reps_secondary; scenarios, enriched_path)
    return si_prepare_metadata(path, config)
end

function ci_write_boundary_enriched(pilot_raw, path)
    u = filter(row -> row.candidate == "U" && row.contrast == "sequence" && row.primary, pilot_raw)
    grouped = combine(groupby(u, :scenario), :boundary => (x -> ci_mean(Float64.(x))) => :boundary_rate)
    filter!(:boundary_rate => >=(0.05), grouped)
    CSV.write(path, grouped)
    return grouped
end

function ci_combine_raw(directory, scenarios)
    files = [joinpath(directory, "raw_$(s.name).csv") for s in scenarios]
    frames = [CSV.read(file, DataFrame) for file in files if isfile(file)]
    raw = isempty(frames) ? DataFrame() : vcat(frames...; cols = :union)
    CSV.write(joinpath(directory, "raw.csv"), raw)
    return raw
end

function ci_run(phase; reps_override = nothing, only_scenario = nothing)
    scenarios = ci_scenarios()
    if only_scenario !== nothing
        scenarios = filter(s -> s.name == only_scenario, scenarios)
        isempty(scenarios) && error("Unknown scenario $only_scenario")
    end
    all_scenarios = ci_scenarios()
    indices = Dict(s.name => i for (i, s) in enumerate(all_scenarios))
    reps_primary = reps_override === nothing ? (phase == "confirm" ? 10_000 : 500) : reps_override
    reps_secondary = reps_override === nothing ? (phase == "confirm" ? 2_000 : 500) : reps_override
    directory = joinpath(CI_ROOT, phase)
    mkpath(directory)
    BLAS.set_num_threads(1)
    enriched = nothing
    if phase == "confirm"
        enriched = joinpath(CI_ROOT, "pilot", "boundary_enriched.csv")
        isfile(enriched) || error("Run pilot before confirm: missing $enriched")
        frozen = joinpath(directory, "boundary_enriched_frozen.csv")
        if isfile(frozen)
            si_file_hash(frozen) == si_file_hash(enriched) ||
                error("Frozen boundary-enriched scenarios differ from the pilot source")
        else
            cp(enriched, frozen)
        end
    end
    ci_metadata(phase, joinpath(directory, "metadata.csv"), reps_primary, reps_secondary;
        scenarios, enriched_path = enriched)
    Threads.@threads for scenario in scenarios
        reps = scenario.primary ? reps_primary : reps_secondary
        path = joinpath(directory, "raw_$(scenario.name).csv")
        completed = ci_complete_replicates(path, scenario.name, indices[scenario.name], phase, reps)
        lmm = ci_model(ci_design(scenario))
        started = time()
        for replicate in 1:reps
            replicate in completed && continue
            rows = ci_replicate_rows(lmm, scenario, indices[scenario.name], replicate, phase)
            CSV.write(path, rows; append = isfile(path))
            if replicate % 100 == 0 || replicate == reps
                println("$phase $(scenario.name): $replicate/$reps, elapsed=$(round(time() - started; digits = 1))s")
                flush(stdout)
            end
        end
    end
    raw = ci_combine_raw(directory, scenarios)
    if phase == "pilot" && !isempty(raw)
        enriched = ci_write_boundary_enriched(raw, joinpath(directory, "boundary_enriched.csv"))
        println("Boundary-enriched scenarios: ", nrow(enriched))
    end
    if !isempty(raw)
        summary = ci_summarize(raw)
        CSV.write(joinpath(directory, "summary.csv"), summary)
    end
    return raw
end

function ci_wilson(k::Int, n::Int; side = :upper, confidence = 0.95)
    n == 0 && return NaN
    z = quantile(Normal(), confidence)
    p = k / n
    den = 1 + z^2 / n
    center = (p + z^2 / (2n)) / den
    half = z * sqrt(p * (1 - p) / n + z^2 / (4n^2)) / den
    return side == :upper ? min(1.0, center + half) : max(0.0, center - half)
end

function ci_group_summary(key, group)
    p = Float64.(group.pvalue)
    available = isfinite.(p)
    pav = p[available]
    covered = Float64.(group.covered)
    covmask = isfinite.(covered)
    cov = covered[covmask]
    dfs = Float64.(group.df)
    dfs = dfs[isfinite.(dfs)]
    n = nrow(group)
    r05 = count(<(0.05), pav)
    r01 = count(<(0.01), pav)
    return merge((scenario = key.scenario, candidate = key.candidate,
        contrast = key.contrast, stratum = key.stratum, n = n,
        n_available = length(pav), availability = length(pav) / n,
        n_boundary = count(group.boundary), fit_failures = count(!, group.fit_ok),
        state_failures = count(!, group.state_ok), reject05 = r05, reject01 = r01,
        type1_05 = isempty(pav) ? NaN : r05 / length(pav),
        type1_01 = isempty(pav) ? NaN : r01 / length(pav),
        upper05 = ci_wilson(r05, length(pav); side = :upper),
        upper01 = ci_wilson(r01, length(pav); side = :upper),
        coverage = isempty(cov) ? NaN : ci_mean(cov),
        coverage_lower = ci_wilson(count(==(1.0), cov), length(cov); side = :lower),
        df_median = ci_quantile(dfs, 0.5), df_q05 = ci_quantile(dfs, 0.05),
        df_q95 = ci_quantile(dfs, 0.95), df_at_one = isempty(dfs) ? NaN : ci_mean(dfs .== 1.0),
        df_nan = 1 - length(dfs) / n), (; ))
end

function ci_summarize(raw)
    work = copy(raw)
    work.stratum = [b ? "boundary" : (isfinite(r) && 1 - abs(r) < 1e-6 ? "near" : "other")
        for (b, r) in zip(work.boundary, work.estimated_rho)]
    overall = copy(work)
    overall.stratum .= "all"
    work = vcat(work, overall)
    rows = NamedTuple[]
    for (key, group) in pairs(groupby(work, [:scenario, :candidate, :contrast, :stratum]))
        push!(rows, ci_group_summary(key, group))
    end
    return DataFrame(rows)
end

function ci_paired_upper(raw, scenario, contrast, alpha; boundary = false)
    u = filter(row -> row.scenario == scenario && row.contrast == contrast &&
        row.candidate == "U" && row.boundary == boundary, raw)
    c = filter(row -> row.scenario == scenario && row.contrast == contrast &&
        row.candidate == "C-est" && row.boundary == boundary, raw)
    joined = innerjoin(select(u, :replicate, :pvalue => :pu),
        select(c, :replicate, :pvalue => :pc), on = :replicate)
    valid = isfinite.(joined.pu) .& isfinite.(joined.pc)
    joined = joined[valid, :]
    isempty(joined) && return NaN, 0
    d = Float64.(joined.pc .< alpha) .- Float64.(joined.pu .< alpha)
    upper = ci_mean(d) + quantile(Normal(), 0.95) * ci_sd(d) / sqrt(length(d))
    return upper, length(d)
end

function ci_gate!(gates, name, passed, observed, threshold, n; complete = true)
    status = !complete ? "INCOMPLETE" : (passed ? "PASS" : "FAIL")
    push!(gates, (gate = name, status = status, observed = observed, threshold = threshold, n = n))
end

function ci_incomplete_decision(directory, reason)
    mkpath(directory)
    gates = DataFrame(gate = ["integrity/files"], status = ["INCOMPLETE"],
        observed = [reason], threshold = ["complete evidence"], n = [0])
    CSV.write(joinpath(directory, "verification_gates.csv"), gates)
    write(joinpath(directory, "decision.txt"), "INCOMPLETE\n")
    println("Decision: INCOMPLETE\n", gates)
    return "INCOMPLETE"
end

function ci_verify(; root = CI_ROOT, scenarios = ci_scenarios(), reps_primary = 10_000,
        reps_secondary = 2_000, min_boundary_n = 1_000)
    directory = joinpath(root, "confirm")
    rawpath = joinpath(directory, "raw.csv")
    isfile(rawpath) || return ci_incomplete_decision(directory, "missing $rawpath")
    raw = CSV.read(rawpath, DataFrame)
    indices = Dict(s.name => i for (i, s) in enumerate(ci_scenarios()))
    reps = Dict(s.name => (s.primary ? reps_primary : reps_secondary) for s in scenarios)
    issues = String[]
    enriched_path = joinpath(directory, "boundary_enriched_frozen.csv")
    enriched = if isfile(enriched_path)
        Set(CSV.read(enriched_path, DataFrame).scenario)
    else
        push!(issues, "missing frozen boundary-enriched scenarios")
        Set{String}()
    end
    append!(issues, si_enriched_issues(enriched, getproperty.(scenarios, :name)))
    pilot_enriched = joinpath(root, "pilot", "boundary_enriched.csv")
    config = ci_run_config("confirm", reps_primary, reps_secondary; scenarios, enriched_path = pilot_enriched)
    append!(issues, si_metadata_issues(joinpath(directory, "metadata.csv"), config))
    append!(issues, si_raw_integrity(raw, getproperty.(scenarios, :name), reps,
        CI_CANDIDATES, CI_CONTRASTS, "confirm", indices, ci_seed))
    complete = isempty(issues)
    gates = NamedTuple[]
    for issue in issues
        ci_gate!(gates, "integrity/$(length(gates) + 1)", false, issue, "valid evidence", 0;
            complete = false)
    end
    summary = ci_summarize(raw)
    CSV.write(joinpath(directory, "verification_summary.csv"), summary)
    for scenario in scenarios
        scenario.name in enriched || continue
        for contrast in CI_CONTRASTS
            b = filter(row -> row.scenario == scenario.name && row.candidate == "C-est" &&
                row.contrast == contrast && row.stratum == "boundary", summary)
            if nrow(b) != 1
                ci_gate!(gates, "$(scenario.name)/$(contrast)/boundary rows", false, nrow(b), 1, 0; complete = complete)
                continue
            end
            row = b[1, :]
            enough = row.n >= min_boundary_n
            ci_gate!(gates, "$(scenario.name)/$(contrast)/alpha05", enough && row.upper05 <= 0.06,
                row.upper05, 0.06, row.n; complete = complete && enough)
            ci_gate!(gates, "$(scenario.name)/$(contrast)/alpha01", enough && row.upper01 <= 0.015,
                row.upper01, 0.015, row.n; complete = complete && enough)
            ci_gate!(gates, "$(scenario.name)/$(contrast)/availability", enough && row.availability >= 0.99,
                row.availability, 0.99, row.n; complete = complete && enough)
            if contrast != "period"
                coverage_ok = row.coverage_lower >= 0.94 && row.coverage <= 0.97
                ci_gate!(gates, "$(scenario.name)/$(contrast)/coverage", enough && coverage_ok,
                    "$(row.coverage_lower)/$(row.coverage)", "0.94/0.97", row.n; complete = complete && enough)
            end
        end
        for contrast in CI_CONTRASTS, (alpha, tolerance) in [(0.05, 0.005), (0.01, 0.002)]
            upper, n = ci_paired_upper(raw, scenario.name, contrast, alpha; boundary = false)
            ci_gate!(gates, "$(scenario.name)/$(contrast)/nonboundary-paired-$(alpha)",
                isfinite(upper) && upper <= tolerance, upper, tolerance, n; complete = complete)
        end
    end
    for scenario in scenarios, contrast in CI_CONTRASTS
        k = filter(row -> row.scenario == scenario.name && row.candidate == "C-known" &&
            row.contrast == contrast && row.stratum == "all", summary)
        if nrow(k) == 1
            row = k[1, :]
            ci_gate!(gates, "$(scenario.name)/$(contrast)/known-alpha05", row.upper05 <= 0.06,
                row.upper05, 0.06, row.n; complete = complete)
            ci_gate!(gates, "$(scenario.name)/$(contrast)/known-alpha01", row.upper01 <= 0.015,
                row.upper01, 0.015, row.n; complete = complete)
        else
            complete = false
        end
    end
    gate_df = DataFrame(gates)
    decision = !complete || isempty(gates) ? "INCOMPLETE" :
        (all(gate_df.status .== "PASS") ? "C-EST_ACCEPTED" : "NAN_POLICY")
    CSV.write(joinpath(directory, "verification_gates.csv"), gate_df)
    write(joinpath(directory, "decision.txt"), decision * "\n")
    println("Decision: ", decision)
    println(gate_df)
    return decision
end

function ci_integrity_verdict_selftest()
    scenario = first(ci_scenarios())
    root = mktempdir()
    pilot = joinpath(root, "pilot")
    confirm = joinpath(root, "confirm")
    mkpath(pilot)
    mkpath(confirm)
    enriched = DataFrame(scenario = [scenario.name], boundary_rate = [1.0])
    CSV.write(joinpath(pilot, "boundary_enriched.csv"), enriched)
    cp(joinpath(pilot, "boundary_enriched.csv"), joinpath(confirm, "boundary_enriched_frozen.csv"))
    ci_metadata("confirm", joinpath(confirm, "metadata.csv"), 4, 4;
        scenarios = [scenario], enriched_path = joinpath(pilot, "boundary_enriched.csv"))
    rows = NamedTuple[]
    for replicate in 1:4, candidate in CI_CANDIDATES, contrast in CI_CONTRASTS
        boundary = replicate <= 2
        push!(rows, (phase = "confirm", scenario = scenario.name, scenario_index = 1,
            replicate = replicate, seed = ci_seed("confirm", 1, replicate), candidate = candidate,
            contrast = contrast, boundary = boundary, estimated_rho = boundary ? 1.0 : 0.9,
            fit_ok = true, state_ok = true, estimate = 0.0, se = 1.0, stat = 0.0, ndf = 1,
            raw_df = 10.0, df = 10.0, pvalue = 0.5, lo = -1.0, hi = 1.0, covered = 0.0))
    end
    valid = DataFrame(rows)
    rawpath = joinpath(confirm, "raw.csv")
    CSV.write(rawpath, valid)
    @testset "C-est verdict rejects incomplete evidence" begin
        @test ci_verify(; root, scenarios = [scenario], reps_primary = 4,
            reps_secondary = 4, min_boundary_n = 1) == "NAN_POLICY"

        duplicated = copy(valid)
        indices = findall(==(1), duplicated.replicate)
        duplicated.candidate[indices] .= "U"
        duplicated.contrast[indices] .= "sequence"
        CSV.write(rawpath, duplicated)
        @test ci_verify(; root, scenarios = [scenario], reps_primary = 4,
            reps_secondary = 4, min_boundary_n = 1) == "INCOMPLETE"

        CSV.write(rawpath, valid)
        CSV.write(joinpath(confirm, "boundary_enriched_frozen.csv"),
            DataFrame(scenario = ["unknown"], boundary_rate = [1.0]))
        @test ci_verify(; root, scenarios = [scenario], reps_primary = 4,
            reps_secondary = 4, min_boundary_n = 1) == "INCOMPLETE"

        cp(joinpath(pilot, "boundary_enriched.csv"), joinpath(confirm, "boundary_enriched_frozen.csv"); force = true)
        CSV.write(rawpath, filter(:candidate => !=("C-est"), valid))
        @test ci_verify(; root, scenarios = [scenario], reps_primary = 4,
            reps_secondary = 4, min_boundary_n = 1) == "INCOMPLETE"
    end
end

function ci_check_generator(lmm, theta)
    maxdiff = 0.0
    reference_cov = zeros(0, 0)
    for b in eachindex(lmm.covstr.vcovblock)
        block = lmm.covstr.vcovblock[b]
        Z = lmm.covstr.z[block, lmm.covstr.zrndur[1]]
        G = [theta[1]^2 theta[3] * theta[1] * theta[2];
             theta[3] * theta[1] * theta[2] theta[2]^2]
        RZ = lmm.covstr.rz[1][block, :]
        R = Diagonal(RZ * (theta[4:5] .^ 2))
        expected = Z * G * Z' + R
        b == 1 && (reference_cov = expected)
        actual = Matrix(Metida.vmatrix(theta, lmm, b))
        maxdiff = max(maxdiff, maximum(abs, expected - actual))
        isposdef(Symmetric(expected)) || error("Generator covariance is not positive definite in block $b")
    end
    maxdiff < 1e-10 || error("Independent V differs from Metida.vmatrix: $maxdiff")
    nreps = 1000
    nsubj = length(lmm.covstr.vcovblock)
    q = length(first(lmm.covstr.vcovblock))
    samples = zeros(nreps * nsubj, q)
    pos = 1
    for _ in 1:nreps
        y = Metida.rand(StableRNG(7_654_321 + pos), lmm, theta, zeros(Metida.rankx(lmm)))
        for block in lmm.covstr.vcovblock
            samples[pos, :] .= y[block]
            pos += 1
        end
    end
    observed_mean = [ci_mean(samples[:, j]) for j in 1:q]
    centered = samples .- permutedims(observed_mean)
    observed_cov = centered' * centered / (size(samples, 1) - 1)
    maximum(abs, observed_mean) < 0.02 || error("Generator mean check failed")
    maximum(abs, observed_cov - reference_cov) < 0.05 || error("Generator covariance check failed")
    println("Generator checks: max V error=$maxdiff, mean error=$(maximum(abs, observed_mean)), covariance error=$(maximum(abs, observed_cov - reference_cov))")
end

function ci_selftest()
    scenario = first(ci_scenarios())
    lmm = ci_model(ci_design(scenario))
    theta = ci_true_theta(scenario)
    ci_check_generator(lmm, theta)
    y1 = Metida.rand(StableRNG(101), lmm, theta, zeros(Metida.rankx(lmm)))
    y2 = Metida.rand(StableRNG(102), lmm, theta, zeros(Metida.rankx(lmm)))
    ci_set_response!(lmm, y1)
    reml1 = Metida.reml_sweep_β(lmm, lmm.dv, theta; maxthreads = 1)[1]
    ci_set_response!(lmm, y2)
    reml2 = Metida.reml_sweep_β(lmm, lmm.dv, theta; maxthreads = 1)[1]
    reml1 != reml2 || error("Response update did not reach block views")
    all(i -> lmm.dv.yv[i] == y2[lmm.covstr.vcovblock[i]], eachindex(lmm.dv.yv)) ||
        error("Response block views are inconsistent")
    original = ci_model(DataFrame(df0))
    Metida.fit!(original; io = IOBuffer(), maxthreads = 1, rhotol = CI_TAU)
    state = ci_unconstrained_state(original)
    state.ok || error("Independent unconstrained state failed")
    all(isnan, Metida.dof_satter(original)) || error("Production boundary guard did not fire")
    healthy = Metida.LMM(@formula(var ~ sequence + period + formulation), DataFrame(df0);
        random = Metida.VarEffect(Metida.@covstr(formulation | subject), Metida.DIAG))
    Metida.fit!(healthy; io = IOBuffer(), maxthreads = 1)
    hstate = ci_unconstrained_state(healthy)
    for (_, L, _) in ci_contrasts(healthy)
        reduced = L[:, healthy.pivotvec]
        _, independent = ci_satter_df(hstate, reduced, hstate.c, Metida.dof_residual(healthy))
        production = Metida.dof_satter(healthy, L)
        isapprox(independent, production; atol = 1e-8, rtol = 1e-8) ||
            error("Independent Satterthwaite differs from production: $independent vs $production")
    end
    L = Metida.lcontrast(original, 4; contrasts = :typeiii)
    vector_df = ci_satter_df(state, vec(L), state.c, Metida.dof_residual(original))[2]
    matrix_df = ci_satter_df(state, L, state.c, Metida.dof_residual(original))[2]
    isapprox(vector_df, matrix_df; atol = 1e-10) || error("Rank-1 vector/matrix mismatch")
    println("Independent Satterthwaite checks passed")
end

function ci_profile()
    ci_selftest()
    directory = joinpath(CI_ROOT, "profile")
    mkpath(directory)
    lmm = ci_model(DataFrame(df0))
    Metida.fit!(lmm; io = IOBuffer(), maxthreads = 1, rhotol = CI_TAU)
    start = Metida.theta(lmm)
    rhos = [0.8, 0.9, 0.95, 0.975, 0.99, 0.995, 0.999, 0.9999, 1.0]
    rows = NamedTuple[]
    for rho in rhos
        state = ci_constrained_state(lmm, start, Dict(3 => rho))
        println("profile rho=$rho status=$(state.status) gradnorm=$(state.gradnorm) hmin=$(state.hmin)")
        for (name, L, term) in ci_contrasts(lmm)
            inf = state.ok ? ci_inference(lmm, state, L, term) : ci_missing_inference()
            push!(rows, (rho = rho, contrast = name, status = state.status,
                theta = join(state.theta, ";"), reml = state.reml, gradnorm = state.gradnorm,
                hmin = state.hmin, raw_df = inf.raw_df, df = inf.df,
                stat = inf.stat, pvalue = inf.pvalue))
        end
    end
    result = DataFrame(rows)
    CSV.write(joinpath(directory, "profile.csv"), result)
    println(select(result, :rho, :contrast, :reml, :df, :pvalue))
    return result
end

function ci_options(args)
    reps = nothing
    scenario = nothing
    i = 1
    while i <= length(args)
        if args[i] == "--reps"
            i += 1
            reps = parse(Int, args[i])
        elseif args[i] == "--scenario"
            i += 1
            scenario = args[i]
        else
            error("Unknown option $(args[i])")
        end
        i += 1
    end
    return reps, scenario
end

function ci_main()
    isempty(ARGS) && error("Mode required: integrity, selftest, profile, pilot, confirm, verify")
    mode = ARGS[1]
    if mode == "integrity"
        si_integrity_selftest()
        ci_integrity_verdict_selftest()
    elseif mode == "profile"
        ci_profile()
    elseif mode == "pilot" || mode == "confirm"
        reps, scenario = ci_options(ARGS[2:end])
        ci_run(mode; reps_override = reps, only_scenario = scenario)
    elseif mode == "verify"
        ci_verify()
    elseif mode == "selftest"
        ci_selftest()
    else
        error("Unknown mode $mode")
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    ci_main()
end
