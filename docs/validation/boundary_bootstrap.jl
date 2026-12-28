struct BIMLFit
    ok::Bool
    status::String
    theta::Vector{Float64}
    beta::Vector{Float64}
    c::Matrix{Float64}
    objective::Float64
end

function bi_ml_values(lmm, theta, L = nothing)
    reml, beta, iC, _, noerrors = Metida.reml_sweep_β(lmm, lmm.dv, theta; maxthreads = 1)
    noerrors && isfinite(reml) || return Inf, beta, iC
    p = Metida.rankx(lmm)
    objective_large = reml - logdet(iC) + p * log(2π)
    if L === nothing
        return objective_large, beta, iC
    end
    C = inv(iC)
    LC = L * C
    beta_c = beta - LC' * inv(Symmetric(LC * L')) * (L * beta)
    reml_c, iC_c, _, noerrors_c = Metida.reml_sweep_β(lmm, lmm.dv, theta, beta_c;
        maxthreads = 1)
    noerrors_c && isfinite(reml_c) || return Inf, beta_c, iC
    objective = reml_c - logdet(iC) + p * log(2π)
    return objective, beta_c, iC
end

function bi_ml_fit(lmm, start_theta, L = nothing)
    theta = copy(start_theta)
    ct = lmm.covstr.ct
    Metida.varlinkrvecapply!(theta, ct; varlinkf = :exp, rholinkf = :sigm)
    f(x) = begin
        natural = Metida.varlinkvecapply(x, ct; varlinkf = :exp, rholinkf = :sigm)
        bi_ml_values(lmm, natural, L)[1]
    end
    options = Optim.Options(g_abstol = 1e-8, x_abstol = 1e-9, f_abstol = 1e-9,
        iterations = 200, time_limit = 60, store_trace = false, show_trace = false)
    result = nothing
    status = "ML optimizer failed"
    try
        td = Optim.TwiceDifferentiable(f, theta; autodiff = :forward)
        result = Optim.optimize(td, theta, Metida.NEWTON_OM, options)
        status = Optim.converged(result) ? "ML ok" : "ML Newton did not converge"
    catch err
        status = "ML Newton error: $(typeof(err))"
    end
    if result === nothing || !Optim.converged(result) || !isfinite(Optim.minimum(result))
        try
            fallback = Optim.optimize(f, theta, Optim.BFGS(), options; autodiff = :forward)
            if result === nothing || (Optim.converged(fallback) && Optim.minimum(fallback) < Optim.minimum(result))
                result = fallback
            end
            status = Optim.converged(result) ? "ML ok (BFGS)" : "ML optimizer did not converge"
        catch err
            status = "ML optimizer error: $(typeof(err))"
        end
    end
    result === nothing && return BIMLFit(false, status, Float64[], Float64[], zeros(0, 0), NaN)
    minimizer = Optim.minimizer(result)
    natural = Metida.varlinkvecapply(minimizer, ct; varlinkf = :exp, rholinkf = :sigm)
    objective, beta, iC = bi_ml_values(lmm, natural, L)
    ok = Optim.converged(result) && isfinite(objective) && all(isfinite, beta) &&
        rank(iC) == size(iC, 1)
    return BIMLFit(ok, status, natural, beta, inv(iC), objective)
end

function bi_pb_summaries(observed, q, reference)
    valid = filter(x -> isfinite(x) && x >= 0, reference)
    n = length(valid)
    n > 0 || return (pb = NaN, bartlett = NaN, gamma = NaN, fstat = NaN,
        df = NaN, pf = NaN, used = 0)
    pboot = (1 + count(>=(observed), valid)) / (n + 1)
    m = ci_mean(valid)
    v = sum((x - m)^2 for x in valid) / max(n - 1, 1)
    bartlett = m > 0 ? ccdf(Chisq(q), q * observed / m) : NaN
    pgamma = m > 0 && v > 0 ? ccdf(Distributions.Gamma(m^2 / v, v / m), observed) : NaN
    fstat = observed / q
    mf = m / q
    df = mf > 1 ? 2mf / (mf - 1) : NaN
    pf = isfinite(df) && df > 0 ? ccdf(FDist(q, df), fstat) : NaN
    return (pb = pboot, bartlett = bartlett, gamma = pgamma, fstat = fstat,
        df = df, pf = pf, used = n)
end

function bi_pbtest(lmm, L::AbstractMatrix, start_theta; nsim = 199, seed = 1)
    reduced = Metida.rankx(lmm) == Metida.coefn(lmm) ? L : L[:, lmm.pivotvec]
    q = rank(reduced)
    q > 0 || error("Non-estimable PB contrast")
    large = bi_ml_fit(lmm, start_theta)
    small = bi_ml_fit(lmm, start_theta, reduced)
    large.ok && small.ok || return (ok = false, status = "observed ML fit failed",
        large = large, small = small, observed = NaN, reference = Float64[],
        failures = nsim, negative = 0, summaries = bi_pb_summaries(NaN, q, Float64[]))
    observed = small.objective - large.objective
    original_y = copy(lmm.data.yv)
    reference = fill(NaN, nsim)
    failures = 0
    negative = 0
    for b in 1:nsim
        y = Metida.rand(StableRNG(seed + 1_000_003 * b), lmm, small.theta, small.beta)
        ci_set_response!(lmm, y)
        large_b = bi_ml_fit(lmm, large.theta)
        small_b = bi_ml_fit(lmm, small.theta, reduced)
        if large_b.ok && small_b.ok
            lrt = small_b.objective - large_b.objective
            if lrt < -1e-7
                negative += 1
            elseif lrt < 0
                lrt = 0.0
            end
            reference[b] = lrt
        else
            failures += 1
        end
    end
    ci_set_response!(lmm, original_y)
    summaries = bi_pb_summaries(observed, q, reference)
    status = "PB ok; failures=$failures; negative=$negative"
    return (ok = failures + negative < nsim, status = status, large = large, small = small,
        observed = observed, reference = reference, failures = failures,
        negative = negative, summaries = summaries)
end

function bi_ml_selftest()
    data = CSV.read(joinpath(ValidationPaths.TEST_ROOT, "csv", "sleepstudy.csv"), DataFrame)
    data.Subject = string.(data.Subject)
    lmm = Metida.LMM(@formula(Reaction ~ Days), data;
        random = Metida.VarEffect(Metida.@covstr(1 | Subject), Metida.SI))
    Metida.fit!(lmm; io = IOBuffer(), maxthreads = 1)
    large = bi_ml_fit(lmm, Metida.theta(lmm))
    large.ok || error("Large ML selftest failed: $(large.status)")
    isapprox(large.objective, Metida.m2logml(lmm, large.beta, large.theta);
        atol = 1e-8, rtol = 1e-8) || error("Profiled ML objective mismatch")
    L = reshape([0.0, 1.0], 1, :)
    small = bi_ml_fit(lmm, Metida.theta(lmm), L)
    small.ok || error("Small ML selftest failed: $(small.status)")
    maximum(abs, L * small.beta) < 1e-7 || error("Constrained GLS does not satisfy Lβ=0")
    small.objective >= large.objective - 1e-7 || error("Small ML objective below large ML")
    println("ML profile and constrained GLS checks passed; LRT=",
        small.objective - large.objective)
end

function bi_bootstrap_replicate(lmm, scenario, scenario_index, replicate, phase, nsim)
    seed, fit_ok, estimated_rho, boundary = bi_prepare_replicate!(lmm, scenario,
        scenario_index, replicate, phase)
    rows = NamedTuple[]
    for (name, L, term) in ci_contrasts(lmm)
        pb = fit_ok ? bi_pbtest(lmm, L, Metida.theta(lmm); nsim = nsim,
            seed = seed + term * 10_000_000) : nothing
        if pb === nothing
            for candidate in ["PBtest", "PB-F"]
                state = CIState()
                push!(rows, merge(ci_row(phase, scenario, scenario_index, replicate, seed,
                    candidate, name, boundary, estimated_rho, false, state, ci_missing_inference()),
                    (nsim = nsim, inner_fail = nsim, negative_lrt = 0)))
            end
            continue
        end
        state = CIState(true, pb.status, copy(pb.large.theta), copy(pb.large.beta),
            copy(pb.large.c), zeros(0, 0), Matrix{Float64}[], pb.large.objective,
            NaN, NaN, false)
        inf_pb = (estimate = NaN, se = NaN, stat = pb.observed, ndf = rank(L),
            raw_df = NaN, df = NaN, pvalue = pb.summaries.pb, lo = NaN, hi = NaN)
        inf_f = (estimate = NaN, se = NaN, stat = pb.summaries.fstat, ndf = rank(L),
            raw_df = pb.summaries.df, df = pb.summaries.df, pvalue = pb.summaries.pf,
            lo = NaN, hi = NaN)
        for (candidate, inf) in [("PBtest", inf_pb), ("PB-F", inf_f)]
            push!(rows, merge(ci_row(phase, scenario, scenario_index, replicate, seed,
                candidate, name, boundary, estimated_rho, fit_ok, state, inf),
                (nsim = nsim, inner_fail = pb.failures, negative_lrt = pb.negative)))
        end
    end
    return DataFrame(rows)
end
