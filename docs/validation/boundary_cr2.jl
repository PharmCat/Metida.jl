struct BICRFit
    state::CIState
    xstar::Matrix{Float64}
    h::Matrix{Float64}
    adjustment::Matrix{Float64}
    blocks::Vector{Vector{Int}}
end

function bi_cr_fit(lmm, base::CIState, kind::String)
    base.ok || return BICRFit(CIState(false, "base fit failed", base.theta, base.beta,
        base.c, zeros(0, 0), Matrix{Float64}[], base.reml, NaN, NaN, false),
        zeros(0, 0), zeros(0, 0), zeros(0, 0), Vector{Int}[])
    kind in ("CR0", "CR2", "CR3") || error("Unknown CR estimator $kind")
    n = Metida.nobs(lmm)
    p = Metida.rankx(lmm)
    X = Metida.rankx(lmm) == Metida.coefn(lmm) ? lmm.data.xv : lmm.data.xv[:, lmm.pivotvec]
    xstar = zeros(n, p)
    ystar = zeros(n)
    adjustment = zeros(n, n)
    min_eigen = Inf
    try
        for rows in lmm.covstr.vcovblock
            V = Matrix(Metida.vmatrix(base.theta, lmm, findfirst(==(rows), lmm.covstr.vcovblock)))
            F = cholesky(Symmetric(V))
            L = Matrix(F.U)'
            xstar[rows, :] .= L \ X[rows, :]
            ystar[rows] .= L \ lmm.data.yv[rows]
        end
    catch err
        return BICRFit(CIState(false, "CR transform failed: $(typeof(err))", base.theta,
            base.beta, base.c, zeros(0, 0), Matrix{Float64}[], base.reml, NaN, NaN, false),
            zeros(0, 0), zeros(0, 0), zeros(0, 0), Vector{Int}[])
    end
    c = inv(Symmetric(xstar' * xstar))
    h = xstar * c * xstar'
    residual = ystar - xstar * base.beta
    scores = zeros(p, length(lmm.covstr.vcovblock))
    for (j, rows) in enumerate(lmm.covstr.vcovblock)
        S = Symmetric(I - h[rows, rows])
        values = eigvals(S)
        min_eigen = min(min_eigen, minimum(values))
        A = if kind == "CR0"
            Matrix{Float64}(I, length(rows), length(rows))
        elseif kind == "CR2"
            es = eigen(S)
            minimum(es.values) > 1e-10 || return BICRFit(CIState(false,
                "CR2 non-positive leverage complement", base.theta, base.beta, base.c,
                zeros(0, 0), Matrix{Float64}[], base.reml, NaN, min_eigen, false),
                xstar, h, adjustment, lmm.covstr.vcovblock)
            es.vectors * Diagonal(1 ./ sqrt.(es.values)) * es.vectors'
        else
            inv(S)
        end
        adjustment[rows, rows] .= A
        scores[:, j] .= xstar[rows, :]' * (A * residual[rows])
    end
    meat = scores * scores'
    vcr = Matrix(Symmetric(c * meat * c))
    all(isfinite, vcr) || return BICRFit(CIState(false, "non-finite empirical covariance",
        base.theta, base.beta, base.c, zeros(0, 0), Matrix{Float64}[], base.reml,
        NaN, min_eigen, false), xstar, h, adjustment, lmm.covstr.vcovblock)
    state = CIState(true, kind, copy(base.theta), copy(base.beta), vcr, zeros(0, 0),
        Matrix{Float64}[], base.reml, NaN, min_eigen, false)
    return BICRFit(state, xstar, h, adjustment, lmm.covstr.vcovblock)
end

function bi_cr_scalar_df(fit::BICRFit, l)
    n = size(fit.xstar, 1)
    v = fit.adjustment * fit.xstar * fit.state.c * l
    leverage = I - fit.h
    gamma = zeros(n, length(fit.blocks))
    for (j, rows) in enumerate(fit.blocks)
        gamma[:, j] .= leverage[:, rows] * v[rows]
    end
    G = gamma' * gamma
    denominator = sum(abs2, G)
    denominator > 0 && isfinite(denominator) || return NaN
    return tr(G)^2 / denominator
end

function bi_aht_inference(lmm, fit::BICRFit, reduced::AbstractMatrix, estimate, omega, Q)
    q = size(reduced, 1)
    p = Metida.rankx(lmm)
    blocks = fit.blocks
    J = length(blocks)
    X = Metida.rankx(lmm) == Metida.coefn(lmm) ? lmm.data.xv : lmm.data.xv[:, lmm.pivotvec]
    bread = inv(Symmetric(fit.xstar' * fit.xstar))
    bread_chol = cholesky(Symmetric(bread)).U
    G = Matrix{Float64}[]
    H = zeros(q, p, J)
    for (k, rows) in enumerate(blocks)
        block_index = findfirst(==(rows), lmm.covstr.vcovblock)
        V = Matrix(Metida.vmatrix(fit.state.theta, lmm, block_index))
        Vchol = cholesky(Symmetric(V)).U
        Lchol = Matrix(Vchol)'
        Atransformed = fit.adjustment[rows, rows]
        Aoriginal = Lchol * Atransformed * inv(Lchol)
        E0 = X[rows, :]' * inv(Symmetric(V))
        ME = bread * E0 * Aoriginal
        push!(G, reduced * ME * Lchol)
        H[:, :, k] .= reduced * ME * X[rows, :] * bread_chol'
    end
    P = zeros(q, q, J, J)
    for s in 1:q, t in s:q
        Hs = H[s, :, :]
        Ht = H[t, :, :]
        tmp = -Hs' * Ht
        for k in 1:J
            tmp[k, k] += dot(G[k][s, :], G[k][t, :])
        end
        P[s, t, :, :] .= tmp
        P[t, s, :, :] .= tmp'
    end
    Omega = [sum(diag(P[s, t, :, :])) for s in 1:q, t in 1:q]
    es = eigen(Symmetric((Omega + Omega') ./ 2))
    all(es.values .> 1e-10) || return ci_missing_inference()
    Omega_nsqrt = es.vectors * Diagonal(1 ./ sqrt.(es.values)) * es.vectors'
    B = zeros(q, q, J, J)
    for k in 1:J, l in 1:J
        B[:, :, k, l] .= Omega_nsqrt * P[:, :, k, l] * Omega_nsqrt
    end
    variance = zeros(q, q)
    for s in 1:q, t in 1:q
        variance[s, t] = sum(B[s, t, :, :] .* B[t, s, :, :]) +
            sum(B[s, s, :, :] .* B[t, t, :, :])
    end
    nu = q * (q + 1) / sum(variance)
    df = nu - q + 1
    delta = max((nu - q + 1) / nu, 0)
    stat = delta * Q / q
    pvalue = df > 0 && isfinite(df) ? ccdf(FDist(q, df), stat) : NaN
    return (estimate = NaN, se = NaN, stat = stat, ndf = q, raw_df = df, df = df,
        pvalue = pvalue, lo = NaN, hi = NaN)
end

function bi_cr_inference(lmm, fit::BICRFit, L::AbstractMatrix)
    fit.state.ok || return ci_missing_inference()
    reduced = Metida.rankx(lmm) == Metida.coefn(lmm) ? L : L[:, lmm.pivotvec]
    estimate = reduced * fit.state.beta
    omega = Symmetric(reduced * fit.state.c * reduced')
    q = rank(omega)
    q > 0 || return ci_missing_inference()
    Q = dot(estimate, inv(omega), estimate)
    if q == 1
        l = vec(reduced)
        df = bi_cr_scalar_df(fit, l)
        est = estimate[1]
        se = sqrt(omega[1])
        stat = est / se
        pvalue = isfinite(df) && df > 0 ? 2 * ccdf(TDist(df), abs(stat)) : NaN
        width = isfinite(df) && df > 0 ? se * quantile(TDist(df), 0.975) : NaN
        return (estimate = est, se = se, stat = stat^2, ndf = 1, raw_df = df,
            df = df, pvalue = pvalue, lo = est - width, hi = est + width)
    end
    return bi_aht_inference(lmm, fit, reduced, estimate, omega, Q)
end

function bi_cr_replicate(lmm, scenario, scenario_index, replicate, phase)
    seed, fit_ok, estimated_rho, boundary = bi_prepare_replicate!(lmm, scenario,
        scenario_index, replicate, phase)
    base = fit_ok ? ci_unconstrained_state(lmm) : CIState()
    fits = Dict(kind => bi_cr_fit(lmm, base, kind) for kind in ["CR0", "CR2", "CR3"])
    rows = NamedTuple[]
    for candidate in ["CR0", "CR2", "CR3"]
        fit = fits[candidate]
        for (name, L, term) in ci_contrasts(lmm)
            inf = fit_ok ? bi_cr_inference(lmm, fit, L) : ci_missing_inference()
            push!(rows, ci_row(phase, scenario, scenario_index, replicate, seed, candidate,
                name, boundary, estimated_rho, fit_ok, fit.state, inf))
        end
    end
    return DataFrame(rows)
end
