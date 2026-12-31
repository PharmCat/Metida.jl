function _kr_un_natural(θ, q)
    result = similar(θ)
    n = 0
    for j in 1:q, i in j:q
        n += 1
        if i == j
            result[n] = θ[i]^2
        else
            r = q + (j - 1) * q - (j - 1) * j ÷ 2 + (i - j)
            result[n] = θ[r] * θ[i] * θ[j]
        end
    end
    return result
end

function _kr_un_internal(η, q)
    θ = similar(η)
    diagonal = Vector{Int}(undef, q)
    diagonal[1] = 1
    for j in 2:q
        diagonal[j] = diagonal[j - 1] + q - j + 2
    end
    for i in 1:q
        θ[i] = sqrt(η[diagonal[i]])
    end
    n = 0
    for j in 1:q, i in j:q
        n += 1
        i == j && continue
        r = q + (j - 1) * q - (j - 1) * j ÷ 2 + (i - j)
        θ[r] = η[n] / (θ[i] * θ[j])
    end
    return θ
end

function _kr_natural(lmm, θ)
    random_un = length(lmm.covstr.random) == 1 && lmm.covstr.random[1].covtype.s isa UN_
    repeated_un = length(lmm.covstr.repeated) == 1 && lmm.covstr.repeated[1].covtype.s isa UN_
    if random_un && !repeated_un
        q = lmm.covstr.q[1]
        return vcat(θ[end]^2, _kr_un_natural(view(θ, 1:length(θ) - 1), q))
    elseif repeated_un && !random_un
        q = lmm.covstr.q[end]
        return _kr_un_natural(θ, q)
    end
    return [lmm.covstr.ct[i] == :var ? θ[i]^2 : θ[i] for i in eachindex(θ)]
end

function _kr_internal(lmm, η)
    random_un = length(lmm.covstr.random) == 1 && lmm.covstr.random[1].covtype.s isa UN_
    repeated_un = length(lmm.covstr.repeated) == 1 && lmm.covstr.repeated[1].covtype.s isa UN_
    if random_un && !repeated_un
        q = lmm.covstr.q[1]
        return vcat(_kr_un_internal(view(η, 2:length(η)), q), sqrt(η[1]))
    elseif repeated_un && !random_un
        q = lmm.covstr.q[end]
        return _kr_un_internal(η, q)
    end
    return [lmm.covstr.ct[i] == :var ? sqrt(η[i]) : η[i] for i in eachindex(η)]
end

function _kr_blockvec(η, lmm, data, block)
    θ = _kr_internal(lmm, η)
    q = length(lmm.covstr.vcovblock[block])
    V = zeros(eltype(θ), q, q)
    gvec = gmatvec(θ, lmm.covstr)
    rθ = lmm.covstr.tr[lmm.covstr.rn + 1:end]
    vmatrix!(V, gvec, θ, rθ, lmm, block)
    return vec(V)
end

function _kr_components(lmm)
    isfitted(lmm) || error("Model not fitted")
    θ = theta(lmm)
    η = _kr_natural(lmm, θ)
    k = length(η)
    p = rankx(lmm)
    T = eltype(η)
    P = [zeros(T, p, p) for _ in 1:k]
    Q = [zeros(T, p, p) for _ in 1:k, _ in 1:k]
    R = [zeros(T, p, p) for _ in 1:k, _ in 1:k]
    # The components live on the retained (full-rank) basis, the same basis as
    # β and C: with a rank-deficient X the blocked views of lmm.dv carry the
    # reduced columns selected by pivotvec, while lmm.data.xv keeps all columns.
    data = lmm.dv
    for block in 1:length(lmm.covstr.vcovblock)
        X = data.xv[block]
        vf = x -> _kr_blockvec(x, lmm, data, block)
        J = ForwardDiff.jacobian(vf, η)
        J2 = ForwardDiff.jacobian(x -> ForwardDiff.jacobian(vf, x), η)
        q = size(X, 1)
        V = Symmetric(reshape(vf(η), q, q), :U)
        Vinv = inv(V)
        dVinv = Vector{Matrix{T}}(undef, k)
        for a in 1:k
            dV = Symmetric(reshape(view(J, :, a), q, q), :U)
            dVinv[a] = -Vinv * dV * Vinv
            P[a] .+= X' * dVinv[a] * X
        end
        for a in 1:k, b in 1:k
            Q[a, b] .+= X' * dVinv[a] * V * dVinv[b] * X
            rows = (a - 1) * q^2 + 1:a * q^2
            d2V = Symmetric(reshape(view(J2, rows, b), q, q), :U)
            R[a, b] .+= X' * Vinv * d2V * Vinv * X
        end
    end
    J = ForwardDiff.jacobian(x -> _kr_natural(lmm, x), θ)
    W = J * getinvhes(lmm) * J'
    return (phi = copy(lmm.result.c), P = P, Q = Q, R = R, W = W)
end

function _kr_adjusted(comp)
    Φ = comp.phi
    P, Q, R, W = comp.P, comp.Q, comp.R, comp.W
    S = zeros(eltype(Φ), size(Φ))
    for a in eachindex(P), b in eachindex(P)
        S .+= W[a, b] .* (Q[a, b] - P[a] * Φ * P[b] - R[a, b] ./ 4)
    end
    return Matrix(Symmetric(Φ + 2 * Φ * S * Φ))
end

function _kr_scalar_df(comp, l)
    Φ = comp.phi
    denom = dot(l, Φ, l)
    denom > 0 || return NaN
    Φl = Φ * l
    a = [dot(Φl, comp.P[i], Φl) / denom for i in eachindex(comp.P)]
    d = dot(a, comp.W, a)
    iszero(d) && return Inf
    d > 0 || return NaN
    return 2 / d
end

function _kr_contrast_df(comp, L)
    size(L, 1) == 1 && return (df = _kr_scalar_df(comp, vec(L)), scale = 1.0)
    Φ = comp.phi
    c = size(L, 1)
    HC = Symmetric(L * Φ * L')
    rank(HC) == c || throw(ArgumentError("contrast matrix must have full row rank"))
    factor = cholesky(HC, check = false)
    issuccess(factor) || throw(ArgumentError("contrast covariance must be positive definite"))
    Z = factor.L \ (L * Φ)
    K = [Z * P * Z' for P in comp.P]
    A1 = zero(eltype(Φ))
    A2 = zero(eltype(Φ))
    for a in eachindex(K), b in eachindex(K)
        A1 += comp.W[a, b] * tr(K[a]) * tr(K[b])
        A2 += comp.W[a, b] * dot(K[a], K[b])
    end
    A2 > 0 || return (df = NaN, scale = NaN)
    B = (A1 + 6 * A2) / (2c)
    g = ((c + 1) * A1 - (c + 4) * A2) / ((c + 2) * A2)
    c1 = g / (3c + 2 * (1 - g))
    c2 = (c - g) / (3c + 2 * (1 - g))
    c3 = (c + 2 - g) / (3c + 2 * (1 - g))
    E = inv(1 - A2 / c)
    V = 2 / c * (1 + c1 * B) / ((1 - c2 * B)^2 * (1 - c3 * B))
    η = V / (2 * E^2)
    ν = 4 + (c + 2) / (c * η - 1)
    λ = ν * E / (ν - 2)
    return (df = ν, scale = λ)
end

function _kr_fvalue(comp, β, L)
    ΦA = _kr_adjusted(comp)
    lcl = L * ΦA * L'
    F = β' * L' * pinv(lcl) * L * β / rank(lcl)
    result = _kr_contrast_df(comp, L)
    return F * result.scale, result.df
end

"""
    vcov_kr(lmm::LMM)

Return the Kenward–Roger adjusted covariance matrix of the fixed-effect
coefficients. Covariance derivatives are evaluated with respect to variances
and correlations, matching the parameter scale used by SPSS.
"""
function vcov_kr(lmm::LMM{T}) where T
    adjusted = _kr_adjusted(_kr_components(lmm))
    cn = coefn(lmm)
    if cn == lmm.rankx
        return adjusted
    end
    result = Matrix{T}(undef, cn, cn)
    fill!(result, NaN)
    result[lmm.pivotvec, lmm.pivotvec] .= adjusted
    return result
end

"""
    dof_kr(lmm::LMM, contrast)

Return Kenward–Roger denominator degrees of freedom for a fitted model. A
vector contrast uses the scalar formula; a full-row-rank matrix uses the
multi-degree-of-freedom approximation. An integer selects one coefficient, and
omitting the contrast returns values for all coefficients.
"""
function dof_kr(lmm::LMM, l::AbstractVector)
    isfitted(lmm) || error("Model not fitted")
    reduced = lmm.rankx == coefn(lmm) ? l : view(l, lmm.pivotvec)
    return _kr_scalar_df(_kr_components(lmm), reduced)
end

function dof_kr(lmm::LMM, i::Int)
    isfitted(lmm) || error("Model not fitted")
    i in 1:coefn(lmm) || error("Wrong coef number")
    if coefn(lmm) != lmm.rankx && !(i in lmm.pivotvec)
        return NaN
    end
    reduced_i = lmm.rankx == coefn(lmm) ? i : findfirst(==(i), lmm.pivotvec)
    l = zeros(rankx(lmm))
    l[reduced_i] = 1
    return _kr_scalar_df(_kr_components(lmm), l)
end

function dof_kr(lmm::LMM)
    comp = _kr_components(lmm)
    result = fill(NaN, coefn(lmm))
    l = zeros(rankx(lmm))
    for i in 1:rankx(lmm)
        fill!(l, 0)
        l[i] = 1
        result[lmm.pivotvec[i]] = _kr_scalar_df(comp, l)
    end
    return result
end

function dof_kr(lmm::LMM, L::AbstractMatrix)
    isfitted(lmm) || error("Model not fitted")
    size(L, 2) == coefn(lmm) || error("size(L, 2) = $(size(L, 2)) not equal to $(coefn(lmm))")
    reduced = lmm.rankx == coefn(lmm) ? L : view(L, :, lmm.pivotvec)
    return _kr_contrast_df(_kr_components(lmm), reduced).df
end
