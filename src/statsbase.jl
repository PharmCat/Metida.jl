"""
    StatsBase.islinear(model::LMM)

"""
StatsBase.islinear(model::LMM) = true


"""
    StatsBase.confint(lmm::LMM{T}; level::Real=0.95, ddf::Symbol = :satter) where T

Confidece interval for coefficients.

ddf = :satter/:contain/:residual/:kr

```math
CI_{U/L} = β ± SE * t_{ddf, 1-α/2}
```

If a standard error or denominator DDF is non-finite, the corresponding interval
is `(NaN, NaN)`; no `TDist` is constructed.

See also: [`dof_satter`](@ref), [`dof_contain`](@ref), [`dof_kr`](@ref), [`dof_residual`](@ref)
"""
function StatsBase.confint(lmm::LMM{T}; level::Real=0.95, ddf::Symbol = :satter) where T
    isfitted(lmm) || error("Model not fitted")
    _checklevel(level)
    alpha = 1.0 - level
    if ddf == :satter
        ddfv = dof_satter(lmm)
    elseif ddf == :contain
        ddfv = dof_contain(lmm)
    elseif ddf == :kr
        ddfv = dof_kr(lmm)
    elseif ddf == :residual
        ddfv = fill!(Vector{Float64}(undef, coefn(lmm)), dof_residual(lmm))
    else
        throw(ArgumentError("unknown ddf type, allowed: :satter, :contain, :residual, :kr (got $ddf)"))
    end
    se = ddf == :kr ? sqrt.(diag(vcov_kr(lmm))) : lmm.result.se
    cis = fill((NaN, NaN), coefn(lmm))
    for i = 1:lmm.rankx
        sei = ddf == :kr ? se[lmm.pivotvec[i]] : se[i]
        dfi = ddfv[lmm.pivotvec[i]]
        if isfinite(sei) && isfinite(dfi) && dfi > 0
            d = sei * quantile(TDist(dfi), 1.0 - alpha / 2)
            cis[lmm.pivotvec[i]] = (lmm.result.beta[i] - d, lmm.result.beta[i] + d)
        end
    end
    cis
end

"""
    StatsBase.confint(lmm::LMM{T}, i::Int; level::Real=0.95, ddf::Symbol = :satter) where T

Confidece interval for coefficient `i`.
"""
function StatsBase.confint(lmm::LMM{T}, i::Int; level::Real=0.95, ddf::Symbol = :satter) where T
    isfitted(lmm) || error("Model not fitted")
    _checklevel(level)
    if i < 1 || i > coefn(lmm)
        error("Wrong coef number")
    end
    if coefn(lmm) == lmm.rankx
        ind = i
    else
        ind = findfirst(x-> x == i, lmm.pivotvec)
        if isnothing(ind) return NaN end
    end

    alpha = 1.0 - level
    if ddf == :satter
        ddfv = dof_satter(lmm, i)
    elseif ddf == :contain
        ddfv = dof_contain(lmm, i)
    elseif ddf == :kr
        ddfv = dof_kr(lmm, i)
    elseif ddf == :residual
        ddfv = dof_residual(lmm)
    else
        throw(ArgumentError("unknown ddf type, allowed: :satter, :contain, :residual, :kr (got $ddf)"))
    end

    se = ddf == :kr ? sqrt(diag(vcov_kr(lmm))[i]) : lmm.result.se[ind]
    if !isfinite(se) || !isfinite(ddfv) || ddfv <= 0
        return (NaN, NaN)
    end
    d = se * quantile(TDist(ddfv), 1.0 - alpha / 2)
    (lmm.result.beta[ind] - d, lmm.result.beta[ind] + d)

end


#=
REML: n = total number of observation - number fixed effect parameters; d = number of covariance parameters
ML:, n = total number of observation; d = number of fixed effect parameters + number of covariance parameters.
=#
"""
    StatsBase.coef(lmm::LMM) = copy(lmm.result.beta)

Model coefficients (β).

If the fixed-effect matrix is not of full column rank, the vector still has
`coefn(lmm)` entries, one per column of `X`. Columns dropped by the pivoted QR
carry `0.0`: the corresponding parameter is redundant and is **set to zero**,
not estimated. Use [`stderror`](@ref) or [`vcov`](@ref) to tell a redundant
parameter from a genuine zero estimate: they carry `NaN` in those positions.
"""
function StatsBase.coef(lmm::LMM{T}) where T
    cn = coefn(lmm)
    if cn == lmm.rankx
        return copy(coef_(lmm))
    else
        v = zeros(T, cn)
        v[lmm.pivotvec] .= coef_(lmm)
        return v
    end
end

function coef_(lmm::LMM)
    return lmm.result.beta
end
"""
    StatsBase.coefnames(lmm::LMM)

Fixed-effect coefficient names in model-matrix column order, returned as a vector.
"""
function StatsBase.coefnames(lmm::LMM)
    names = StatsBase.coefnames(lmm.f)[2]
    return names isa AbstractString ? [names] : collect(names)
end

"""
    StatsBase.nobs(lmm::LMM)

Number of observations.
"""
function StatsBase.nobs(lmm::Union{LMM, MILMM})
    return length(lmm.data.yv)
end

"""
    StatsBase.dof_residual(lmm::LMM)

DOF residuals: N - rank(X), where N - total number of observations.
"""
function StatsBase.dof_residual(lmm::LMM)
    return nobs(lmm) - lmm.rankx
end

"""
    StatsBase.dof(lmm::LMM)

DOF.
"""
function StatsBase.dof(lmm::LMM)
    return lmm.rankx + lmm.covstr.tl
end

"""
    StatsBase.loglikelihood(lmm::LMM)

Return loglikelihood value.
"""
function StatsBase.loglikelihood(lmm::LMM)
    return -lmm.result.reml/2
end

"""
    StatsBase.aic(lmm::LMM)

Akaike Information Criterion.
"""
function StatsBase.aic(lmm::LMM)
    l = loglikelihood(lmm)
    d = lmm.covstr.tl
    return -2l + 2d
end

"""
    StatsBase.bic(lmm::LMM)

Bayesian information criterion.
"""
function StatsBase.bic(lmm::LMM)
    l = loglikelihood(lmm)
    d = lmm.covstr.tl
    n = nobs(lmm) - lmm.rankx
    n <= 0 && return NaN
    return -2l + d * log(n)
end

"""
    StatsBase.aicc(lmm::LMM)

Corrected Akaike Information Criterion.

Returns `NaN` when the correction is not defined: `n ≤ 0` or `n - d - 1 ≤ 0`
(`n` is the residual sample size, `d` the number of covariance parameters).
Such values must be excluded from model ranking.
"""
function StatsBase.aicc(lmm::LMM)
    l = loglikelihood(lmm)
    d = lmm.covstr.tl
    n = nobs(lmm) - lmm.rankx
    n - d - 1 <= 0 && return NaN
    return -2l + (2d * n) / (n - d - 1.0)
end

"""
    caic(lmm::LMM)

Conditional Akaike Information Criterion.
"""
function caic(lmm::LMM)
    l = loglikelihood(lmm)
    d = lmm.covstr.tl
    n = nobs(lmm) - lmm.rankx
    n <= 0 && return NaN
    return -2l + d * (log(n) + 1.0)
end

"""
    StatsBase.isfitted(lmm::LMM)
"""
function StatsBase.isfitted(lmm::LMM)
    return lmm.result.fit
end
"""
    StatsBase.vcov(lmm::LMM)

Variance-covariance matrix of β.

Rows and columns of parameters dropped by the rank reduction are filled with
`NaN`; the remaining block is `(X'V⁻¹X)⁻¹` for the estimable parameters.
"""
function StatsBase.vcov(lmm::LMM{T}) where T 
    cn = coefn(lmm) 
    if cn == lmm.rankx
        return copy(lmm.result.c)
    else
        m = Matrix{T}(undef, cn, cn)
        fill!(m, NaN)
        m[lmm.pivotvec, lmm.pivotvec] .= lmm.result.c
        return m
    end
end
"""
    StatsBase.stderror(lmm::LMM)

Standard error.

Parameters dropped by the rank reduction carry `NaN`, because a redundant
parameter has no standard error. The matching entry of [`coef`](@ref) is `0.0`
by convention.

If the covariance Hessian has a near-null direction, the model log identifies
the dominant covariance parameter or parameter combination. With a model fitted
using `fit!(lmm; hes = false)`, the Hessian is computed on demand at this call.
"""
function StatsBase.stderror(lmm::LMM{T}) where T
    isfitted(lmm) && _log_unidentified!(msg -> lmmlog!(lmm, 1, msg), lmm)
    cn = coefn(lmm) 
    if cn == lmm.rankx
        return copy(stderror_(lmm))
    else
        v = Vector{T}(undef, cn)
        fill!(v, NaN)
        v[lmm.pivotvec] .= stderror_(lmm)
        return v
    end
end    

function stderror_(lmm::LMM)
    return lmm.result.se
end

function stderror!(v, lmm::LMM) 
    cn = coefn(lmm) 
    if cn == lmm.rankx
        copyto!(v, lmm.result.se)
        return v 
    else
        fill!(v, NaN)
        v[lmm.pivotvec] .= stderror_(lmm)
        return v
    end
end

"""
    StatsBase.modelmatrix(lmm::LMM)

Fixed effects matrix.
"""
StatsBase.modelmatrix(lmm::LMM) = lmm.data.xv
"""
    StatsBase.response(lmm::LMM)

Response vector.
"""
StatsBase.response(lmm::LMM) = lmm.data.yv

"""
    crossmodelmatrix(lmm::LMM)

Return X'X.
"""
StatsBase.crossmodelmatrix(lmm::LMM) = (x = modelmatrix(lmm); Symmetric(x' * x))

"""
    coeftable(lmm::LMM; ddf::Symbol = :z)

Return a coefficients table. With the default `ddf = :z`, report the normal
approximation. With `ddf = :satter`, `:contain`, `:residual` or `:kr`, report
the corresponding degrees of freedom and use the t distribution.
Kenward–Roger uses the covariance from [`vcov_kr`](@ref).
"""
function StatsBase.coeftable(lmm::LMM; ddf::Symbol = :z)
    co = coef(lmm)
    se = stderror!(similar(co), lmm)
    statistic = co ./ se
    names = coefnames(lmm)
    if !isa(names, AbstractVector) names = [names] end
    if ddf == :z
        pvalue = ccdf.(Chisq(1), abs2.(statistic))
        return CoefTable(
            hcat(co, se, statistic, pvalue),
            ["Coef.", "Std. Error", "z", "Pr(>|z|)"],
            names,
            4,
            3,
        )
    elseif ddf == :satter
        df = dof_satter(lmm)
    elseif ddf == :contain
        df = dof_contain(lmm)
    elseif ddf == :kr
        df = dof_kr(lmm)
        se = sqrt.(diag(vcov_kr(lmm)))
        statistic = co ./ se
    elseif ddf == :residual
        df = fill(dof_residual(lmm), coefn(lmm))
    else
        throw(ArgumentError("unknown ddf type, allowed: :z, :satter, :contain, :residual, :kr (got $ddf)"))
    end
    pvalue = [isfinite(df[i]) && df[i] > 0 ?
        2 * ccdf(TDist(df[i]), abs(statistic[i])) : NaN for i in eachindex(statistic)]
    return CoefTable(
        hcat(co, se, statistic, df, pvalue),
        ["Coef.", "Std. Error", "t", "DF", "Pr(>|t|)"],
        names,
        5,
        3,
    )
end

"""
    responsename(lmm::LMM)

Responce varible name.
"""
function StatsBase.responsename(lmm::LMM)
    return StatsBase.coefnames(lmm.f)[1]
end

"""
    StatsBase.predict(lmm::LMM; type = :conditional)

Return fitted means for the observations used to fit `lmm`, in `response(lmm)` order.
With `type = :conditional`, return `Xβ + Zû`; with `type = :marginal`, return `Xβ`.
"""
function StatsBase.predict(lmm::LMM{T}; type::Symbol = :conditional) where T
    if !isfitted(lmm) error("Model not fitted") end
    if type != :conditional && type != :marginal
        throw(ArgumentError("unknown prediction type, allowed: :conditional, :marginal (got $type)"))
    end
    result = Vector{T}(undef, nobs(lmm))
    for block in 1:nblocks(lmm)
        inds = lmm.covstr.vcovblock[block]
        result[inds] .= lmm.dv.xv[block] * lmm.result.beta
        if type == :conditional && raneffn(lmm) > 0
            re = raneff(lmm, block)
            u = reduce(vcat, [reduce(vcat, last.(re[r])) for r in 1:raneffn(lmm)])
            result[inds] .+= blockzmatrix(lmm, block) * u
        end
    end
    return result
end

"""
    StatsBase.residuals(lmm::LMM; type = :conditional)

Return raw residuals `response(lmm) - predict(lmm; type)`. With `type = :conditional`,
the residual is `y - Xβ - Zû`; with `type = :marginal`, it is `y - Xβ`.
"""
function StatsBase.residuals(lmm::LMM; type::Symbol = :conditional)
    return response(lmm) - predict(lmm; type = type)
end

# This can be supported
#=
StatsBase.weights(model::LMM) = error("weights is not defined for $(typeof(model)).")
StatsBase.predict!(model::LMM) = error("predict! is not defined for $(typeof(model)).")
StatsBase.leverage(model::LMM) = error("leverage is not defined for $(typeof(model)).")
StatsBase.deviance(model::LMM) = error("deviance is not defined for $(typeof(model)).")
=#
