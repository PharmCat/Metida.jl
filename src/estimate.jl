struct EstimateTable
    name::Vector{String}
    estimate::Vector{Float64}
    se::Vector{Float64}
    df::Vector{Float64}
    t::Vector{Float64}
    pval::Vector{Float64}
    level::Vector{Float64}
    cil::Vector{Float64}
    ciu::Vector{Float64}
end
_contrast_estimable(l, P) = norm(l' .- l' * P) <= 1e-8 * max(1.0, norm(l))

"""
    check_contrast_estimable(lmm, l::AbstractMatrix)

Throw `ArgumentError` when a row of the contrast matrix `l` is not estimable
with respect to the fitted basis of `X` (rank-deficient models only): the
value of `L β` then depends on which columns the rank reduction dropped, so
no estimable hypothesis exists and the test must not proceed with a finite
result. Full-rank models pass without checks.

See also [`contrast_se`](@ref).
"""
function check_contrast_estimable(lmm, l::AbstractMatrix)
    coefn(lmm) == lmm.rankx && return nothing
    piv = view(lmm.pivotvec, 1:lmm.rankx)
    P   = pinv(lmm.data.xv) * lmm.data.xv
    for i = 1:size(l, 1)
        li = vec(view(l, i:i, :))
        dropped = any(j -> !(j in piv) && !iszero(li[j]), eachindex(li))
        if dropped && !_contrast_estimable(li, P)
            throw(ArgumentError("Contrast row $i ($(vec(collect(li)))) is not estimable: it is not in the row space of the fitted model matrix X, so L β depends on the dropped basis columns. Reformulate the hypothesis as an estimable function."))
        end
    end
    return nothing
end

# Стандартная ошибка контраста.
function contrast_se(lmm, l::AbstractVector)
    coefn(lmm) == lmm.rankx && return sqrt(dot(l, lmm.result.c, l))
    piv = view(lmm.pivotvec, 1:lmm.rankx)
    loads_dropped = false
    for i in 1:coefn(lmm)
        if !(i in piv) && !iszero(l[i])
            loads_dropped = true
            break
        end
    end
    if loads_dropped
        X = lmm.data.xv
        P = pinv(X) * X
        _contrast_estimable(l, P) || return oftype(float(l[1]), NaN)
    end
    lr = view(l, piv)
    sqrt(dot(lr, lmm.result.c, lr))
end

_checklevel(level) = (0 < level < 1) || throw(ArgumentError("level must be in the open interval (0, 1), got $level"))

function contrast_stats(est, se, df, level)
    _checklevel(level)
    (isfinite(se) && isfinite(df) && df > 0) && isfinite(est) || return (NaN, NaN, NaN, NaN)
    t    = est / se
    pval = ccdf(TDist(df), abs(t)) * 2
    d    = se * quantile(TDist(df), 1 - (1 - level) / 2)
    (t, pval, est - d, est + d)
end
"""
    estimate(lmm, l::AbstractVector; level = 0.95, name = "Estimate")

Estimate table for l vector. Satter DF used.

On a model of deficient rank a contrast with zero load on every dropped
coefficient uses the retained model basis directly. With a nonzero dropped
load its standard error is finite only when `l` also belongs to the row space
of `X`; otherwise it is `NaN`. Loading on a dropped coefficient alone does not
make a contrast non-estimable. Where `se` or `df` is `NaN`, `t`, `pval` and the
interval are `NaN` too and no `TDist` is built.
"""
function estimate(lmm, l::AbstractVector; level = 0.95, name = "Estimate")
    est  = coef(lmm)'*l
    se   = contrast_se(lmm, l)
    df   = dof_satter(lmm, l)
    t, pval, cil, ciu = contrast_stats(est, se, df, level)
    EstimateTable([name], [est], [se], [df], [t], [pval], [level], [cil], [ciu])
end
"""
    estimate(lmm; level = 0.95)

Estimates table. Satter DF used.
"""
function estimate(lmm; level = 0.95)
    coe   = coef(lmm)
    l     = zeros(length(coe))
    vname = coefnames(lmm)
    vest  = Vector{Float64}(undef, length(coe))
    vse   = Vector{Float64}(undef, length(coe))
    vdf   = Vector{Float64}(undef, length(coe))
    vt    = Vector{Float64}(undef, length(coe))
    vpval = Vector{Float64}(undef, length(coe))
    vlevel= fill(level, length(coe))
    vcil  = Vector{Float64}(undef, length(coe))
    vciu  = Vector{Float64}(undef, length(coe))
    for i = 1:length(coe)
        fill!(l, 0)
        l[i]  = 1
        vest[i] = coe'*l
        vse[i]  = contrast_se(lmm, l)
        vdf[i]  = dof_satter(lmm, l)
        vt[i], vpval[i], vcil[i], vciu[i] = contrast_stats(vest[i], vse[i], vdf[i], level)
    end
    EstimateTable(vname, vest, vse, vdf, vt, vpval, vlevel, vcil, vciu)
end

function Base.show(io::IO, et::EstimateTable)
    println(io, "  Estiamte")
    mx = metida_table(et.name,  et.estimate, et.se, et.df, et.t, et.pval, et.level, et.cil, et.ciu; names = (:Name, :Estimate, :SE, :DF, :t, :pval, :Level, :LCI, :UCI))
    _show_compact_table(io, mx)
end
