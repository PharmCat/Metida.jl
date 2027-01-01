#dof_satter.jl

const SATTERTHWAITE_RHOTOL = 1e-8

function _rho_boundary_indices(theta, ct, tolerance)
    return findall(i -> ct[i] == :rho && 1.0 - abs(theta[i]) < tolerance, eachindex(theta))
end

_rho_boundary_indices(lmm, tolerance) =
    _rho_boundary_indices(lmm.result.theta, lmm.covstr.ct, tolerance)

function _satter_rho_boundary(lmm)
    indices = _rho_boundary_indices(lmm, SATTERTHWAITE_RHOTOL)
    isempty(indices) && return indices
    labels = join(["$i: $(strip(lmm.covstr.rcnames[i]))" for i in indices], ", ")
    msg = "Satterthwaite DF unavailable: estimated correlation parameter(s) on the boundary " *
        "($(labels)); 1 − |ρ̂| < $(SATTERTHWAITE_RHOTOL). " *
        "No frequency-validated approximation is available for this fit."
    any(m -> m.type == :ERROR && m.msg == msg, lmm.log) ||
        lmmlog!(lmm, 1, LMMLogMsg(:ERROR, msg))
    return indices
end

function gradc(lmm::LMM{T}, theta) where T
    if !lmm.result.fit error("Model not fitted!") end
    if !isnothing(lmm.result.grc) return lmm.result.grc end
    vloptf(x) = sweep_β_cov(lmm, lmm.dv, x, lmm.result.beta)
    chunk  = ForwardDiff.Chunk{min(10, length(theta))}()
    jcfg   = ForwardDiff.JacobianConfig(vloptf, theta, chunk)
    jic    = ForwardDiff.jacobian(vloptf, theta, jcfg)
    grad   = Vector{Matrix{T}}(undef, thetalength(lmm))
    for i in 1:thetalength(lmm)
        gic     = reshape(view(jic, :, i), rankx(lmm), rankx(lmm)) #<Opt
        grad[i] = - lmm.result.c * gic * lmm.result.c
    end
    lmm.result.grc = grad
    grad
end


function _hessian_spectrum(lmm::LMM{T}) where T
    if isnothing(lmm.result.h)
        lmm.result.h = reml_hessian(lmm)
    end
    H = lmm.result.h
    all(isfinite, H) || return nothing
    n = size(H, 1)
    s = Vector{T}(undef, n)
    @inbounds for i in 1:n
        d = H[i, i]
        s[i] = d > eps(T) ? inv(sqrt(d)) : one(T)
    end
    # приведение к корреляционному виду
    H_scaled = Matrix{T}(undef, n, n)
    @inbounds for j in 1:n
        sj = s[j]
        for i in 1:j
            val = s[i] * ((H[i, j] + H[j, i]) / 2) * sj
            H_scaled[i, j] = val
            H_scaled[j, i] = val
        end
    end
    F = eigen(Symmetric(H_scaled))
    scale = maximum(abs, F.values)
    tol = scale * sqrt(eps(T)) * n
    keep = findall(>(tol), F.values)

    return F, keep, s
end
#=
function _hessian_spectrum(lmm::LMM{T}) where T
    if isnothing(lmm.result.h)
        lmm.result.h = reml_hessian(lmm)
    end
    H = lmm.result.h
    all(isfinite, H) || return nothing
    F = eigen(Symmetric((H .+ H') ./ 2))
    scale = maximum(abs, F.values)
    tol = scale * sqrt(eps(T)) * thetalength(lmm)
    keep = findall(x -> x > tol, F.values)
    return F, keep
end
=#
function _log_unidentified!(logmsg::Function, lmm::LMM)
    spectrum = _hessian_spectrum(lmm)
    isnothing(spectrum) && return nothing
    F, keep = spectrum # третья компонента s корректно игнорируется

    n = thetalength(lmm)
    for i in setdiff(1:n, keep)
        weights = abs2.(view(F.vectors, :, i))
        largest = maximum(weights)
        dominant = findall(x -> x >= 0.25 * largest, weights)
        labels = join(["$j: $(strip(lmm.covstr.rcnames[j]))" for j in dominant], ", ")
        logmsg(LMMLogMsg(:WARN,
            "Covariance parameters are not identifiable along Hessian direction $i " *
            "(scaled eigenvalue $(F.values[i])); dominant parameter(s): $labels. " *
            "Standard errors and degrees of freedom depending on this direction can be unreliable."))
    end
    return nothing
end
#=
function _log_unidentified!(logmsg::Function, lmm::LMM)
    spectrum = _hessian_spectrum(lmm)
    isnothing(spectrum) && return nothing
    F, keep = spectrum
    n = thetalength(lmm)
    for i in setdiff(1:n, keep)
        weights = abs2.(view(F.vectors, :, i))
        largest = maximum(weights)
        dominant = findall(x -> x >= 0.25 * largest, weights)
        labels = join(["$j: $(strip(lmm.covstr.rcnames[j]))" for j in dominant], ", ")
        logmsg(LMMLogMsg(:WARN,
            "Covariance parameters are not identifiable along Hessian direction $i " *
            "(eigenvalue $(F.values[i])); dominant parameter(s): $labels. " *
            "Standard errors and degrees of freedom depending on this direction can be unreliable."))
    end
    nothing
end
=#
function getinvhes(lmm::LMM{T}) where T
    _log_unidentified!(msg -> lmmlog!(lmm, 1, msg), lmm)
    n = thetalength(lmm)

    for i = 1:n
        if lmm.covstr.ct[i] == :rho && 1.0 - abs(lmm.result.theta[i]) <= 1E-6
            lmmlog!(lmm, 1, LMMLogMsg(:WARN, "Theta parameter $(i): 1 − |ρ̂| ≤ 1e-6 , results can be unstable."))
        end
    end

    spectrum = _hessian_spectrum(lmm)
    if isnothing(spectrum)
        lmmlog!(lmm, 1, LMMLogMsg(:ERROR, "Hessian contains non-finite values; Satterthwaite DF not available."))
        return fill(T(NaN), n, n)
    end
    F, keep, s = spectrum

    if length(keep) < n
        lmmlog!(lmm, 1, LMMLogMsg(:WARN, "Hessian rank deficient or not positive definite: $(length(keep)) of $n directions retained; Satterthwaite DF computed on a reduced set."))
    end
    if isempty(keep)
        lmmlog!(lmm, 1, LMMLogMsg(:ERROR, "Hessian has no usable directions; Satterthwaite DF not available."))
        return fill(T(NaN), n, n)
    end

    Q = s .* view(F.vectors, :, keep)
    inv_vals = one(T) ./ view(F.values, keep)
    invH = 2 .* (Q * Diagonal(inv_vals) * Q')

    return (invH .+ invH') ./ 2
end
#=
function getinvhes(lmm::LMM{T}) where T
    _log_unidentified!(msg -> lmmlog!(lmm, 1, msg), lmm)
    H = lmm.result.h
    n = thetalength(lmm)

    for i = 1:n
        if lmm.covstr.ct[i] == :rho && 1.0 - abs(lmm.result.theta[i]) <= 1E-6
            lmmlog!(lmm, 1, LMMLogMsg(:WARN, "Theta parameter $(i): 1 − |ρ̂| ≤ 1e-6 , results can be unstable."))
        end
    end

    if !all(isfinite, H)
        lmmlog!(lmm, 1, LMMLogMsg(:ERROR, "Hessian contains non-finite values; Satterthwaite DF not available."))
        return fill(T(NaN), n, n)
    end

    F, keep = _hessian_spectrum(lmm)

    if length(keep) < n
        lmmlog!(lmm, 1, LMMLogMsg(:WARN, "Hessian rank deficient or not positive definite: $(length(keep)) of $n directions retained; Satterthwaite DF computed on a reduced set."))
    end
    if isempty(keep)
        lmmlog!(lmm, 1, LMMLogMsg(:ERROR, "Hessian has no usable directions; Satterthwaite DF not available."))
        return fill(T(NaN), n, n)
    end

    Q = view(F.vectors, :, keep)
    return 2 .* (Q * Diagonal(one(T) ./ view(F.values, keep)) * Q')
end
=#
"""
    dof_satter(lmm::LMM{T}, l) where T

Satterthwaite approximation for the denominator degrees of freedom of the
contrast `l`, a vector or a matrix of estimable linear combinations of the
fixed-effect coefficients `β`.

```math
df = \\frac{2(LCL')^{2}}{g'Ag}
```

Where: ``A = 2H^{-1}``, ``g = \\triangledown_{\\theta}(LC^{-1}_{\\theta}L')``,
``C = (X'V^{-1}X)^{-1}``, and ``H`` is the Hessian of ``-2\\log REML`` at
``\\hat\\theta``. The gradient is taken by automatic differentiation. The result
is clamped to ``[1, \\mathrm{dof\\_residual}]``, and is `NaN` when the contrast
has no estimable variance.

Called with an integer, returns the value for that coefficient; with no
contrast at all, the vector for every coefficient. Those are the values
[`coeftable`](@ref) and [`confint`](@ref) use.

An estimated correlation parameter within `1e-8` of ``±1`` makes the
unconstrained Satterthwaite approximation unreliable. In that case every
Satterthwaite contrast returns `NaN` and the model log records an `:ERROR`.
This guard does not change Kenward–Roger, residual or containment DDF.

See also [`dof_contain`](@ref), [`typeiii`](@ref), [`contrast`](@ref).

# References

Satterthwaite, F. E. (1941) Synthesis of variance. *Psychometrika* 6, 309–316.

Giesbrecht, F. G., Burns, J. C. (1985) Two-stage analysis based on a mixed
model: large-sample asymptotic theory and small-sample simulation results.
*Biometrics* 41, 853–862.

Hrong-Tai Fai, A., Cornelius, P. L. (1996) Approximate F-tests of multiple
degree of freedom hypotheses in generalized least squares analyses of
unbalanced split-plot experiments. *Journal of Statistical Computation and
Simulation* 54, 363–378. - the multi-row case.
"""
function dof_satter(lmm::LMM{T}, l::AbstractVector) where T
    isfitted(lmm) || error("Model not fitted")
    dof_satter_(lmm, ifelse(lmm.rankx == coefn(lmm), l, view(l, lmm.pivotvec)))
end

function dof_satter_(lmm::LMM{T}, l::AbstractVector) where T
    isempty(_satter_rho_boundary(lmm)) || return T(NaN)
    A     = getinvhes(lmm)
    grad  = gradc(lmm, lmm.result.theta)
    g  = Vector{T}(undef, length(grad))
    for i = 1:length(grad)
        g[i] = dot(l, grad[i], l)
    end
    #d = g' * A * g
    d = dot(g, A, g)
    df = 2*(dot(l, lmm.result.c, l))^2 / d
    if df <= 0
        lmmlog!(lmm, 1, LMMLogMsg(:ERROR,  "DF <= 0, indefinite matrix A"))
        return T(NaN)
    elseif df < 1.0
        return one(T) 
    elseif df > dof_residual(lmm) 
        return dof_residual(lmm) 
    else 
        return df 
    end
end
"""
    dof_satter(lmm::LMM{T}, i::Int) where T

Return Satterthwaite approximation for the denominator degrees of freedom, where `n` - coefficient number.
"""
function dof_satter(lmm::LMM{T}, i::Int) where T
    isfitted(lmm) || error("Model not fitted")
    if coefn(lmm) == lmm.rankx
        ind = i
    else
        ind = findfirst(x-> x == i, lmm.pivotvec)
        if isnothing(ind) return T(NaN) end
    end
    l = zeros(T, lmm.rankx)
    l[ind] = one(T)
    # l is already in the reduced (pivoted) space, so call the inner method
    # directly: the public method would apply pivotvec a second time.
    return dof_satter_(lmm, l)
end

"""
    dof_satter(lmm::LMM{T}) where T

Return Satterthwaite approximation for the denominator degrees of freedom for all coefficients.

"""
function dof_satter(lmm::LMM{T}) where T
    isfitted(lmm) || error("Model not fitted")
    isempty(_satter_rho_boundary(lmm)) || return fill(T(NaN), coefn(lmm))
    lb       = lmm.rankx
    A        = getinvhes(lmm)
    grad     = gradc(lmm, lmm.result.theta)
    dof      = Vector{T}(undef, coefn(lmm))
    fill!(dof, T(NaN))
    l        = Vector{T}(undef, lb)
    for gi = 1:lb
        fill!(l, zero(T))
        l[gi] = one(T)
        g     = Vector{T}(undef, length(grad))
        for i = 1:length(grad)
            g[i] = dot(l, grad[i], l)
        end
        #d = g' * A * g
        d = dot(g, A, g)
        dofn = lmm.pivotvec[gi]
        if !(d > 0)
            lmmlog!(lmm, 1, LMMLogMsg(:WARN, "Zero or non-finite variance of contrast estimate."))
            dof[dofn] = T(NaN); continue
        end
        df = 2*(dot(l, lmm.result.c, l))^2 / d
        
        if df <= 0
            lmmlog!(lmm, 1, LMMLogMsg(:WARN, "DF <= 0, indefinite matrix A"))
            dof[dofn] = T(NaN)
        elseif df < 1.0 
            dof[dofn] = 1.0 
        elseif df > dof_residual(lmm) 
            dof[dofn] = dof_residual(lmm) 
        else 
            dof[dofn] = df 
        end
    end
    dof
end

"""
    dof_satter(lmm::LMM{T}, l::Matrix) where T

Return Satterthwaite approximation for the denominator degrees of freedom for conrast matrix `l`.

For `size(l, 1)` > 1:

```math
df = \\frac{2E}{E - rank(LCL')}
```

where:

* let ``LCL' = QΛQ^{-1}``, where ``QΛQ^{-1}`` - spectral decomposition of ``LCL'``
* ``Lq_i`` is the i-th row of ``Q^{-1}L``
* ``A = 2H^{-1}``, ``g = \\triangledown_{\\theta}(Lq_i C^{-1}_{\\theta} Lq_i')``
* ``v_i = \\frac{2*Λ_{i,i}^2}{g' * A * g}``
* ``E = \\sum_{i=1}^n {\\frac{v_i}(v_i - 2)}`` for ``v_i > 2``

For ``rank(LCL') == 1`` the result is ``v_1``, the single-degree-of-freedom
Satterthwaite value, which is what the vector method returns for the same
hypothesis.
"""
function dof_satter(lmm::LMM{T}, l::AbstractMatrix) where T
    isfitted(lmm) || error("Model not fitted")
    if coefn(lmm) != size(l, 2) error("size(l, 2) = $(size(l, 2)) not equal number of fixed effect coefficients = $(coefn(lmm))!") end
    dof_satter_(lmm, ifelse(lmm.rankx == coefn(lmm), l, view(l, :, lmm.pivotvec)))
end

function dof_satter_(lmm::LMM{T}, l::AbstractMatrix) where T
    isempty(_satter_rho_boundary(lmm)) || return T(NaN)
    A     = getinvhes(lmm)
    grad  = gradc(lmm, lmm.result.theta)
    g     = Vector{T}(undef, length(grad))

    lcl   = l * lmm.result.c * l'
    lclr  = rank(lcl)
    lclr == 0 && return T(NaN)              # контраст вырожден полностью

    lcls  = Symmetric((lcl .+ lcl') ./ 2)
    lcle  = eigen(lcls)                     
    pl    = lcle.vectors' * l               

    nl    = size(lcls, 1)
    rng   = (nl - lclr + 1):nl

    vm    = Vector{T}(undef, lclr)
    em    = zero(T)
    for (i, k) in enumerate(rng)
        plm = view(pl, k, :)
        for i2 = 1:length(grad)
            g[i2] = dot(plm, grad[i2], plm)
        end
        d     = dot(g, A, g)
        vm[i] = 2 * lcle.values[k]^2 / d
        if vm[i] > 2.0
            em += vm[i] / (vm[i] - 2.0)
        end
    end

    df = lclr == 1 ? vm[1] : 2em / (em - lclr)  # df = 2em / (em - lclr)
    if df <= 0
        lmmlog!(lmm, 1, LMMLogMsg(:WARN, "DF <= 0, indefinite matrix A"))
        return T(NaN)
    elseif df < 1.0
        return one(T) 
    elseif df > dof_residual(lmm)
        return T(dof_residual(lmm))
    else
        return df
    end
end