################################################################################
#              Раскладка терма по столбцам модельной матрицы
################################################################################
"""
    termstrides(wid)

Шаги по компонентам терма с ширинами `wid`: `stride[k] = prod(wid[1:k-1])`.
"""
termstrides(wid) = isempty(wid) ? Int[] : [1; cumprod(wid)[1:end-1]]
"""
    termcolumn(idx, st)

Номер столбца внутри терма, в который попадает мультииндекс компонент `idx`
при шагах `st` из [`termstrides`](@ref).
"""
termcolumn(idx, st) = 1 + sum((idx[k] - 1) * st[k] for k in eachindex(st); init = 0)

################################################################################
# Variance estimate via OLS and QR decomposition.
################################################################################
function initvar(y::Vector, X::Matrix{T}) where T
    qrx  = qr(X)
    β    = (inv(qrx.R) * qrx.Q') * y
    r    = copy(y)
    LinearAlgebra.BLAS.gemv!('N', one(T), X, β, -one(T), r)
    #r    = y .- X * β
    return dot(r, r)/(length(r) - size(X, 2)), β
end
################################################################################
function fixedeffn(f::FormulaTerm)
    length(f.rhs.terms) - !StatsModels.hasintercept(f)
end
function fixedeffn(lmm::LMM)
    fixedeffn(lmm.f) 
end

function nterms(rhs::Union{Tuple{Vararg{AbstractTerm}}, Nothing, AbstractTerm})
    if isa(rhs, Term)
        p = 1
    elseif isa(rhs, Tuple)
        p = length(rhs)
    else
        p = 0
    end
    return p
end
"""
    Term name.
"""
tname(t::AbstractTerm) = "$(t.sym)"
tname(::Type{Symbol}, t::AbstractTerm) = t.sym
tname(t::InteractionTerm) = join(tname.(t.terms), " & ")
tname(t::InterceptTerm) = "(Intercept)"
function tname(t::FunctionTerm) 
    string(t.exorig)
end
#=
function tname(t::FunctionTerm) 
    args = string(t.args_parsed[1])
    if length(t.args_parsed) > 1
        for i = 2:length(t.args_parsed)
            args *= ", "*string(t.args_parsed[i])
        end
    end
    string(t.forig)*"("*args*")"
end
=#


"""
    lcontrast(lmm::LMM, i::Int; contrasts::Symbol = :terms)

Contrast matrix `L` for the `i`-th term of the fixed-effect formula, with one
column per fixed-effect coefficient. Pass it to [`contrast`](@ref),
[`fvalue`](@ref) or [`dof_satter`](@ref) to test `L β = 0`.

`contrasts` picks the null hypothesis the rows encode:

  * `:terms` (default) - the coefficients of the term are zero in the
    parameterization the model was fitted in. A factor gives the differences
    of its levels from its first level, everything else the indicator rows of
    its columns.
  * `:typeiii` - the equally weighted marginal means defined by the term are
    equal (Searle, Speed & Milliken, 1980). `L` is the Type III estimable
    function of the term (Goodnight, 1980): the identity on the term's own
    columns, and on the columns of each term containing it the weights that
    average over the levels of the CLASS variables absent from this term.

See [`typeiii`](@ref) for when the two coincide.

# Example

```julia
# response ~ 1 + factor * time
lcontrast(lmm, 3)                          # time at the reference level of factor
# 1x4 Matrix{Float64}:
#  0.0  0.0  1.0  0.0

lcontrast(lmm, 3; contrasts = :typeiii)    # time averaged over factor levels
# 1x4 Matrix{Float64}:
#  0.0  0.0  1.0  0.5
```

# References

Goodnight, J. H. (1980) Tests of hypotheses in fixed effects linear models.
*Communications in Statistics - Theory and Methods* 9, 167–180.

Searle, S. R., Speed, F. M., Milliken, G. A. (1980) Population marginal means
in the linear model: an alternative to least squares means. *The American
Statistician* 34, 216–221.
"""
function lcontrast(lmm::LMM, i::Int; contrasts::Symbol = :terms)
    n = length(lmm.f.rhs.terms)
    if i > n || i < 1 error("Factor number ($(i)) out of range 1-$(n)") end
    contrasts === :terms   && return lcontrast_terms(lmm, i)
    contrasts === :typeiii && return lcontrast3(lmm, i)
    throw(ArgumentError("unknown contrasts type, allowed: :terms, :typeiii (got $contrasts)"))
end

function lcontrast_terms(lmm::LMM, i::Int)
    n = length(lmm.f.rhs.terms)
    p = size(lmm.data.xv, 2)
    if i > n || i < 1 error("Factor number ($(i)) out of range 1-$(n)") end
    inds = findall(x -> x==i, assign(lmm))
    if typeof(lmm.f.rhs.terms[i]) <: CategoricalTerm
        mxc   = zeros(size(lmm.f.rhs.terms[i].contrasts.matrix, 1), p)
        mxcv  = view(mxc, :, inds)
        mxcv .= lmm.f.rhs.terms[i].contrasts.matrix
        mx    = zeros(size(lmm.f.rhs.terms[i].contrasts.matrix, 1) - 1, p)
        for i = 2:size(lmm.f.rhs.terms[i].contrasts.matrix, 1)
            mx[i-1, :] .= mxc[i, :] - mxc[1, :]
        end
    else
        mx = zeros(length(inds), p)
        for j = 1:length(inds)
            mx[j, inds[j]] = 1
        end
    end
    return mx
end
################################################################################
#                        VAR LINK
################################################################################

function vlink(σ::T) where T <: Real
    if σ < -21.0 return one(T)*7.582560427911907e-10 end #Experimental
    return exp(σ)
end
function vlinkr(σ::T) where T <: Real
    return log(σ)
end

function vlinksq(σ::T) where T <: Real
    return σ*σ
end
function vlinksqr(σ::T) where T <: Real
    return sqrt(σ)
end

function rholinkpsigmoid(ρ::T) where T <: Real
    return 1/(1 + exp(-ρ / 2))
end
function rholinkpsigmoidr(ρ::T) where T <: Real
    return - log(1/ρ - 1) * 2
end

function rholinksigmoid(ρ::T) where T <: Real
    return 1/(1 + exp(- ρ * 0.1)) * 2 - 1
end
function rholinksigmoidr(ρ::T) where T <: Real
    return - log(1/(ρ + 1) * 2 - 1) / 0.1
end

function rholinksqsigmoid(ρ::T) where T <: Real
    return ρ/sqrt(1 + (ρ)^2)
end
function rholinksqsigmoidr(ρ::T) where T <: Real
    return sign(ρ)*sqrt(ρ^2/(1 - ρ^2))
end

function rholinksigmoidatan(ρ::T) where T <: Real
    return atan(ρ) / pi * 2
end
function rholinksigmoidatanr(ρ::T) where T <: Real
    return tan(ρ * pi / 2)
end

################################################################################
################################################################################
function varlinkvecapply!(v, p; varlinkf = :exp, rholinkf = :sigm)
    @inbounds for i = 1:length(v)
        if p[i] == :var
            if varlinkf == :exp
                v[i] = vlink(v[i])
            elseif varlinkf == :sq
                v[i] = vlinksq(v[i])
            elseif varlinkf == :identity
                v[i] = identity(v[i])
            end
        elseif p[i] == :rho
            if rholinkf == :sigm
                v[i] = rholinksigmoid(v[i])
            elseif rholinkf == :atan
                v[i] = rholinksigmoidatan(v[i])
            elseif rholinkf == :sqsigm
                v[i] = rholinksqsigmoid(v[i])
            elseif rholinkf == :psigm
                v[i] = rholinkpsigmoid(v[i])
            end
        end
    end
    return v
end
function varlinkrvecapply!(v, p; varlinkf = :exp, rholinkf = :sigm)
    @inbounds for i = 1:length(v)
        if p[i] == :var
            if varlinkf == :exp
                v[i] = vlinkr(v[i])
            elseif varlinkf == :sq
                v[i] = vlinksqr(v[i])
            elseif varlinkf == :identity
                v[i] = identity(v[i])
            end
        elseif p[i] == :rho
            if rholinkf == :sigm
                v[i] = rholinksigmoidr(v[i])
            elseif rholinkf == :atan
                v[i] = rholinksigmoidatanr(v[i])
            elseif rholinkf == :sqsigm
                v[i] = rholinksqsigmoidr(v[i])
            elseif rholinkf == :psigm
                v[i] = rholinkpsigmoidr(v[i])
            end
        end
    end
    return v
end
function varlinkvecapply(v, p; varlinkf = :exp, rholinkf = :sigm)
    s = similar(v)
    @inbounds for i = 1:length(v)
        if p[i] == :var
            if varlinkf == :exp
                s[i] = vlink(v[i])
            elseif varlinkf == :sq
                s[i] = vlinksq(v[i])
            elseif varlinkf == :identity
                s[i] = identity(v[i])
            end
        elseif p[i] == :rho
            if rholinkf == :sigm
                s[i] = rholinksigmoid(v[i])
            elseif rholinkf == :atan
                s[i] = rholinksigmoidatan(v[i])
            elseif rholinkf == :sqsigm
                s[i] = rholinksqsigmoid(v[i])
            elseif rholinkf == :psigm
                s[i] = rholinkpsigmoid(v[i])
            end
        else
            s[i] = v[i]
        end
    end
    return s
end
################################################################################

"""
    m2logreml(lmm::LMM, θ = theta(lmm); maxthreads::Int = num_cores())

Evaluate profiled `-2logREML`, with the fixed effects profiled out at `β̂(θ)`.
"""
function m2logreml(lmm::LMM, θ = theta(lmm); maxthreads::Int = num_cores())
    if θ == theta(lmm)
        return lmm.result.reml
    else
        return reml_sweep_β(lmm, LMMDataViews(lmm), θ; maxthreads = maxthreads)[1]
    end
end
"""
    logreml(lmm::LMM, θ = theta(lmm); maxthreads::Int = num_cores())

logREML
"""
function logreml(lmm::LMM, θ = theta(lmm); maxthreads::Int = num_cores())
    return -m2logreml(lmm, θ; maxthreads = maxthreads)/2
end


"""
    m2logml(lmm::LMM, β = coef(lmm), θ = theta(lmm); maxthreads::Int = num_cores())

Evaluate `-2logML` at the supplied `β` and `θ` as
`log|V| + (y−Xβ)′V⁻¹(y−Xβ) + N log 2π`.

Unlike the provided-β form of `reml_sweep_β`, this criterion has no
`log|X′V⁻¹X|` term and uses `N`, not `N − p`, in the constant. It is therefore
the appropriate criterion when `β` is genuinely known rather than profiled out.
"""
function m2logml(lmm::LMM, β = coef(lmm), θ = theta(lmm); maxthreads::Int = num_cores())
    c             = length(lmm.data.yv)*log(2π)
    θ₁, θ₂, θ₃, noerror = core_sweep_β(lmm, LMMDataViews(lmm), θ, β, length(lmm.covstr.vcovblock); maxthreads = maxthreads)
    if !noerror @warn "There was probably an error during the calculations. The result may be incorrect." end
    return   θ₁ + θ₃ + c
end
"""
    logml(lmm::LMM, beta = coef(lmm), θ = theta(lmm); maxthreads::Int = num_cores())

Evaluate `logML` at the supplied `beta` and `θ`, equal to `-m2logml(...) / 2`.
"""
function logml(lmm::LMM, beta = coef(lmm), θ = theta(lmm); maxthreads::Int = num_cores())
    return -m2logml(lmm, beta, θ; maxthreads = maxthreads)/2
end


################################################################################

function optim_callback(os)
    return false
end
################################################################################
"""
    zeroeff(eff)

Return true if CovarianceType is ZERO.
"""
function zeroeff(eff)
    return isa(eff.covtype.s, ZERO)
end
"""
    raneffn(lmm)
Retuen number of random effects.
"""
function raneffn(lmm)
    if zeroeff(lmm.covstr.random[1]) 
        return 0
    end
    return length(lmm.covstr.random)
end

"""
    gmatrix(lmm::LMM{T}, r::Int) where T
"""
function gmatrix(lmm::LMM{T}, r::Int) where T
    if isnothing(lmm.result.theta) error("No results or model not fitted!") end
    if r > length(lmm.covstr.random) error("Invalid random effect number: $(r)!") end
    G = zeros(T, lmm.covstr.q[r], lmm.covstr.q[r])
    gmat!(G, view(lmm.result.theta, lmm.covstr.tr[r]), lmm.covstr.random[r].covtype.s)
    return Symmetric(G)
end


"""
    gmatrixipd(lmm::LMM)

Return true if all variance-covariance matrix (G) of random effect is positive definite.
"""
function gmatrixipd(lmm::LMM)
    return lmm.result.ipd
end

"""
    rmatrix(lmm::LMM{T}, i::Int) where T
"""
function rmatrix(lmm::LMM{T}, i::Int) where T
    if !lmm.result.fit error("Model not fitted!") end
    if i > length(lmm.covstr.vcovblock) error("Invalid block number: $(i)!") end
    q    = length(lmm.covstr.vcovblock[i])
    R    = zeros(T, q, q)
    rθ   = lmm.covstr.tr[lmm.covstr.rn + 1:end]
    rmat_base_inc!(R, lmm.result.theta, rθ, lmm.covstr, i)
    return Symmetric(R)
end

#####################################################################

function applywts!(::Any, ::Int, ::Nothing)
    nothing
end

function applywts!(V::AbstractMatrix, i::Int, wts::LMMWts{<:Vector})
    return mulβdαβd!(V, wts.sqrtwts[i])
end

function applywts!(V::AbstractMatrix, i::Int, wts::LMMWts{<:Matrix})
    V .*= wts.sqrtwts[i]
    return V
end

#####################################################################

#####################################################################
"""
    vmatrix!(V, θ, lmm, i)

Update variance-covariance matrix V for i bolock. Upper triangular updated.
"""
function vmatrix!(V, θ, lmm::LMM, i::Int) # pub API
    gvec = gmatvec(θ, lmm.covstr)
    rθ   = lmm.covstr.tr[lmm.covstr.rn + 1:end]
    rmat_base_inc!(V, θ, rθ, lmm.covstr, i) # Repeated vector
    applywts!(V, i, lmm.wts) 
    return zgz_base_inc!(V, gvec, lmm.covstr, i) 
end

# !!! Main function REML used
@noinline function vmatrix!(V, G, θ, rθ, lmm::LMM, i::Int)
    rmat_base_inc!(V, θ, rθ, lmm.covstr, i)  # Repeated vector
    applywts!(V, i, lmm.wts) 
    return zgz_base_inc!(V, G, lmm.covstr, i)
end

"""
    vmatrix(lmm::LMM, i::Int)

Return variance-covariance matrix V for i bolock.
"""
function vmatrix(lmm::LMM, i::Int)
    return vmatrix(lmm.result.theta, lmm, i)
end

function vmatrix(θ::AbstractVector{T}, lmm::LMM, i::Int) where T
    V    = zeros(T, length(lmm.covstr.vcovblock[i]), length(lmm.covstr.vcovblock[i]))
    gvec = gmatvec(θ, lmm.covstr)
    rθ   = lmm.covstr.tr[lmm.covstr.rn + 1:end]
    vmatrix!(V, gvec, θ, rθ, lmm, i) # Repeated vector
    return Symmetric(V)
end
# For Multiple Imputation
function vmatrix(θ::Vector, covstr::CovStructure, lmmwts, i::Int)
    V    = zeros(length(covstr.vcovblock[i]), length(covstr.vcovblock[i]))
    gvec = gmatvec(θ, covstr)
    rθ   = covstr.tr[covstr.rn + 1:end]
    rmat_base_inc!(V, θ, rθ, covstr, i)  # Repeated vector
    applywts!(V, i, lmmwts) 
    zgz_base_inc!(V, gvec, covstr, i)
    return Symmetric(V)
end

function blockgmatrix(lmm::LMM{T}) where T
    return blockgmatrix(lmm, (1, 1))
end

function blockgmatrix(lmm::LMM{T}, v) where T
    if raneffn(lmm) == 0 return nothing end
    p = 0
    for i = 1:raneffn(lmm)
        p += lmm.covstr.q[i]*v[i]
    end
    G = zeros(T, p, p)
    s = 1
    for i = 1:raneffn(lmm)
        g = gmatrix(lmm, i)
        for j = 1:v[i]
            e = s + lmm.covstr.q[i]-1
            G[s:e, s:e] .= g
            s = e + 1
        end
    end
    return G
end

function blockzmatrix(lmm::LMM{T}, i) where T
    sn = raneflenv(lmm.covstr, i)
    mx = Vector{Matrix{T}}(undef, raneffn(lmm))
    s = 1
    for j = 1:raneffn(lmm)
        e  = s + lmm.covstr.q[j] - 1
        obsn = length(lmm.covstr.vcovblock[i])
        zv   = view(lmm.covstr.z, lmm.covstr.vcovblock[i], s:e) 
        smx  = zeros(T, obsn, length(lmm.covstr.esb.sblock[i,j])*lmm.covstr.q[j])
        for k = 1:length(lmm.covstr.esb.sblock[i,j])
            s1 = 1 + (k - 1) * lmm.covstr.q[j]
            e1 = s1 + lmm.covstr.q[j] - 1
            smx[lmm.covstr.esb.sblock[i,j][k][1], s1:e1] .= view(zv, lmm.covstr.esb.sblock[i,j][k][1], :)
        end
        s  = e + 1
        mx[j] = smx
    end
    return hcat(mx...)
end
"""
    raneff(lmm::LMM{T}, i)

Vector of random effect coefficients for block `i`.
"""
function raneff(lmm::LMM{T}, block) where T
    if raneffn(lmm) == 0 return nothing end
    sn = raneflenv(lmm.covstr, block)
    G  = blockgmatrix(lmm, sn)
    Z  = blockzmatrix(lmm, block)
    rv = G * Z' * inv(vmatrix(lmm, block)) * (lmm.dv.yv[block] - lmm.dv.xv[block]*lmm.result.beta)
    
    rvsbj = Vector{Vector}(undef, length(sn))
    for i = 1:raneffn(lmm)
        rvsbj[i] = Vector{Pair}(undef, sn[i])
        st = 1
        if i > 1
            for j = 1:i-1
                st += sn[j] * lmm.covstr.q[j]
            end
        end
        for j = 1:sn[i]
            s = st + (j - 1) * lmm.covstr.q[i]
            e = s  + lmm.covstr.q[i] - 1
            sbnn     = getsubjnn(lmm.covstr, i, block, j)
            subjname = getsubjname(lmm.covstr, sbnn)
            rvsbj[i][j] =  subjname => rv[s:e]
        end
    end
    return rvsbj  
end
"""
    raneff(lmm::LMM{T})

Vector of random effect coefficients for all subjects by each random effect.
"""
function raneff(lmm::LMM)
    fb = raneff(lmm, 1)
    n = nblocks(lmm)
    if n > 1
        for i = 2:n
            sb = raneff(lmm, i)
            for j = 1:raneffn(lmm)
                append!(fb[j], sb[j])
            end
        end
    end
    return fb
end

"""
    raneff_table(lmm::LMM)

Return random-effect BLUPs as a Tables-compatible `MetidaTable` in long format.

Each row represents one component for one subject. The columns are `effect` (random-effect
number), `component` (coefficient name), `subject` (the original grouping key, including a
tuple for `&` groupings), and `blup`. A fitted model without random effects returns an empty
table with the same columns.
"""
function raneff_table(lmm::LMM{T}) where T
    if !isfitted(lmm) error("Model not fitted!") end
    effect = Int[]
    component = String[]
    subject = Any[]
    blup = T[]
    if raneffn(lmm) > 0
        re = raneff(lmm)
        for r in 1:raneffn(lmm)
            names = StatsBase.coefnames(lmm.covstr.schema[r])
            names = names isa AbstractString ? [names] : collect(names)
            for pair in re[r]
                for j in 1:lmm.covstr.q[r]
                    push!(effect, r)
                    push!(component, names[j])
                    push!(subject, pair[1])
                    push!(blup, pair[2][j])
                end
            end
        end
    end
    return metida_table(effect, component, subject, blup;
        names = (:effect, :component, :subject, :blup))
end

"""
    g_shrinkage(lmm::LMM)
    g_shrinkage(lmm::LMM, r::Int)

Return empirical G-side variance shrinkage of the random-effect BLUPs.

For component `j` of random effect `r`, the result is
`1 - var(uhat[j, :]; corrected = true) / G[j, j]`, where `uhat` contains the BLUPs
returned by [`raneff`](@ref) and `G = gmatrix(lmm, r)`.

The method with `r` returns a vector with one value per component. The method without
`r` returns a vector of such vectors, one per random effect. If the model has no random
effects, both methods return `nothing`.

Values outside `[0, 1]` are possible because the numerator is a finite-sample variance.
The result is `NaN` with fewer than two subjects and non-finite when `G[j, j]` is zero.
"""
function g_shrinkage(lmm::LMM)
    if raneffn(lmm) == 0 return nothing end
    if !isfitted(lmm) error("Model not fitted!") end
    re = raneff(lmm)
    return [_g_shrinkage(re[r], gmatrix(lmm, r)) for r in 1:raneffn(lmm)]
end

function g_shrinkage(lmm::LMM, r::Int)
    if raneffn(lmm) == 0 return nothing end
    if !isfitted(lmm) error("Model not fitted!") end
    if r < 1 || r > raneffn(lmm) error("Invalid random effect number: $(r)!") end
    re = raneff(lmm)
    return _g_shrinkage(re[r], gmatrix(lmm, r))
end

function _g_shrinkage(re, G)
    u = reduce(hcat, last.(re))
    return [1 - StatsBase.var(view(u, j, :)) / G[j, j] for j in axes(u, 1)]
end

"""
    Number of blocks
"""
function nblocks(lmm::LMM)
    return length(lmm.covstr.vcovblock)
end


struct REMLObjective{L, D}
    lmm::L
    dv::D
end
(f::REMLObjective)(x) = reml_sweep_β(f.lmm, f.dv, x)[1]
"""
    reml_hessian(lmm, theta)

Calculate Hessian matrix of REML for theta.
"""
function reml_hessian(lmm, theta; chunk = ForwardDiff.Chunk{min(8, length(theta))}())
    f    = REMLObjective(lmm, lmm.dv)
    gcfg = ForwardDiff.GradientConfig(f, theta, chunk)
    g(x) = ForwardDiff.gradient(f, x, gcfg, Val{false}())

    n = length(theta)
    H = Matrix{Float64}(undef, n, n)
    x = copy(theta)
    for i in 1:n
        h     = max(abs(theta[i]), one(eltype(theta))) * cbrt(eps())
        x[i]  = theta[i] + h;  gp = g(x)
        x[i]  = theta[i] - h;  gm = g(x)
        x[i]  = theta[i]
        @views H[:, i] .= (gp .- gm) ./ (2h)
    end
    return Symmetric((H .+ H') ./ 2)
end
#=
function reml_hessian(lmm, theta)
    #if !lmm.result.fit error("Model not fitted!") end
    vloptf(x) = reml_sweep_β(lmm, lmm.dv, x)[1]
    chunk  = ForwardDiff.Chunk{min(8, length(theta))}()
    hcfg   = ForwardDiff.HessianConfig(vloptf, theta, chunk)
    return ForwardDiff.hessian(vloptf, theta, hcfg)
end
=#
function reml_hessian(lmm)
    if !lmm.result.fit error("Model not fitted!") end
    return reml_hessian(lmm, lmm.result.theta)
end
###############################################################################
###############################################################################
function StatsModels.termvars(ve::VarEffect)
    return termvars(ve.formula)
end
function StatsModels.termvars(ve::Vector{VarEffect})
    return union(termvars.(ve)...)
end

###############################################################################
#=
asgn(f::FormulaTerm) = asgn(f.rhs)
asgn(t) = mapreduce(((i,t), ) -> i*ones(StatsModels.width(t)),
                    append!,
                    enumerate(StatsModels.vectorize(t)),
                    init=Int[])
=#

###############################################################################
# CHECK RANK
###############################################################################


function checkrank(mat::AbstractMatrix{T}; rtol=sqrt(eps())) where T
    m, n  = size(mat)
    pivot = collect(axes(mat, 2))
    iszero(n) && return (n, pivot)

    qrdec     = qr(mat, ColumnNorm())
    rabsdiag  = abs.(diag(qrdec.R))
    fval      = first(rabsdiag)
    comp      = fval * rtol
    (last(rabsdiag) > comp) && return (n, pivot)

    rank = searchsortedlast(rabsdiag, comp; rev=true)
    
    pivot = qrdec.p

    if m > 1
        fcol = view(mat, 1, :)
        if all(isone, fcol) && first(pivot) ≠ 1
            fcol .*= (fval + one(T)) / sqrt(m)
            qrdec = qr(mat, ColumnNorm())
            pivot = qrdec.p
            fill!(fcol, one(T))
        end
    end

    return (rank, sort!(pivot[1:rank]))
end

###############################################################################
###############################################################################
###############################################################################