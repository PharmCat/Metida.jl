struct MIResult{T}
    method::Symbol
    milmm::MILMM{T}
    lmm::Vector{LMM}
    status::Symbol
    converged::Bool
    diagnostics::Dict{Symbol, Float64}
    failures::Int
    boundary::Bool
    burnin::Int
    maxit::Int
    thin::Int
end

struct MIPooledResult
    beta::Vector{Float64}
    within::Vector{Float64}
    between::Vector{Float64}
    total::Vector{Float64}
    se::Vector{Float64}
    df::Vector{Float64}
    ci::Vector{Tuple{Float64, Float64}}
    status::Symbol
end

function _mi_missing(x)
    return ismissing(x) || (x isa Number && isnan(x))
end

function _mi_mask(column)
    return [_mi_missing(x) for x in column]
end

function _mi_variables(lmm)
    response = termvars(lmm.model.lhs)[1]
    predictors = unique(vcat(termvars(lmm.model.rhs), termvars(lmm.covstr.random),
        termvars(lmm.covstr.repeated)))
    subject = isempty(termvars(lmm.covstr.random)) ? nothing : first(termvars(lmm.covstr.random))
    return response, predictors, subject
end

function _mi_table(data, variables)
    columns = Tables.columntable(data)
    return NamedTuple{tuple(variables...)}(Tuple(columns[v] for v in variables))
end

function _mi_column(column, values)
    if column isa CategoricalVector
        return CategoricalVector(values; levels = CategoricalArrays.levels(column),
            ordered = CategoricalArrays.isordered(column))
    end
    return Vector{eltype(column)}(values)
end

function _mi_impute_table(data, variables, values)
    columns = Tables.columntable(data)
    result = NamedTuple{tuple(variables...)}(Tuple(
        haskey(values, v) ? _mi_column(columns[v], values[v]) : columns[v] for v in variables))
    return result
end

function _mi_levels(column)
    if column isa CategoricalVector
        return CategoricalArrays.levels(column)
    end
    observed = unique(x for x in column if !_mi_missing(x))
    return sort(collect(observed))
end

function _mi_design(data, variables, subject)
    n = length(Tables.getcolumn(data, first(variables)))
    columns = [ones(Float64, n)]
    for variable in variables
        variable == subject && continue
        column = Tables.getcolumn(data, variable)
        if eltype(column) <: Union{Missing, Number}
            push!(columns, Float64.(column))
        else
            levels = _mi_levels(column)[2:end]
            for level in levels
                push!(columns, Float64.(column .== level))
            end
        end
    end
    if subject !== nothing
        subject_column = Tables.getcolumn(data, subject)
        for level in _mi_levels(subject_column)[2:end]
            push!(columns, Float64.(subject_column .== level))
        end
    end
    return hcat(columns...)
end

function _mi_gaussian(rng, x, y; ridge = 1e-8)
    a = x' * x + ridge * I
    beta_ols = a \ (x' * y)
    residual = y - x * beta_ols
    df = max(length(y) - size(x, 2), 1)
    rss = dot(residual, residual)
    sigma2 = rss / rand(rng, Chisq(df))
    beta = beta_ols + (a \ I * sigma2) * randn(rng, size(a, 1))
    return beta, sigma2
end

function _mi_logistic(x, y; ridge = 1e-4)
    function objective(beta)
        eta = x * beta
        value = 0.0
        for i in eachindex(y)
            value -= y[i] * eta[i] - log1p(exp(eta[i]))
        end
        return value + ridge * dot(beta, beta) / 2
    end
    initial = zeros(Float64, size(x, 2))
    options = Optim.Options(iterations = 100, time_limit = 10,
        store_trace = false, show_trace = false)
    result = Optim.optimize(objective, initial, Optim.BFGS(), options)
    if !Optim.converged(result)
        options = Optim.Options(iterations = 200, time_limit = 20,
            store_trace = false, show_trace = false)
        result = Optim.optimize(objective, initial, Optim.BFGS(), options)
    end
    return Optim.minimizer(result), Optim.converged(result)
end

function _mi_softmax(x, beta)
    eta = x * beta
    p = similar(eta)
    for i in eachindex(eta)
        p[i] = inv(1 + exp(-eta[i]))
    end
    return p
end

function _mi_categorical(x, classes, nlevels; ridge = 1e-4)
    coefficients = Vector{Float64}[]
    ok = true
    for level in 2:nlevels
        y = Float64.(classes .== level)
        beta, converged = _mi_logistic(x, y; ridge)
        ok &= converged
        push!(coefficients, beta)
    end
    return coefficients, ok
end

function _mi_sample_categorical(x, coefficients, nlevels, rng)
    logits = nlevels == 2 ? reshape(x * coefficients[1], :, 1) :
        hcat([x * beta for beta in coefficients]...)
    probabilities = zeros(Float64, size(logits, 1), nlevels)
    for i in axes(logits, 1)
        row = vcat(0.0, logits[i, :])
        maximum_value = maximum(row)
        probabilities[i, :] .= exp.(row .- maximum_value)
        probabilities[i, :] ./= sum(probabilities[i, :])
    end
    result = Int[]
    for i in axes(probabilities, 1)
        threshold = rand(rng)
        cumulative = 0.0
        level = nlevels
        for k in 1:nlevels
            cumulative += probabilities[i, k]
            if threshold <= cumulative
                level = k
                break
            end
        end
        push!(result, level)
    end
    return result
end

function _mi_pmm(predicted, observed, rng; donors = 5)
    result = Float64[]
    observed_indices = findall(observed)
    for value in predicted
        candidates = sortperm(abs.(predicted[observed_indices] .- value))[1:min(donors, length(observed_indices))]
        push!(result, predicted[observed_indices[rand(rng, candidates)]])
    end
    return result
end

function _mi_fit_lmm(model, data, subject)
    lmm = LMM(model, data; random = VarEffect(@covstr(1 | subject), SI))
    fit!(lmm; hes = false, io = IOBuffer(), maxthreads = 1)
    return lmm
end

function _mi_draw_conditional_lmm(lmm, rng)
    y = Vector{Float64}[]
    for block in 1:nblocks(lmm)
        g = gmatrix(lmm, 1)[1, 1]
        z = blockzmatrix(lmm, block)
        v = Matrix(vmatrix(lmm, block))
        r = Matrix(rmatrix(lmm, block))
        residual = lmm.dv.yv[block] - lmm.dv.xv[block] * lmm.result.beta
        u = g * z' * (v \ residual)
        ucov = max(g - g * z' * (v \ z) * g, 0.0)
        udraw = u .+ sqrt(ucov) .* randn(rng, length(u))
        mu = lmm.dv.xv[block] * lmm.result.beta + z * udraw
        push!(y, mu + rand(rng, MvNormal(Symmetric(r))))
    end
    return y
end

function _mi_fit_models(lmm, data)
    response, _, _ = _mi_variables(lmm)
    fitted = LMM[]
    failures = 0
    for table in data
        model_y, model_x = modelcols(lmm.f, table)
        model = LMM(lmm.model, lmm.f, lmm.modstr, lmm.covstr,
            LMMData(model_x, table[response]),
            LMMDataViews(model_x, table[response], lmm.covstr.vcovblock),
            lmm.nfixed, lmm.rankx, lmm.pivotvec, deepcopy(lmm.result),
            lmm.maxvcbl, lmm.wts, Vector{LMMLogMsg}(undef, 0))
        try
            fit!(model; refitinit = false, hes = false, io = IOBuffer(), maxthreads = 1)
            isfitted(model) || (failures += 1)
        catch
            failures += 1
        end
        isfitted(model) && push!(fitted, model)
    end
    return fitted, failures
end

function _mi_impute_mice(lmm, data, n, burnin, maxit, thin, rng, predictor_map, use_pmm, verbose, convergence_tol)
    response, variables, subject = _mi_variables(lmm)
    variables = unique(vcat(response, variables))
    masks = Dict(v => _mi_mask(Tables.getcolumn(data, v)) for v in variables)
    initial = Dict(v => copy(Tables.getcolumn(data, v)) for v in variables)
    for v in variables
        observed = initial[v][.!masks[v]]
        isempty(observed) && error("No observed values for $v")
        for i in findall(masks[v])
            if eltype(initial[v]) <: Union{Missing, Number}
                initial[v][i] = mean(observed)
            else
                counts = Dict(value => count(==(value), observed) for value in unique(observed))
                initial[v][i] = argmax(counts)
            end
        end
    end
    chain = Dict(v => Float64[] for v in variables if eltype(Tables.getcolumn(data, v)) <: Union{Missing, Number})
    datasets = NamedTuple[]
    for chain_id in 1:thin:n
        values = deepcopy(initial)
        for iteration in 1:(burnin + maxit)
            for v in variables
                any(masks[v]) || continue
                predictors = get(predictor_map, v, [x for x in variables if x != v])
                x = _mi_design(values, predictors, subject)
                observed = .!masks[v]
                if eltype(values[v]) <: Union{Missing, Number}
                    if use_pmm || subject === nothing || length(_mi_levels(Tables.getcolumn(values, subject))) <= 30
                        beta, sigma2 = _mi_gaussian(rng, x[observed, :], Float64.(values[v][observed]))
                        predictions = x * beta
                        if use_pmm
                            imputed = _mi_pmm(predictions, observed, rng)
                        else
                            imputed = predictions[masks[v]] .+ sqrt(sigma2) .* randn(rng, count(masks[v]))
                        end
                    else
                        formula = FormulaTerm(Term(v), Tuple(Term.(predictors)))
                        conditional = _mi_fit_lmm(formula, values, subject)
                        imputed = reduce(vcat, _mi_draw_conditional_lmm(conditional, rng))[masks[v]]
                    end
                else
                    levels = _mi_levels(values[v])
                    classes = [findfirst(==(value), levels) for value in values[v]]
                    coefficients, _ = _mi_categorical(x[observed, :], classes[observed], length(levels))
                    indices = _mi_sample_categorical(x[masks[v], :], coefficients, length(levels), rng)
                    imputed = levels[indices]
                end
                values[v][masks[v]] .= imputed
                if haskey(chain, v)
                    push!(chain[v], mean(values[v]))
                end
            end
        end
        push!(datasets, _mi_impute_table(values, variables, values))
        if verbose && chain_id % 10 == 0
            println("MICE chain: $chain_id/$n")
        end
    end
    diagnostics = Dict{Symbol, Float64}()
    for (v, means) in chain
        length(means) >= 2 || continue
        midpoint = length(means) ÷ 2
        first_mean = mean(means[1:midpoint])
        second_mean = mean(means[(midpoint + 1):end])
        diagnostics[v] = abs(second_mean - first_mean) / max(abs(second_mean), 1e-8)
    end
    converged = all(value <= convergence_tol for value in Base.values(diagnostics))
    return datasets, converged, diagnostics
end

"""
    impute(lmm, data; method = :mice, n = 20, burnin = 5, maxit = 10,
        thin = 1, init = lmm.result.theta, rng = default_rng(), verbose = true)

Multiple imputation for a fitted linear mixed model.

- `method = :conditional`: corrected one-step conditional Gaussian imputation;
- `method = :mice`: iterative fully conditional specification for response and covariates.

`burnin` applies to MICE. `convergence_tol` is the maximum allowed relative
change between the first and second halves of each imputed-variable chain mean.
`:conditional` uses independent draws by default; `refine = true` performs a
separate iterative imputation/refit refinement and is not a Markov-chain burn-in.
Use `refine = false` for the standard procedure.

PMM is enabled with `pmm = true`. Custom `predictors` can be supplied as a
`Dict{Symbol, Vector{Symbol}}` mapping an incomplete variable to its predictors.
The original model and observed cells are not modified.
"""
function impute(lmm::LMM, data; method = :mice, n = 20, burnin = 5, maxit = 10,
        thin = 1, init = lmm.result.theta, rng = default_rng(), verbose = true,
        predictors = Dict{Symbol, Vector{Symbol}}(), pmm = false, refine = false,
        convergence_tol = 0.25)
    isfitted(lmm) || throw(ArgumentError("lmm not fitted!"))
    Tables.istable(data) || throw(ArgumentError("Data not a table"))
    method in (:conditional, :mice) || throw(ArgumentError("Unknown MI method: $method"))
    n >= 1 || throw(ArgumentError("n must be positive"))
    burnin >= 0 || throw(ArgumentError("burnin must be nonnegative"))
    maxit >= 1 || throw(ArgumentError("maxit must be positive"))
    thin >= 1 || throw(ArgumentError("thin must be positive"))
    boundary = _covariance_boundary(lmm)
    if method == :conditional
        mi = MILMM(lmm, data)
        converged = true
        diagnostics = Dict{Symbol, Float64}()
        if refine
            previous = copy(lmm.result.theta)
            converged = false
            for iteration in 1:maxit
                refined = milmm(mi; n = 1, verbose = false, rng)
                current = refined.lmm[1].result.theta
                change = maximum(abs.(current - previous))
                mi = MILMM(refined.lmm[1], data)
                previous = current
                if change <= 1e-4
                    converged = true
                    break
                end
            end
        end
        result = milmm(mi; n, verbose, rng)
        status = boundary ? :boundary : (converged ? :ok : :not_converged)
        return MIResult(:conditional, mi, result.lmm, status, converged, diagnostics,
            0, boundary, burnin, maxit, thin)
    end
    mi = MILMM(lmm, data)
    datasets, converged, diagnostics = _mi_impute_mice(lmm, data, n, burnin, maxit,
        thin, rng, predictors, pmm, verbose, convergence_tol)
    fitted, failures = _mi_fit_models(lmm, datasets)
    status = failures > 0 ? :fit_failure : (boundary ? :boundary : (converged ? :ok : :not_converged))
    return MIResult(:mice, mi, fitted, status, converged, diagnostics,
        failures, boundary, burnin, maxit, thin)
end

function miboot(result::MIResult; n = 100, double = true, bootn = 100,
        verbose = true, rng = default_rng())
    br = Vector{BootstrapResult{eltype(result.milmm.lmm.result.beta)}}(undef, length(result.lmm))
    for i in eachindex(result.lmm)
        br[i] = bootstrap(result.lmm[i]; double, n = bootn, verbose = false,
            init = result.lmm[i].result.theta, rng)
    end
    return MIBootResult(MILMMResult(result.milmm, result.lmm), br)
end

function _mi_pool_df(m, within, between, total, dfcom)
    (isfinite(within) && isfinite(between) && isfinite(total) &&
        isfinite(dfcom) && dfcom > 0 && total >= 0) || return NaN
    r = within > 0 ? (1 + 1 / m) * between / within : (between > 0 ? Inf : 0.0)
    old = m <= 1 || r == 0 ? Inf : (isinf(r) ? Float64(m - 1) : (m - 1) * (1 + 1 / r)^2)
    lambda = isinf(r) ? 1.0 : r / (1 + r)
    observed = (dfcom + 1) / (dfcom + 3) * dfcom * (1 - lambda)
    isinf(old) && return observed
    isinf(observed) && return old
    return old * observed / (old + observed)
end

function _pool_fits(fits, status)
    valid = filter(isfitted, fits)
    if isempty(valid)
        return MIPooledResult(Float64[], Float64[], Float64[], Float64[], Float64[],
            Float64[], Tuple{Float64, Float64}[], :fit_failure)
    end
    m = length(valid)
    beta = mean(coef(lmm) for lmm in valid)
    within = mean(stderror(lmm) .^ 2 for lmm in valid)
    between = m > 1 ? [var([coef(lmm)[j] for lmm in valid]; corrected = true) for j in 1:coefn(first(valid))] : zeros(coefn(first(valid)))
    total = within .+ (1 + 1 / m) .* between
    se = sqrt.(total)
    dfcom = dof_residual(first(valid))
    df = [_mi_pool_df(m, within[j], between[j], total[j], dfcom) for j in eachindex(beta)]
    ci = Vector{Tuple{Float64, Float64}}(undef, length(beta))
    for j in eachindex(ci)
        if status == :ok && isfinite(beta[j]) && isfinite(se[j]) && !isnan(df[j]) && df[j] > 0
            critical = isfinite(df[j]) ? quantile(TDist(df[j]), 0.975) : quantile(Normal(), 0.975)
            ci[j] = (beta[j] - critical * se[j], beta[j] + critical * se[j])
        else
            ci[j] = (NaN, NaN)
        end
    end
    return MIPooledResult(beta, within, between, total, se, df, ci, status)
end

"""
    pool(result)

Pool completed LMM fits using Rubin within/between variance and Barnard–Rubin
degrees of freedom adjusted by the complete-data residual DDF. Returns a
`MIPooledResult` with estimates, standard errors, DDF, and 95% confidence intervals.
"""
function pool(result::MIResult)
    return _pool_fits(result.lmm, result.status)
end

function pool(result::MILMMResult)
    return _pool_fits(result.lmm, :ok)
end

function StatsBase.confint(result::MIPooledResult, n::Int; level = 0.95)
    1 <= n <= length(result.ci) || throw(ArgumentError("Invalid coefficient index"))
    level == 0.95 || throw(ArgumentError("Only the stored 0.95 level is supported"))
    return result.ci[n]
end

function StatsBase.confint(result::MIPooledResult; level = 0.95)
    level == 0.95 || throw(ArgumentError("Only the stored 0.95 level is supported"))
    return result.ci
end

function StatsBase.confint(result::MIResult, n::Int; level = 0.95)
    return confint(pool(result), n; level)
end

function StatsBase.confint(result::MIResult; level = 0.95)
    return confint(pool(result); level)
end

function StatsBase.confint(result::MILMMResult, n::Int; level = 0.95)
    return confint(pool(result), n; level)
end

function StatsBase.confint(result::MILMMResult; level = 0.95)
    return confint(pool(result); level)
end

function Base.show(io::IO, result::MIPooledResult)
    println(io, "    Pooled multiple-imputation result: $(result.status)")
    println(io, "------------------------------------------------")
    mt = metida_table(result.beta, result.within, result.between, result.total, result.se, result.df;
        names = (:beta, :within, :between, :total, :se, :df))
    _show_compact_table(io, mt)
end
