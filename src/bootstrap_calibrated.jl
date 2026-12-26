struct CalibratedBootstrapResult{T}
    br::BootstrapResult{T}
    level::Float64
    alpha_grid::Vector{Float64}
    coverage_grid::Matrix{Float64}
    adjusted_alpha::Vector{T}
    status::Vector{Symbol}
    outer_failures::Int
    inner_failures::Int
    boundary::Bool
    boundary_replicates::Int
end

function _calibrated_alpha(grid, coverage, target)
    monotone = accumulate(min, coverage)
    monotone[1] < target && return grid[1], :calibration_limit
    monotone[end] > target && return grid[end], :calibration_limit
    for i in 1:(length(grid) - 1)
        if monotone[i] >= target && monotone[i + 1] <= target
            if monotone[i] == monotone[i + 1]
                return (grid[i] + grid[i + 1]) / 2, :ok
            end
            weight = (monotone[i] - target) / (monotone[i] - monotone[i + 1])
            return exp(log(grid[i]) + weight * (log(grid[i + 1]) - log(grid[i]))), :ok
        end
    end
    return grid[argmin(abs.(monotone .- target))], :calibration_limit
end

function _calibrated_fit!(lmm, init, dist, rng)
    for j in 1:nblocks(lmm)
        rand!(rng, dist[j], lmm.dv.yv[j])
    end
    fit!(lmm; init, hes = false, maxthreads = 1)
    return isfitted(lmm)
end

function _push_calibrated_fit!(bv, vv, tv, lmm)
    reduced_beta = coef_(lmm)
    reduced_se = stderror_(lmm)
    reduced_theta = theta_(lmm)
    for j in 1:length(bv)
        if j in lmm.pivotvec
            reduced = findfirst(==(j), lmm.pivotvec)
            push!(bv[j], reduced_beta[reduced])
            push!(vv[j], reduced_se[reduced])
        else
            push!(bv[j], NaN)
            push!(vv[j], NaN)
        end
    end
    for j in 1:length(tv)
        push!(tv[j], reduced_theta[j])
    end
end

"""
    calibrated_bootstrap(lmm; outer = 199, inner = 99, level = 0.95,
        init = lmm.result.theta, rng = default_rng(), verbose = true)

Experimental calibrated double bootstrap for fixed-effect coefficients.

For every outer replicate, an inner parametric bootstrap estimates the coverage
of the studentized interval. The nominal tail probability is calibrated on a
30-point log-spaced grid from 0.001 to 0.4 and then applied to the outer pivot.
This is distinct from `bootstrap(...; double = true)`, which is a two-stage
parametric algorithm without coverage calibration.

At least 80% valid outer and inner replicates are required. Covariance
boundaries, failed fits, insufficient replicates and calibration limits are
reported in `status`; corresponding confidence intervals are `(NaN, NaN)`.
The original model is not modified. Equal random number generators produce
identical results.
"""
function calibrated_bootstrap(lmm::LMM; outer = 199, inner = 99, level = 0.95,
        init = lmm.result.theta, rng = default_rng(), verbose = true)
    isfitted(lmm) || throw(ArgumentError("lmm not fitted!"))
    outer >= 2 || throw(ArgumentError("outer must be at least 2"))
    inner >= 2 || throw(ArgumentError("inner must be at least 2"))
    0 < level < 1 || throw(ArgumentError("level must be between 0 and 1"))
    grid = exp.(range(log(0.001), log(0.4), length = 30))
    status = fill(:pending, coefn(lmm))
    br = _empty_bootstrap_result(lmm)
    boundary = _covariance_boundary(lmm)
    if boundary
        status .= :boundary
        return CalibratedBootstrapResult(br, level, grid, zeros(length(grid), 0),
            fill(NaN, coefn(lmm)), status, 0, 0, true, 0)
    end
    bv = [Float64[] for _ in 1:coefn(lmm)]
    vv = [Float64[] for _ in 1:coefn(lmm)]
    tv = [Float64[] for _ in 1:thetalength(lmm)]
    coverage = zeros(Int, length(grid), coefn(lmm))
    coverage_n = zeros(Int, coefn(lmm))
    outer_failures = 0
    inner_failures = 0
    outer_failures_indices = Int[]
    dist = Vector{FullNormal}(undef, nblocks(lmm))
    make_dist_vec!(dist, lmm)
    for replicate in 1:outer
        outer_lmm = _bootstrap_scratch(lmm)
        outer_ok = try
            _calibrated_fit!(outer_lmm, init, dist, rng)
        catch
            false
        end
        if !outer_ok
            outer_failures += 1
            push!(outer_failures_indices, replicate)
            continue
        end
        inner_br = try
            bootstrap_(outer_lmm; n = inner, verbose = false,
                init = outer_lmm.result.theta, del = false, rng)
        catch
            nothing
        end
        if inner_br === nothing || length(inner_br.rml) > inner * 0.2
            inner_failures += inner_br === nothing ? inner : length(inner_br.rml)
            continue
        end
        inner_failures += length(inner_br.rml)
        _push_calibrated_fit!(bv, vv, tv, outer_lmm)
        for j in 1:coefn(lmm)
            outer_beta = coef_(outer_lmm)[findfirst(==(j), outer_lmm.pivotvec)]
            outer_se = stderror_(outer_lmm)[findfirst(==(j), outer_lmm.pivotvec)]
            if !isfinite(outer_beta) || !isfinite(outer_se) || outer_se <= 0
                continue
            end
            covered_any = false
            for (k, alpha) in enumerate(grid)
                lo, hi = _studentized_interval(outer_beta, outer_se,
                    inner_br.bv[j], inner_br.vv[j], 1 - alpha)
                if isfinite(lo) && isfinite(hi)
                    coverage[k, j] += lo <= br.beta[j] <= hi
                    covered_any = true
                end
            end
            coverage_n[j] += covered_any
        end
        if verbose && replicate % 100 == 0
            println("Calibrated bootstrap: $replicate/$outer")
        end
    end
    outer_valid = length(tv) == 0 ? 0 : length(tv[1])
    outer_valid >= ceil(Int, 0.8outer) || (status .= :insufficient_replicates)
    for j in 1:coefn(lmm)
        if !isfinite(br.se[j])
            status[j] = :nonestimable
        elseif status[j] != :insufficient_replicates && coverage_n[j] < ceil(Int, 0.8outer_valid)
            status[j] = :insufficient_replicates
        end
    end
    result_br = BootstrapResult(lmm, br.cn, br.beta, br.se, br.theta, bv, vv, tv,
        outer_failures_indices, [outer_failures], br.log)
    boundary_replicates = _bootstrap_boundary_count(lmm, tv)
    coverage_grid = hcat([coverage[:, j] ./ max(coverage_n[j], 1) for j in 1:coefn(lmm)]...)
    adjusted = fill(NaN, coefn(lmm))
    for j in 1:coefn(lmm)
        if status[j] == :pending
            adjusted[j], status[j] = _calibrated_alpha(grid, coverage_grid[:, j], level)
        end
    end
    return CalibratedBootstrapResult(result_br, level, grid, coverage_grid,
        adjusted, status, outer_failures, inner_failures, false, boundary_replicates)
end

function StatsBase.confint(result::CalibratedBootstrapResult, n::Int; level = result.level)
    level == result.level || throw(ArgumentError("Recalibration is required for a different level"))
    1 <= n <= nvar(result.br) || throw(ArgumentError("Invalid coefficient index"))
    result.status[n] == :ok || return (NaN, NaN)
    return _studentized_interval(result.br.beta[n], result.br.se[n],
        result.br.bv[n], result.br.vv[n], 1 - result.adjusted_alpha[n])
end

function StatsBase.confint(result::CalibratedBootstrapResult; level = result.level)
    return [confint(result, i; level) for i in 1:nvar(result.br)]
end

function Base.show(io::IO, result::CalibratedBootstrapResult)
    println(io, "    Calibrated double bootstrap (experimental)")
    println(io, "------------------------------------------------")
    println(io, "    Outer failures: $(result.outer_failures)")
    println(io, "    Inner failures: $(result.inner_failures)")
    println(io, "    Boundary replicates: $(result.boundary_replicates)")
    for i in 1:nvar(result.br)
        println(io, "    $(result.br.cn[i]): $(result.status[i]); alpha=$(result.adjusted_alpha[i])")
    end
end
