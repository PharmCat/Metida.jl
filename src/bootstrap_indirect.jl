struct IndirectBootstrapResult{T}
    br::BootstrapResult{T}
    level::Float64
    gamma::Vector{T}
    correction::Vector{T}
    iterations::Vector{Int}
    status::Vector{Symbol}
    failures::Int
    boundary::Bool
    boundary_replicates::Int
end

_indirect_update(gamma, observed, simulated_mean) = gamma + observed - simulated_mean

"""
    indirect_bootstrap(lmm; n = 999, maxiter = 3, rtol = 1e-3,
        level = 0.95, init = lmm.result.theta, rng = default_rng(), verbose = true)

Experimental indirect inference / simulation-based bias correction for
fixed-effect coefficients.

At each iteration, the coefficient-specific simulation mean is matched to the
observed coefficient by updating `gamma += beta_observed - mean(beta_star)`.
Covariance parameters remain fixed at their fitted values. At most `maxiter`
iterations are performed, with convergence declared when the update is at most
`rtol * SE`. A final parametric bootstrap uses the calibrated `gamma` as the
center of the studentized pivot.

At least 80% valid replicates are required. Covariance boundaries, failed fits,
insufficient replicates and calibration limits are reported in `status`;
corresponding confidence intervals are `(NaN, NaN)`. The original model is not
modified. Equal random number generators produce identical results.
"""
function indirect_bootstrap(lmm::LMM; n = 999, maxiter = 3, rtol = 1e-3,
        level = 0.95, init = lmm.result.theta, rng = default_rng(), verbose = true)
    isfitted(lmm) || throw(ArgumentError("lmm not fitted!"))
    n >= 2 || throw(ArgumentError("n must be at least 2"))
    maxiter >= 1 || throw(ArgumentError("maxiter must be positive"))
    rtol > 0 || throw(ArgumentError("rtol must be positive"))
    0 < level < 1 || throw(ArgumentError("level must be between 0 and 1"))
    br = _empty_bootstrap_result(lmm)
    boundary = _covariance_boundary(lmm)
    status = fill(:pending, coefn(lmm))
    gamma = copy(br.beta)
    if boundary
        status .= :boundary
        return IndirectBootstrapResult(br, level, gamma, gamma - br.beta,
            zeros(Int, coefn(lmm)), status, 0, true, 0)
    end
    current = copy(lmm.result.beta)
    theta = lmm.result.theta
    iterations = zeros(Int, coefn(lmm))
    for j in 1:coefn(lmm)
        if !(j in lmm.pivotvec) || !isfinite(br.se[j]) || br.se[j] <= 0
            status[j] = :nonestimable
        end
    end
    failures = 0
    final_br = br
    for iteration in 1:maxiter
        all(status[j] != :pending for j in 1:coefn(lmm)) && break
        dist = Vector{FullNormal}(undef, nblocks(lmm))
        make_dist_vec!(dist, lmm, theta, current)
        iteration_br = try
            _bootstrap_with_(lmm, theta, current; n, verbose = false, init, rng, del = false)
        catch
            nothing
        end
        if iteration_br === nothing
            failures += n
            status .= :fit_failure
            break
        end
        failures += length(iteration_br.rml)
        final_br = iteration_br
        for j in 1:coefn(lmm)
            status[j] == :pending || continue
            valid = isfinite.(iteration_br.bv[j]) .& isfinite.(iteration_br.vv[j]) .&
                (iteration_br.vv[j] .> 0)
            if count(valid) < ceil(Int, 0.8n)
                status[j] = :insufficient_replicates
                continue
            end
            reduced = findfirst(==(j), lmm.pivotvec)
            simulated_mean = mean(iteration_br.bv[j][valid])
            delta = _indirect_update(0.0, br.beta[j], simulated_mean)
            current[reduced] += delta
            gamma[j] = current[reduced]
            iterations[j] = iteration
            if abs(delta) <= rtol * br.se[j]
                status[j] = :ok
            elseif iteration == maxiter
                status[j] = :calibration_limit
            end
        end
        if verbose
            println("Indirect bootstrap calibration: $iteration/$maxiter")
        end
    end
    if any(status[j] == :fit_failure for j in 1:coefn(lmm))
    else
        dist = Vector{FullNormal}(undef, nblocks(lmm))
        make_dist_vec!(dist, lmm, theta, current)
        final_br = try
            _bootstrap_with_(lmm, theta, current; n, verbose = false, init, rng, del = false)
        catch
            nothing
        end
        if final_br === nothing
            failures += n
            status .= :fit_failure
            final_br = br
        else
            failures += length(final_br.rml)
        end
    end
    for j in 1:coefn(lmm)
        if status[j] == :pending
            status[j] = :calibration_limit
        elseif status[j] == :ok
            valid = isfinite.(final_br.bv[j]) .& isfinite.(final_br.vv[j]) .&
                (final_br.vv[j] .> 0)
            count(valid) >= ceil(Int, 0.8n) || (status[j] = :insufficient_replicates)
        end
    end
    boundary_replicates = _bootstrap_boundary_count(lmm, final_br.tv)
    return IndirectBootstrapResult(final_br, level, gamma, gamma - br.beta,
        iterations, status, failures, false, boundary_replicates)
end

function StatsBase.confint(result::IndirectBootstrapResult, n::Int; level = result.level)
    level == result.level || throw(ArgumentError("A different level requires a new indirect bootstrap"))
    1 <= n <= nvar(result.br) || throw(ArgumentError("Invalid coefficient index"))
    result.status[n] == :ok || return (NaN, NaN)
    return _studentized_interval(result.gamma[n], result.br.se[n],
        result.br.bv[n], result.br.vv[n], level)
end

function StatsBase.confint(result::IndirectBootstrapResult; level = result.level)
    return [confint(result, i; level) for i in 1:nvar(result.br)]
end

function Base.show(io::IO, result::IndirectBootstrapResult)
    println(io, "    Indirect bootstrap (experimental)")
    println(io, "------------------------------------------------")
    println(io, "    Failures: $(result.failures)")
    println(io, "    Boundary replicates: $(result.boundary_replicates)")
    for i in 1:nvar(result.br)
        println(io, "    $(result.br.cn[i]): $(result.status[i]); gamma=$(result.gamma[i]); " *
            "correction=$(result.correction[i]); iterations=$(result.iterations[i])")
    end
end
