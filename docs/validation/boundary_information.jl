function bi_vderivatives(lmm, theta, block)
    f(x) = vec(Matrix(Metida.vmatrix(x, lmm, block)))
    J = ForwardDiff.jacobian(f, theta)
    q = length(lmm.covstr.vcovblock[block])
    return [Matrix(Symmetric(reshape(view(J, :, j), q, q))) for j in eachindex(theta)]
end

function bi_information_matrices(lmm, state::CIState)
    k = length(state.theta)
    n = Metida.nobs(lmm)
    X = Metida.rankx(lmm) == Metida.coefn(lmm) ? lmm.data.xv : lmm.data.xv[:, lmm.pivotvec]
    Vinv = zeros(n, n)
    derivatives = [zeros(n, n) for _ in 1:k]
    for block in eachindex(lmm.covstr.vcovblock)
        rows = lmm.covstr.vcovblock[block]
        V = Matrix(Metida.vmatrix(state.theta, lmm, block))
        Vinv[rows, rows] .= inv(Symmetric(V))
        dV = bi_vderivatives(lmm, state.theta, block)
        for j in 1:k
            derivatives[j][rows, rows] .= dV[j]
        end
    end
    Q = Vinv - Vinv * X * state.c * X' * Vinv
    wir = Vinv * (lmm.data.yv - X * state.beta)
    expected = zeros(k, k)
    average = zeros(k, k)
    for s in 1:k, t in 1:k
        expected[s, t] = 0.5 * tr(Q * derivatives[s] * Q * derivatives[t])
        average[s, t] = 0.5 * dot(wir, derivatives[s] * Q * derivatives[t], wir)
    end
    return Symmetric((expected + expected') ./ 2), Symmetric((average + average') ./ 2)
end

function bi_information_state(lmm, base::CIState, information::Symmetric, label)
    all(isfinite, information) || return CIState(false, "$label contains non-finite values",
        copy(base.theta), copy(base.beta), copy(base.c), zeros(0, 0), base.grads,
        base.reml, NaN, NaN, false)
    values = eigvals(information)
    hmin = minimum(values)
    isposdef(information) || return CIState(false, "$label is not positive definite",
        copy(base.theta), copy(base.beta), copy(base.c), zeros(0, 0), base.grads,
        base.reml, NaN, hmin, false)
    A = inv(information)
    return CIState(true, label, copy(base.theta), copy(base.beta), copy(base.c),
        Matrix(A), base.grads, base.reml, NaN, hmin, false)
end

function bi_information_states(lmm, base::CIState)
    base.ok || return Dict("OIM" => base,
        "EIM" => CIState(false, "base fit failed", Float64[], Float64[], zeros(0, 0),
            zeros(0, 0), Matrix{Float64}[], NaN, NaN, NaN, false),
        "AI" => CIState(false, "base fit failed", Float64[], Float64[], zeros(0, 0),
            zeros(0, 0), Matrix{Float64}[], NaN, NaN, NaN, false))
    if length(base.grads) != length(base.theta)
        free = collect(eachindex(base.theta))
        grads = ci_gradients(lmm, base.theta, free, base.theta, base.beta, base.c)
        H = ci_natural_hessian(lmm, base.theta, free, base.theta)
        A, hmin, status = ci_inverse_hessian(H)
        A === nothing && return Dict("OIM" => CIState(false, status, base.theta, base.beta,
            base.c, zeros(0, 0), grads, base.reml, NaN, hmin, false),
            "EIM" => CIState(), "AI" => CIState())
        base = CIState(true, status, copy(base.theta), copy(base.beta), copy(base.c),
            A, grads, base.reml, NaN, hmin, false)
    end
    expected, average = bi_information_matrices(lmm, base)
    return Dict("OIM" => base,
        "EIM" => bi_information_state(lmm, base, expected, "EIM"),
        "AI" => bi_information_state(lmm, base, average, "AI"))
end

function bi_information_replicate(lmm, scenario, scenario_index, replicate, phase)
    seed, fit_ok, estimated_rho, boundary = bi_prepare_replicate!(lmm, scenario,
        scenario_index, replicate, phase)
    base = fit_ok ? ci_unconstrained_state(lmm) : CIState()
    states = fit_ok ? bi_information_states(lmm, base) : Dict("OIM" => base,
        "EIM" => CIState(), "AI" => CIState())
    rows = NamedTuple[]
    for candidate in ["OIM", "EIM", "AI"]
        state = states[candidate]
        for (name, L, term) in ci_contrasts(lmm)
            inf = fit_ok && state.ok ? ci_inference(lmm, state, L, term) : ci_missing_inference()
            push!(rows, ci_row(phase, scenario, scenario_index, replicate, seed, candidate,
                name, boundary, estimated_rho, fit_ok, state, inf))
        end
    end
    return DataFrame(rows)
end

function bi_information_selftest()
    data = ci_design(CIScenario("si-check", 12, 0.8, true, 1.0, true))
    lmm = Metida.LMM(@formula(var ~ sequence + period + formulation), data;
        repeated = Metida.VarEffect(Metida.@covstr(1 | subject), Metida.SI))
    theta = [0.4]
    ci_set_response!(lmm, Metida.rand(StableRNG(4401), lmm, theta,
        zeros(Metida.rankx(lmm))))
    Metida.fit!(lmm; io = IOBuffer(), maxthreads = 1)
    base = ci_unconstrained_state(lmm)
    base.ok || error("SI information selftest fit failed")
    expected, _ = bi_information_matrices(lmm, base)
    sigma = Metida.theta(lmm)[1]
    analytic = 2 * (Metida.nobs(lmm) - Metida.rankx(lmm)) / sigma^2
    isapprox(expected[1, 1], analytic; rtol = 1e-8, atol = 1e-8) ||
        error("EIM scaling mismatch: $(expected[1, 1]) vs $analytic")
    println("EIM analytic scaling check passed: ", expected[1, 1])
end

function bi_information_external_check()
    path = joinpath(BI_ROOT, "external-r", "information.csv")
    isfile(path) || error("Missing R oracle $path")
    oracle = CSV.read(path, DataFrame)
    data = CSV.read(joinpath(ValidationPaths.TEST_ROOT, "csv", "sleepstudy.csv"), DataFrame)
    data.Subject = string.(data.Subject)
    lmm = Metida.LMM(@formula(Reaction ~ Days), data;
        random = Metida.VarEffect(Metida.@covstr(1 | Subject), Metida.SI))
    Metida.fit!(lmm; io = IOBuffer(), maxthreads = 1)
    base = ci_unconstrained_state(lmm)
    expected, average = bi_information_matrices(lmm, base)
    for (label, actual) in [("expected", expected), ("average", average)]
        rows = filter(:type => ==(label), oracle)
        reference = [rows.value[findfirst(r -> r.i == i && r.j == j, eachrow(rows))]
            for i in 1:2, j in 1:2]
        isapprox(actual, reference; rtol = 2e-4, atol = 1e-9) ||
            error("R $label information mismatch: $actual vs $reference")
    end
    println("R lmeInfo information checks passed")
end

function bi_information_profile()
    bi_information_selftest()
    directory = joinpath(BI_ROOT, "information", "profile")
    mkpath(directory)
    lmm = ci_model(DataFrame(df0))
    Metida.fit!(lmm; io = IOBuffer(), maxthreads = 1, rhotol = CI_TAU)
    start = Metida.theta(lmm)
    rhos = [0.8, 0.9, 0.95, 0.975, 0.99, 0.995, 0.999, 0.9999, 1.0]
    rows = NamedTuple[]
    for rho in rhos
        base = ci_constrained_state(lmm, start, Dict(3 => rho))
        states = base.ok ? bi_information_states(lmm, base) : Dict("OIM" => base,
            "EIM" => CIState(), "AI" => CIState())
        for candidate in ["OIM", "EIM", "AI"]
            state = states[candidate]
            for (name, L, term) in ci_contrasts(lmm)
                inf = state.ok ? ci_inference(lmm, state, L, term) : ci_missing_inference()
                push!(rows, (rho = rho, candidate = candidate, contrast = name,
                    status = state.status, reml = state.reml, hmin = state.hmin,
                    raw_df = inf.raw_df, df = inf.df, stat = inf.stat, pvalue = inf.pvalue))
            end
        end
        println("information profile rho=$rho complete")
    end
    result = DataFrame(rows)
    CSV.write(joinpath(directory, "profile.csv"), result)
    println(select(result, :rho, :candidate, :contrast, :df, :pvalue))
    return result
end
