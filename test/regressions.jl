# regressions.jl
#
# Defect registry for Metida.jl.
#
#   * "Regression guards"  - defects already fixed; plain @test so a relapse fails CI.
#   * "Resolved diagnostics and 0.17 compatibility policies" - fixed behavior
#     and documented compatibility decisions, kept as plain regression tests.
#   * "Static source checks" - lint-style guards for defects that cannot be reached
#                            through the public API without contrived input.
#
# Included from runtests.jl AFTER test.jl, so the datasets loaded by testdata.jl
# (df0, df1, dfrdsfda, ...) are already in scope.

using ForwardDiff          # a Metida dependency, available in the test environment
# `std` is taken from StatsBase, which re-exports it, and not from Statistics:
# Statistics is neither a Metida dependency nor a test extra, so `using
# Statistics` made `Pkg.test("Metida")` fail from a clean environment with
# "Package Statistics not found in current path". It passed here only because a
# development environment has it transitively.
using StatsBase: std       # for the bootstrap bookkeeping guard

################################################################################
#                                  helpers
################################################################################

# Reference model used throughout: df0, DIAG random effect by formulation|subject.
_refmodel() = Metida.LMM(@formula(var ~ sequence + period + formulation), df0;
    random = Metida.VarEffect(Metida.@covstr(formulation | subject), Metida.DIAG))

# Rank-deficient model: 82 fixed-effect columns reduced to 81.
_rdmodel() = Metida.LMM(@formula(lnpk ~ sequence + period + treatment + subject), dfrdsfda;
    random = Metida.VarEffect(Metida.@covstr(treatment | subject), Metida.DIAG))

# Central-difference Hessian of an arbitrary scalar objective; used as an
# independent reference, deliberately NOT reusing Metida's own implementation.
function _fd_hessian(f, x)
    n = length(x)
    H = Matrix{Float64}(undef, n, n)
    g(v) = begin
        gr = similar(v)
        for i in eachindex(v)
            h  = max(abs(v[i]), 1.0) * cbrt(eps())
            xp = copy(v); xp[i] += h
            xm = copy(v); xm[i] -= h
            gr[i] = (f(xp) - f(xm)) / (2h)
        end
        gr
    end
    for i in 1:n
        h  = max(abs(x[i]), 1.0) * sqrt(sqrt(eps()))
        xp = copy(x); xp[i] += h
        xm = copy(x); xm[i] -= h
        H[:, i] .= (g(xp) .- g(xm)) ./ (2h)
    end
    (H .+ H') ./ 2
end

# Brute-force partition join, used as the oracle for the union-find implementation.
function _bruteforce_cross(d1, d2, n::Int)
    lab = collect(1:n)
    changed = true
    while changed
        changed = false
        for d in (d1, d2), v in values(d)
            isempty(v) && continue
            mn = minimum(lab[r] for r in v)
            for r in v
                if lab[r] != mn
                    lab[r] = mn
                    changed = true
                end
            end
        end
    end
    groups = Dict{Int, Vector{Int}}()
    for r in 1:n
        push!(get!(() -> Int[], groups, lab[r]), r)
    end
    sort!(collect(values(groups)); by = first)
end

# Каталог исходников. `pathof` возвращает `nothing`, когда Metida включена в
# Main через include, а не загружена как пакет, и тогда падали все проверки,
# читающие исходник. Запасной путь берется от самого файла проверок: test/ и
# src/ лежат рядом при любом способе запуска.
const _SRCDIR = let p = pathof(Metida)
    isnothing(p) ? normpath(joinpath(@__DIR__, "..", "src")) : dirname(p)
end

_srcfile(name) = read(joinpath(_SRCDIR, name), String)

# Every source file of the package, so a lint-style check cannot be defeated by
# moving the offending call into a file the check does not list.
_srcfiles() = filter(f -> endswith(f, ".jl"), readdir(_SRCDIR))

################################################################################
@testset "  Regression guards (fixed defects)                        " begin
################################################################################

    # ------------------------------------------------------------------ H10 --
    # lmm.result.h must be the Hessian of the PROFILED criterion (β concentrated
    # out), not of the criterion at a frozen β. The two differ by
    # H_θβ H_ββ⁻¹ H_βθ. Measured magnitude of that correction, ‖corr‖/‖H‖:
    #
    #   df0  DIAG(formulation|subject)   1.4e-22   ΔDF  0        (V diagonal within
    #   ftdf CSH 40x10                   2.8e-22   ΔDF  0         subject ⇒ term ≡ 0)
    #   df0  CSH/DIAG                    0.564     ΔDF -0.0009
    #   df1  CSH/DIAG (unbalanced)       0.266     ΔDF -0.279    ← discriminating
    #
    # df1 is therefore the model that can tell the two Hessians apart.
    @testset "    H10: result.h is the profiled Hessian" begin
        lmm = _refmodel(); Metida.fit!(lmm)
        θ   = copy(Metida.theta(lmm))
        fprof(x) = Metida.reml_sweep_β(lmm, lmm.dv, x)[1]
        @test !isnothing(lmm.result.h)
        @test isapprox(Matrix(lmm.result.h), _fd_hessian(fprof, θ); rtol = 1e-3)

        # Discriminating model: profiled 3.70261, frozen-β 3.98110.
        linc = Metida.LMM(@formula(var ~ sequence + period + formulation), df1;
            random   = Metida.VarEffect(Metida.@covstr(formulation | subject), Metida.CSH),
            repeated = Metida.VarEffect(Metida.@covstr(formulation | subject), Metida.DIAG))
        Metida.fit!(linc; hes = false)
        d = Metida.dof_satter(linc, 6)
        @test d ≈ 3.702612265174825 atol = 1e-4        # profiled
        @test !isapprox(d, 3.981102548214154; atol = 1e-2)   # frozen-β value
    end

    # ------------------------------------------------------------------ M18 --
    # dof must count estimated parameters: rank(X) + number of covariance
    # parameters. Using the number of model TERMS also corrupted bic/aicc/caic.
    @testset "    M18: dof uses rank(X), not the term count" begin
        lmm = _refmodel(); Metida.fit!(lmm)
        @test Metida.dof(lmm) == lmm.rankx + Metida.thetalength(lmm)
        @test Metida.dof(lmm) != lmm.nfixed + Metida.thetalength(lmm)
        # AIC is independent of the defect and anchors the others.
        @test Metida.aic(lmm) ≈ Metida.m2logreml(lmm) + 2 * Metida.thetalength(lmm) atol = 1e-8
    end

    # ------------------------------------------------------------------- M8 --
    # fit(LMM, f, data; kwargs...) must forward LMM-construction keywords to the
    # constructor; previously they went to fit! and `wts` was silently dropped.
    @testset "    M8: fit(LMM, ...) forwards wts to the constructor" begin
        lw = Metida.LMM(@formula(var ~ sequence + period + formulation), df0;
            random = Metida.VarEffect(Metida.@covstr(formulation | subject), Metida.DIAG),
            wts = "wts")
        Metida.fit!(lw)
        lc = Metida.fit(Metida.LMM, @formula(var ~ sequence + period + formulation), df0;
            random = Metida.VarEffect(Metida.@covstr(formulation | subject), Metida.DIAG),
            wts = "wts")
        @test Metida.m2logreml(lc) ≈ Metida.m2logreml(lw) atol = 1e-8
        @test Metida.m2logreml(lc) ≈ 17.823729 atol = 1e-6
    end

    # ------------------------------------------------------------------ M16 --
    # Refitting must invalidate the cached ∂C/∂θ, otherwise dof_satter returns
    # values computed for the previous fit.
    @testset "    M16: refit invalidates the gradient cache" begin
        lmm = _refmodel(); Metida.fit!(lmm)
        @test isnothing(lmm.result.grc)
        Metida.dof_satter(lmm, 1)
        @test !isnothing(lmm.result.grc)
        Metida.fit!(lmm)
        @test isnothing(lmm.result.grc)
    end

    # ------------------------------------------------------------------- L1 --
    # `aifirst = true` was compared with == instead of being assigned, so the
    # Boolean form silently did nothing.
    @testset "    L1: aifirst = true performs the AI pre-step" begin
        lb = _refmodel(); Metida.fit!(lb)
        lai = _refmodel(); Metida.fit!(lai; aifirst = :ai)
        lt = _refmodel(); Metida.fit!(lt; aifirst = true)
        @test Metida.msgnum(lai.log) > Metida.msgnum(lb.log)
        @test Metida.msgnum(lt.log) == Metida.msgnum(lai.log)
        @test Metida.m2logreml(lt) ≈ Metida.m2logreml(lb) atol = 1e-6
    end

    # ------------------------------------------------------------------ L17 --
    # confint(br, i; delrml = true) called a non-existent `deleteat` (no bang).
    @testset "    L17: bootstrap confint with delrml = true" begin
        lmm = _refmodel(); Metida.fit!(lmm)
        br  = Metida.bootstrap(lmm; n = 20, verbose = false, rng = StableRNG(7))
        ci  = Metida.confint(br, 1; delrml = true)
        @test length(ci) == 2
        @test ci[1] < ci[2]
    end

    # ------------------------------------------------------------------ M12 --
    # initvar must return the OLS estimate and residual variance.
    @testset "    M12: initvar matches OLS" begin
        rng = StableRNG(11)
        X = rand(rng, 30, 5); y = rand(rng, 30)
        v, b = Metida.initvar(y, X)
        bols = X \ y
        r    = y .- X * bols
        @test b ≈ bols atol = 1e-10
        @test v ≈ dot(r, r) / (30 - 5) atol = 1e-10
        @test isfinite(v)
    end

    # ------------------------------------------------------------------- H1 --
    # Union-find join of two observation partitions, against a brute-force oracle.
    # The previous implementation deleted Dict entries while iterating and never
    # reached a fixed point, so blocks could be split where correlation exists.
    @testset "    H1: subjcrossdicts equals the brute-force join" begin
        rng = StableRNG(1234)
        ok  = true
        for _ in 1:200
            n  = 40
            g1 = rand(rng, 1:5, n); g2 = rand(rng, 1:5, n)
            d1 = Dict{Int, Vector{Int}}(); d2 = Dict{Int, Vector{Int}}()
            for r in 1:n
                push!(get!(() -> Int[], d1, g1[r]), r)
                push!(get!(() -> Int[], d2, g2[r]), r)
            end
            got = sort!(collect(values(Metida.subjcrossdicts(d1, d2, n))); by = first)
            exp = _bruteforce_cross(d1, d2, n)
            ok &= (got == exp)
            ok &= all(issorted, got)                    # data order inside a block
            ok &= (sort!(vcat(got...)) == collect(1:n)) # exact partition
        end
        @test ok
    end

    # ------------------------------------------------------------------ M20 --
    # Rank deficiency across the whole API: vectorised dof_satter, the scalar
    # method, contrast and rand. See details.md §18 for the reporting convention.
    @testset "    M20: rank-deficient X across the API" begin
        lrd = _rdmodel(); Metida.fit!(lrd)
        @test Metida.coefn(lrd) > lrd.rankx          # the model is really deficient

        d = Metida.dof_satter(lrd)                   # vectorised path works
        @test length(d) == Metida.coefn(lrd)
        @test count(isnan, d) == Metida.coefn(lrd) - lrd.rankx

        # scalar method: l is built in the reduced space, so dof_satter_ must be
        # called directly - the public method would pivot a second time
        @test isfinite(Metida.dof_satter(lrd, lrd.pivotvec[2]))
        @test Metida.dof_satter(lrd, lrd.pivotvec[2]) ≈ d[lrd.pivotvec[2]] atol = 1e-8
        # a dropped coefficient has no DF
        dropped = first(setdiff(1:Metida.coefn(lrd), lrd.pivotvec))
        @test isnan(Metida.dof_satter(lrd, dropped))
        # contrast must accept the same width lcontrast produces
        L = Metida.lcontrast(lrd, 2)
        @test size(L, 2) == Metida.coefn(lrd)
        @test (c = Metida.contrast(lrd, L); isfinite(c.f[1]))
        # rand accepts beta in the reduced space (result.beta) and in the full
        # layout (coef), and both give the same mean structure
        @test length(Metida.rand(StableRNG(3), lrd)) == Metida.nobs(lrd)
        @test Metida.rand(StableRNG(3), lrd, Metida.theta(lrd), Metida.coef(lrd)) ≈
              Metida.rand(StableRNG(3), lrd, Metida.theta(lrd), lrd.result.beta) atol = 1e-10
        @test_throws ErrorException Metida.rand(StableRNG(3), lrd,
                     Metida.theta(lrd), zeros(Metida.coefn(lrd) + 5))
    end

    # ------------------------------------------- rank-deficiency convention --
    # Documented convention (details.md §18), matching SPSS MIXED: a redundant
    # parameter is reported with an estimate of 0.0 and a missing standard
    # error. NOT the R convention, where both are NA. Guards the asymmetry so it
    # cannot be "tidied up" into NaN/NaN by mistake.
    @testset "    Rank deficiency: coef = 0, stderror = NaN" begin
        lrd = _rdmodel(); Metida.fit!(lrd)
        nd   = Metida.coefn(lrd) - lrd.rankx
        @test nd > 0                                        # model really deficient
        drop = findall(isnan, Metida.stderror(lrd))
        keep = lrd.pivotvec

        # one NaN standard error per dropped column, and they are exactly the
        # positions missing from pivotvec
        @test length(drop) == nd
        @test sort(vcat(drop, keep)) == collect(1:Metida.coefn(lrd))

        # coef: exactly zero in those positions, finite elsewhere
        @test all(iszero, Metida.coef(lrd)[drop])
        @test all(isfinite, Metida.coef(lrd)[keep])
        @test !any(isnan, Metida.coef(lrd))

        # vcov: NaN in the whole row and column of a dropped parameter,
        # finite on the estimable block
        V = Metida.vcov(lrd)
        @test all(isnan, V[drop, :]) && all(isnan, V[:, drop])
        @test all(isfinite, V[keep, keep])

        # dof_satter: NaN for dropped, finite for estimable
        d = Metida.dof_satter(lrd)
        @test all(isnan, d[drop])
        @test all(isfinite, d[keep])

        # the documented idiom for filtering estimable coefficients
        estimable = .!isnan.(Metida.stderror(lrd))
        @test count(estimable) == lrd.rankx
        @test all(isfinite, Metida.coef(lrd)[estimable])
    end

    # ------------------------------------------------------- type stability --
    # Both the value path (Float64) and the AD path (Dual) must infer concretely;
    # the failure mode was `return Inf, ...` instead of `T(Inf), ...`.
    @testset "    Type stability of reml_sweep_β" begin
        lmm = _refmodel(); Metida.fit!(lmm)
        θ   = copy(Metida.theta(lmm))
        rtF = Base.return_types(Metida.reml_sweep_β,
                (typeof(lmm), typeof(lmm.dv), Vector{Float64}))[1]
        @test isconcretetype(rtF)
        D   = ForwardDiff.Dual{Nothing, Float64, 3}
        rtD = Base.return_types(Metida.reml_sweep_β,
                (typeof(lmm), typeof(lmm.dv), Vector{D}))[1]
        @test isconcretetype(rtD)
        @test_nowarn @inferred Metida.reml_sweep_β(lmm, lmm.dv, θ)
    end

    # ------------------------------------------------------------------ M22 --
    # An unrecognised `ddf` used to leave `df = Vector{Float64}(undef, c)`
    # untouched, so typeiii reported p-values computed from uninitialised memory
    # (observed: df = [2.1e-314, 6.9e-310, ...]) while confint threw an
    # UndefVarError on `ddfv`. Both now validate the keyword.
    @testset "    M22: ddf keyword is validated" begin
        lmm = _refmodel(); Metida.fit!(lmm)
        @test_throws ArgumentError Metida.typeiii(lmm; ddf = :nonexistent)
        @test_throws ArgumentError Metida.confint(lmm; ddf = :nonexistent)
        # the three documented values still work
        for d in (:satter, :contain, :residual)
            @test_nowarn Metida.typeiii(lmm; ddf = d)
            @test_nowarn Metida.confint(lmm; ddf = d)
        end
    end

    # ------------------------------------------------------------------ M23 --
    # A rank-1 contrast matrix and the equivalent vector must follow the same
    # Satterthwaite path. On a healthy fit they return the same finite value.
    # The former discriminating CSH/DIAG fit is now on a correlation boundary,
    # where both forms must return the documented NaN instead.
    @testset "    M23: rank-1 contrast matrix equals the vector form" begin
        bnd = Metida.LMM(@formula(var ~ sequence + period + formulation), df0;
            random   = Metida.VarEffect(Metida.@covstr(formulation|subject), Metida.CSH),
            repeated = Metida.VarEffect(Metida.@covstr(formulation|subject), Metida.DIAG))
        Metida.fit!(bnd; io = IOBuffer())
        L = Metida.lcontrast(bnd, 4; contrasts = :typeiii)
        @test size(L, 1) == 1
        @test rank(L * bnd.result.c * L') == 1
        @test isnan(Metida.dof_satter(bnd, vec(L)))
        @test isnan(Metida.dof_satter(bnd, L))
        @test isnan(Metida.typeiii(bnd; contrasts = :typeiii).df[4])

        ok = _refmodel(); Metida.fit!(ok)
        Lok = Metida.lcontrast(ok, 4; contrasts = :typeiii)
        dv = Metida.dof_satter(ok, vec(Lok))
        dm = Metida.dof_satter(ok, Lok)
        @test isfinite(dv)
        @test dm ≈ dv atol = 1e-12
        @test Metida.typeiii(ok; contrasts = :typeiii).df[4] ≈ dv atol = 1e-12
    end

    # ------------------------------------------------------------------ M24 --
    # `estimate` took the standard error as `sqrt(dot(l, vcov(lmm), l))`. On a
    # model of deficient rank `vcov` is `NaN` along the whole row and column of
    # the dropped coefficient, and `0 * NaN = NaN`, so the quadratic form came
    # out `NaN` for EVERY contrast - including one that is zero at that
    # position and perfectly estimable. `stderror` computes the same quantity
    # from the reduced `C` and `pivotvec` and returned the right number all
    # along, so the two public functions disagreed on one model.
    #
    # Found through `lsmeans`: a margin reported `estimable = true` with
    # `SE = NaN`. `estimate` now uses the same reduced form; a nonzero dropped
    # load additionally requires the contrast to belong to the row space of X.
    #
    # The same testset found a second one behind it: with `df = NaN` - which is
    # what `dof_satter` returns for a dropped coefficient, by its own
    # documented contract - `estimate` built `TDist(NaN)` and THREW
    # `DomainError`, in both the single-contrast and the whole-table form. So
    # `estimate(lmm)` on a rank-deficient model did not return a table at all.
    # `confint` has guarded this since it was written (its source carries the
    # same error message as a comment, it fills `(NaN, NaN)` and loops only to
    # `rankx`); `estimate` never did, because nothing in the suite called it on
    # such a model.
    @testset "    M24: estimate agrees with stderror on a rank-deficient model" begin
        lrd = Metida.LMM(@formula(lnpk ~ sequence + period + treatment + subject),
                dfrdsfda;
                random = Metida.VarEffect(Metida.@covstr(treatment|subject), Metida.DIAG))
        Metida.fit!(lrd; io = IOBuffer())
        @test Metida.rankx(lrd) < Metida.coefn(lrd)
        drop = setdiff(1:Metida.coefn(lrd), view(lrd.pivotvec, 1:Metida.rankx(lrd)))
        @test !isempty(drop)
        @test any(isnan, Metida.vcov(lrd))              # vcov по-прежнему NaN

        # контраст, не нагруженный на выброшенный столбец
        l = zeros(Metida.coefn(lrd)); l[1] = 1.0
        @test all(i -> iszero(l[i]), drop)
        se = Metida.estimate(lrd, l).se[1]
        @test !isnan(se)
        @test se ≈ Metida.stderror(lrd)[1] atol = 1E-12
        @test Metida.estimate(lrd).se[1] ≈ Metida.stderror(lrd)[1] atol = 1E-12

        # контраст, нагруженный на него, остается NaN: он и правда неоценим
        lbad = zeros(Metida.coefn(lrd)); lbad[drop[1]] = 1.0
        ebad = Metida.estimate(lrd, lbad)          # раньше бросало DomainError
        @test isnan(ebad.se[1])
        @test isnan(ebad.df[1]) && isnan(ebad.t[1]) && isnan(ebad.pval[1])
        @test isnan(ebad.cil[1]) && isnan(ebad.ciu[1])

        # таблица по всем коэффициентам строится целиком, а не падает
        et = Metida.estimate(lrd)
        @test length(et.name) == Metida.coefn(lrd)
        @test count(isnan, et.se) == length(drop)
        @test all(i -> isnan(et.t[i]) && isnan(et.pval[i]), drop)
        @test Metida.estimate(lrd; level = 0.9).level[1] == 0.9

        # на модели полного ранга путь не изменился
        ok = _refmodel(); Metida.fit!(ok)
        @test Metida.estimate(ok, [0, 0, 0, 0, 0, 1.0]).se[1] ≈
              Metida.stderror(ok)[6] atol = 1E-12
    end

    # ------------------------------------------------------------------ M25 --
    # A dropped column is only one possible basis for the same fixed-effect
    # space. A contrast may load on it and still be estimable. On another
    # platform QR pivoting can drop a different interaction column; requiring
    # zero loads made the LSMeans result platform-dependent.
    @testset "    M25: estimable contrasts do not depend on the dropped column" begin
        lrd = Metida.LMM(@formula(var ~ 1 + period & formulation), df0;
                random = Metida.VarEffect(Metida.@covstr(formulation | subject), Metida.DIAG))
        Metida.fit!(lrd; io = IOBuffer())
        lfi = Metida.LMM(@formula(var ~ 0 + period & formulation), df0;
                random = Metida.VarEffect(Metida.@covstr(formulation | subject), Metida.DIAG))
        Metida.fit!(lfi; io = IOBuffer())
        tr = Metida.lsmeans(lrd, :formulation)
        tf = Metida.lsmeans(lfi, :formulation)
        @test all(tr.estimable)
        @test all(isfinite, tr.means.estimate) && all(isfinite, tr.means.se)
        @test all(isfinite, tr.means.df)
        @test tr.means.estimate ≈ tf.means.estimate atol = 1E-8
        @test tr.means.se ≈ tf.means.se atol = 1E-8
        @test tr.means.df ≈ tf.means.df atol = 1E-6

        drop = setdiff(1:Metida.coefn(lrd), view(lrd.pivotvec, 1:Metida.rankx(lrd)))
        Ls = [Metida.lsml(lrd, Dict(:formulation => lv)) for lv in ("1", "2")]
        @test any(L -> any(i -> abs(L[i]) > 1E-10, drop), Ls)
        X = Metida.modelmatrix(lrd)
        P = pinv(X) * X
        for L in Ls
            @test Metida.lsmestimable(lrd, L, P)
            e = Metida.estimate(lrd, L)
            @test isfinite(e.estimate[1]) && isfinite(e.se[1]) && isfinite(e.df[1])
        end

        lbad = zeros(Metida.coefn(lrd))
        lbad[drop[1]] = 1.0
        @test !Metida.lsmestimable(lrd, lbad, P)
        @test isnan(Metida.estimate(lrd, lbad).se[1])
    end

    # ------------------------------------------------------------------ M26 --
    # Simulation did not validate automatic constrained Satterthwaite inference
    # at an estimated correlation boundary. The public contract is therefore
    # unavailable DF, not a residual-DDF substitution or a numerical exception.
    @testset "    M26: correlation boundary propagates unavailable Satterthwaite inference" begin
        bnd = Metida.LMM(@formula(var ~ sequence + period + formulation), df0;
            random   = Metida.VarEffect(Metida.@covstr(formulation|subject), Metida.CSH),
            repeated = Metida.VarEffect(Metida.@covstr(formulation|subject), Metida.DIAG))
        Metida.fit!(bnd; io = IOBuffer())
        @test 1 - Metida.theta(bnd)[3] < 1E-8
        @test all(isnan, Metida.dof_satter(bnd))
        @test all(isnan, Metida.dof_satter(bnd))
        @test count(m -> m.type == :ERROR &&
            occursin("Satterthwaite DF unavailable", m.msg), bnd.log) == 1

        L = Metida.lcontrast(bnd, 4; contrasts = :typeiii)
        t3 = Metida.typeiii(bnd; contrasts = :typeiii)
        @test all(isfinite, t3.f)
        @test all(isnan, t3.df) && all(isnan, t3.pval)
        ct = Metida.contrast(bnd, L)
        @test isnan(ct.df[1]) && isnan(ct.pval[1])
        ctab = coeftable(bnd; ddf = :satter)
        @test all(isnan, ctab.cols[4]) && all(isnan, ctab.cols[5])

        ci = Metida.confint(bnd)
        @test all(x -> isnan(x[1]) && isnan(x[2]), ci)
        @test all(isnan, Metida.confint(bnd, 1))
        est = Metida.estimate(bnd)
        @test all(isfinite, est.estimate) && all(isfinite, est.se)
        @test all(isnan, est.df) && all(isnan, est.pval)
        @test all(isnan, est.cil) && all(isnan, est.ciu)
        lsm = Metida.lsmeans(bnd, :formulation; pairwise = true)
        @test all(lsm.estimable)
        @test all(isfinite, lsm.means.estimate) && all(isfinite, lsm.means.se)
        @test all(isnan, lsm.means.df) && all(isnan, lsm.means.pval)
        @test all(isnan, lsm.pairs.df)

        θ = Metida.theta(bnd)
        β = zeros(Metida.rankx(bnd))
        y1 = Metida.rand(StableRNG(2601), bnd, θ, β)
        y2 = Metida.rand(StableRNG(2601), bnd, θ, β)
        @test y1 == y2
        @test length(y1) == Metida.nobs(bnd)

        ok = _refmodel(); Metida.fit!(ok)
        @test all(isfinite, Metida.dof_satter(ok))
        @test all(x -> all(isfinite, x), Metida.confint(ok))
    end

    # ------------------------------------------------------------------ M17 --
    # confint(br; metric = ...) computed the right length for the metric but
    # forwarded no metric to the per-index call, so :sd and :theta intervals
    # were actually intervals of the coefficients.
    @testset "    M17: bootstrap confint forwards `metric`" begin
        lmm = _refmodel(); Metida.fit!(lmm)
        br  = Metida.bootstrap(lmm; n = 20, verbose = false, rng = StableRNG(9))
        ccoef  = Metida.confint(br; metric = :coef)
        csd    = Metida.confint(br; metric = :sd)
        ctheta = Metida.confint(br; metric = :theta)
        @test ccoef[1] != csd[1]
        @test ccoef[1] != ctheta[1]
        @test_throws ErrorException Metida.confint(br; metric = :nonexistent)
    end

    # ------------------------------------------------------------------- log --
    # lmmlog! had branches for verbose 1/2/3 only, so every lmmlog!(lmm, 0, ...)
    # call was a no-op and the whole Satterthwaite diagnostic was dead. The
    # dispatcher now rejects an unknown level instead of dropping the message,
    # which is what keeps the defect from coming back silently.
    @testset "    lmmlog! rejects an unknown verbose level" begin
        lmm = _refmodel(); Metida.fit!(lmm)
        n0  = length(lmm.log)
        @test_throws ArgumentError Metida.lmmlog!(lmm, 0, Metida.LMMLogMsg(:WARN, "probe"))
        @test length(lmm.log) == n0
        Metida.lmmlog!(lmm, 1, Metida.LMMLogMsg(:WARN, "probe"))
        @test length(lmm.log) == n0 + 1
        # a raw String payload has no LMMLogMsg fields and still must not be accepted
        @test_throws MethodError Metida.lmmlog!(lmm, 1, "plain string payload")
    end

    # ------------------------------------------------------------------ dofn --
    # In dof_satter(lmm) the guard `if !(d > 0) ... dof[dofn] = NaN; continue end`
    # ran BEFORE `dofn = lmm.pivotvec[gi]` was assigned. Reached here by
    # poisoning the cached Hessian so getinvhes returns NaN and d becomes NaN:
    # the result must be a vector of NaN, not an UndefVarError.
    @testset "    dofn is assigned before the d <= 0 guard" begin
        lmm = _refmodel(); Metida.fit!(lmm)
        lmm.result.h   = fill(NaN, Metida.thetalength(lmm), Metida.thetalength(lmm))
        lmm.result.grc = nothing
        d = Metida.dof_satter(lmm)
        @test length(d) == Metida.coefn(lmm)
        @test all(isnan, d)
    end

    # ------------------------------------------------------------ dof_contain --
    # A model with no random effects carries the ZERO placeholder in
    # covstr.random, with zrndur = 0:0 and a zero-column covstr.z, so zmatrix
    # indexed column 0 of an N×0 matrix and dof_contain threw a BoundsError.
    # With no Z there is nothing to contain, so the answer is the residual df.
    @testset "    dof_contain on a model with no random effects" begin
        l = Metida.LMM(@formula(var ~ sequence + period + formulation), df0;
            repeated = Metida.VarEffect(Metida.@covstr(formulation | subject), Metida.DIAG))
        Metida.fit!(l)
        resid = Metida.nobs(l) - Metida.rankx(l)
        @test Metida.dof_contain(l, 1)   == resid
        @test Metida.dof_contain_f(l, 1) == resid
        @test all(==(resid), Metida.dof_contain(l))
        @test_nowarn Metida.confint(l; ddf = :contain)
        @test_nowarn Metida.typeiii(l; ddf = :contain)
        # a model WITH random effects must be unaffected
        lr = _refmodel(); Metida.fit!(lr)
        @test Metida.dof_contain(lr) == [8, 8, 8, 8, 8, 6]
    end

    # --------------------------------------------------------------- rmat! --
    # gmat! covers all four members of the Toeplitz family, rmat! only the
    # parameterised two, so TOEP and TOEPH built as repeated effects and then
    # died mid-fit with "No rmat! method defined" inside a TaskFailedException.
    #
    # The lag is the difference of LEVEL indices, which is what makes the
    # parameter count agree with covstrparam and matches gmat! for the same
    # type. Where the two conventions coincide - block size equal to the number
    # of levels, each level once per subject - the result must equal the
    # parameterised variant with p = t, and that is the cross-check here.
    @testset "    TOEP and TOEPH are usable as repeated effects" begin
        mk(ct) = (l = Metida.LMM(@formula(resp ~ 0 + device), devday;
                    repeated = Metida.VarEffect(Metida.@covstr(device | subj & day), ct));
                  Metida.fit!(l); l)
        lt, ltp   = mk(Metida.TOEP),  mk(Metida.TOEPP(4))
        lth, lthp = mk(Metida.TOEPH), mk(Metida.TOEPHP(4))
        @test Metida.isfitted(lt) && Metida.isfitted(lth)
        @test Metida.thetalength(lt)  == 4    # 1 variance + 3 lags
        @test Metida.thetalength(lth) == 7    # 4 variances + 3 lags
        @test Metida.m2logreml(lt)  ≈ Metida.m2logreml(ltp)  atol = 1E-6
        @test Metida.m2logreml(lth) ≈ Metida.m2logreml(lthp) atol = 1E-6
        @test isposdef(Metida.rmatrix(lth, 1))
        # nesting by flexibility: UN ≤ TOEPH ≤ CSH ≤ TOEP
        lun = mk(Metida.UN); lcsh = mk(Metida.CSH)
        @test Metida.m2logreml(lun) <= Metida.m2logreml(lth) <= Metida.m2logreml(lt)
        @test Metida.m2logreml(lcsh) <= Metida.m2logreml(lt)
        # Where the two conventions coincide they must agree - asserted above.
        # Where they do not, they are DIFFERENT models, and this is what the
        # level-indexed variant exists for. Drop one occasion so a block holds
        # levels A, C, D out of A, B, C, D: the lag of (A, C) is 2 and of (A, D)
        # is 3 by level, but 1 and 2 by row position, so TOEPP collapses the
        # lags across the gap and never uses its own lag-3 parameter in that
        # block.
        dd = devday[setdiff(1:size(devday, 1),
                findfirst(r -> r.subj == "1" && r.day == "d1" && r.device == "B",
                          eachrow(devday))), :]
        mki(ct) = (l = Metida.LMM(@formula(resp ~ 0 + device), dd;
                     repeated = Metida.VarEffect(Metida.@covstr(device | subj & day), ct));
                   Metida.fit!(l); l)
        li, lip   = mki(Metida.TOEP),  mki(Metida.TOEPP(4))
        lih, lihp = mki(Metida.TOEPH), mki(Metida.TOEPHP(4))
        @test Metida.thetalength(li) == Metida.thetalength(lip)      # same θ length
        @test !isapprox(Metida.m2logreml(li), Metida.m2logreml(lip), atol = 1E-4)
        @test !isapprox(Metida.m2logreml(lih), Metida.m2logreml(lihp), atol = 1E-4)
        @test Metida.m2logreml(li)  ≈ 1027.883576 atol = 1E-5
        @test Metida.m2logreml(lip) ≈ 1028.071682 atol = 1E-5
        # the lags themselves, read off the 3×3 block
        θ  = Metida.theta(li); σ² = θ[1]^2
        bi = findfirst(b -> size(Metida.rmatrix(li, b), 1) == 3, 1:Metida.nblocks(li))
        r  = Metida.rmatrix(li, bi)
        @test r[1, 2] / σ² ≈ θ[3] atol = 1E-6      # (A, C): lag 2
        @test r[1, 3] / σ² ≈ θ[4] atol = 1E-6      # (A, D): lag 3
        @test r[2, 3] / σ² ≈ θ[2] atol = 1E-6      # (C, D): lag 1

        # the level-indexed construction needs every level at most once per
        # subject, exactly as UN does; otherwise R is singular and a warning
        # must be raised at construction instead of a mid-fit crash
        for ct in (Metida.TOEP, Metida.TOEPH, Metida.UN)
            @test_logs (:warn,) match_mode = :any Metida.LMM(@formula(var ~ sequence + period + formulation), df0;
                repeated = Metida.VarEffect(Metida.@covstr(formulation | subject), ct))
        end
        # random-effect use is untouched
        for ct in (Metida.TOEP, Metida.TOEPH)
            l = Metida.LMM(@formula(response ~ 1), ftdf3;
                random = Metida.VarEffect(Metida.@covstr(r1 | subject), ct))
            Metida.fit!(l)
            @test Metida.isfitted(l)
        end
    end

    # ------------------------------------------------------------------ mulθ₃ --
    # mulθ₃ sized its fitted-value buffer from eltype(V) only, and core_sweep_β
    # typed accθ₃ from eltype(θ) only, so a β carrying a different (outer) Dual
    # tag could not be promoted. That blocked ∂/∂β of a ∂/∂θ gradient - exactly
    # Kenward-Roger's H_θβ. Checked against central differences of the same
    # objective, deliberately not against Metida's own derivative code.
    @testset "    mulθ₃ promotes β and V element types (H_θβ)" begin
        lmm = Metida.LMM(@formula(var ~ sequence + period + formulation), df1;
            random = Metida.VarEffect(Metida.@covstr(formulation | subject), Metida.CSH))
        Metida.fit!(lmm)
        θ = copy(Metida.theta(lmm)); β = copy(Metida.coef(lmm))
        f(t, b) = Metida.reml_sweep_β(lmm, lmm.dv, t, b; maxthreads = 1)[1]
        J = ForwardDiff.jacobian(b -> ForwardDiff.gradient(t -> f(t, b), θ), β)
        @test size(J) == (length(θ), length(β))
        @test all(isfinite, J)
        @test norm(J) > 0                      # not identically zero here
        # central-difference reference
        h = 1e-5
        Jfd = zeros(length(θ), length(β))
        for a in eachindex(θ), b in eachindex(β)
            ha = h * max(abs(θ[a]), 1); hb = h * max(abs(β[b]), 1)
            ea = [i == a ? ha : 0.0 for i in eachindex(θ)]
            eb = [i == b ? hb : 0.0 for i in eachindex(β)]
            Jfd[a, b] = (f(θ .+ ea, β .+ eb) - f(θ .+ ea, β .- eb)
                       - f(θ .- ea, β .+ eb) + f(θ .- ea, β .- eb)) / (4 * ha * hb)
        end
        @test maximum(abs, J .- Jfd) < 1E-3 * max(1.0, norm(Jfd) / length(Jfd))
    end

    @testset "    gradc matches central differences on the Cholesky path" begin
        lmm = Metida.LMM(@formula(var ~ sequence + period + formulation), df1;
            random = Metida.VarEffect(Metida.@covstr(formulation | subject), Metida.CSH))
        Metida.fit!(lmm; io = IOBuffer())
        θ = copy(Metida.theta(lmm))
        β = copy(Metida.coef(lmm))
        grad = Metida.gradc(lmm, θ)
        C = lmm.result.c
        for a in eachindex(θ)
            h = 1e-5 * max(abs(θ[a]), 1.0)
            xp = copy(θ); xm = copy(θ)
            xp[a] += h; xm[a] -= h
            cp = Matrix(Metida.sweep_β_cov(lmm, lmm.dv, xp, β; maxthreads = 1))
            cm = Matrix(Metida.sweep_β_cov(lmm, lmm.dv, xm, β; maxthreads = 1))
            expected = -C * ((cp - cm) ./ (2h)) * C
            @test maximum(abs, grad[a] - expected) < 1E-5 * max(1.0, maximum(abs, expected))
        end
    end

    @testset "    s10_linc KR components against independent differences" begin
        lmm = Metida.LMM(@formula(var ~ sequence + period + formulation), df1;
            random = Metida.VarEffect(Metida.@covstr(formulation | subject), Metida.CSH),
            repeated = Metida.VarEffect(Metida.@covstr(formulation | subject), Metida.DIAG))
        Metida.fit!(lmm; io = IOBuffer())
        θ = copy(Metida.theta(lmm)); β = copy(Metida.coef(lmm))
        η = Metida._kr_natural(lmm, θ)
        comp = Metida._kr_components(lmm)
        p = lmm.rankx
        f(x) = vec(Matrix(Metida.sweep_β_cov(lmm, lmm.dv,
            Metida._kr_internal(lmm, x), β; maxthreads = 1)))
        for a in eachindex(η)
            h = 1e-5 * max(abs(η[a]), 1.0)
            xp = copy(η); xm = copy(η); xp[a] += h; xm[a] -= h
            expected = reshape((f(xp) - f(xm)) ./ (2h), p, p)
            @test maximum(abs, comp.P[a] - expected) < 1E-6 * max(1.0, maximum(abs, expected))
        end
        for block in 1:length(lmm.covstr.vcovblock)
            vf = x -> Metida._kr_blockvec(x, lmm, lmm.dv, block)
            q = length(lmm.covstr.vcovblock[block])
            J2 = ForwardDiff.jacobian(x -> ForwardDiff.jacobian(vf, x), η)
            for a in eachindex(η), b in eachindex(η)
                ha = 1e-5 * max(abs(η[a]), 1.0); hb = 1e-5 * max(abs(η[b]), 1.0)
                ea = zeros(length(η)); eb = zeros(length(η)); ea[a] = ha; eb[b] = hb
                expected = (vf(η + ea + eb) - vf(η + ea - eb) -
                    vf(η - ea + eb) + vf(η - ea - eb)) ./ (4ha * hb)
                rows = (a - 1) * q^2 + 1:a * q^2
                @test maximum(abs, J2[rows, b] - expected) < 1E-5
            end
        end
        Φ = comp.phi
        phi_f(x) = vec(inv(Matrix(Metida.sweep_β_cov(lmm, lmm.dv,
            Metida._kr_internal(lmm, x), β; maxthreads = 1))))
        J2phi = ForwardDiff.jacobian(x -> ForwardDiff.jacobian(phi_f, x), η)
        for a in eachindex(η), b in eachindex(η)
            direct = reshape(J2phi[(a - 1) * p^2 + 1:a * p^2, b], p, p)
            identity = Φ * (comp.P[a] * Φ * comp.P[b] + comp.P[b] * Φ * comp.P[a] -
                comp.Q[a, b] - comp.Q[b, a] + comp.R[a, b]) * Φ
            @test maximum(abs, direct - identity) < 1E-9
        end
        L = Metida.lcontrast(lmm, 3; contrasts = :typeiii)
        M = L' * inv(L * Φ * L') * L
        A1 = 0.0; A2 = 0.0
        for a in eachindex(comp.P), b in eachindex(comp.P)
            MPa = M * Φ * comp.P[a] * Φ
            MPb = M * Φ * comp.P[b] * Φ
            A1 += comp.W[a, b] * tr(MPa) * tr(MPb)
            A2 += comp.W[a, b] * tr(MPa * MPb)
        end
        c = size(L, 1)
        B = (A1 + 6A2) / (2c)
        g = ((c + 1) * A1 - (c + 4) * A2) / ((c + 2) * A2)
        c1 = g / (3c + 2 * (1 - g))
        c2 = (c - g) / (3c + 2 * (1 - g))
        c3 = (c + 2 - g) / (3c + 2 * (1 - g))
        E = inv(1 - A2 / c)
        V = 2 / c * (1 + c1 * B) / ((1 - c2 * B)^2 * (1 - c3 * B))
        eta = V / (2E^2)
        ν = 4 + (c + 2) / (c * eta - 1)
        λ = ν * E / (ν - 2)
        shortcut = Metida._kr_contrast_df(comp, L)
        @test ν ≈ shortcut.df rtol = 1E-10
        @test λ ≈ shortcut.scale rtol = 1E-10
    end

    # -------------------------------------------------------------- bootstrap --
    @testset "    bootstrap bookkeeping" begin
        lmm = _refmodel(); Metida.fit!(lmm)
        # deln used to be [length(length(rml))] == [1] always
        br  = Metida.bootstrap(lmm; n = 50, verbose = false, rng = StableRNG(31))
        @test br.deln == [50 - length(Metida.straps(br, 1))]
        brd = Metida.bootstrap(lmm; n = 50, double = true, verbose = false, rng = StableRNG(31))
        @test length(brd.deln) == 2
        # the two paths must agree on the layout of the result
        @test length(br.bv) == length(brd.bv) == Metida.coefn(lmm)
        @test length(Metida.straps(br, 1)) > 0 && length(Metida.straps(brd, 1)) > 0
        # step II must not store aliases of the live result vector
        @test std(Metida.straps(brd, 1)) > 0
        # a rank-deficient model must produce straps, not an empty sample
        lrd = _rdmodel(); Metida.fit!(lrd)
        for d in (false, true)
            b = Metida.bootstrap(lrd; n = 4, double = d, verbose = false, rng = StableRNG(7))
            @test length(b.bv) == Metida.coefn(lrd)
            @test length(Metida.straps(b, 1)) == 4
            # dropped positions keep NaN, estimable ones are finite
            est = findall(!isnan, Metida.stderror(lrd))
            @test all(isfinite, Metida.straps(b, first(est)))
        end
    end

    # ------------------------------------------- final REML error logging --
    @testset "    final REML failure is logged" begin
        message = "The last optimization step wasn't accurate. Results can be wrong!"
        function zero_residual_model()
            data = (
                var = zeros(Float64, 20),
                subject = repeat(["s1", "s2", "s3", "s4", "s5"], inner = 4),
            )
            return Metida.LMM(@formula(var ~ 1), data;
                random = Metida.VarEffect(Metida.@covstr(1 | subject), Metida.SI))
        end

        lmm = zero_residual_model()
        io = IOBuffer()
        Metida.fit!(lmm; iterations = 0, hes = false, verbose = 1, io = io)
        @test Metida.reml_sweep_β(lmm, lmm.dv, Metida.theta(lmm))[5] == false
        @test !Metida.isfitted(lmm)
        @test count(m -> m.type == :ERROR && m.msg == message, Metida.getlog(lmm)) == 1
        @test isempty(String(take!(io)))

        io3 = IOBuffer()
        lmm3 = zero_residual_model()
        Metida.fit!(lmm3; iterations = 0, hes = false, verbose = 3, io = io3)
        @test count(m -> m.type == :ERROR && m.msg == message, Metida.getlog(lmm3)) == 1
        @test occursin(message, String(take!(io3)))

        healthy = _refmodel()
        Metida.fit!(healthy; hes = false, io = IOBuffer())
        @test !any(m -> m.msg == message, Metida.getlog(healthy))
    end

    # ------------------------------------------- categorical contrasts shim --
    @testset "    categorical contrasts compatibility" begin
        x = categorical(["b", "a", "c", "b"], levels = ["c", "b", "a"], ordered = true)
        lev = levels(x)
        cmd = StatsModels.ContrastsMatrix(StatsModels.DummyCoding(base = "b"), lev)
        cmf = StatsModels.ContrastsMatrix(StatsModels.FullDummyCoding(), lev)
        @test cmd.matrix == [1.0 0.0; 0.0 0.0; 0.0 1.0]
        @test cmd.coefnames == ["c", "a"]
        @test cmd.levels == ["c", "b", "a"]
        @test cmf.matrix == [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 1.0]
        @test cmf.coefnames == ["c", "b", "a"]
        @test cmf.levels == ["c", "b", "a"]

        df = copy(df0)
        df.formulation = categorical(df.formulation, levels = ["2", "1"], ordered = true)
        lmm = Metida.LMM(@formula(var ~ sequence + period + formulation), df;
            random = Metida.VarEffect(Metida.@covstr(formulation | subject), Metida.DIAG))
        @test coefnames(lmm)[end] == "formulation: 1"
        @test modelmatrix(lmm)[:, end] == Float64.(df.formulation .== "1")
        Metida.fit!(lmm)
        @test Metida.isfitted(lmm)
        ls = Metida.lsmeans(lmm, :formulation)
        @test ls.levels == [["2"], ["1"]]
        @test occursin("formulation: 1", sprint(show, lmm))

        df.numcat = categorical(mod.(1:nrow(df), 3))
        lmmnum = Metida.LMM(@formula(var ~ numcat), df;
            random = Metida.VarEffect(Metida.@covstr(formulation | subject), Metida.DIAG))
        @test coefnames(lmmnum) == ["(Intercept)", "numcat: 1", "numcat: 2"]
        @test size(modelmatrix(lmmnum), 2) == 3

        dfm = copy(df)
        allowmissing!(dfm, :var)
        dfm.var[1] = missing
        lmmm = Metida.LMM(@formula(var ~ formulation), dfm;
            random = Metida.VarEffect(Metida.@covstr(formulation | subject), Metida.DIAG))
        @test nobs(lmmm) == nrow(dfm) - 1
        @test size(modelmatrix(lmmm), 1) == nrow(dfm) - 1
    end

    # ------------------------------------------------------------ maxthreads --
    # `fit!(lmm; maxthreads = n)` had no effect: REMLOptObjective called
    # reml_sweep_β without forwarding the value.
    #
    # Этот сторож дважды ломался на раскладке исходника, а не на утверждении:
    # сначала когда вызов стал трехстрочным, потом когда объект переехал. Поле
    # проверяется отражением, которому раскладка безразлична. Вызов ищется во
    # всех файлах src, а пробелы и переводы строк вокруг знака равенства не
    # фиксируются. Утверждений три, и при падении видно, какое именно.
    @testset "    maxthreads reaches the objective" begin
        @test :maxthreads in fieldnames(Metida.REMLOptObjective)
        bodies = String[]
        for f in _srcfiles()
            m = match(r"\(\s*f\s*::\s*REMLOptObjective\s*\)\s*\(\s*x\s*\)\s*=.*?\[1\]"s,
                      _srcfile(f))
            isnothing(m) || push!(bodies, m.match)
        end
        isempty(bodies) && @info "определение (f::REMLOptObjective)(x) не найдено в src"
        @test length(bodies) == 1
        @test occursin("maxthreads", get(bodies, 1, ""))
    end

end

################################################################################
@testset "  Resolved diagnostics and 0.17 compatibility policies      " begin
################################################################################

    # ------------------------------ unidentified variance diagnostics --
    #
    # On `var ~ period * formulation` with `SI(formulation + sequence | nosubj)`
    # the REML objective is EXACTLY FLAT in the random variance: 21.7657981909
    # at every value from 0 to 5; the Hessian is singular, with eigenvalues 0
    # and 242.87 in exact arithmetic and the first one at ±1e-8 in floating
    # point, whichever way the arithmetic path rounds. Metida
    # stops at 0.049410, SPSS at 0.154791, and the difference in `-2logREML`
    # between those two points is 1.2e-10.
    #
    # The estimate does not care - the marginal means are the same at both
    # points - but `C = (X'V⁻¹X)⁻¹` does, so EVERY standard error and every
    # confidence interval of a contrast on this model is an arbitrary number
    # picked by where the optimizer stopped. Metida reports it as if it were
    # determined: 0.307737 for the `formulation` margin against SPSS's 0.503,
    # and nothing in the log says the parameter behind it is unidentified.
    #
    # SPSS says so twice: "The final Hessian matrix is not positive definite"
    # and, for that parameter, `Std. Error = 0.000000` with `Wald Z = '.'`.
    #
    # Generic warnings about a non-positive-definite Hessian and a small `QR.R`
    # diagonal are not sufficient: both threshold a numerical zero and vary with
    # compilation flags. The reproducible diagnostic must use the Hessian
    # spectrum, say "unidentified" and name the dominant parameter direction.
    # It runs at fit time when the Hessian is already requested and lazily when
    # inference needs it, so `fit!(hes = false)` itself keeps its lower cost.
    @testset "    unidentified variance parameter is named in the log" begin
        hasproperty(df0, :nosubj) || (df0.nosubj = ones(nrow(df0)))
        lmc = Metida.LMM(@formula(var ~ period * formulation), df0;
                random = Metida.VarEffect(Metida.@covstr(formulation + sequence | nosubj),
                                          Metida.SI))
        Metida.fit!(lmc; io = IOBuffer())

        # The flat ridge, measured rather than asserted from theory.
        θ    = Metida.theta(lmc)
        base = Metida.m2logreml(lmc)
        @test all(abs(Metida.m2logreml(lmc, [sqrt(v), θ[2]]) - base) < 1E-8
                  for v in (0.0, 0.01, 0.154791, 1.0, 5.0))

        # The stable requirement is independent of the optional generic warnings:
        # the log names the non-identifiability and its dominant direction.
        msgs = [string(l) for l in Metida.getlog(lmc)]
        @test any(m -> occursin("identif", m), msgs)
        @test any(m -> occursin("dominant parameter", m), msgs)

        # Why the two Hessian warnings of `fit!` cannot be asserted either way.
        # The parameter is unidentified, so the Hessian is singular in exact
        # arithmetic and its smallest eigenvalue is zero to within round-off.
        # Both checks in `fit!` compare that numerical zero with a fixed
        # absolute bound: `isposdef(Symmetric(h))` against its own sign, and
        # `abs(qr(h).R[i,i])` against `singtol` = 1e-8. A change of 2e-14 in θ̂
        # moves the eigenvalue across zero, so the warnings appear or not with
        # the arithmetic path:
        #
        #   --check-bounds=yes   θ̂₁ = 0.22228297780581713   λ_min = -7.63e-9
        #                        isposdef false, |R₁₁| = 8.02e-9  → both warn
        #   --check-bounds=no    θ̂₁ = 0.22228297780579567   λ_min = +2.17e-8
        #                        isposdef true,  |R₁₁| = 2.30e-8  → silent
        #
        # `Pkg.test` passes --check-bounds=yes by default and a plain session
        # does not, so the same suite saw the warning in one and not the other,
        # and an earlier form of this guard asserted the warning and broke under
        # `Pkg.test` with an Unexpected Pass. What is asserted here is the cause:
        # the thresholded quantity sits within one order of magnitude of the
        # threshold, on either side, which is what makes the comparison noise.
        ev = eigvals(Symmetric(lmc.result.h))
        @test abs(first(ev)) < 1E-7 && last(ev) > 1.0
        @test 1E-9 < abs(qr(lmc.result.h).R[1,1]) < 1E-7

        # The DF diagnostic uses the Hessian spectrum with a tolerance tied to
        # its original scale, excluding positive and negative numerical zeros
        # consistently rather than relying on the optional fit-time warnings.
        Metida.dof_satter(lmc, 1)
        @test any(m -> occursin("Hessian rank deficient", m),
                  [string(l) for l in Metida.getlog(lmc)])

        lazy = Metida.LMM(@formula(var ~ period * formulation), df0;
                random = Metida.VarEffect(Metida.@covstr(formulation + sequence | nosubj),
                                          Metida.SI))
        Metida.fit!(lazy; hes = false, io = IOBuffer())
        @test isnothing(lazy.result.h)
        Metida.stderror(lazy)
        @test any(m -> occursin("identif", m), string.(Metida.getlog(lazy)))

        full = Metida.LMM(@formula(var ~ sequence + period + formulation), df0;
                random = Metida.VarEffect(Metida.@covstr(formulation | subject), Metida.DIAG))
        Metida.fit!(full; io = IOBuffer())
        @test !any(m -> occursin("identif", m), string.(Metida.getlog(full)))
    end

    @testset "    positive numerical-zero Hessian direction is dropped" begin
        lmc = Metida.LMM(@formula(var ~ period * formulation), df0;
                random = Metida.VarEffect(Metida.@covstr(formulation + sequence | nosubj),
                                          Metida.SI))
        Metida.fit!(lmc; io = IOBuffer())
        F = eigen(Symmetric(lmc.result.h))
        values = copy(F.values)
        values[1] = 1E-7
        lmc.result.h = F.vectors * Diagonal(values) * transpose(F.vectors)
        lmc.result.grc = nothing

        # This value is above the failed scaled threshold but below the
        # original-scale threshold, and reproduced the seven CI failures.
        @test values[1] > 2sqrt(eps())
        @test values[1] < maximum(abs, values) * sqrt(eps()) * length(values)
        spectrum, keep = Metida._hessian_spectrum(lmc)
        @test spectrum.values ≈ values
        @test keep == [2]
        residual = Metida.dof_residual(lmc)
        @test all(==(residual), Metida.dof_satter(lmc))
        @test all(==(residual), Metida.typeiii(lmc).df)
        @test Metida.dof_satter(lmc, Matrix{Float64}(I, Metida.coefn(lmc), Metida.coefn(lmc))) == residual
        @test any(m -> occursin("Hessian rank deficient", m),
                  [string(l) for l in Metida.getlog(lmc)])
    end

    # --------------------------- coeftable ignores DF, confint does not --------
    #
    # `coeftable(lmm)` reports `z` and `Pr(>|z|)` from `Chisq(1)` - a
    # large-sample test with no degrees of freedom in it - while `confint(lmm)`
    # defaults to a `t` quantile on Satterthwaite DF. The same coefficients of
    # the same model are therefore described by two different reference
    # distributions, and on a model with few blocks the gap is not small: on
    # `df0` with `DIAG(formulation|subject)` the intercept's p-value is
    # 1.509e-6 from `Chisq(1)` against 0.01483 from `t(3.191)`, a factor of
    # 9828 across the six coefficients.
    #
    # An optional `ddf` keyword provides a t-based table with a DF column;
    # the default remains z for compatibility in the 0.17 series. SPSS prints
    # `t` and `df` in its own fixed-effects table, which is what
    # `validation_spss.jl` §4 compares against - through `coef`, `stderror` and
    # `dof_satter`, not through `coeftable`.
    #
    # The `z` / `Chisq(1)` form follows MixedModels.jl's default. Changing the
    # default distribution changes printed output for every user, so the current
    # deviation is retained in the 0.17 compatibility series.
    @testset "    coeftable and confint use different reference distributions" begin
        m = Metida.LMM(@formula(var ~ sequence + period + formulation), df0;
                random = Metida.VarEffect(Metida.@covstr(formulation | subject), Metida.DIAG))
        Metida.fit!(m; io = IOBuffer())
        ct = Metida.coeftable(m)
        @test ct.colnms == ["Coef.", "Std. Error", "z", "Pr(>|z|)"]

        # The gap, measured.
        z   = Metida.coef(m) ./ Metida.stderror(m)
        dfv = Metida.dof_satter(m)
        pz  = Metida.ccdf.(Metida.Chisq(1), abs2.(z))
        pt  = [Metida.ccdf(Metida.TDist(dfv[i]), abs(z[i])) * 2 for i in eachindex(z)]
        @test pz[1] ≈ 1.5091535E-6 atol = 1E-12
        @test pt[1] ≈ 0.0148323     atol = 5E-7
        @test maximum(pt ./ pz) > 9000

        # The optional t-based table uses the same DF as confint.
        @test applicable(Metida.coeftable, m; ddf = :satter)
    end

    # ------------------------------------------------------------ dof_contain --

end

################################################################################
@testset "  Static source checks                                     " begin
################################################################################

    # A raw String payload has no LMMLogMsg fields and throws on push.
    # `[^()]*` cannot cross a parenthesis, so a legitimate
    # `lmmlog!(io, lmm, verbose, LMMLogMsg(:INFO, "text"))` is not matched -
    # only a quote that is itself a top-level argument.
    @testset "    no String payloads in lmmlog! calls" begin
        n = 0
        for f in _srcfiles()
            n += count(r"lmmlog!\([^()]*\"", _srcfile(f))
        end
        @test n == 0
    end

    # Every lmmlog! call must use a verbose level the dispatcher understands;
    # it now throws on anything else, so a stray 0 would fail loudly, but the
    # static check keeps it out of the source in the first place.
    @testset "    no lmmlog! calls with verbose = 0" begin
        n = 0
        for f in _srcfiles()
            n += count(r"lmmlog!\(\s*lmm\s*,\s*0\s*,", _srcfile(f))
        end
        @test n == 0
    end

    # The provided-beta inference path shares the Cholesky block kernel with
    # the REML objective instead of maintaining a second numerical route.
    @testset "    gradc no longer depends on the sweep operator" begin
        src = _srcfile("reml.jl")
        m   = match(r"function core_sweep_β.*?\nend"s, src)
        @test !isnothing(m)
        @test !occursin("sweepb!", m.match)
    end

    # The traceability matrix in the documentation is generated from these test
    # files. A new public name that nobody added to the suite would silently be
    # missing from it, so the page is required to mention every exported name,
    # every covariance structure and every dataset the generator knows about.
    # Counts and section numbers are not checked here: regenerate the page with
    # `julia --project=. docs/traceability.jl --write` after moving tests.
    # Эталоны живут в test/references/values.csv, тесты берут их по ключу.
    # Ключ, которого нет в словаре, обрушил бы тест в середине прогона, поэтому
    # соответствие проверяется отдельно и сразу.
    @testset "    reference keys used by test.jl all exist" begin
        # Комментарии выбрасываются: в них стоят примеры вида `@refcheck "ключ"`,
        # и без этого пример попадал бы в список использованных ключей. Решетка
        # внутри строкового литерала не считается началом комментария, поэтому
        # рез идет только по `#` с четным числом кавычек слева.
        function nocomments(text)
            io = IOBuffer()
            for l in split(text, '\n')
                out, q = IOBuffer(), 0
                for c in l                      # по символам: в файле UTF-8
                    c == '"' && (q += 1)
                    c == '#' && iseven(q) && break
                    print(out, c)
                end
                println(io, String(take!(out)))
            end
            String(take!(io))
        end
        src  = nocomments(read(joinpath(@__DIR__, "test.jl"), String))
        # Ключ попадает в тест двумя путями: через `ref`/`refv` и через
        # `@refcheck`. Учитывать надо оба, иначе перевод раздела на @refcheck
        # вывел бы его ключи из-под этой проверки.
        used = Set{String}()
        for m in eachmatch(r"\brefv?\(\"([^\"]+)\"\)", src);   push!(used, m.captures[1]); end
        for m in eachmatch(r"@refcheck\s+\"([^\"]+)\"", src);  push!(used, m.captures[1]); end
        have = Set(string.(REFVALUES.key))
        missed = sort(collect(setdiff(used, have)))
        isempty(missed) || @info "ключей нет в values.csv" missed
        @test isempty(missed)
        @test length(used) > 100
        # неиспользованные ключи - не ошибка: в словарь можно заранее положить
        # внешние эталоны (source = spss) для отчетов
        unused = sort(collect(setdiff(have, used)))
        isempty(unused) || @info "ключи в словаре, но не используются в test.jl" count = length(unused)
    end

    # Ключ ссылается на модель, спецификация которой лежит в models.csv: по ней
    # строится синтаксис SPSS и таблицы прослеживаемости. Повисшая ссылка не
    # обрушит тест, но тихо выбросит модель из обоих, поэтому проверяется здесь.
    @testset "    every model_id in values.csv has a specification" begin
        ids = Set(string(x) for x in skipmissing(REFVALUES.model_id) if !isempty(strip(string(x))))
        spec = Set(string.(REFMODELS.model_id))
        dangling = sort(collect(setdiff(ids, spec)))
        isempty(dangling) || @info "model_id без строки в models.csv" dangling
        @test isempty(dangling)
        # У каждой модели, для которой строится синтаксис, должен быть хотя бы
        # один эффект, иначе получится MIXED без /RANDOM и /REPEATED. Фильтр по
        # purpose тот же, что в make_spss.jl: модели, записанные внутри
        # @test_throws (purpose = error) и только для печати (show), ковариации
        # не имеют по построению.
        built = [string(r.model_id) for r in eachrow(REFMODELS)
                 if string(r.purpose) ∉ ("error", "show")]
        noeff = sort([id for id in built if isempty(REFEFFECTS[REFEFFECTS.model_id .== id, :])])
        isempty(noeff) || @info "модели без эффектов в effects.csv" noeff
        @test isempty(noeff)

        # То же для lsmeans_probe.csv: по нему make_spss.jl кладет числа Metida
        # в шапку docs/validation/spss/lsmeans_run.sps, и модель без спецификации выпадет
        # из синтаксиса молча. Сами числа пересчитывает validation_spss.jl §8.
        pf = joinpath(@__DIR__, "references", "lsmeans_probe.csv")
        if isfile(pf)
            pids = Set(string.(CSV.read(pf, DataFrame).model_id))
            @test !isempty(pids)
            pdangling = sort(collect(setdiff(pids, spec)))
            isempty(pdangling) || @info "model_id из lsmeans_probe.csv без строки в models.csv" pdangling
            @test isempty(pdangling)
        end
    end

    # Имена термов, с которыми код сравнивает через `isa`, должны разрешаться
    # внутри модуля. Пропущенное в `import StatsModels:` имя модуль не ломает:
    # падает только тот вызов, который до него доходит, и падает не своим
    # исключением. Без `ContinuousTerm` в списке `lsmeans` на модели с
    # ковариатой бросала UndefVarError вместо собственного ArgumentError, а
    # модели без ковариат проходили, - то есть четыре проверки §14 падали
    # вместе, и ни одна не называла причину. Здесь причина называется одной
    # строкой. Регуляркой по src это не ловится: часть имен импортируется
    # по файлам (varstruct.jl), а часть встречается в докстрингах.
    # Кириллическая буква, совпадающая по начертанию с латинской, внутри имени
    # на латинице. Такое имя работает, Julia принимает Unicode, но выглядит оно
    # ровно как имя на латинице, и правка с латинской буквой создаст новое
    # неопределенное имя. В regressions.jl так была набрана переменная из
    # буквы l и кириллической а, теперь это lai.
    #
    # Проверяется именно эта ловушка: токен с латинскими буквами, где ВСЕ
    # кириллические буквы - из списка совпадающих по начертанию. Слово из
    # строкового литерала, где есть Г, И или Я, не ловится: эти буквы
    # начертанием ни с чем не совпадают.
    #
    # Сканируется и код, и комментарии: пример-литерал в комментарии эта
    # проверка поймала бы как настоящее имя, поэтому в комментариях таких
    # примеров нет.
    @testset "    нет имен со смешением похожих букв" begin
        look = Set(collect("аеорсухАВЕКМНОРСТХ"))
        hits = String[]
        for f in vcat(joinpath.(_SRCDIR, _srcfiles()),
                      joinpath.(@__DIR__, filter(x -> endswith(x, ".jl"), readdir(@__DIR__))))
            for w in eachmatch(r"\b\w+\b", read(f, String))
                t = w.match
                cyr = [c for c in t if 'А' <= c <= 'я' || c == 'ё' || c == 'Ё']
                lat = any(c -> 'A' <= c <= 'Z' || 'a' <= c <= 'z', t)
                (lat && !isempty(cyr) && all(in(look), cyr)) &&
                    push!(hits, basename(f) * ": " * t)
            end
        end
        isempty(hits) || @info "имена со смешением похожих букв" sort(unique(hits))
        @test isempty(hits)
    end

    @testset "    типы термов StatsModels разрешаются внутри Metida" begin
        for n in (:AbstractTerm, :Term, :ConstantTerm, :FunctionTerm, :InterceptTerm,
                  :CategoricalTerm, :ContinuousTerm, :InteractionTerm, :MatrixTerm,
                  :FormulaTerm, :ModelFrame, :ModelMatrix, :AbstractContrasts,
                  :ContrastsMatrix)
            isdefined(Metida, n) || @info "имя StatsModels не импортировано в Metida" n
            @test isdefined(Metida, n)
        end
    end

    @testset "    bootstrap studentized formulas and validation" begin
        lmm = _refmodel(); Metida.fit!(lmm)
        bv = [[0.8, 1.2, 1.4], [2.1, 1.9, 2.2]]
        vv = [[0.1, 0.2, 0.25], [0.3, 0.5, 0.6]]
        tv = [Float64[] for _ in 1:Metida.thetalength(lmm)]
        br = Metida.BootstrapResult(lmm, ["a", "b"], [1.0, 2.0], [0.2, 0.4],
            Metida.theta(lmm), bv, vv, tv, Int[], [0], Metida.LMMLogMsg[])
        for i in 1:2
            t = (bv[i] .- br.beta[i]) ./ vv[i]
            expected = (br.beta[i] - quantile(t, 0.975) * br.se[i],
                br.beta[i] - quantile(t, 0.025) * br.se[i])
            @test Metida.confint(br, i; method = :studentized) == expected
        end
        @test length(Metida.confint(br; method = :studentized)) == 2
        @test_throws ArgumentError Metida.confint(br, 1; method = :studentized, metric = :sd)
        @test_throws ArgumentError Metida.confint(br, 1; method = :studentized, level = 1.0)
        bad = deepcopy(br)
        bad.vv[1] .= 0.0
        @test all(isnan, Metida.confint(bad, 1; method = :studentized))
        bad.vv[1] .= NaN
        @test all(isnan, Metida.confint(bad, 1; method = :studentized))
        removed = Metida.BootstrapResult(lmm, br.cn, br.beta, br.se, br.theta,
            br.bv, br.vv, br.tv, [1], [0], br.log)
        t = (bv[1][2:end] .- br.beta[1]) ./ vv[1][2:end]
        expected = (br.beta[1] - quantile(t, 0.975) * br.se[1],
            br.beta[1] - quantile(t, 0.025) * br.se[1])
        @test Metida.confint(removed, 1; method = :studentized, delrml = true) == expected

        grid = [0.01, 0.05, 0.1]
        alpha, state = Metida._calibrated_alpha(grid, [0.99, 0.95, 0.8], 0.95)
        @test alpha ≈ 0.05
        @test state == :ok
        @test Metida._calibrated_alpha(grid, [0.9, 0.8, 0.7], 0.95)[2] == :calibration_limit
        @test Metida._calibrated_alpha(grid, [0.99, 0.98, 0.97], 0.95)[2] == :calibration_limit
        @test Metida._indirect_update(1.0, 1.2, 0.7) ≈ 1.5

        calibrated = Metida.CalibratedBootstrapResult(br, 0.95, grid,
            zeros(3, 2), [0.5, 0.5], [:ok, :ok], 0, 0, false, 0)
        t = (bv[1] .- br.beta[1]) ./ vv[1]
        expected = (br.beta[1] - quantile(t, 0.75) * br.se[1],
            br.beta[1] - quantile(t, 0.25) * br.se[1])
        @test Metida.confint(calibrated, 1) == expected
        @test_throws ArgumentError Metida.confint(calibrated, 1; level = 0.9)
        indirect = Metida.IndirectBootstrapResult(br, 0.95, [1.4, 2.2], [0.4, 0.2],
            [1, 1], [:ok, :ok], 0, false, 0)
        t = (bv[1] .- 1.4) ./ vv[1]
        expected = (1.4 - quantile(t, 0.975) * br.se[1],
            1.4 - quantile(t, 0.025) * br.se[1])
        @test Metida.confint(indirect, 1) == expected
    end

    @testset "    bootstrap RNG, boundary and failure contracts" begin
        lmm = _refmodel(); Metida.fit!(lmm)
        original_y = copy(lmm.data.yv)
        original_beta = copy(lmm.result.beta)
        original_theta = copy(lmm.result.theta)
        for double in (false, true)
            br1 = Metida.bootstrap(lmm; n = 5, double, verbose = false, rng = StableRNG(101))
            br2 = Metida.bootstrap(lmm; n = 5, double, verbose = false, rng = StableRNG(101))
            @test br1.bv == br2.bv
            @test br1.vv == br2.vv
            @test br1.tv == br2.tv
            @test Metida.confint(br1, 1; method = :studentized) ==
                Metida.confint(br2, 1; method = :studentized)
        end
        calibrated1 = calibrated_bootstrap(lmm; outer = 3, inner = 3,
            verbose = false, rng = StableRNG(102))
        calibrated2 = calibrated_bootstrap(lmm; outer = 3, inner = 3,
            verbose = false, rng = StableRNG(102))
        @test calibrated1.br.bv == calibrated2.br.bv
        @test calibrated1.br.tv == calibrated2.br.tv
        @test calibrated1.adjusted_alpha == calibrated2.adjusted_alpha
        @test calibrated1.status == calibrated2.status
        indirect1 = indirect_bootstrap(lmm; n = 5, maxiter = 2,
            verbose = false, rng = StableRNG(103))
        indirect2 = indirect_bootstrap(lmm; n = 5, maxiter = 2,
            verbose = false, rng = StableRNG(103))
        @test indirect1.br.bv == indirect2.br.bv
        @test indirect1.br.tv == indirect2.br.tv
        @test indirect1.gamma == indirect2.gamma
        @test indirect1.status == indirect2.status
        @test lmm.data.yv == original_y
        @test lmm.result.beta == original_beta
        @test lmm.result.theta == original_theta

        data = (var = 1e-6 .* randn(StableRNG(100), 20), subject = repeat(string.(1:5), inner = 4))
        boundary_lmm = Metida.LMM(@formula(var ~ 1), data;
            random = Metida.VarEffect(Metida.@covstr(1 | subject), Metida.SI))
        Metida.fit!(boundary_lmm; hes = false)
        @test Metida.isfitted(boundary_lmm)
        @test Metida._covariance_boundary(boundary_lmm)
        cb = calibrated_bootstrap(boundary_lmm; outer = 2, inner = 2, verbose = false)
        @test all(==(:boundary), cb.status)
        @test all(isnan, Metida.confint(cb, 1))
        ib = indirect_bootstrap(boundary_lmm; n = 2, verbose = false)
        @test all(==(:boundary), ib.status)
        @test all(isnan, Metida.confint(ib, 1))

        failed = calibrated_bootstrap(lmm; outer = 2, inner = 2, verbose = false,
            init = fill(NaN, Metida.thetalength(lmm)))
        @test failed.outer_failures == 2
        @test all(==(:insufficient_replicates), failed.status)
        failed_indirect = indirect_bootstrap(lmm; n = 2, verbose = false,
            init = fill(NaN, Metida.thetalength(lmm)))
        @test all(status -> status in (:fit_failure, :insufficient_replicates), failed_indirect.status)

        lrd = _rdmodel(); Metida.fit!(lrd)
        dropped = findfirst(isnan, Metida.stderror(lrd))
        brd = Metida.bootstrap(lrd; n = 2, verbose = false, rng = StableRNG(104))
        @test all(isnan, Metida.confint(brd, dropped; method = :studentized))
    end

    @testset "    multiple imputation conditional Gaussian moments" begin
        mx = Symmetric([5.0 2.0; 2.0 1.0])
        dist = Metida.mvconddist(mx, [1, 2], [1], [0.0], zeros(2, 1), [NaN, 3.0])
        @test mean(dist)[1] ≈ 6.0
        @test cov(dist)[1, 1] ≈ 1.0
    end

    @testset "    MICE imputation, pooling and RNG" begin
        rng = StableRNG(501)
        subject = repeat(string.(1:6), inner = 4)
        treatment = repeat([0.0, 1.0], 12)
        y = randn(rng, 24)
        full = (y = copy(y), subject = subject, treatment = treatment)
        lmm = Metida.LMM(@formula(y ~ treatment), full;
            random = Metida.VarEffect(Metida.@covstr(1 | subject), Metida.SI))
        Metida.fit!(lmm)
        y[3] = NaN
        y[7] = NaN
        treatment[4] = NaN
        treatment[8] = NaN
        data = (y = y, subject = subject, treatment = treatment)
        design = Metida._mi_design(data, [:treatment, :subject], :subject)
        @test size(design) == (24, 7)
        Random.seed!(510)
        r1 = impute(lmm, data; n = 2, burnin = 1, maxit = 2,
            verbose = false, rng = StableRNG(502))
        Random.seed!(511)
        r2 = impute(lmm, data; n = 2, burnin = 1, maxit = 2,
            verbose = false, rng = StableRNG(502))
        @test r1.status == r2.status
        @test r1.lmm[1].data.yv == r2.lmm[1].data.yv
        @test r1.lmm[2].data.yv == r2.lmm[2].data.yv
        @test r1.lmm[1].data.xv == r2.lmm[1].data.xv
        @test r1.lmm[2].data.xv == r2.lmm[2].data.xv
        @test r1.lmm[1].data.yv[1] == y[1]
        @test r1.lmm[1].data.yv[2] == y[2]
        @test all(isfinite, r1.lmm[1].data.yv)
        @test all(isfinite, r2.lmm[1].data.yv)
        pooled = pool(r1)
        @test length(pooled.beta) == 2
        @test pooled.status == r1.status
        @test all(isfinite, pooled.se)
        @test all(isfinite, pooled.df)
        m = length(r1.lmm)
        dfcom = dof_residual(r1.lmm[1])
        for j in eachindex(pooled.df)
            r = (1 + 1 / m) * pooled.between[j] / pooled.within[j]
            old = (m - 1) * (1 + 1 / r)^2
            lambda = (1 + 1 / m) * pooled.between[j] / pooled.total[j]
            observed = (dfcom + 1) / (dfcom + 3) * dfcom * (1 - lambda)
            @test pooled.df[j] ≈ old * observed / (old + observed)
        end
        @test all(ci -> all(isnan, ci), confint(impute(lmm, data; n = 2, burnin = 1, maxit = 2,
            verbose = false, rng = StableRNG(503), convergence_tol = 0.0)))
        conditional = impute(lmm, data; method = :conditional, n = 2,
            verbose = false, rng = StableRNG(504))
        @test conditional.status == :ok
        @test all(isfitted, conditional.lmm)
        @test length(confint(conditional)) == 2
        @test length(Metida.miboot(conditional; n = 2, bootn = 2,
            verbose = false, rng = StableRNG(505)).br) == 2
        single = impute(lmm, data; n = 1, burnin = 1, maxit = 1,
            verbose = false, rng = StableRNG(507))
        @test pool(single).between == zeros(2)
        @test all(isfinite, pool(single).df)
        @test all(≈((dof_residual(lmm) + 1) / (dof_residual(lmm) + 3) * dof_residual(lmm)), pool(single).df)

        categorical_levels = repeat(["a", "b"], 12)
        categorical_full = (y = full.y, subject = subject, treatment = categorical_levels)
        categorical_lmm = Metida.LMM(@formula(y ~ treatment), categorical_full;
            random = Metida.VarEffect(Metida.@covstr(1 | subject), Metida.SI))
        Metida.fit!(categorical_lmm)
        categorical = Vector{Union{Missing, String}}(categorical_levels)
        categorical[4] = missing
        categorical[8] = missing
        categorical_data = (y = y, subject = subject, treatment = categorical)
        categorical_result = impute(categorical_lmm, categorical_data; n = 2, burnin = 1,
            maxit = 2, verbose = false, rng = StableRNG(506))
        @test categorical_result.status in (:ok, :not_converged)
        @test all(isfinite, categorical_result.lmm[1].data.yv)
        @test all(isfitted, categorical_result.lmm)
    end

    @testset "    conditional Gaussian mean and covariance (M01)" begin
        for (corr, expected_mean) in [(0.5, 1.5), (-0.5, -1.5), (0.0, 0.0)]
            mx = [1.0 corr; corr 1.0]
            dist = Metida.mvconddist(mx, [1, 2], [1], [0.0], zeros(2, 1), [NaN, 3.0])
            @test mean(dist)[1] ≈ expected_mean atol = 1e-10
            @test cov(dist)[1, 1] ≈ 1 - corr^2 atol = 1e-10
        end
        # Reordering: missing and observed positions cannot change the answer.
        mx = [1.0 0.5; 0.5 1.0]
        reordered = Metida.mvconddist(mx, [2, 1], [2], [0.0], zeros(2, 1), [3.0, NaN])
        @test mean(reordered)[1] ≈ 1.5 atol = 1e-10
        @test cov(reordered)[1, 1] ≈ 0.75 atol = 1e-10
        # Entire missing block: marginal draw, not a failed conditional solve.
        marginal = Metida.mvconddist(mx, [1, 2], [1, 2], [0.0], zeros(2, 1), [NaN, NaN])
        @test all(isfinite, mean(marginal)) && all(isfinite, cov(marginal))
    end

    @testset "    AUD2-M20: each imputation owns its journal" begin
        model = Metida.LMM(@formula(var ~ sequence + period + formulation), df0m;
            random = Metida.VarEffect(Metida.@covstr(formulation | subject), Metida.DIAG))
        Metida.fit!(model; io = IOBuffer())
        mi = Metida.MILMM(model, df0m)
        result = Metida.milmm(mi; n = 3, verbose = false, rng = StableRNG(878))
        @test result.lmm[1].log !== result.lmm[2].log
        @test result.lmm[1].log !== result.lmm[3].log
        for imputed in result.lmm
            resulting = only(filter(m -> startswith(m.msg, "Resulting θ:"), Metida.getlog(imputed)))
            @test occursin(string(Metida.theta(imputed)), resulting.msg)
        end
        @test Metida.theta(result.lmm[1]) ≈
            [0.433971227710644, 0.36169406328987785, 0.20620736123713412]
        @test Metida.theta(result.lmm[3]) ≈
            [0.4427778082741113, 0.36789575626977095, 0.18295379663743194]
        Metida.lmmlog!(result.lmm[2], 1, Metida.LMMLogMsg(:WARN, "AUD2-M20 marker"))
        @test !any(m -> m.msg == "AUD2-M20 marker", Metida.getlog(result.lmm[1]))
        @test any(m -> m.msg == "AUD2-M20 marker", Metida.getlog(result.lmm[2]))
        @test !any(m -> m.msg == "AUD2-M20 marker", Metida.getlog(result.lmm[3]))
    end

    @testset "    fit with @lmmformula keeps wts (M02)" begin
        rng = StableRNG(42)
        x = collect(1:24)
        g = repeat(1:8, inner = 3)
        y = 9 .+ 1.5 .* x .+ randn(rng, 24)
        D = (y = y, x = float.(x), g = g, w = [fill(1.0, 23); 0.01])
        f = Metida.@lmmformula(y ~ x, random = 1 | g:SI)
        lmmw = fit(LMM, f, D; wts = :w)
        lmmr = fit!(Metida.LMM(f, D; wts = :w))
        @test lmmw.wts !== nothing
        @test coef(lmmw) ≈ coef(lmmr)
        @test Metida.theta(lmmw) ≈ Metida.theta(lmmr)
        @test stderror(lmmw) ≈ stderror(lmmr)
        @test Metida.m2logreml(lmmw) ≈ Metida.m2logreml(lmmr)
        lmm0 = fit(LMM, f, D)
        @test lmm0.wts === nothing
        @test !(coef(lmm0) ≈ coef(lmmw))
        # Unknown kwargs are rejected instead of being silently dropped.
        @test_throws ArgumentError fit!(Metida.LMM(f, D); not_a_keyword = 1)
    end

    @testset "    convergence is separated from estimate availability (M04)" begin
        lmm = _refmodel()
        Metida.fit!(lmm; iterations = 1)
        @test isfitted(lmm)           # estimates are available...
        @test lmm.result.converged == false  # ...but the optimizer did not confirm convergence
        # Bootstrap replicate screening must exclude non-converged fits.
        rml = Int[]
        log = Metida.LMMLogMsg[]
        @test Metida.check_lmm!(rml, log, lmm, 1) == false
        @test rml == [1]
        Metida.fit!(lmm)
        @test lmm.result.converged == true
        empty!(rml)
        @test Metida.check_lmm!(rml, log, lmm, 1) == true
        @test isempty(rml)
    end

    @testset "    refit invalidates the Hessian cache (M05)" begin
        lmm = _refmodel()
        Metida.fit!(lmm)
        @test lmm.result.h !== nothing
        Metida.fit!(lmm; hes = false)
        @test lmm.result.h === nothing
        Metida.fit!(lmm; hes = true)
        @test lmm.result.h !== nothing
        # hes = false after a completed fit: lazy DF must recompute the Hessian
        # and match the DF of an equivalent fresh fit with hes = true.
        lmm1 = _refmodel()
        Metida.fit!(lmm1)
        lmm2 = _refmodel()
        Metida.fit!(lmm2; init = Metida.theta(lmm1), hes = false)
        @test lmm2.result.h === nothing
        @test Metida.dof_satter(lmm2) ≈ Metida.dof_satter(lmm1) atol = 1E-6
    end

    @testset "    external wts are masked with missing-data rows (M06)" begin
        rng = StableRNG(43)
        x = collect(1:24)
        g = repeat(1:8, inner = 3)
        y = 9 .+ 1.5 .* x .+ randn(rng, 24)
        ym = Vector{Union{Missing, Float64}}(copy(y))
        ym[5] = missing
        Dm = (y = ym, x = float.(x), g = g, w = [fill(1.0, 23); 0.01])
        f = Metida.@lmmformula(y ~ x, random = 1 | g:SI)
        lcol = Metida.LMM(f, Dm; wts = :w)
        Metida.fit!(lcol)
        # Full-length external vector: the missing-data row mask is applied to it.
        lvec = Metida.LMM(f, Dm; wts = Dm.w)
        Metida.fit!(lvec)
        @test coef(lvec) ≈ coef(lcol)
        @test Metida.theta(lvec) ≈ Metida.theta(lcol)
        @test Metida.m2logreml(lvec) ≈ Metida.m2logreml(lcol)
        # Complete-case aligned vector gives the same fit.
        lcc = Metida.LMM(f, Dm; wts = Dm.w[.!ismissing.(ym)])
        Metida.fit!(lcc)
        @test coef(lcc) ≈ coef(lcol)
        # The same row mask is applied to both axes of a weight matrix.
        wm = Symmetric(Matrix(Diagonal(inv.(Dm.w))))
        lmat = Metida.LMM(f, Dm; wts = wm)
        Metida.fit!(lmat)
        @test coef(lmat) ≈ coef(lcol)
        @test_throws ErrorException Metida.LMM(f, Dm; wts = ones(22))
        @test_throws ErrorException Metida.LMM(f, Dm; wts = ones(22, 22))
        # Integer weights are converted to a floating type (InexactError before).
        Di = (y = y, x = float.(x), g = g)
        li = Metida.LMM(f, Di; wts = fill(2, 24))
        Metida.fit!(li)
        @test Metida.isfitted(li)
    end

    @testset "    rank-deficient X still gets a starting variance (M07)" begin
        rng = StableRNG(44)
        x = rand(rng, 20)
        z = copy(x)                 # exact collinearity
        y = 1 .+ 2 .* x .+ randn(rng, 20)
        g = repeat(1:5, 4)
        lmm = Metida.LMM(@formula(y ~ x + z), (y = y, x = x, z = z, g = g);
            random = Metida.VarEffect(Metida.@covstr(1 | g), Metida.SI))
        @test lmm.rankx == 2
        initX = lmm.data.xv[:, lmm.pivotvec]
        v0, b0 = Metida.initvar(y, initX)
        @test b0 ≈ (initX \ y)
        @test v0 ≈ dot(y - initX * b0, y - initX * b0) / (length(y) - size(initX, 2))
        Metida.fit!(lmm)            # previously LAPACKException from inv of a singular R
        @test Metida.isfitted(lmm)
        # Null column: another way to lose rank before any rounding.
        lmm0 = Metida.LMM(@formula(y ~ x + zn), (y = y, x = x, zn = zeros(20), g = g);
            random = Metida.VarEffect(Metida.@covstr(1 | g), Metida.SI))
        @test lmm0.rankx == 2
        Metida.fit!(lmm0)
        @test Metida.isfitted(lmm0)
        # Scale/permute the duplicated predictor: the fit still identifies the signal.
        lmm1 = Metida.LMM(@formula(y ~ zn1 + x), (y = y, x = x, zn1 = 3 .* z, g = g);
            random = Metida.VarEffect(Metida.@covstr(1 | g), Metida.SI))
        @test lmm1.rankx == 2
        Metida.fit!(lmm1)
        @test Metida.isfitted(lmm1)
    end

    @testset "    non-estimable contrast is rejected, estimable one is consistent (M08)" begin
        rng = StableRNG(45)
        x = rand(rng, 20)
        z = copy(x)
        y = 1 .+ 2 .* x .+ randn(rng, 20)
        g = repeat(1:5, 4)
        lmm = fit(LMM, Metida.@lmmformula(y ~ x + z,
            random = 1 | g:SI),
            (y = y, x = x, z = z, g = g))
        @test lmm.rankx == 2
        # Estimable: the sum of the two slopes is identified by the data.
        ct = Metida.contrast(lmm, [0.0 1.0 1.0]; ddf = :satter)
        @test isfinite(ct.f[1]) && isfinite(ct.pval[1])
        # Non-estimable: its value depends on the dropped basis - rejected with diagnostics.
        @test_throws ArgumentError Metida.contrast(lmm, [0.0 1.0 2.0]; ddf = :residual)
        @test_throws ArgumentError Metida.contrast(lmm, [0.0 1.0 2.0]; ddf = :kr)
        # Scale-aware estimability and joint rank: a non-estimable row cannot be
        # hidden either by extreme scaling or inside a joint hypothesis.
        for scale in (1e-6, 1e6)
            scaled = Metida.contrast(lmm, scale .* [0.0 1.0 1.0]; ddf = :satter)
            @test isfinite(scaled.f[1]) && isfinite(scaled.pval[1])
            @test_throws ArgumentError Metida.contrast(lmm, scale .* [0.0 1.0 2.0]; ddf = :residual)
        end
        @test_throws ArgumentError Metida.contrast(lmm, [0.0 1.0 1.0; 0.0 1.0 2.0]; ddf = :residual)

        # Kenward–Roger uses the same retained basis (M11): components build on
        # lmm.dv rather than the full matrix, and dropped entries stay unavailable.
        ctkr = Metida.contrast(lmm, [0.0 1.0 1.0]; ddf = :kr)
        @test all(isfinite, ctkr.f) && all(isfinite, ctkr.df) && all(isfinite, ctkr.pval)
        @test isfinite(Metida.dof_kr(lmm, 1))
        vkr = Metida.vcov_kr(lmm)
        @test size(vkr, 1) == Metida.coefn(lmm)
        @test all(isnan, vkr[3, :]) && all(isnan, vkr[:, 3])

        # Consistency between contrast() and estimate() for the same estimable row.
        est = Metida.estimate(lmm, [0.0, 1.0, 1.0])
        @test ct.df[1] ≈ est.df[1]
        @test ct.f[1] ≈ est.t[1]^2 atol = 1e-10
    end

    @testset "    signed t in estimate and level validation (M15)" begin
        lmm = _refmodel()
        Metida.fit!(lmm)
        l = zeros(Metida.coefn(lmm))
        l[1] = -1                       # negative of the intercept: negative estimate
        est = Metida.estimate(lmm, l)
        @test sign(est.t[1]) == -1      # was stored as |t| before
        @test est.pval[1] ≈ 2 * Metida.ccdf(Metida.TDist(est.df[1]), abs(est.t[1]))
        # The confidence level must be a proper probability in every interface.
        for badlevel in (-0.5, 0.0, 1.0, 1.5)
            @test_throws ArgumentError Metida.estimate(lmm, l; level = badlevel)
            @test_throws ArgumentError confint(lmm; level = badlevel)
            @test_throws ArgumentError confint(lmm, 1; level = badlevel)
            @test_throws ArgumentError confint(lmm; level = badlevel, ddf = :residual)
        end
        br = Metida.bootstrap(lmm; n = 3, double = false, verbose = false, rng = StableRNG(46))
        @test_throws ArgumentError confint(br, 1; level = -0.5)
        @test_throws ArgumentError Metida.lsmeans(lmm, [:sequence]; level = 1.2)
    end

    @testset "    AICc is unavailable outside its defined sample range (M14)" begin
        function tiny_model(n)
            data = (var = collect(1.0:n), treatment = repeat(["R", "T"], inner = cld(n, 2))[1:n],
                subject = fill("s", n))
            lmm = Metida.LMM(@formula(var ~ treatment), data;
                repeated = Metida.VarEffect(Metida.@covstr(treatment | subject), Metida.DIAG))
            Metida.fit!(lmm; io = IOBuffer())
            return lmm
        end
        @test isnan(Metida.aicc(tiny_model(4)))  # n = d
        @test isnan(Metida.aicc(tiny_model(5)))  # n = d + 1
        @test isfinite(Metida.aicc(tiny_model(6))) # n = d + 2
    end

    @testset "    AUD2-M19: fit warning and Satterthwaite availability use their own thresholds" begin
        @test Metida._rho_boundary_indices([1.0, 0.0, 0.999, 0.0],
            [:rho, :rho, :rho, :var], 1.0) == [1, 3]
        @test Metida._rho_boundary_indices([1.0 - 1e-9, -(1.0 - 1e-9)],
            [:rho, :rho], 1e-8) == [1, 2]
        @test isempty(Metida._rho_boundary_indices([0.999], [:rho], 1e-8))

        function boundary_rds(i, rhotol)
            data = CSV.File(joinpath(path, "csv", "berds", "rds$(i).csv"),
                types = Dict(:PK => Float64, :subject => String, :period => String,
                    :sequence => String, :treatment => String)) |> DataFrame
            dropmissing!(data)
            data.lnpk = log.(data.PK)
            model = Metida.LMM(@formula(lnpk ~ sequence + period + treatment), data;
                random = Metida.VarEffect(Metida.@covstr(treatment | subject), Metida.CSH),
                repeated = Metida.VarEffect(Metida.@covstr(treatment | subject), Metida.DIAG))
            Metida.fit!(model; rhotol, io = IOBuffer())
            return model
        end
        rds9 = boundary_rds(9, 0.001)
        warning9 = only(filter(m -> occursin("Correlation parameter", m.msg), Metida.getlog(rds9))).msg
        @test occursin("Satterthwaite DF remains available", warning9)
        @test !occursin("will be unavailable", warning9)
        @test isfinite(Metida.dof_satter(rds9)[end])

        rds1 = boundary_rds(1, 1e-14)
        warnings1 = filter(m -> occursin("Correlation parameter", m.msg), Metida.getlog(rds1))
        @test length(warnings1) <= 1
        isempty(warnings1) || @test occursin("Satterthwaite DF will be unavailable", only(warnings1).msg)
        @test isnan(Metida.dof_satter(rds1)[end])
        @test all(isnan, confint(rds1; level = 0.9, ddf = :satter)[end])
    end

    @testset "    containment uses syntactic nesting and rank contribution (M17)" begin
        data = (var = zeros(32), subject = repeat(1:8, inner = 4),
            formulation = repeat(["R", "T"], inner = 2, outer = 8))
        lmm = Metida.LMM(@formula(var ~ formulation), data;
            random = Metida.VarEffect(Metida.@covstr(formulation | subject), Metida.DIAG))
        # rank([X Z]) = 16, rank(X) = 2, so the random effect contributes 14,
        # not the full rank 16 that the old intersection rule returned.
        @test Metida.dof_contain(lmm, 2) == 14
        @test Metida.dof_contain_f(lmm, 2) == 14
        @test Metida.dof_contain(lmm) == [16, 14]
    end

    @testset "    bootstrap confint center follows the metric (M03) and delrml keeps the object (M09)" begin
        lmm = _refmodel()
        Metida.fit!(lmm)
        mkbr(; rml = Int[]) = Metida.BootstrapResult(lmm,
            Metida.coefnames(lmm),
            [10.0, 20.0], [0.5, 1.0], [2.0, 0.3],
            [[9.9, 10.0, 10.1], [19.8, 20.0, 20.2]],
            [[0.4, 0.5, 0.6], [0.8, 1.0, 1.2]],
            [[1.9, 2.0, 2.1], [0.27, 0.3, 0.33]],
            rml, [0, 0], Metida.LMMLogMsg[])
        br = mkbr()
        # :norm centers the interval at the point estimate of the selected metric:
        # replicates [1.9, 2.0, 2.1] have sd 0.1, so a 95% Normal interval around 2.0.
        @test all(confint(br, 1; method = :norm, metric = :theta) .≈ (1.8040035909557714, 2.1959964090442286))
        @test all(confint(br, 1; method = :norm, metric = :sd)    .≈
            (0.5 - quantile(Metida.Normal(), 0.975) * 0.1, 0.5 + quantile(Metida.Normal(), 0.975) * 0.1))
        @test all(confint(br, 1; method = :norm, metric = :coef)  .≈ (9.804003590955771, 10.195996409044229))
        # :bcnorm/:rbp use the same center (bias correction is zero for symmetric replicates).
        @test all(confint(br, 1; method = :bcnorm, metric = :theta) .≈ (1.8040035909557714, 2.1959964090442286))
        @test all(confint(br, 1; method = :rbp, metric = :theta)    .≈ (1.905, 2.095))
        # :bp is quantile-based and was never centered on beta.
        @test confint(br, 1; method = :bp, metric = :theta) ==
            (quantile([1.9, 2.0, 2.1], 0.025), quantile([1.9, 2.0, 2.1], 0.975))
        # theta with one coefficient (audit M03: BoundsError from indexing beta beyond its length).
        br1 = Metida.BootstrapResult(lmm, ["a"], [10.0], [0.5], [2.0],
            [[9.9, 10.0, 10.1]], [[0.4, 0.5, 0.6]], [[1.9, 2.0, 2.1]],
            Int[], [0, 0], Metida.LMMLogMsg[])
        @test all(confint(br1, 1; method = :norm, metric = :theta) .≈ (1.8040035909557714, 2.1959964090442286))
        @test length(confint(br1; method = :norm, metric = :theta)) == 1
        # :jn is disabled because its legacy acceleration is not subject-level BCa.
        brd = Metida.BootstrapResult(lmm, ["a"], [10.0], [0.5], [2.0],
            [[9.9, 10.0, 10.1]], [[0.4, 0.5, 0.6]], [[2.0, 2.0, 2.0]],
            Int[], [0, 0], Metida.LMMLogMsg[])
        @test_throws ArgumentError confint(brd, 1; method = :jn, metric = :theta)
        # delrml excludes replicates via a copy: the stored vectors stay untouched (M09).
        bre = mkbr(; rml = [1])
        before = (copy(bre.tv[1]), copy(bre.bv[1]), copy(bre.vv[1]))
        ci = confint(bre, 1; method = :bp, metric = :theta, delrml = true)
        @test ci == (quantile([2.0, 2.1], 0.025), quantile([2.0, 2.1], 0.975))
        @test bre.tv[1] == before[1] && bre.bv[1] == before[2] && bre.vv[1] == before[3]
    end

end
