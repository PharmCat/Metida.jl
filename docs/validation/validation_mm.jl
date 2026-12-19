# Восстановленная категория 1 (MixedModels): sleepstudy / Pastes / Penicillin.
# Самодостаточный include: подключает paths.jl и validation_init.jl, если они
# ещё не загружены в текущем сеансе.
if !isdefined(@__MODULE__, :ValidationPaths)
    include(joinpath(@__DIR__, "paths.jl"))
end
if !isdefined(@__MODULE__, :Metida) || !isdefined(@__MODULE__, :REFVALUES)
    include(joinpath(@__DIR__, "validation_init.jl"))
end

using .ValidationPaths

mm_sigmas(mm) = mapreduce(
    v -> collect(values(v.σ)),
    vcat,
    values(MixedModels.VarCorr(mm).σρ),
)

if !MM_AVAILABLE
    @error "MixedModels недоступна: validation_mm.jl выполнена не будет"
else

################################################################################
#                             sleepstudy.csv
################################################################################

df = CSV.File(joinpath(ValidationPaths.TEST_ROOT, "csv", "sleepstudy.csv"); types = [String, Float64, String, String]) |> DataFrame

@testset "  Model 1: sleepstudy.csv SI/SI                            " begin
    #=
    SPSS
    REML 1729.492560
    Random 1375.465318
    Residual 987.588488
    =#
    lmm = Metida.LMM(@formula(Reaction ~ Days), df;
        random = Metida.VarEffect(Metida.@covstr(1 | Subject), Metida.SI),
    )
    Metida.fit!(lmm)
    @test lmm.result.reml ≈ 1729.4925602367025 atol = 1E-6

    # Живая сверка с MixedModels: та же SI-структура — один случайный intercept.
    mm = MixedModels.fit(MixedModels.MixedModel, @formula(Reaction ~ Days + (1 | Subject)), df; REML = true)
    @test MixedModels.objective(mm) ≈ lmm.result.reml rtol = 1E-6
    @test Metida.coef(lmm) ≈ MixedModels.coef(mm) rtol = 1E-4
    @test Metida.theta(lmm)[1] ≈ only(mm_sigmas(mm)) rtol = 1E-4
    @test Metida.theta(lmm)[2] ≈ sqrt(MixedModels.varest(mm)) rtol = 1E-4
end

@testset "  Model 2: sleepstudy.csv CS/SI                            " begin
    # REML SPSS 1904.327
    # 1662.172084
    # 296.693108
    lmm = Metida.LMM(@formula(Reaction ~ 1), df;
        random = Metida.VarEffect(Metida.@covstr(Days | Subject), Metida.CS),
    )
    Metida.fit!(lmm)
    @test lmm.result.reml ≈ 1904.3265170722132 atol = 1E-6
end

@testset "  Model 3: sleepstudy.csv CSH/SI                           " begin
    # REML 1772.095
    lmm = Metida.LMM(@formula(Reaction ~ 1), df;
        random = Metida.VarEffect(Metida.@covstr(Days | Subject), Metida.CSH)
    )
    Metida.fit!(lmm; init = [26.4881, 35.5197, 34.8287, 56.1999, 63.8281, 85.4346, 94.218, 92.8584, 113.679, 129.721, 0.959643, 22.5597])
    @test lmm.result.reml ≈ 1772.0953251997046 atol = 1E-6
end

@testset "  Model 4: sleepstudy.csv ARH/SI                           " begin
    # REML 1730.189543
    lmm = Metida.LMM(@formula(Reaction ~ 1), df;
        random = Metida.VarEffect(Metida.@covstr(Days | Subject), Metida.ARH)
    )
    Metida.fit!(lmm; init = [37.9896, 41.1392, 34.1041, 48.1435, 52.2191, 72.4237, 83.3405, 76.7782, 90.2571, 102.617, 0.900038, 6.83327])
    @test lmm.result.reml ≈ 1730.1895427398322 atol = 1E-6
end

################################################################################
#                             Pastes.csv
################################################################################

df = CSV.File(joinpath(ValidationPaths.TEST_ROOT, "csv", "Pastes.csv"); types = [String, Float64, String, String, String]) |> DataFrame
@testset "  Model 5: Pastes.csv SI,SI/SI                             " begin
    # REML 246.990746
    lmm = Metida.LMM(@formula(strength ~ 1), df;
        random = [Metida.VarEffect(Metida.@covstr(1 | batch), Metida.SI),
                  Metida.VarEffect(Metida.@covstr(1 | batch & cask), Metida.SI)]
    )
    Metida.fit!(lmm)
    @test lmm.result.reml ≈ 246.99074585348623 atol = 1E-6
    @test coef(lmm)[1] ≈ 60.053333333333335 atol = 1E-6
    @test Metida.theta(lmm)[1] ≈ 1.2873649995145917 atol = 1E-6
    @test Metida.theta(lmm)[2] ≈ 2.9040775930864386 atol = 1E-6
    @test Metida.theta(lmm)[3] ≈ 0.8234075540095553 atol = 1E-6

    # Живая сверка с MixedModels: два вложенных случайных intercept.
    mm = MixedModels.fit(MixedModels.MixedModel, @formula(strength ~ 1 + (1 | batch) + (1 | batch & cask)), df; REML = true)
    @test MixedModels.objective(mm) ≈ lmm.result.reml rtol = 1E-6
    @test Metida.coef(lmm) ≈ MixedModels.coef(mm) rtol = 1E-4
    @test Metida.theta(lmm)[3] ≈ sqrt(MixedModels.varest(mm)) rtol = 1E-4
    mmσ = mm_sigmas(mm)
    @test sort(Metida.theta(lmm)[1:2]) ≈ sort(mmσ) rtol = 1E-4
end

@testset "  Model 6: Pastes.csv ARMA/SI                              " begin
    # SPSS REML 246.818951
    lmm = Metida.LMM(@formula(strength ~ 1), df;
        random = Metida.VarEffect(Metida.@covstr(cask | batch), Metida.ARMA),
    )
    Metida.fit!(lmm)
    @test lmm.result.reml ≈ 246.81895071012508 atol = 1E-6
end

################################################################################
#                             Penicillin.csv
################################################################################

df = CSV.File(joinpath(ValidationPaths.TEST_ROOT, "csv", "Penicillin.csv"); types = [String, Float64, String, String]) |> DataFrame
@testset "  Model 7: Penicillin.csv SI,SI/SI                         " begin
    # SPSS 330.860589
    lmm = Metida.LMM(@formula(diameter ~ 1), df;
        random = [Metida.VarEffect(Metida.@covstr(1 | plate), Metida.SI),
                  Metida.VarEffect(Metida.@covstr(1 | sample), Metida.SI)],
    )
    Metida.fit!(lmm)
    @test lmm.result.reml ≈ 330.86058899109184 atol = 1E-6

    # SPSS-ожидания параметров (как в validation_s2.jl)
    @test Metida.coef(lmm)[1] ≈ 22.9722 atol = 1E-4
    @test Metida.stderror(lmm)[1] ≈ 0.808573 atol = 1E-4
    @test Metida.theta(lmm)[1]^2 ≈ 0.716908 atol = 1E-4
    @test Metida.theta(lmm)[2]^2 ≈ 3.73092 atol = 1E-4
    @test Metida.theta(lmm)[3]^2 ≈ 0.302415 atol = 1E-4

    # Живая сверка с MixedModels: два скрещенных случайных intercept.
    mm = MixedModels.fit(MixedModels.MixedModel, @formula(diameter ~ 1 + (1 | plate) + (1 | sample)), df; REML = true)
    @test MixedModels.objective(mm) ≈ lmm.result.reml rtol = 1E-6
    @test Metida.coef(lmm) ≈ MixedModels.coef(mm) rtol = 1E-4
    @test sort(Metida.theta(lmm)[1:2].^2) ≈ sort(mm_sigmas(mm).^2) rtol = 1E-4
    @test Metida.theta(lmm)[3]^2 ≈ MixedModels.varest(mm) rtol = 1E-4
end

end # MM_AVAILABLE
