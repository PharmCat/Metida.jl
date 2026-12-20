# lsmeans_probe.jl - числа Metida для сверки lsmeans с SPSS.
#
# Правило построения L живет в Metida (`Metida.lsml`, src/lsmeans.jl). Здесь
# только перечень запросов и запись результата:
#
#   test/references/lsmeans_probe.csv   средние, ошибки, DF, число наблюдений
#   test/references/lsmeans_fit.csv     -2logREML, theta, имена коэффициентов
#
# Их читают make_spss.jl (кладет числа в шапку spss/lsmeans_run.sps) и
# validation_spss.jl §8.
#
#   julia --project=docs docs/validation/lsmeans_probe.jl
#       # отчет на stdout, CSV не перезаписываются (dry-run по умолчанию)
#   julia --project=docs docs/validation/lsmeans_probe.jl --write
#       # перезапись test/references/lsmeans_*.csv (REFDIR из paths.jl)
#
# Запуск нужен после любого изменения правила или моделей: синтаксис SPSS и
# раздел 8 валидации сверяются с этими файлами.

using Metida, DataFrames, CSV, StatsModels, StatsBase, CategoricalArrays, LinearAlgebra

if !isdefined(@__MODULE__, :ValidationPaths)
    include(joinpath(@__DIR__, "paths.jl"))
end
using .ValidationPaths

# testdata.jl строит пути через глобальную `path` и ждет каталог test/
const path = ValidationPaths.TEST_ROOT
include(joinpath(ValidationPaths.TEST_ROOT, "testdata.jl"))
df0.nosubj = ones(size(df0, 1))
transform!(df0, :formulation => categorical, renamecols = false)

# ------------------------------------------------------------------ модели ----
# id => (модель, подпись). Три из них есть в models.csv, nosubj у s6_lmmc
# требует производного столбца.
function models()
    m = Dict{String,Any}()
    m["api_refmodel"] = Metida.LMM(@formula(var ~ sequence + period + formulation), df0;
        random = Metida.VarEffect(Metida.@covstr(formulation | subject), Metida.DIAG))
    m["s6_lmmc"] = Metida.LMM(@formula(var ~ period * formulation), df0;
        random = Metida.VarEffect(Metida.@covstr(formulation + sequence | nosubj), Metida.SI))
    m["lsm_cov"] = Metida.LMM(@formula(var ~ sequence + period + formulation + var2), df0;
        random = Metida.VarEffect(Metida.@covstr(formulation | subject), Metida.DIAG))
    m["lsm_covint"] = Metida.LMM(@formula(var ~ formulation * var2), df0;
        random = Metida.VarEffect(Metida.@covstr(formulation | subject), Metida.DIAG))
    for (_, v) in m; Metida.fit!(v; io = IOBuffer()); end
    m
end

# Что снимается: по модели список запросов. Каждый - уровни факторов и, если
# нужно, значение ковариаты.
const WANTS = [
    # s6_lmmc: главные эффекты и ВСЕ ячейки взаимодействия
    ("s6_lmmc", Dict(:formulation => "1")), ("s6_lmmc", Dict(:formulation => "2")),
    [("s6_lmmc", Dict(:period => p)) for p in ("1", "2", "3", "4")]...,
    [("s6_lmmc", Dict(:period => p, :formulation => f))
     for p in ("1", "2", "3", "4"), f in ("1", "2")]...,
    # lsm_cov: ковариата главным эффектом, в x̄
    [("lsm_cov", Dict(:formulation => f)) for f in ("1", "2")]...,
    [("lsm_cov", Dict(:sequence => s)) for s in ("1", "2")]...,
    [("lsm_cov", Dict(:period => p)) for p in ("1", "2", "3", "4")]...,
    # lsm_covint: фактор x ковариата
    [("lsm_covint", Dict(:formulation => f)) for f in ("1", "2")]...,
    # api_refmodel: все 16 комбинаций, половина без наблюдений
    [("api_refmodel", Dict(:sequence => s, :period => p, :formulation => f))
     for s in ("1", "2"), p in ("1", "2", "3", "4"), f in ("1", "2")]...,
]

# Запросы с явным значением ковариаты: проверяют, что умолчание - это x̄
# (var2 = 4.655 должно совпасть с умолчанием до последнего знака), и заодно
# будущий аргумент at (var2 = 5).
const ATWANTS = [
    ("lsm_cov",    Dict(:formulation => "1"), Dict(:var2 => 4.655)),
    ("lsm_cov",    Dict(:formulation => "2"), Dict(:var2 => 4.655)),
    ("lsm_covint", Dict(:formulation => "1"), Dict(:var2 => 5.0)),
    ("lsm_covint", Dict(:formulation => "2"), Dict(:var2 => 5.0)),
]

# Попарные сравнения: L первого минус L второго.
const DIFFS = [
    ("s6_lmmc",      :formulation, "1", "2", Dict{Symbol,Float64}()),
    ("lsm_cov",      :formulation, "1", "2", Dict{Symbol,Float64}()),
    ("lsm_cov",      :sequence,    "1", "2", Dict{Symbol,Float64}()),
    ("lsm_covint",   :formulation, "1", "2", Dict{Symbol,Float64}()),
    ("lsm_covint",   :formulation, "1", "2", Dict(:var2 => 5.0)),
    ("api_refmodel", :formulation, "1", "2", Dict{Symbol,Float64}()),
]

label(want) = join([string(k) * "=" * want[k] for k in sort(collect(keys(want)))], ",")
atlabel(at) = isempty(at) ? "" :
    join([string(k) * "=" * string(at[k]) for k in sort(collect(keys(at)))], ",")

function nobs_of(want)
    cols = collect(keys(want))
    count(1:nrow(df0)) do i
        all(c -> string(df0[i, c]) == want[c], cols)
    end
end

function main(; write::Bool = false)
    m = models()
    proj = Dict(id => (X = Metida.modelmatrix(v); pinv(X) * X) for (id, v) in m)
    rows = NamedTuple[]
    for (id, want) in WANTS
        lmm = m[id]
        L   = Metida.lsml(lmm, want)
        est = Metida.lsmestimable(lmm, L, proj[id])
        e   = est ? Metida.estimate(lmm, L) : nothing
        push!(rows, (model_id = id, kind = "mean", factors = label(want), at = "",
                     estimable = est, nobs = nobs_of(want),
                     estimate = est ? e.estimate[1] : NaN,
                     se = est ? e.se[1] : NaN,
                     df = est ? e.df[1] : NaN,
                     pval = est ? e.pval[1] : NaN,
                     l = join(string.(L), " ")))
    end
    for (id, want, at) in ATWANTS
        lmm = m[id]
        L   = Metida.lsml(lmm, want; at = at)
        e   = Metida.estimate(lmm, L)
        push!(rows, (model_id = id, kind = "mean", factors = label(want), at = atlabel(at),
                     estimable = true, nobs = nobs_of(want),
                     estimate = e.estimate[1], se = e.se[1], df = e.df[1], pval = e.pval[1],
                     l = join(string.(L), " ")))
    end
    for (id, f, a, b, at) in DIFFS
        lmm = m[id]
        L   = Metida.lsml(lmm, Dict(f => a); at = at) .-
              Metida.lsml(lmm, Dict(f => b); at = at)
        e   = Metida.estimate(lmm, L)
        push!(rows, (model_id = id, kind = "diff",
                     factors = string(f) * "=" * a * "-" * b, at = atlabel(at),
                     estimable = true, nobs = -1,
                     estimate = e.estimate[1], se = e.se[1], df = e.df[1], pval = e.pval[1],
                     l = join(string.(L), " ")))
    end
    out = DataFrame(rows)
    fit = DataFrame(model_id = String[], m2logreml = Float64[], theta = String[],
                    coefnames = String[])
    for id in sort(collect(keys(m)))
        lmm = m[id]
        push!(fit, (id, Metida.m2logreml(lmm),
                    join(string.(round.(Metida.theta(lmm); digits = 10)), " "),
                    join(Metida.coefnames(lmm), " | ")))
    end
    if write
        CSV.write(joinpath(ValidationPaths.REFDIR, "lsmeans_probe.csv"), out)
        CSV.write(joinpath(ValidationPaths.REFDIR, "lsmeans_fit.csv"), fit)
    end

    println(write ? "записано: " : "dry-run (без --write ничего не записано): ",
            "references/lsmeans_probe.csv  строк: ", nrow(out))
    println(write ? "записано: " : "dry-run: ",
            "references/lsmeans_fit.csv    строк: ", nrow(fit))
    println()
    for g in groupby(out, :model_id)
        println("### ", g.model_id[1])
        for r in eachrow(g)
            println("  ", rpad(r.kind, 5), rpad(r.factors, 28), rpad(r.at, 12),
                    r.estimable ? "  " : " НЕОЦЕНИМО ",
                    rpad(round(r.estimate; digits = 6), 12),
                    rpad(round(r.se; digits = 6), 12),
                    rpad(round(r.df; digits = 4), 10),
                    "n=", r.nobs)
        end
    end
end

# Включение файла не должно ничего писать: validation_spss.jl читает CSV, а не
# пересчитывает их. Запись - только с явным --write.
if abspath(PROGRAM_FILE) == (@__FILE__)
    main(; write = "--write" in ARGS)
end
