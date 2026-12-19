################################################################################
# Синтаксис SPSS для моделей из тестов.
#
#   julia --project=docs docs/validation/make_spss.jl              # отчет, что получится
#   julia --project=docs docs/validation/make_spss.jl --write      # spss/*.sps
#   julia --project=docs docs/validation/make_spss.jl --api --write  # spss/api/*.sps
#
# Два набора. Основной (`--write`) - по минимальной команде на модель, ровно под
# те эталоны, что уже лежат в values.csv. Расширенный (`--api --write`) покрывает
# разделы «Publick API basic tests» с запасом: каждая модель дважды, с DF по
# Саттертвейту и по Кенворду-Роджеру, полный /PRINT, таблицы /EMMEANS с
# попарными сравнениями, плюс отдельный файл с пятью параметризациями факторов
# на df0. Это заготовка для будущих эталонов lsmeans, KR и W.
#
# На вход идут test/references/models.csv и effects.csv (REFDIR из paths.jl; их
# собирает docs/validation/make_references.jl), на выход - по файлу .sps на
# модель: импорт того же CSV, что читают тесты, команда MIXED и, в комментарии,
# собственные значения Metida из values.csv, чтобы вывод SPSS можно было
# сравнить сразу. Без флага --write скрипт только печатает, ничего не пишет.
#
# Границы переноса, которые нельзя пройти механически, помечены в файле как
# ВНИМАНИЕ, а в сводке spss/INDEX.md (рядом с этим файлом) - колонкой «статус»:
#
#   ready        команда собрана целиком
#   check        собрана, но одно место требует проверки человеком
#   unsupported  в SPSS нет этой структуры; файл не пишется
#
# Главные из них:
#
#   * Повторный эффект `1|subject` в Metida значит «по порядку строк внутри
#     субъекта». SPSS требует явную переменную-индекс: /REPEATED=time |
#     SUBJECT(...). Подставить ее вместо <ИНДЕКС> может только человек.
#   * Опорный уровень фактора: у SPSS последний, у Metida первый. Совпадают
#     -2logREML, оценки ковариации и F, но не отдельные коэффициенты.
#   * `TOEPP(p)`/`TOEPHP(p)` ниже полного порядка: в SPSS только TP/TPH
#     полного порядка.
#   * `ACOV`, `BAND`, `SWC` и пользовательские структуры собственные для
#     Metida - эталона в SPSS нет.
################################################################################

using CSV, DataFrames, StatsModels, CategoricalArrays, LinearAlgebra

if !isdefined(@__MODULE__, :ValidationPaths)
    include(joinpath(@__DIR__, "paths.jl"))
end
using .ValidationPaths

# R - этот каталог (вывод spss/ рядом), path - test/: testdata.jl строит пути
# через глобальную `path` и ждет каталог test/
const R    = @__DIR__
const path = ValidationPaths.TEST_ROOT
using Metida
include(joinpath(ValidationPaths.TEST_ROOT, "testdata.jl"))

const MODELS  = CSV.read(joinpath(ValidationPaths.REFDIR, "models.csv"), DataFrame)
const EFFECTS = CSV.read(joinpath(ValidationPaths.REFDIR, "effects.csv"), DataFrame)
const VALUES  = CSV.read(joinpath(ValidationPaths.REFDIR, "values.csv"), DataFrame;
                         types = Dict(:value => String))

# набор данных -> (DataFrame, путь к csv)
const DATA = Dict{String,Any}(
    "df0"         => (df0,      "csv/df0.csv"),
    "df0m"        => (df0m,     "csv/df0miss.csv"),
    "df1"         => (df1,      "csv/df1.csv"),
    "ftdf"        => (ftdf,     "csv/1fptime.csv"),
    "ftdf2"       => (ftdf2,    "csv/1freparma.csv"),
    "ftdf3"       => (ftdf3,    "csv/ftdf3.csv"),
    "spatdf"      => (spatdf,   "csv/spatialdata.csv"),
    "devday"      => (devday,   "csv/devday.csv"),
    "dfrdsfda"    => (dfrdsfda, "csv/berds/rds1.csv"),
    "rep_missing" => (rep_missing, "csv/repeated_missing.csv"),
    "sleepstudy"  => (sleepstudy,  "csv/sleepstudy.csv"),
)
# dfrds - локальная переменная тестов: тот же набор, но из berds2x2
let d = CSV.File(joinpath(ValidationPaths.TEST_ROOT, "csv", "berds2x2", "rds1.csv"),
                 types = Dict(:Var => Float64, :Subject => String, :Period => String,
                              :Sequence => String, :Formulation => String)) |> DataFrame
    DATA["dfrds"] = (d, "csv/berds2x2/rds1.csv")
    # этот файл с табуляцией, а не запятой
    DATA["dfrds_tab"] = true
end

# Metida -> SPSS COVTYPE
const COVTYPE = Dict(
    "SI" => "ID", "DIAG" => "DIAG", "CS" => "CS", "CSH" => "CSH",
    "AR" => "AR1", "ARH" => "ARH1", "ARMA" => "ARMA11",
    "TOEP" => "TP", "TOEPH" => "TPH", "UN" => "UN",
    "SPEXP" => "SP(EXP)", "SPPOW" => "SP(POW)", "SPGAU" => "SP(GAU)",
)
const NOSPSS = Dict(
    "ACOV" => "модификатор ACOV - собственная структура Metida",
    "BAND" => "модификатор BAND - собственная структура Metida",
    "SWC"  => "взвешенная ковариация SWC - собственная структура Metida",
    "SPEXPD" => "вариант с добавкой D к диагонали - в SPSS нет",
    "SPPOWD" => "вариант с добавкой D к диагонали - в SPSS нет",
    "SPGAUD" => "вариант с добавкой D к диагонали - в SPSS нет",
    "TOEPP"  => "TOEPP(p) ниже полного порядка - в SPSS только TP",
    "TOEPHP" => "TOEPHP(p) ниже полного порядка - в SPSS только TPH",
    "CustomCovarianceType" => "пользовательская структура",
    "CustomCovarianceStructure" => "пользовательская структура",
)

#-------------------------------------------------------------------------------
# разбор формулы и эффектов
#-------------------------------------------------------------------------------

iscat(df, v) = hasproperty(df, Symbol(v)) &&
               (eltype(df[!, Symbol(v)]) <: AbstractString ||
                eltype(df[!, Symbol(v)]) <: Union{Missing,AbstractString})

# термы правой части формулы Julia -> термы SPSS; возвращает еще и список
# переменных и признак свободного члена
function fixedterms(formula)
    occursin("~", formula) || return (resp = "", terms = String[], vars = String[], noint = false)
    resp, rhs = strip.(split(formula, "~", limit = 2))
    toks = strip.(split(rhs, "+"))
    noint = any(t -> t == "0", toks)
    # `a * b` в @formula - ПОЛНОЕ СКРЕЩИВАНИЕ: a + b + a&b. В SPSS `a*b` значит
    # только взаимодействие, главные эффекты надо выписывать отдельно. Из-за
    # этого s6_lmmc выдал один терм `period*formulation` с 7 степенями свободы
    # вместо главных эффектов и взаимодействия. `a & b` в Julia - как раз
    # взаимодействие, и переводится в `a*b` один к одному.
    terms = String[]
    for t in toks
        (t == "0" || t == "1") && continue
        if occursin("*", t)
            parts = String.(strip.(split(replace(t, r"\s*&\s*" => "*"), "*")))
            k = length(parts)
            # все непустые подмножества, по возрастанию размера, порядок внутри
            # терма - как в формуле: a*b дает a, b, a*b
            for n in 1:k, m in 0:(2^k - 1)
                count_ones(m) == n || continue
                j = join([parts[i] for i in 1:k if (m >> (i - 1)) & 1 == 1], "*")
                j in terms || push!(terms, j)
            end
        else
            push!(terms, replace(t, r"\s*&\s*" => "*"))
        end
    end
    vars = unique(reduce(vcat, [split(t, "*") for t in terms]; init = String[]))
    (resp = String(resp), terms = terms, vars = String.(strip.(vars)), noint = noint)
end

# Повторный эффект `1|subject` в Metida значит «по порядку строк внутри
# субъекта». SPSS требует переменную-индекс, и подходит она только если ее
# значения внутри каждого субъекта РАЗЛИЧНЫ (это же условие SPSS проверяет сам)
# и покрывают весь блок. Такую переменную можно не угадывать, а найти по
# данным: берется первая подходящая в порядке столбцов CSV.
# SPSS требует, чтобы уровни повторного эффекта были РАЗЛИЧНЫ внутри субъекта,
# иначе выдает «Уровни повторяющегося эффекта не различаются для всех наблюдений
# внутри повторяющегося объекта» и результат недостоверен. В Metida
# `formulation|subject` с диагональной структурой такого требования не несет: там
# это просто дисперсия, зависящая от уровня. Документированный перевод (п. 4
# шапки validation_spss.jl, сверено побитово) - расширить субъект до
# `subject*period`, чтобы в блоке осталось по одной строке. Для НЕдиагональной
# структуры так делать нельзя: это изменило бы модель, - поэтому там остается
# предупреждение.
isdiagonal(st) = st in ("DIAG", "SI", "VC")

function uniquein(df, levelvar, subjvars)
    hasproperty(df, Symbol(levelvar)) || return true
    key = isempty(subjvars) ? fill("", nrow(df)) :
          [join([string(df[i, Symbol(v)]) for v in subjvars], "\x1f") for i in 1:nrow(df)]
    g = Dict{String,Vector{Any}}()
    for i in 1:nrow(df); push!(get!(g, key[i], Any[]), df[i, Symbol(levelvar)]); end
    all(v -> length(unique(v)) == length(v), values(g))
end

# Субъект, внутри которого уровни эффекта различны: к исходному добавляется
# минимум переменных. Возвращает (выражение, добавленные).
function repsubject(df, effect, subj)
    base = [String(x) for x in strip.(split(replace(subj, r"[&*]" => " ")))
            if hasproperty(df, Symbol(strip(x)))]
    lev  = first([String(x) for x in strip.(split(replace(effect, r"[+&|*]" => " ")))
                  if hasproperty(df, Symbol(strip(x)))], 1)
    isempty(lev) && return (subj, String[])
    uniquein(df, lev[1], base) && return (subj, String[])
    cands = [String(c) for c in names(df)
             if String(c) ∉ base && String(c) != lev[1] && iscat(df, String(c))]
    for c in cands
        uniquein(df, lev[1], vcat(base, c)) && return (subj * "*" * c, [c])
    end
    # Одной переменной может не хватить: у `formulation|1` субъект постоянен, и
    # ни subject, ни period по отдельности уровни не разделяют. Пара разделяет -
    # блок становится однострочным, а это та же диагональная матрица.
    for i in eachindex(cands), j in (i+1):length(cands)
        pair = [cands[i], cands[j]]
        uniquein(df, lev[1], vcat(base, pair)) &&
            return ((isempty(base) ? "" : subj * "*") * join(pair, "*"), pair)
    end
    (subj, String[])
end

function repindex(df, subjexpr, resp)
    # В /REPEATED у SPSS может стоять только ФАКТОР, поэтому непрерывные
    # столбцы не рассматриваются; фиксированный фактор, наоборот, кандидат
    # обычный - `/FIXED=period ... /REPEATED=period | SUBJECT(subject)` это
    # штатная запись.
    svars = [String(x) for x in strip.(split(replace(subjexpr, r"[&*]" => " ")))
             if hasproperty(df, Symbol(strip(x)))]
    key = isempty(svars) ? fill("", nrow(df)) :
          [join([string(df[i, Symbol(v)]) for v in svars], "\x1f") for i in 1:nrow(df)]
    for c in names(df)
        cs = String(c)
        (cs == resp || cs in svars) && continue
        iscat(df, cs) || continue
        vals = df[!, c]
        groups = Dict{String,Vector{Any}}()
        for i in 1:nrow(df); push!(get!(groups, key[i], Any[]), vals[i]); end
        all(g -> length(unique(g)) == length(g), values(groups)) || continue
        length(unique(length(g) for g in values(groups))) == 1 && return cs
    end
    ""
end

# `1 + formulation | subject & period` -> (INTERCEPT formulation, subject*period)
function spsseffect(effect, subject)
    toks = strip.(split(effect, "+"))
    names = String[]
    for t in toks
        t == "0" && continue
        if t == "1"
            push!(names, "INTERCEPT")
        else
            # `var^2` не имя переменной для SPSS: подставляется столбец var_sq,
            # который считает COMPUTE из powcompute
            push!(names, join(powname.(strip.(split(replace(t, r"\s*&\s*" => "*"), "*"))), "*"))
        end
    end
    subj = replace(strip(subject), r"\s*&\s*" => "*")
    (effects = names, subject = subj)
end

# Загрузка данных. SPSS отказывается открывать csv/*.csv («Ошибка открытия
# файла»), поэтому берется одноименный .sav из того же каталога, а импорт из
# CSV остается в файле закомментированным - если .sav не окажется, достаточно
# поменять местами одну строку и блок.
savpath(csvpath) = replace(csvpath, r"\.csv$" => ".sav")

function loaddata(io, dfx, csvpath)
    println(io, "GET FILE=\"", savpath(csvpath), "\".")
    println(io, "* Если .sav нет - закомментируйте строку выше и раскомментируйте это:")
    println(io, "* GET DATA /TYPE=TXT")
    println(io, "*   /FILE=\"", csvpath, "\"")
    println(io, "*   /DELIMITERS=\"", occursin("berds2x2", csvpath) ? "\\t" : ",",
            "\" /QUALIFIER='\"' /ARRANGEMENT=DELIMITED")
    println(io, "*   /FIRSTCASE=2 /IMPORTCASE=ALL /VARIABLES=")
    for c in names(dfx)
        println(io, "*     ", c, " ",
                eltype(dfx[!, c]) <: Union{Missing,AbstractString} ? "A32" : "F18.9")
    end
    println(io, "*   .")
    println(io, "* CACHE.")
    println(io, "* EXECUTE.")
end

#-------------------------------------------------------------------------------
# расширенный вывод: EMMEANS (least-squares means) и полный PRINT
#-------------------------------------------------------------------------------

# Все, что MIXED умеет печатать. CORB и COVB дают корреляции и ковариации
# оценок beta, TESTCOV - оценки параметров ковариации с их W, LMATRIX - матрицы L
# для каждого терма Type III, HISTORY - историю итераций.
const FULLPRINT = "CORB COVB DESCRIPTIVES G HISTORY(1) LMATRIX R SOLUTION TESTCOV"

# Главный предел точности эталона - не вычисления SPSS, а ЧИСЛО НАПЕЧАТАННЫХ
# ЗНАКОВ. По умолчанию SPSS печатает мало, и снятое значение известно хуже, чем
# нужно допускам 5e-6, с которыми сверяется validation_spss.jl. OUTPUT MODIFY
# расширяет печать уже выведенных таблиц, поэтому идет В КОНЦЕ файла, после
# всех MIXED. Форма взята из шапки validation_spss.jl - ею получены все
# нынешние эталоны.
const OUTMODIFY = """
* --- Расширить печать: без этого снятые числа грубее допусков -----------.
* Действует на таблицы, уже выведенные выше, поэтому стоит в конце файла.
* Форма из шапки validation_spss.jl: ею получены все нынешние эталоны. Она
* расширяет ячейки класса CORRELATION - матрицы COVB/CORB и W.
*
* Варианта без SELECT НЕ БЫВАЕТ: при первом запуске SPSS ответила
* «Требуется подкоманда TABLECELLS: SELECT». Для таблиц оценок и параметров
* ковариации надежный путь - не печать, а OMS (блок в конце файла).
OUTPUT MODIFY /SELECT TABLES
  /TABLECELLS SELECT=[CORRELATION] SELECTDIMENSION=COLUMNS
              SELECTCONDITION=ALL FORMAT="F.5" APPLYTO=ROW.
"""

# Фактор годится для EMMEANS, если он категориальный, стоит в фиксированной
# части и уровней у него столько, что таблицу можно читать.
const EMMAXLEVELS = 12
emmok(df, v) = !occursin("(", v) && iscat(df, v) &&
               length(unique(skipmissing(df[!, Symbol(v)]))) <= EMMAXLEVELS

nlev(df, v) = length(unique(skipmissing(df[!, Symbol(v)])))

# Одно и то же примечание не должно повторяться: команд на модель теперь
# несколько, и каждая проходит по тем же эффектам.
addnote!(notes, n) = n in notes || push!(notes, n)

# Столбец значениями по номеру наблюдения: не зависит ни от типов в .sav, ни от
# наличия столбца в нем. Одинаковые значения группируются, чтобы не писать по
# строке на наблюдение.
function bycase(df, col, why)
    v = df[!, Symbol(col)]
    groups = Dict{Any,Vector{Int}}()
    for i in eachindex(v); push!(get!(groups, v[i], Int[]), i); end
    io = IOBuffer()
    println(io, "* ", why, ".")
    ks = sort(collect(keys(groups)), by = x -> length(groups[x]), rev = true)
    println(io, "COMPUTE ", col, " = ", ks[1], ".")
    for k in ks[2:end]
        cond = join(["\$CASENUM = " * string(i) for i in groups[k]], " OR ")
        println(io, "IF (", cond, ") ", col, " = ", k, ".")
    end
    rstrip(String(take!(io)))
end

# Команды, которые могут уронить SPSS, помечаются этой строкой: в сводном файле
# по ней они отрезаются от текста модели и уносятся в конец, чтобы сбой не
# прерывал основной вывод на середине.
const RISKYMARK = "* @@RISKY"

# Таблицы EMMEANS для модели. Разделение на TABLES и COMPARE здесь не
# косметическое, а вынужденное: на df0 команда
#
#   /EMMEANS=TABLES(period) COMPARE(period) ADJ(LSD)
#
# роняет SPSS 28 внутренней ошибкой, тогда как TABLES(period) без COMPARE
# проходит, и COMPARE на двухуровневых sequence и formulation тоже проходит,
# в том числе двумя подкомандами в одной команде. Поэтому:
#   * сами средние (TABLES без COMPARE) собираются в одну команду - безопасно;
#   * COMPARE для факторов с двумя уровнями идет одной отдельной командой;
#   * COMPARE для фактора с тремя и более уровнями - своей командой на фактор,
#     чтобы сбой стоил одну таблицу, а не весь файл.
function emmeans(df, f)
    out = NamedTuple{(:table, :compare, :levels),Tuple{String,String,Int}}[]
    for t in f.terms
        parts = String.(strip.(split(t, "*")))
        all(v -> emmok(df, v), parts) || continue
        if length(parts) == 1
            push!(out, (table = parts[1], compare = parts[1], levels = nlev(df, parts[1])))
        else
            tbl = join(parts, "*")
            for v in parts
                push!(out, (table = tbl, compare = v, levels = nlev(df, v)))
            end
        end
    end
    unique(out)
end

#-------------------------------------------------------------------------------
# сборка одного файла
#-------------------------------------------------------------------------------

# log(v) в формуле -> отдельный столбец l_v и COMPUTE для него
logname(v) = "l_" * replace(v, r"^log\(|\)$" => "")
islog(v) = occursin(r"^log\(", v)

# Столбцы, которых нет в CSV: их строят сами тесты перед построением модели.
# Без этих COMPUTE файл не запускается, поэтому они не «замечание человеку», а
# часть синтаксиса. Источник - начало блока «Publick API basic tests» в test.jl.
# Комментарий идет ОТДЕЛЬНОЙ строкой перед COMPUTE, а не после точки на той же:
# точка завершает команду, и все, что за ней, разбирается уже как следующая.
const DERIVED = Dict(
    "nosubj" => "* df0.nosubj = ones(n): один блок на всю выборку.\nCOMPUTE nosubj = 1.",
    "wtsc"   => "* df0.wtsc = fill(0.5, n).\nCOMPUTE wtsc = 0.5.",
    # Int.(ceil.(var2)). В SPSS нет CEIL, и -TRUNC(-x) ею НЕ является: TRUNC
    # режет к нулю, поэтому -TRUNC(-1.2) = 1, а ceil(1.2) = 2. Из-за этой ошибки
    # -2logREML модели s10_lmmint вышел 86.260 против 84.234 у Metida.
    # Верно: TRUNC(x) + (x > TRUNC(x)).
    "varint" => "* df0.varint = Int.(ceil.(df0.var2)); CEIL в SPSS нет, TRUNC + остаток ее заменяет.\nCOMPUTE varint = TRUNC(var2) + (var2 > TRUNC(var2)).",
)

# `var^2` в эффекте -> столбец var_sq и COMPUTE для него
powname(v) = (m = match(r"^(\w+)\^(\d+)$", v); m === nothing ? v :
              m.captures[2] == "2" ? m.captures[1] * "_sq" : m.captures[1] * "_p" * m.captures[2])
ispow(v) = occursin(r"^\w+\^\d+$", v)
powcompute(v) = (m = match(r"^(\w+)\^(\d+)$", v);
                 "* функциональный терм " * v * ".\nCOMPUTE " * powname(v) * " = " *
                 m.captures[1] * " ** " * m.captures[2] * ".")

struct Plan
    id::String
    status::String
    notes::Vector{String}
    text::String
    computes::Vector{String}      # COMPUTE для столбцов, которых нет в CSV
    dataset::String
    csvpath::String
    nfixed::Int                   # столбцов X: по нему решается, что печатать
end
# короткая форма для досрочных выходов
Plan(id, status, notes, text) = Plan(id, status, notes, text, String[], "", "", 0)

# Веса наблюдений. В SPSS MIXED им соответствует /REGWGT=<столбец>: один
# числовой столбец данных. Все, что не сводится к столбцу, в MIXED не
# переносится, и это должно быть видно в статусе файла, а не потеряно молча.
#   wts = "col" | :col      -> /REGWGT=col
#   wts = df.col            -> тот же столбец, но его может не быть в CSV
#   wts = ones(10)          -> Metida отбрасывает веса неверной длины
#   wts = <матрица>         -> матричных весов в MIXED нет
function weightspec(call)
    m = match(r"wts\s*=\s*([^,;\n]+)", call)
    m === nothing && return nothing
    # В записанном вызове за значением идут закрывающие скобки самого LMM(...),
    # поэтому лишние правые скобки отрезаются: `ones(10))` -> `ones(10)`.
    v = strip(m.captures[1])
    while count(==('('), v) < count(==(')'), v)
        v = strip(chop(v))
    end
    sm = match(r"^\"(\w+)\"$|^:(\w+)$", v)
    sm !== nothing && return (kind = :column, name = something(sm.captures[1], sm.captures[2]), expr = v)
    dm = match(r"^\w+\.(\w+)$", v)
    dm !== nothing && return (kind = :column, name = dm.captures[1], expr = v)
    occursin(r"^(ones|zeros|fill|rand)\(", v) && return (kind = :literal, name = "", expr = v)
    return (kind = :opaque, name = "", expr = v)
end

# Описание одной команды MIXED: метод DF, что печатать из EMMEANS, REML или ML,
# полная печать или короткая.
const RUN_CORE = (df = "SATTERTHWAITE", emm = :tables,   method = "REML", full = true,  tag = "satter")
const RUN_KR   = (df = "KENWARDROGER",  emm = :tables,   method = "REML", full = true,  tag = "kr")
const RUN_ML   = (df = "SATTERTHWAITE", emm = :none,     method = "ML",   full = true,  tag = "ml")
const RUN_CMP  = (df = "SATTERTHWAITE", emm = :compare2, method = "REML", full = false, tag = "cmp2")
const RUN_LEAN = (df = "SATTERTHWAITE", emm = :none,     method = "REML", full = false, tag = "lean")

function plan(row; full::Bool = false, bodyonly::Bool = false, runs = nothing)
    id    = row.model_id
    notes = String[]
    ds    = row.dataset === missing ? "" : String(row.dataset)
    (ds == "" || !haskey(DATA, ds)) &&
        return Plan(id, "unsupported", ["набор данных «$ds» не разобран"], "")
    df, csvpath = DATA[ds]

    f = fixedterms(row.formula === missing ? "" : String(row.formula))
    isempty(f.resp) &&
        return Plan(id, "unsupported", ["формула не разобрана"], "")
    computes = String[]
    for v in vcat(f.vars, [f.resp])
        islog(v) || continue
        push!(computes, "COMPUTE " * logname(v) * " = LN(" * replace(v, r"^log\(|\)$" => "") * ").")
    end
    if !isempty(computes)
        push!(notes, "функциональные термы перенесены как COMPUTE ... = LN(...): проверьте")
        f = (resp = islog(f.resp) ? logname(f.resp) : f.resp,
             terms = [join([islog(x) ? logname(x) : x for x in split(t, "*")], "*") for t in f.terms],
             vars = [islog(v) ? logname(v) : v for v in f.vars],
             noint = f.noint)
    end

    eff = EFFECTS[EFFECTS.model_id .== id, :]
    rnd = [r for r in eachrow(eff) if r.side == "G"]
    rep = [r for r in eachrow(eff) if r.side == "R"]

    # функциональные термы случайной части: var^2 -> столбец var_sq
    powcomputes = Pair{String,String}[]
    for r in eachrow(eff), w in split(replace(String(r.effect === missing ? "" : r.effect),
                                              r"[+&|*]" => " "))
        w = strip(w)
        ispow(w) && (powname(w) => powcompute(w)) ∉ powcomputes &&
            push!(powcomputes, powname(w) => powcompute(w))
    end

    isspatial(st) = st in ("SPEXP", "SPPOW", "SPGAU")
    for r in vcat(rnd, rep)
        st = r.structure === missing ? "" : String(r.structure)
        haskey(NOSPSS, st) && return Plan(id, "unsupported", [NOSPSS[st]], "")
        (isempty(st) || !haskey(COVTYPE, st)) &&
            return Plan(id, "unsupported", ["структура «$st» не разобрана"], "")
    end

    # MIXED допускает ровно один /REPEATED. В Metida повторная часть может быть
    # ВЕКТОРОМ эффектов, то есть суммой нескольких R-структур, и этого в SPSS
    # записать нечем: два /REPEATED - синтаксическая ошибка, а не «проверьте».
    length(rep) > 1 &&
        return Plan(id, "unsupported",
                    ["повторная часть из $(length(rep)) эффектов: MIXED допускает " *
                     "только один /REPEATED"], "")

    weightcols = String[]
    wsp = weightspec(replace(String(row.call === missing ? "" : row.call), r"\s+" => " "))
    if wsp !== nothing
        wsp.kind == :opaque &&
            return Plan(id, "unsupported",
                        ["веса «$(wsp.expr)» не сводятся к столбцу: в MIXED есть " *
                         "только /REGWGT=<столбец>"], "")
        wsp.kind == :literal &&
            push!(notes, "веса «$(wsp.expr)» Metida отбрасывает (длина не равна числу " *
                         "наблюдений) - в SPSS модель без /REGWGT, это и есть эталон")
        # Столбец весов должен быть в списке производных: иначе SPSS скажет
        # «Переменная веса регрессии wtsc не существует в активном файле».
        # Так и случилось при первом запуске: wtsc встречается только в
        # ключевом слове wts=, по формуле и эффектам его не найти.
        wsp.kind == :column && push!(weightcols, wsp.name)
    end

    # BY / WITH по типам столбцов того же CSV, что читают тесты
    allvars = unique(vcat(f.vars, reduce(vcat, [[r.effect === missing ? "" : String(r.effect),
                                                 r.subject === missing ? "" : String(r.subject)]
                                                for r in eachrow(eff)]; init = String[])))
    byv, withv = String[], String[]
    for v in f.vars
        occursin("(", v) && continue
        iscat(df, v) ? push!(byv, v) : push!(withv, v)
    end
    for r in eachrow(eff)
        for v in split(replace(String(r.effect === missing ? "" : r.effect), r"[+&|*]" => " "))
            v = strip(v); (isempty(v) || v in ("0", "1") || occursin("(", v)) && continue
            if ispow(v)                           # var^2 -> числовой столбец var_sq
                powname(v) in withv || push!(withv, powname(v)); continue
            end
            hasproperty(df, Symbol(v)) || continue
            iscat(df, v) ? (v in byv || push!(byv, v)) : (v in withv || push!(withv, v))
        end
    end

    # Индекс повторного эффекта ищется ДО сборки команды: его нужно успеть
    # добавить в BY, а BY печатается первой строкой MIXED.
    repidx = Dict{Int,String}()
    for (i, r) in enumerate(rep)
        e = spsseffect(String(r.effect), String(r.subject === missing ? "" : r.subject))
        (e.effects == ["INTERCEPT"] || isempty(e.effects)) || continue
        isspatial(String(r.structure)) && continue
        subj = isempty(e.subject) || e.subject in ("1",) ? "nosubj" : e.subject
        idx = repindex(df, subj == "nosubj" ? "" : subj, f.resp)
        repidx[i] = idx
        isempty(idx) || idx in byv || push!(byv, idx)
    end

    # Сколько столбцов будет у X: по этому числу решается, печатать ли COVB и
    # LMATRIX - у модели с 82 коэффициентами это таблицы 82x82, и в документе
    # от них нет пользы.
    nfixedcols = f.noint ? 0 : 1
    for t in f.terms
        w = 1
        for v in String.(strip.(split(t, "*")))
            w *= iscat(df, v) ? max(1, length(unique(skipmissing(df[!, Symbol(v)]))) - 1) : 1
        end
        nfixedcols += w
    end

    # Все COMPUTE собираются в список: в отдельном файле они печатаются сразу
    # после импорта, а в сводном - один раз на набор данных, потому что импорт
    # там общий для всех его моделей.
    computelines = String[]
    extra = copy(weightcols)
    for v in vcat(allvars, [f.resp]), w in split(replace(v, r"[+&|*]" => " "))
        w = strip(w); isempty(w) || push!(extra, String(w))
    end
    append!(computelines, computes)
    # Столбцы, которые уже посчитаны выше (логарифмы отклика и термов, степени),
    # не должны еще и объявляться отсутствующими: COMPUTE для них уже выпущен.
    # Имена берутся из самих команд, а не из формулы: к этому месту f.resp уже
    # переписан с log(var) на l_var, и по нему ничего не найти.
    made = String[]
    for c in vcat(computes, [x.second for x in powcomputes])
        m = match(r"COMPUTE\s+(\w+)\s*=", c)
        m === nothing || push!(made, m.captures[1])
    end
    for v in setdiff(filter(v -> !occursin("(", v), unique(extra)),
                     vcat(String.(names(df)), made))
        v in ("0", "1", "") && continue
        ispow(v) && continue
        v in ("ci",) && (push!(notes, "столбец «ci» - CartesianIndex, в SPSS не переносится"); continue)
        if haskey(DERIVED, v)
            push!(computelines, DERIVED[v])
        else
            push!(notes, "столбца «$v» нет в CSV: добавьте его в SPSS командой COMPUTE")
            push!(computelines, "* ВНИМАНИЕ: столбца " * v * " нет в CSV - нужен COMPUTE.")
        end
    end
    # Столбец, который В CSV есть, а в .sav может не оказаться (при первом
    # запуске не нашлось wts), выписывается значениями по номеру наблюдения из
    # того же файла, что читают тесты. Это не зависит от того, как .sav хранит
    # переменные, но ОПИРАЕТСЯ НА ПОРЯДОК СТРОК - он проверяется выводом
    # DISPLAY DICTIONARY и LIST на этапе 0.
    for v in intersect(weightcols, String.(names(df)))
        push!(computelines, bycase(df, v,
              "столбец " * v * " из csv/" * basename(csvpath) * ", по номеру наблюдения"))
    end
    for (_, c) in powcomputes; push!(computelines, c); end

    io = IOBuffer()
    bodyonly && @goto body
    println(io, "* ", id, " - ", row.testset, ".")
    println(io, "* Источник: test/", row.file, ", строка ", row.line, ".")
    println(io, "* Julia: ", replace(String(row.call), r"\s+" => " "), ".")
    println(io, "*")
    println(io, "* Путь к данным относительный: запускайте из каталога Metida.jl/test")
    println(io, "* или подставьте свой в /FILE.")
    println(io, "*")
    println(io, "* Опорный уровень фактора: у SPSS последний, у Metida первый.")
    println(io, "* Сравнимы -2logREML, параметры ковариации, F и DF; отдельные")
    println(io, "* коэффициенты - только после пересчета базы.")
    vals = VALUES[coalesce.(VALUES.model_id, "") .== id, :]
    if !isempty(vals)
        println(io, "*")
        println(io, "* Значения Metida (test/references/values.csv):")
        for g in groupby(vals, :key)
            println(io, "*   ", rpad(g.key[1], 46), " ",
                    nrow(g) == 1 ? g.value[1] : "[" * join(g.value, ", ") * "]")
        end
    end
    isempty(notes) || (println(io, "*"); for n in notes; println(io, "* ВНИМАНИЕ: ", n, "."); end)
    println(io)

    # импорт данных
    loaddata(io, df, csvpath)
    for c in computelines; println(io, c); end
    println(io)

    @label body
    # MIXED. Команда собирается один раз, а печатается столько раз, сколько
    # нужно вариантов DF-метода: сравнивать SATTERTHWAITE и KENWARDROGER имеет
    # смысл только на буквально одной и той же модели.
    # emm: :none - без EMMEANS, :tables - только средние, :compare2 - COMPARE по
    # двухуровневым факторам, (:compare, "фактор") - COMPARE по одному фактору
    function writemixed(io, dfmethod, emm; method = "REML", fullprint = emm !== :none)
        head = "MIXED " * f.resp
        isempty(byv)   || (head *= " BY " * join(byv, " "))
        isempty(withv) || (head *= " WITH " * join(withv, " "))
        println(io, head)
        println(io, "  /CRITERIA=DFMETHOD(", dfmethod, ") CIN(95) MXITER(100) MXSTEP(10) SCORING(1)")
        println(io, "    SINGULAR(0.000000000001) HCONVERGE(0, ABSOLUTE) LCONVERGE(0, ABSOLUTE)")
        println(io, "    PCONVERGE(0.000001, ABSOLUTE)")
        println(io, "  /FIXED=", join(f.terms, " "), f.noint ? " | NOINT SSTYPE(3)" : " | SSTYPE(3)")
        println(io, "  /METHOD=", method)
        if wsp !== nothing && wsp.kind == :column
            println(io, "  /REGWGT=", wsp.name)
        end
        for r in rnd
            e = spsseffect(String(r.effect), String(r.subject === missing ? "" : r.subject))
            subj = isempty(e.subject) || e.subject in ("1",) ? "nosubj" : e.subject
            println(io, "  /RANDOM=", join(e.effects, " "), " | SUBJECT(", subj, ") COVTYPE(",
                    COVTYPE[String(r.structure)], ")")
        end
        for (ri, r) in enumerate(rep)
            e = spsseffect(String(r.effect), String(r.subject === missing ? "" : r.subject))
            subj = isempty(e.subject) || e.subject in ("1",) ? "nosubj" : e.subject
            ev = e.effects
            if isspatial(String(r.structure))
                coords = join(replace.(split(String(r.effect), "+"), r"\s" => ""), " ")
                addnote!(notes, "пространственная структура: SPSS берет координаты в " *
                             "COVTYPE(SP(...)(" * coords * ")) - проверьте форму записи")
                println(io, "  /REPEATED=<ИНДЕКС> | SUBJECT(", subj, ") COVTYPE(",
                        COVTYPE[String(r.structure)], "(", coords, "))")
                continue
            end
            if ev == ["INTERCEPT"] || isempty(ev)
                idx = get(repidx, ri, "")
                if isempty(idx)
                    addnote!(notes, "повторный эффект задан порядком строк " *
                                 "(`1|$(subj)`), переменной-индекса в наборе нет: " *
                                 "подставьте ее вместо <ИНДЕКС>")
                    println(io, "  /REPEATED=<ИНДЕКС> | SUBJECT(", subj, ") COVTYPE(",
                            COVTYPE[String(r.structure)], ")")
                else
                    # Пояснение идет в примечание, а НЕ строкой `*` внутри команды:
                    # строка, начинающаяся со звездочки, - это команда COMMENT,
                    # она обрывает MIXED. Внутри команды допустим только /* */.
                    addnote!(notes, "индекс повторного эффекта выбран по данным: " *
                                 "`$(idx)` различна внутри субъекта и покрывает блок " *
                                 "целиком - проверьте, что это тот порядок строк, " *
                                 "который имел в виду `1|$(subj)`")
                    println(io, "  /REPEATED=", idx, " | SUBJECT(", subj, ") COVTYPE(",
                            COVTYPE[String(r.structure)], ")   /* индекс выбран по данным */")
                end
            else
                st = String(r.structure)
                sj, added = isdiagonal(st) ? repsubject(df, String(r.effect), subj) :
                            (subj, String[])
                if !isempty(added)
                    addnote!(notes, "субъект повторного эффекта расширен до " *
                             "`$(sj)`: SPSS требует различных уровней внутри субъекта, " *
                             "а у Metida `$(join(ev, " "))|$(subj)` этого не требует; " *
                             "при диагональной структуре модель та же")
                elseif !uniquein(df, first(ev, 1)[1], [String(x) for x in
                            strip.(split(replace(subj, r"[&*]" => " ")))
                            if hasproperty(df, Symbol(strip(x)))])
                    addnote!(notes, "уровни повторного эффекта не различаются внутри " *
                             "субъекта, а структура не диагональная: SPSS выдаст " *
                             "предупреждение и его результат недостоверен")
                end
                println(io, "  /REPEATED=", join(ev, " "), " | SUBJECT(", sj, ") COVTYPE(",
                        COVTYPE[st], ")")
            end
        end
        # Набор EMMEANS, выписанный снаружи буквально. Автоматический выбор
        # (таблицы по всем годным факторам) покрывает только главные эффекты
        # одного фактора; для эталонов lsmeans нужны еще ячейки взаимодействия
        # и явное значение ковариаты, а их по формуле не угадать.
        if emm isa AbstractVector{<:AbstractString}
            for line in emm; println(io, "  /EMMEANS=", line); end
            println(io, "  /PRINT=",
                    fullprint ? printfor(nfixedcols) : "COVB G R SOLUTION TESTCOV", ".")
            return
        end
        for e in emmeans(df, f)
            if emm === :tables
                e.table == e.compare && println(io, "  /EMMEANS=TABLES(", e.table, ")")
            elseif emm === :compare2
                e.levels <= 2 && println(io, "  /EMMEANS=TABLES(", e.table,
                                         ") COMPARE(", e.compare, ") ADJ(LSD)")
            elseif emm isa Tuple && emm[1] === :compare
                e.compare == emm[2] && println(io, "  /EMMEANS=TABLES(", e.table,
                                               ") COMPARE(", e.compare, ")")
            end
        end
        println(io, "  /PRINT=",
                fullprint ? printfor(nfixedcols) : "COVB G R SOLUTION TESTCOV", ".")
    end

    # Какие команды выпускать. Снаружи (сводный файл) набор задается явно, здесь
    # остается умолчание: одна короткая команда, либо полный набор для файла на
    # модель.
    rs = runs !== nothing ? runs :
         full ? [RUN_CORE, RUN_KR, RUN_ML, RUN_CMP] : [RUN_LEAN]
    for (i, r) in enumerate(rs)
        r.emm === :compare2 && !any(e -> e.levels <= 2, emmeans(df, f)) && continue
        bodyonly || i == 1 || println(io)
        bodyonly || println(io, "ECHO '### MODEL=", id, " RUN=", r.tag, " DATA=", ds, "'.")
        writemixed(io, r.df, r.emm; method = r.method, fullprint = r.full)
    end

    Plan(id, isempty(notes) ? "ready" : "check", notes, String(take!(io)),
         computelines, ds, csvpath, nfixedcols)
end

#-------------------------------------------------------------------------------
# параметризация факторов на df0
#-------------------------------------------------------------------------------
#
# У MIXED нет подкоманды /CONTRAST: опорный уровень фактора в BY всегда
# последний, и поменять его нельзя. Поэтому единственный способ сравнивать
# отдельные коэффициенты с Metida - построить столбцы плана явно командами
# COMPUTE и подать их как ковариаты в WITH. Тогда X у SPSS буквально та же,
# что у Metida, и сравнимы не только -2logREML и F, но и каждый коэффициент,
# его стандартная ошибка и его DF.
#
# Числа для COMPUTE берутся не из описания кодировки, а из самой матрицы
# контрастов StatsModels в построенной модели: что бы StatsModels ни делала,
# синтаксис повторит это буквально.

# Столбец плана значениями по номеру наблюдения. Сравнение с уровнем фактора
# (`sequence = "2"`) не годится: в .sav факторы могут храниться числами, и при
# первом запуске все COMPUTE этого блока упали, а за ними пять команд MIXED с
# «неопределенная переменная c_sequence_2». Значения же берутся из той же
# таблицы, что читают тесты, и от типов не зависят. Словесная запись столбца
# остается комментарием рядом.
function colbycase(df, v, levels, col, name)
    vals = Float64[]
    lv = string.(levels)
    for i in 1:nrow(df)
        j = findfirst(==(string(df[i, Symbol(v)])), lv)
        push!(vals, j === nothing ? 0.0 : col[j])
    end
    words = join([(isinteger(x) ? string(Int(x)) : string(x)) * " при " * v * "=" *
                  string(levels[i]) for (i, x) in enumerate(col) if !iszero(x)], ", ")
    groups = Dict{Float64,Vector{Int}}()
    for i in eachindex(vals); push!(get!(groups, vals[i], Int[]), i); end
    io = IOBuffer()
    println(io, "* ", name, ": ", isempty(words) ? "ноль везде" : words, ".")
    ks = sort(collect(keys(groups)), by = x -> length(groups[x]), rev = true)
    fmt(x) = isinteger(x) ? string(Int(x)) : string(x)
    println(io, "COMPUTE ", name, " = ", fmt(ks[1]), ".")
    for k in ks[2:end]
        cond = join(["\$CASENUM = " * string(i) for i in groups[k]], " OR ")
        println(io, "IF (", cond, ") ", name, " = ", fmt(k), ".")
    end
    rstrip(String(take!(io)))
end

# Имя столбца для SPSS берется из имени коэффициента Metida, а не из матрицы
# контрастов: у EffectsCoding и HelmertCoding первый ненулевой элемент стоит в
# опорном уровне у всех столбцов терма, и имена по нему вышли бы одинаковыми.
spssname(coefname) = "c_" * strip(replace(replace(string(coefname),
                                                  r"[^A-Za-z0-9_]+" => "_"), r"_+" => "_"), '_')

# Столбцы фиксированной части построенной модели: имя для SPSS, выражение и
# имя коэффициента у Metida - по одному на столбец X, кроме свободного члена.
function designcols(lmm, dfx)
    out = NamedTuple{(:name, :expr, :coefname),Tuple{String,String,String}}[]
    cn  = Metida.coefnames(lmm)
    # Со свободным членом он занимает первый столбец, без него (0 + ...) первый
    # столбец уже принадлежит первому фактору.
    k   = any(t -> t isa InterceptTerm && StatsModels.width(t) == 1,
              lmm.f.rhs.terms) ? 1 : 0
    for t in lmm.f.rhs.terms
        w = StatsModels.width(t)
        w == 0 && continue
        if t isa CategoricalTerm
            lv = t.contrasts.levels
            for j in 1:size(t.contrasts.matrix, 2)
                k += 1
                nm = spssname(cn[k])
                push!(out, (name = nm,
                            expr = colbycase(dfx, string(t.sym), lv,
                                             t.contrasts.matrix[:, j], nm),
                            coefname = cn[k]))
            end
        elseif t isa InterceptTerm
            continue
        else
            k += 1
            push!(out, (name = spssname(cn[k]), expr = string(t), coefname = cn[k]))
        end
    end
    out
end

function codingfile(; standalone::Bool = true)
    io = IOBuffer()
    dfx, csvpath = DATA["df0"]
    fcts = ["sequence", "period", "formulation"]
    lastlev = Dict(v => string(sort(unique(string.(dfx[!, Symbol(v)])))[end]) for v in fcts)
    codings = Any[
        ("DummyCoding()", "по умолчанию в StatsModels: опорный уровень первый",
         Dict(Symbol(v) => StatsModels.DummyCoding() for v in fcts), false),
        ("DummyCoding(base = последний)",
         "опорный уровень последний - та же база, что у SPSS в BY; коэффициенты " *
         "этого прогона обязаны совпасть с прогоном 0",
         Dict(Symbol(v) => StatsModels.DummyCoding(base = lastlev[v]) for v in fcts), false),
        ("EffectsCoding()", "отклонения от среднего по уровням",
         Dict(Symbol(v) => StatsModels.EffectsCoding() for v in fcts), false),
        ("HelmertCoding()", "последовательные контрасты Хелмерта",
         Dict(Symbol(v) => StatsModels.HelmertCoding() for v in fcts), false),
        ("без свободного члена: var ~ 0 + sequence + period + formulation",
         "у первого фактора все уровни (FullDummyCoding), опорного уровня нет " *
         "вообще - единственная параметризация, где коэффициенты сравнимы без " *
         "пересчета базы; именно ее использует validation_spss.jl, п. 3 шапки",
         Dict{Symbol,Any}(), true),
    ]

    standalone && println(io, "* Параметризация факторов на df0 - эталонная модель раздела.")
    standalone || println(io, "* Модель та же, что api_refmodel; пять параметризаций фиксированной части.")
    println(io, "* Собран docs/validation/make_spss.jl --api; данные те же, что читают тесты.")
    println(io, "*")
    println(io, "* Модель: var ~ sequence + period + formulation,")
    println(io, "*         random = DIAG(formulation | subject).")
    println(io, "*")
    println(io, "* Прогон 0 - натуральная запись BY: опорный уровень у SPSS последний,")
    println(io, "* у Metida по умолчанию первый, поэтому отдельные коэффициенты двух")
    println(io, "* пакетов напрямую не сравнимы. Прогоны 1-4 строят столбцы плана")
    println(io, "* командами COMPUTE по матрице контрастов StatsModels: X совпадает")
    println(io, "* буквально, и сравним каждый коэффициент.")
    println(io, "*")
    println(io, "* ВНИМАНИЕ 1: в прогонах 1-4 факторы поданы как ковариаты, поэтому Type III")
    println(io, "* проверяет КАЖДЫЙ СТОЛБЕЦ по отдельности, а не терм целиком. Совместный")
    println(io, "* F для терма читается из прогона 0, где period стоит фактором.")
    println(io, "*")
    println(io, "* ВНИМАНИЕ 2: -2logREML НЕ инвариантен к параметризации X. В него входит")
    println(io, "* log|X'V^-1 X|, и при X~ = X*T он сдвигается ровно на 2*log|det T|. У")
    println(io, "* смены опорного уровня |det T| = 1, поэтому прогоны 0-2 дают одно и то")
    println(io, "* же -2logREML и сравнимы с SPSS напрямую. EffectsCoding и HelmertCoding")
    println(io, "* столбцы масштабируют, |det T| != 1, и их -2logREML сдвинут - сравнивать")
    println(io, "* его между прогонами нельзя. Сдвиг посчитан и напечатан в шапке каждого")
    println(io, "* прогона, так что проверить сдвиг можно арифметически. Оценки beta, их")
    println(io, "* стандартные ошибки и F эквивалентных гипотез инвариантны, и theta тоже:")
    println(io, "* сравнивать надо их.")
    println(io, "*")
    println(io, "* ВНИМАНИЕ 3: знаменательный DF терма из НЕСКОЛЬКИХ степеней свободы")
    println(io, "* (period) зависит от базиса строк L, а не только от гипотезы: в")
    println(io, "* приближении Фая-Корнелиуса участвуют собственные числа LCL\', а они при")
    println(io, "* L~ = ML переходят в числа M(LCL\')M\' и не сохраняются. На df0 Type III")
    println(io, "* для period дает 7.5754 при DummyCoding и 7.2618 при EffectsCoding - это")
    println(io, "* свойство приближения, а не ошибка. Значит, сверять DF многостепенного")
    println(io, "* терма с другим пакетом можно только когда L совпадает ПОСТРОЧНО:")
    println(io, "* печатайте /PRINT=LMATRIX и сравнивайте матрицы. У одностепенных термов")
    println(io, "* (sequence, formulation) базис единственен с точностью до множителя, и DF")
    println(io, "* инвариантен.")
    println(io, "*")
    println(io, "* ВНИМАНИЕ 4: /EMMEANS с COMPARE по фактору, у которого больше двух")
    println(io, "* уровней, роняет SPSS 28 внутренней ошибкой - на этих же данных команда")
    println(io, "* с TABLES(period) COMPARE(period) ADJ(LSD) не выполняется, тогда как")
    println(io, "* TABLES(period) без COMPARE проходит, и COMPARE по двухуровневым")
    println(io, "* sequence и formulation тоже. Поэтому средние и попарные сравнения")
    println(io, "* разнесены по разным командам, а сравнения по period не запрашиваются.")
    println(io)
    standalone && (loaddata(io, dfx, csvpath); println(io))
    println(io, "* Столбцы плана задаются значениями по номеру наблюдения: так они не")
    println(io, "* зависят от того, числами или строками .sav хранит факторы. Словесная")
    println(io, "* запись каждого столбца - в комментарии над ним.")
    println(io)

    println(io, "* ======== Прогон 0: натуральная запись BY ============================.")
    for m in ("SATTERTHWAITE",)
        println(io, "ECHO '### CODING=natural_by RUN=satter DATA=df0'.")
        println(io, "MIXED var BY sequence period formulation")
        println(io, "  /CRITERIA=DFMETHOD(", m, ") CIN(95) MXITER(100) MXSTEP(10) SCORING(1)")
        println(io, "    SINGULAR(0.000000000001) HCONVERGE(0, ABSOLUTE) LCONVERGE(0, ABSOLUTE)")
        println(io, "    PCONVERGE(0.000001, ABSOLUTE)")
        println(io, "  /FIXED=sequence period formulation | SSTYPE(3)")
        println(io, "  /METHOD=REML")
        println(io, "  /RANDOM=formulation | SUBJECT(subject) COVTYPE(DIAG)")
        println(io, "  /EMMEANS=TABLES(sequence)")
        println(io, "  /EMMEANS=TABLES(period)")
        println(io, "  /EMMEANS=TABLES(formulation)")
        println(io, "  /PRINT=", FULLPRINT, ".")
        println(io)
    end
    println(io, "* Попарные сравнения - отдельной командой, см. ВНИМАНИЕ 4 в шапке.")
    println(io, "ECHO '### CODING=natural_by RUN=cmp2 DATA=df0'.")
    println(io, "MIXED var BY sequence period formulation")
    println(io, "  /CRITERIA=DFMETHOD(SATTERTHWAITE) CIN(95) MXITER(100) MXSTEP(10) SCORING(1)")
    println(io, "    SINGULAR(0.000000000001) HCONVERGE(0, ABSOLUTE) LCONVERGE(0, ABSOLUTE)")
    println(io, "    PCONVERGE(0.000001, ABSOLUTE)")
    println(io, "  /FIXED=sequence period formulation | SSTYPE(3)")
    println(io, "  /METHOD=REML")
    println(io, "  /RANDOM=formulation | SUBJECT(subject) COVTYPE(DIAG)")
    println(io, "  /EMMEANS=TABLES(sequence) COMPARE(sequence) ADJ(LSD)")
    println(io, "  /EMMEANS=TABLES(formulation) COMPARE(formulation) ADJ(LSD)")
    println(io, "  /PRINT=SOLUTION TESTCOV.")
    println(io)

    base = Metida.LMM(@formula(var ~ sequence + period + formulation), dfx;
            random = Metida.VarEffect(Metida.@covstr(formulation | subject), Metida.DIAG))
    Metida.fit!(base; io = IOBuffer())

    for (n, (nm, note, cod, noint)) in enumerate(codings)
        lmm = noint ?
            Metida.LMM(@formula(var ~ 0 + sequence + period + formulation), dfx;
                random = Metida.VarEffect(Metida.@covstr(formulation | subject), Metida.DIAG)) :
            Metida.LMM(@formula(var ~ sequence + period + formulation), dfx;
                random = Metida.VarEffect(Metida.@covstr(formulation | subject), Metida.DIAG),
                contrasts = cod)
        Metida.fit!(lmm; io = IOBuffer())
        cols = designcols(lmm, dfx)
        b    = Metida.coef(lmm); se = Metida.stderror(lmm); dfv = Metida.dof_satter(lmm)
        # T переводит столбцы базовой параметризации в столбцы этой:
        # X_base * T = X, поэтому предсказанный сдвиг -2logREML равен 2log|det T|
        println(io, "* ======== Прогон ", n, ": ", nm, " ==============================.")
        println(io, "* ", note, ".")
        println(io, "* Metida на этой параметризации:")
        println(io, "*   -2logREML = ", Metida.m2logreml(lmm))
        if size(Metida.modelmatrix(lmm), 2) == size(Metida.modelmatrix(base), 2)
            Tm    = Metida.modelmatrix(base) \ Metida.modelmatrix(lmm)
            shift = 2 * log(abs(det(Tm)))
            println(io, "*   |det T| = ", abs(det(Tm)), ", сдвиг 2log|det T| = ", shift)
            println(io, "*   -2logREML базовой параметризации + сдвиг = ",
                    Metida.m2logreml(base) + shift)
        end
        println(io, "*   -2logML   = ", Metida.m2logml(lmm))
        println(io, "*   theta = ", Metida.theta(lmm))
        println(io, "*   ", rpad("коэффициент", 26), rpad("столбец SPSS", 20),
                rpad("оценка", 22), rpad("ст. ошибка", 22), "DF")
        off = length(b) - length(cols)          # 1 со свободным членом, 0 без него
        off == 1 && println(io, "*   ", rpad("(Intercept)", 26), rpad("(свободный член)", 20),
                            rpad(b[1], 22), rpad(se[1], 22), dfv[1])
        for (i, c) in enumerate(cols)
            println(io, "*   ", rpad(c.coefname, 26), rpad(c.name, 20),
                    rpad(b[i+off], 22), rpad(se[i+off], 22), dfv[i+off])
        end
        println(io, "*")
        for c in cols
            println(io, c.expr)
        end
        println(io, "EXECUTE.")
        nms = join([c.name for c in cols], " ")
        for m in ("SATTERTHWAITE",)
            println(io, "ECHO '### CODING=run", n, " RUN=satter DATA=df0'.")
            println(io, "MIXED var BY formulation WITH ", nms)
            println(io, "  /CRITERIA=DFMETHOD(", m, ") CIN(95) MXITER(100) MXSTEP(10) SCORING(1)")
            println(io, "    SINGULAR(0.000000000001) HCONVERGE(0, ABSOLUTE) LCONVERGE(0, ABSOLUTE)")
            println(io, "    PCONVERGE(0.000001, ABSOLUTE)")
            println(io, "  /FIXED=", nms, noint ? " | NOINT SSTYPE(3)" : " | SSTYPE(3)")
            println(io, "  /METHOD=REML")
            println(io, "  /RANDOM=formulation | SUBJECT(subject) COVTYPE(DIAG)")
            println(io, "  /PRINT=", FULLPRINT, ".")
            println(io)
        end
    end
    standalone && print(io, OUTMODIFY)
    String(take!(io))
end

#-------------------------------------------------------------------------------

# Полная печать разумна, пока таблицы обозримы. COVB и LMATRIX растут как
# квадрат числа коэффициентов, поэтому у крупных моделей они снимаются.
printfor(nfx) = nfx <= 20 ? FULLPRINT :
    "DESCRIPTIVES G HISTORY(1) R SOLUTION TESTCOV"

# Сводный файл: один .sps на все разделы Publick API basic tests.
#
# Три требования, из которых собрана эта функция, и все три - из опыта запуска:
#   * SPSS не принимает относительные пути, поэтому путь к каталогу стоит в
#     ОДНОМ месте, в четырех строках GET FILE наверху;
#   * наборы данных открываются один раз, получают имена через DATASET NAME и
#     дальше только активируются DATASET ACTIVATE;
#   * команд должно быть мало. Из 23 моделей разделов различны как команды SPSS
#     только 19 - остальные дают буквально ту же команду (api_refmodel, s1_lmmf
#     и s9_lbad это одна и та же модель: @lmmformula - другая запись той же
#     формулы, а веса неверной длины Metida отбрасывает). Поэтому одинаковые
#     команды выпускаются один раз, а в метке перечислены все модели, которым
#     результат принадлежит. KR, ML и попарные сравнения берутся не для всех
#     моделей, а для выбранных, и каждое - своим этапом, который можно
#     запустить отдельно.
const PLACEHOLDER = "C:\\Metida\\test"

# Модели, для которых стоит снять KR: эталонная, граничная по ро, модель с
# взаимодействием и dof_contain, и несбалансированная.
const KR_MODELS  = ["api_refmodel", "s8_be", "s6_lmmc", "s10_linc"]
const ML_MODELS  = ["api_refmodel", "s8_be"]
const CMP_MODELS = ["api_refmodel", "s6_lmmc", "s8_be"]

function stage(io, n, title, note = "")
    println(io)
    println(io, "* ==================================================================.")
    println(io, "* ЭТАП ", n, ". ", title)
    isempty(note) || for l in split(note, "\n"); println(io, "* ", l); end
    println(io, "* ==================================================================.")
    println(io, "ECHO '### STAGE=", n, " ", title, "'.")
end

function onefile(rows)
    io = IOBuffer()
    byid = Dict(String(r.model_id) => r for r in rows)

    println(io, "* ==================================================================.")
    println(io, "* Metida.jl - SPSS для разделов Publick API basic tests.")
    println(io, "* Собран docs/validation/make_spss.jl --one --write.")
    println(io, "* ==================================================================.")
    println(io, "*")
    println(io, "* 1. ПУТЬ. SPSS не принимает относительные пути, поэтому замените")
    println(io, "*    ", PLACEHOLDER, " на свой каталог Metida.jl/test - он встречается")
    println(io, "*    ровно в четырех строках ниже, одной заменой по файлу.")
    println(io, "*")
    println(io, "* 2. НАБОРЫ открываются один раз и получают имена: df0, df0m, df1,")
    println(io, "*    rds1. Дальше нужный только активируется DATASET ACTIVATE.")
    println(io, "*")
    println(io, "* 3. ЭТАПЫ. Файл разбит на этапы, каждый начинается меткой")
    println(io, "*    ### STAGE=N и запускается отдельно (выделить блок и Run Selection).")
    println(io, "*    Этап 1 - главный: по одной команде на каждую различную модель.")
    println(io, "*    Этапы 2-4 - добавки: KR, ML, попарные сравнения. Этап 5 -")
    println(io, "*    параметризации факторов. Если что-то падает, сообщите номер")
    println(io, "*    этапа и метку ### MODEL=... последней прошедшей команды.")
    println(io, "*")
    println(io, "* 4. МЕТКИ. Перед каждой командой строка")
    println(io, "*      ### MODEL=api_refmodel RUN=satter DATA=df0")
    println(io, "*    Она попадает в вывод отдельным блоком, по ней таблица относится")
    println(io, "*    к модели. В метке может стоять несколько моделей через запятую:")
    println(io, "*    это значит, что команда SPSS у них буквально одна и та же.")
    println(io, "*")
    println(io, "* 5. ВЫГРУЗКА. В конце - OUTPUT MODIFY (печать с запасом знаков) и")
    println(io, "*    закомментированный OUTPUT EXPORT в XLSX и DOC. Там же OMS: если")
    println(io, "*    напечатанных знаков не хватит, он снимает таблицы данными.")
    println(io, "*")
    println(io, "* 6. ПРЕДУПРЕЖДЕНИЯ. Два вида ждем и они не мешают:")
    println(io, "*    «Финальная матрица Гессе не является положительно определенной» -")
    println(io, "*    на моделях, где оценка корреляции выходит на границу (s8_be и")
    println(io, "*    родственные). Metida на тех же данных упирается в ту же границу, так")
    println(io, "*    что это скорее подтверждение, чем беда.")
    println(io, "*    «Уровни повторяющегося эффекта не различаются» БОЛЬШЕ НЕ ДОЛЖНО")
    println(io, "*    быть: субъект повторного эффекта расширен до subject*period.")
    println(io, "*    А вот «Итерации прекращены, сходимость не достигнута» числа")
    println(io, "*    обесценивает: сообщите, после каких меток ### MODEL= это вышло.")
    println(io, "*")
    println(io, "* 7. ПОРЯДОК СТРОК. Столбцы, которых нет в .sav (wts), и столбцы плана")
    println(io, "*    задаются значениями по \$CASENUM, то есть ОПИРАЮТСЯ НА ПОРЯДОК")
    println(io, "*    СТРОК .sav. Этап 0 печатает DISPLAY DICTIONARY и первые 8")
    println(io, "*    наблюдений каждого набора - пришлите их, и я сверю с CSV.")

    # --- этап 0: открыть все ------------------------------------------------
    order  = ["df0", "df0m", "df1", "dfrdsfda"]
    dsname = Dict("df0" => "df0", "df0m" => "df0m", "df1" => "df1", "dfrdsfda" => "rds1")
    plans  = Dict{String,Any}()
    for r in rows
        p = plan(r; runs = [RUN_CORE], bodyonly = true)
        p.status == "unsupported" || (plans[String(r.model_id)] = p)
    end
    used = unique([p.dataset for p in values(plans)])

    stage(io, 0, "Открыть наборы данных и добавить производные столбцы",
          "Каждый набор открывается один раз и получает имя. Производные столбцы\n" *
          "строят сами тесты, в .sav их нет.")
    for ds in order
        ds in used || continue
        dfx, csvpath = DATA[ds]
        println(io)
        println(io, "GET FILE='", PLACEHOLDER, "\\", replace(savpath(csvpath), "/" => "\\"), "'.")
        println(io, "DATASET NAME ", dsname[ds], " WINDOW=FRONT.")
        cl = unique(reduce(vcat, [p.computes for p in values(plans) if p.dataset == ds];
                           init = String[]))
        if !isempty(cl)
            for c in cl; println(io, c); end
            println(io, "EXECUTE.")
        end
        println(io, "ECHO '### DICT=", dsname[ds], "'.")
        println(io, "DISPLAY DICTIONARY.")
        println(io, "LIST VARIABLES=ALL /CASES FROM 1 TO ", min(8, nrow(dfx)), ".")
    end

    # --- этап 1: ядро, по одной команде на различную модель ------------------
    stage(io, 1, "По одной команде на каждую различную модель",
          "DF по Саттертвейту, REML, полная печать, таблицы EMMEANS без COMPARE.\n" *
          "Это главный этап: он покрывает все модели разделов.")
    groups = Dict{Tuple{String,String},Vector{String}}()
    for (mid, p) in plans
        push!(get!(groups, (p.dataset, p.text), String[]), mid)
    end
    # порядок устойчивый: по набору, затем по первой модели группы
    keys_sorted = sort(collect(keys(groups)); by = k -> (findfirst(==(k[1]), order), minimum(groups[k])))
    curds = ""
    for k in keys_sorted
        ds, body = k
        ids = sort(groups[k])
        if ds != curds
            println(io)
            println(io, "DATASET ACTIVATE ", dsname[ds], ".")
            curds = ds
        end
        println(io)
        r = byid[first(ids)]
        println(io, "* ", join(ids, ", "), " - ", r.testset, ".")
        length(ids) > 1 &&
            println(io, "* У этих моделей команда SPSS совпадает буквально.")
        println(io, "* Julia: ", replace(String(r.call), r"\s+" => " "), ".")
        for mid in ids
            vals = VALUES[coalesce.(VALUES.model_id, "") .== mid, :]
            isempty(vals) && continue
            println(io, "* Значения Metida, ", mid, ":")
            for g in groupby(vals, :key)
                println(io, "*   ", rpad(g.key[1], 44), " ",
                        nrow(g) == 1 ? g.value[1] : "[" * join(g.value, ", ") * "]")
            end
        end
        for n in plans[first(ids)].notes; println(io, "* ВНИМАНИЕ: ", n, "."); end
        println(io, "ECHO '### MODEL=", join(ids, ","), " RUN=satter DATA=", ds, "'.")
        print(io, body)
    end

    # --- этапы 2-4: добавки на выбранных моделях -----------------------------
    for (n, title, note, mods, run) in (
        (2, "Kenward-Roger на четырех моделях",
            "Отличия от этапа 1 - это и есть поправка KR: она может менять и\n" *
            "матрицу Phi (столбец «Стд. ошибка»), и знаменательные DF. Сверьте\n" *
            "-2logREML с этапом 1: бывает, что с KR SPSS уходит в не-ПО гессиан\n" *
            "и дальше от оптимума - тогда числа брать нельзя.",
            KR_MODELS, RUN_KR),
        (3, "Максимальное правдоподобие на двух моделях",
            "-2logML - другой критерий: N·log(2pi) вместо (N-p)·log(2pi) и нет\n" *
            "слагаемого log|X'V^-1 X|. У Metida это m2logml, и внешнего эталона\n" *
            "у него нет ни одного.",
            ML_MODELS, RUN_ML),
        (4, "Попарные сравнения по двухуровневым факторам",
            "Только двухуровневые: COMPARE по фактору с четырьмя уровнями\n" *
            "(period) роняет SPSS 28 внутренней ошибкой, тогда как те же средние\n" *
            "без COMPARE на этапе 1 считаются. Для БЭ существенно сравнение по\n" *
            "formulation, и он двухуровневый.",
            CMP_MODELS, RUN_CMP))
        stage(io, n, title, note)
        curds = ""
        for mid in mods
            haskey(plans, mid) || continue
            r  = byid[mid]
            pp = plan(r; runs = [run], bodyonly = true)
            isempty(strip(pp.text)) && continue
            if pp.dataset != curds
                println(io)
                println(io, "DATASET ACTIVATE ", dsname[pp.dataset], ".")
                curds = pp.dataset
            end
            println(io)
            println(io, "* ", mid, " - ", r.testset, ".")
            println(io, "ECHO '### MODEL=", mid, " RUN=", run.tag, " DATA=", pp.dataset, "'.")
            print(io, pp.text)
        end
    end

    # --- этап 5: параметризации ---------------------------------------------
    stage(io, 5, "Параметризация факторов на df0",
          "Пять записей одной и той же модели. У MIXED нет подкоманды /CONTRAST,\n" *
          "поэтому столбцы плана выписаны командами COMPUTE по матрице контрастов\n" *
          "StatsModels: X совпадает с Metida буквально, и сравним каждый\n" *
          "коэффициент, а не только -2logREML и F.")
    println(io, "DATASET ACTIVATE df0.")
    print(io, codingfile(; standalone = false))

    print(io, OUTMODIFY)
    println(io)
    println(io, "* --- OMS: снять таблицы ДАННЫМИ, а не печатью ---------------------.")
    println(io, "* Печать ограничена числом знаков, OMS пишет значения как они есть.")
    println(io, "* Если точности напечатанного не хватит, оберните этап 1 в эти две")
    println(io, "* команды: первую поставить ПЕРЕД ним, вторую - ПОСЛЕ.")
    println(io, "* OMS /SELECT TABLES /IF COMMANDS=['Mixed']")
    println(io, "*   /DESTINATION FORMAT=XLSX")
    println(io, "*   OUTFILE='", PLACEHOLDER, "\\metida_oms.xlsx'.")
    println(io, "* OMSEND.")
    println(io)
    println(io, "* --- Выгрузка: раскомментируйте одну строку и поправьте путь -----.")
    println(io, "* OUTPUT EXPORT /CONTENTS EXPORT=ALL")
    println(io, "*   /XLSX DOCUMENTFILE='", PLACEHOLDER, "\\metida_api_spss.xlsx'")
    println(io, "*   OPERATION=CREATEFILE.")
    println(io, "* OUTPUT EXPORT /CONTENTS EXPORT=ALL")
    println(io, "*   /DOC DOCUMENTFILE='", PLACEHOLDER, "\\metida_api_spss.doc'.")
    String(take!(io))
end

#-------------------------------------------------------------------------------
# отдельный прогон: эталоны для lsmeans
#-------------------------------------------------------------------------------
#
# Главный прогон (api_all.sps) снял предельные средние только ГЛАВНЫХ эффектов
# и только на моделях без ковариат - 24 эталона api_refmodel.lsmean*. Правило
# построения L состоит из трех частей, и внешне подтверждена одна:
#
#   подтверждено   прочий категориальный фактор -> средние столбцов контрастов
#   НЕ подтверждено терм взаимодействия -> произведение весов компонент
#   НЕ подтверждено непрерывная ковариата -> выборочное среднее x̄
#
# Плюс два вопроса, на которые отвечает только внешний пакет:
#
#   * комбинация уровней, которой в данных НЕТ. У модели только с главными
#     эффектами такая ячейка ОЦЕНИМА: L лежит в строчном пространстве X, и
#     Metida выдает число (api_refmodel, 8 ячеек из 16 с нулем наблюдений).
#     Проверка на оценимость их не ловит - она и не должна. Вопрос в том, что
#     делает SPSS: печатает, помечает сноской или прячет. От ответа зависит,
#     нужен ли в таблице lsmeans столбец с числом наблюдений.
#   * явное значение ковариаты - будущий аргумент at. В SPSS это WITH(var2=5).
#     Заодно WITH(var2=4.655) должно совпасть с умолчанием до последнего знака:
#     это и есть внешняя проверка, что умолчание - именно x̄.
#
# Числа Metida берутся из test/references/lsmeans_probe.csv (REFDIR), его пишет
# docs/validation/lsmeans_probe.jl - там же лежит само правило.

const LSMPROBE = let f = joinpath(ValidationPaths.REFDIR, "lsmeans_probe.csv")
    isfile(f) ? CSV.read(f, DataFrame) : nothing
end
const LSMFIT = let f = joinpath(ValidationPaths.REFDIR, "lsmeans_fit.csv")
    isfile(f) ? CSV.read(f, DataFrame) : nothing
end

# Этапы прогона. Каждый - одна команда MIXED, чтобы падение SPSS било по
# одному этапу, а не по файлу: TABLES по взаимодействию и по тройному
# взаимодействию раньше не запускались ни разу, а COMPARE по четырехуровневому
# period роняет SPSS 28 внутренней ошибкой - его здесь нет и быть не может.
const LSMSTAGES = [
    (n = 1, id = "s6_lmmc", title = "Главные эффекты модели с взаимодействием",
     note = "Фактор интереса на своем уровне, другой фактор - средними столбцов\n" *
            "контрастов. То же правило, что уже подтверждено на api_refmodel, но\n" *
            "теперь в модели есть терм period*formulation, и в L он дает\n" *
            "произведение весов. Это первая проверка части правила про\n" *
            "взаимодействие.",
     emm = ["TABLES(formulation) COMPARE(formulation) ADJ(LSD)",
            "TABLES(period)"]),
    (n = 2, id = "s6_lmmc", title = "Ячейки взаимодействия period*formulation",
     note = "Восемь ячеек. Здесь правило произведения весов проверяется прямо:\n" *
            "оба фактора заданы, и L - это ровно один столбец каждого терма.\n" *
            "COMPARE нет: по period он роняет SPSS.",
     emm = ["TABLES(period*formulation)"]),
    (n = 3, id = "lsm_cov", title = "Ковариата главным эффектом",
     note = "Первая модель с непрерывным столбцом. Две таблицы по formulation:\n" *
            "одна с умолчанием, вторая с WITH(var2=4.655). Если правило «в\n" *
            "среднее» верно, они совпадут ЦЕЛИКОМ - и среднее, и стандартная\n" *
            "ошибка, и DF.",
     emm = ["TABLES(formulation) COMPARE(formulation) ADJ(LSD)",
            "TABLES(formulation) WITH(var2=4.655)",
            "TABLES(sequence) COMPARE(sequence) ADJ(LSD)",
            "TABLES(period)"]),
    (n = 4, id = "lsm_covint", title = "Фактор, умноженный на ковариату",
     note = "Терм formulation*var2: в L он дает x̄ в столбце уровня фактора, а не\n" *
            "ноль. WITH(var2=5) показывает, как сдвигается среднее при другом\n" *
            "значении ковариаты - это эталон будущего аргумента at.",
     emm = ["TABLES(formulation) COMPARE(formulation) ADJ(LSD)",
            "TABLES(formulation) WITH(var2=5) COMPARE(formulation) ADJ(LSD)"]),
    (n = 5, id = "api_refmodel", title = "Ячейки, которых в данных нет",
     note = "16 комбинаций sequence*period*formulation на модели только с\n" *
            "главными эффектами. В данных есть 8, остальные 8 пустые, и все 16\n" *
            "ОЦЕНИМЫ. Главное здесь не числа, а поведение: печатает ли SPSS\n" *
            "пустые ячейки и помечает ли их.",
     emm = ["TABLES(sequence*period*formulation)"]),
]

# Какие строки lsmeans_probe.csv относятся к этому этапу. Берутся не все строки
# модели, а ровно те, что команда этапа и напечатает: иначе в шапке стоят числа,
# которых в выводе нет, и сверять приходится вслепую.
#   TABLES(a*b)      -> средние, у которых заданы ровно a и b
#   WITH(var2=5)     -> те же, но со значением ковариаты 5
#   COMPARE(f)       -> разность по f
factorset(s) = Set(String(split(p, "=")[1]) for p in split(s, ","))
atnum(s) = begin
    s = strip(String(s))
    isempty(s) ? nothing : tryparse(Float64, String(split(s, "=")[end]))
end
atsame(a, b) = (a === nothing && b === nothing) ||
               (a !== nothing && b !== nothing && isapprox(a, b; atol = 1e-9))

function lsmrows(id, emm)
    LSMPROBE === nothing && return LSMPROBE
    want = Tuple{Set{String},Union{Nothing,Float64}}[]
    diffs = Tuple{String,Union{Nothing,Float64}}[]
    for line in emm
        m = match(r"TABLES\(([^)]*)\)", line)
        m === nothing && continue
        fs = Set(String.(strip.(split(m.captures[1], "*"))))
        w  = match(r"WITH\(([^)]*)\)", line)
        at = w === nothing ? nothing : atnum(w.captures[1])
        push!(want, (fs, at))
        c = match(r"COMPARE\(([^)]*)\)", line)
        c === nothing || push!(diffs, (String(strip(c.captures[1])), at))
    end
    rows = LSMPROBE[string.(LSMPROBE.model_id) .== id, :]
    sel = [r for r in eachrow(rows) if
           (r.kind == "mean" &&
            any(w -> w[1] == factorset(r.factors) && atsame(w[2], atnum(coalesce(r.at, ""))),
                want)) ||
           (r.kind == "diff" &&
            any(d -> startswith(r.factors, d[1] * "=") &&
                     atsame(d[2], atnum(coalesce(r.at, ""))), diffs))]
    sel
end

function lsmvalues(io, id, emm)
    LSMPROBE === nothing && return
    if LSMFIT !== nothing
        fr = LSMFIT[string.(LSMFIT.model_id) .== id, :]
        if !isempty(fr)
            println(io, "* -2logREML Metida: ", fr.m2logreml[1], "   theta: ", fr.theta[1])
            println(io, "* коэффициенты Metida: ", fr.coefnames[1])
        end
    end
    sel = lsmrows(id, emm)
    isempty(sel) && return
    println(io, "* Предельные средние Metida (test/references/lsmeans_probe.csv):")
    println(io, "*   ", rpad("что", 30), rpad("ковариата", 12), rpad("среднее", 12),
            rpad("ст.ошибка", 12), rpad("DF", 10), "набл.")
    for r in sel
        println(io, "*   ", rpad(r.factors, 30), rpad(String(coalesce(r.at, "")), 12),
                rpad(round(r.estimate; digits = 6), 12),
                rpad(round(r.se; digits = 6), 12),
                rpad(round(r.df; digits = 4), 10),
                r.kind == "diff" ? "разность" :
                    (r.nobs == 0 ? "НЕТ НАБЛЮДЕНИЙ" : string(r.nobs)))
    end
end

function lsmfile()
    io   = IOBuffer()
    byid = Dict(String(r.model_id) => r for r in eachrow(MODELS))

    println(io, "* ==================================================================.")
    println(io, "* Metida.jl - эталоны для lsmeans: взаимодействие, ковариата, пустые")
    println(io, "* ячейки. Собран docs/validation/make_spss.jl --lsm --write.")
    println(io, "* ==================================================================.")
    println(io, "*")
    println(io, "* 1. ПУТЬ. Замените ", PLACEHOLDER, " на свой каталог")
    println(io, "*    Metida.jl/test - он встречается в ДВУХ строках: GET FILE на")
    println(io, "*    этапе 0 и OMS на этапе 6.")
    println(io, "*")
    println(io, "* 2. ЭТАПОВ ШЕСТЬ, в каждом ОДНА команда MIXED. Запускать по одному")
    println(io, "*    (выделить блок, Run Selection) - тогда падение одного этапа не")
    println(io, "*    уносит остальные. Этапы 2 и 5 раньше не запускались ни разу:")
    println(io, "*    это таблицы по взаимодействию, и именно они под вопросом.")
    println(io, "*")
    println(io, "* 3. ЧЕГО В ФАЙЛЕ НЕТ И ПОЧЕМУ. COMPARE по period: четыре уровня,")
    println(io, "*    SPSS 28 отвечает внутренней ошибкой - это уже проверено, не")
    println(io, "*    добавляйте. Попарные сравнения есть только по двухуровневым")
    println(io, "*    факторам (formulation, sequence).")
    println(io, "*")
    println(io, "* 4. ТОЧНОСТЬ. Прошлый прогон напечатал средние с ТРЕМЯ знаками, а")
    println(io, "*    сверять их надо до 1e-6. Поэтому этап 6 прогоняет те же пять")
    println(io, "*    команд под OMS: он пишет таблицы ЗНАЧЕНИЯМИ в xlsx, без")
    println(io, "*    округления печати. Печать этапов 1-5 все равно остается в")
    println(io, "*    выводе, так что присылайте и Word, и этот xlsx.")
    println(io, "*")
    println(io, "* 5. МЕТКИ. Перед каждой командой строка ### MODEL=... RUN=lsm, по")
    println(io, "*    ней таблица относится к модели. В шапке каждого этапа - числа")
    println(io, "*    Metida, с которыми сверяется вывод.")
    println(io, "*")
    println(io, "* 6. ПРЕДУПРЕЖДЕНИЯ. Ждем и не мешают: «Финальная матрица Гессе не")
    println(io, "*    является положительно определенной» на моделях с оценкой")
    println(io, "*    корреляции на границе. А «Итерации прекращены, сходимость не")
    println(io, "*    достигнута» числа обесценивает - сообщите, на каком этапе.")

    dfx, csvpath = DATA["df0"]
    stage(io, 0, "Открыть df0 и добавить производный столбец",
          "nosubj = 1 - один блок на всю выборку, в .sav его нет.")
    println(io)
    println(io, "GET FILE='", PLACEHOLDER, "\\", replace(savpath(csvpath), "/" => "\\"), "'.")
    println(io, "DATASET NAME df0 WINDOW=FRONT.")
    println(io, split(DERIVED["nosubj"], "\n")[1])
    println(io, split(DERIVED["nosubj"], "\n")[2])
    println(io, "EXECUTE.")
    println(io, "ECHO '### DICT=df0'.")
    println(io, "DISPLAY DICTIONARY.")
    println(io, "LIST VARIABLES=ALL /CASES FROM 1 TO 8.")

    for st in LSMSTAGES
        row = byid[st.id]
        stage(io, st.n, st.title, st.note)
        println(io)
        println(io, "* Julia: ", replace(String(row.call), r"\s+" => " "), ".")
        lsmvalues(io, st.id, st.emm)
        println(io, "DATASET ACTIVATE df0.")
        println(io, "ECHO '### MODEL=", st.id, " RUN=lsm", st.n, " DATA=df0'.")
        p = plan(row; bodyonly = true,
                 runs = [(df = "SATTERTHWAITE", emm = st.emm, method = "REML",
                          full = true, tag = "lsm" * string(st.n))])
        print(io, p.text)
        for n in p.notes; println(io, "* ВНИМАНИЕ: ", n, "."); end
    end

    stage(io, 6, "Те же команды под OMS - значения вместо печати",
          "OMS снимает таблицы данными, без округления печати: три знака прошлого\n" *
          "прогона недостаточны для допуска 1e-6. Печать не отключена\n" *
          "(VIEWER=YES), так что вывод этапов 1-5 остается. Этот этап надо\n" *
          "запускать ЦЕЛИКОМ: OMS открывается первой командой и закрывается\n" *
          "OMSEND в конце, иначе файл останется недописанным.")
    println(io)
    println(io, "OMS /SELECT TABLES /IF COMMANDS=['Mixed']")
    println(io, "  /DESTINATION FORMAT=XLSX VIEWER=YES")
    println(io, "  OUTFILE='", PLACEHOLDER, "\\metida_lsmeans_oms.xlsx'.")
    for st in LSMSTAGES
        row = byid[st.id]
        println(io)
        println(io, "ECHO '### MODEL=", st.id, " RUN=oms", st.n, " DATA=df0'.")
        p = plan(row; bodyonly = true,
                 runs = [(df = "SATTERTHWAITE", emm = st.emm, method = "REML",
                          full = false, tag = "oms" * string(st.n))])
        print(io, p.text)
    end
    println(io)
    println(io, "OMSEND.")

    println(io)
    println(io, "* --- Выгрузка печати: раскомментируйте и поправьте путь -----------.")
    println(io, "* OUTPUT EXPORT /CONTENTS EXPORT=ALL")
    println(io, "*   /DOC DOCUMENTFILE='", PLACEHOLDER, "\\metida_lsmeans_spss.doc'.")
    String(take!(io))
end

const APIMODELS = [row for row in eachrow(MODELS)
                   if startswith(String(row.testset_path === missing ? "" : row.testset_path),
                                 "Publick API basic tests") &&
                      String(row.purpose) ∉ ("error", "show")]

# Модель, ставшая unsupported, не должна оставлять на диске файл от прошлого
# прогона: INDEX.md его уже не перечисляет, а синтаксис внутри может быть
# невалидным. Поэтому перед записью каталог подчищается от .sps, которых в
# этом прогоне нет. Сводный api_all.sps и df0_coding.sps сохраняются.
# SPSS определяет кодировку файла синтаксиса по метке порядка байтов: без нее
# UTF-8 читается как локальная кодировка и русские комментарии превращаются в
# мусор. Поэтому все .sps пишутся с BOM.
const BOM = "\ufeff"
writesps(path, text) = write(path, BOM * text)

function sweep(dir, keep)
    isdir(dir) || return
    k = Set(string.(keep) .* ".sps")
    push!(k, "api_all.sps", "df0_coding.sps", "lsmeans_run.sps")
    for f in readdir(dir)
        endswith(f, ".sps") && f ∉ k && rm(joinpath(dir, f))
    end
end

plans = Any[]
for row in eachrow(MODELS)
    String(row.purpose) in ("error", "show") && continue
    push!(plans, plan(row))
end

apiplans = [plan(row; full = true) for row in APIMODELS]

if "--lsm" in ARGS
    txt = lsmfile()
    if "--write" in ARGS
        f = joinpath(R, "spss", "lsmeans_run.sps"); mkpath(dirname(f))
        writesps(f, txt)
        println("записано: ", f, "  строк: ", count(==('\n'), txt),
                "  команд MIXED: ", count(i -> true, eachmatch(r"^MIXED "m, txt)),
                "  EMMEANS: ", count(i -> true, eachmatch(r"/EMMEANS="m, txt)))
    else
        print(txt)
    end
    exit(0)
end

if "--one" in ARGS
    txt = onefile(APIMODELS)
    if "--write" in ARGS
        f = joinpath(R, "spss", "api_all.sps"); mkpath(dirname(f))
        writesps(f, txt)
        println("записано: ", f, "  строк: ", count(==('\n'), txt),
                "  команд MIXED: ", count(i -> true, eachmatch(r"^MIXED "m, txt)),
                "  меток ECHO: ", count(i -> true, eachmatch(r"^ECHO '###"m, txt)))
    else
        print(txt)
    end
    exit(0)
end

if "--api" in ARGS
    if "--write" in ARGS
        dir = joinpath(R, "spss", "api"); mkpath(dir)
        sweep(dir, [p.id for p in apiplans if p.status != "unsupported"])
        for p in apiplans
            p.status == "unsupported" && continue
            writesps(joinpath(dir, p.id * ".sps"), p.text)
        end
        writesps(joinpath(dir, "df0_coding.sps"), codingfile())
        open(joinpath(dir, "INDEX.md"), "w") do io
            println(io, "# SPSS для разделов «Publick API basic tests»\n")
            println(io, "Собран `julia --project=docs docs/validation/make_spss.jl --api --write`.")
            println(io, "В отличие от `../spss/*.sps` (основной набор, режим `--write`), где команда минимальна и отвечает")
            println(io, "ровно тем эталонам, что уже есть в `values.csv`, здесь вывод взят с")
            println(io, "запасом: каждая модель прогоняется дважды, с DF по Саттертвейту и по")
            println(io, "Кенворду-Роджеру, с `/PRINT=", FULLPRINT, "`")
            println(io, "и с таблицами `/EMMEANS` по каждому фактору, включая попарные")
            println(io, "сравнения `COMPARE`. Это те числа, из которых потом берутся эталоны")
            println(io, "для `lsmeans`, для KR и для `W`.\n")
            println(io, "Отдельно `df0_coding.sps` - та же эталонная модель в пяти")
            println(io, "параметризациях факторов; в прогонах 1-4 столбцы плана построены")
            println(io, "командами COMPUTE по матрице контрастов StatsModels, поэтому `X`")
            println(io, "совпадает с Metida буквально и сравним каждый коэффициент. В шапке")
            println(io, "каждого прогона уже напечатаны оценки, стандартные ошибки и DF,")
            println(io, "которые дает Metida.\n")
            println(io, "| Модель | Статус | Файл | Раздел | Замечание |")
            println(io, "|---|---|---|---|---|")
            ord = Dict("ready" => 1, "check" => 2, "unsupported" => 3)
            byid = Dict(String(r.model_id) => String(r.testset) for r in APIMODELS)
            for p in sort(apiplans, by = x -> (ord[x.status], x.id))
                println(io, "| `", p.id, "` | ", p.status, " | ",
                        p.status == "unsupported" ? "-" : "`" * p.id * ".sps`", " | ",
                        get(byid, p.id, ""), " | ",
                        isempty(p.notes) ? "" : join(p.notes, "; "), " |")
            end
            println(io, "| - | ready | `df0_coding.sps` | параметризация факторов | |")
        end
        println("записано: ", dir, "  файлов: ",
                count(p -> p.status != "unsupported", apiplans) + 1)
    end
    for st in ("ready", "check", "unsupported")
        sel = filter(p -> p.status == st, apiplans)
        println("\nAPI ", uppercase(st), ": ", length(sel))
        for p in sel
            println("  ", rpad(p.id, 24), isempty(p.notes) ? "" : join(p.notes, "; "))
        end
    end
    exit(0)
end

if "--write" in ARGS
    dir = joinpath(R, "spss"); mkpath(dir)
    sweep(dir, [p.id for p in plans if p.status != "unsupported"])
    for p in plans
        p.status == "unsupported" && continue
        writesps(joinpath(dir, p.id * ".sps"), p.text)
    end
    open(joinpath(dir, "INDEX.md"), "w") do io
        println(io, "# Синтаксис SPSS для моделей из тестов\n")
        println(io, "Собран `docs/validation/make_spss.jl` из `test/references/models.csv` и")
        println(io, "`effects.csv`. По файлу на модель; в шапке каждого - ее значения")
        println(io, "Metida из `values.csv`, чтобы вывод SPSS сравнивался сразу.\n")
        println(io, "| Модель | Статус | Файл | Замечание |")
        println(io, "|---|---|---|---|")
        ord = Dict("ready" => 1, "check" => 2, "unsupported" => 3)
        for p in sort(plans, by = x -> (ord[x.status], x.id))
            println(io, "| `", p.id, "` | ", p.status, " | ",
                    p.status == "unsupported" ? "-" : "`" * p.id * ".sps`", " | ",
                    isempty(p.notes) ? "" : join(p.notes, "; "), " |")
        end
    end
    println("записано: ", dir, "  файлов: ", count(p -> p.status != "unsupported", plans))
end

for st in ("ready", "check", "unsupported")
    sel = filter(p -> p.status == st, plans)
    println("\n", uppercase(st), ": ", length(sel))
    for p in sel
        println("  ", rpad(p.id, 40), isempty(p.notes) ? "" : join(p.notes, "; "))
    end
end
