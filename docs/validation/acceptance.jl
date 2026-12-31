################################################################################
#                      ПРИЁМКА ВАЛИДАЦИОННОГО ОТЧЁТА
#
# Файл загружается первым и отдельным чанком. Он определяет запись сравнений и
# вердикт, и должен попасть в область видимости даже если пакет, нужный только
# для отображения таблиц, отсутствует в активном окружении: Weave прерывает
# чанк на первом упавшем выражении и переходит к следующему, поэтому отсутствие
# такого пакета стоит отчёту таблиц, а не записи о том, что он сравнил.
#
# Чем это отличается от приёмки MetidaNCA. Там каждое сравнение делает и
# записывает сам отчёт. Здесь большая часть сравнений записана до него: каждая
# проверка test.jl пишет строку в журнал testlog.csv — секция,
# функция, ключ словаря, ожидаемое, полученное, разность, допуск, источник
# эталона, род утверждения, статус. Прогон кладёт свежую копию в OUTDIR, и
# отчёт этот журнал оттуда ЧИТАЕТ, а записывает сам
# только то, чего в журнале нет: результат прогона пакета и три категории
# валидации, каждая со своим числом проверок.
#
# Поэтому вердикт складывается из трёх источников, и ни один не подменяет
# другой:
#
#   1. журнал проверок API текущего прогона, каждая со своим статусом;
#   2. собственные записи отчёта — прогон пакета и категории валидации;
#   3. перечень обязательных разделов: раздел, чей чанк упал, не пишет ничего,
#      и без этой проверки пропал бы молча.
################################################################################

using CSV, DataFrames, Test, Printf

# Пути — единый модуль ValidationPaths: словарь эталонов живёт в REFDIR, журнал
# проверок и TSV-приёмки отчёт кладёт в OUTDIR. Модуль подключается с защитой от
# повторного include: Weave и внешняя проверка вердикта грузят этот файл в один
# модуль, и повторная загрузка сделала бы видимой старую копию констант.
if !isdefined(@__MODULE__, :ValidationPaths)
    include(joinpath(@__DIR__, "paths.jl"))
end
using .ValidationPaths

const ACC_REFDIR = ValidationPaths.REFDIR

# Критерий одного сравнения:
#
#     |x − x_ref| ≤ rtol · |x_ref| + atol
#
# Допуск НЕ один на весь отчёт, и это не упущение. У каждой величины он свой и
# приходит оттуда же, откуда эталон: в словаре допуск лежит в колонках `atol` и
# `rtol` рядом со значением, у категорий валидации он объявлен в их заголовках
# (1e-6 к значению SPSS для -2logREML, 1e-4 к MixedModels.jl, половина
# последнего знака к опубликованной таблице). Единый допуск на всё либо
# завысил бы требование там, где эталон напечатан с шестью знаками, либо
# занизил бы там, где сравнение идёт с замкнутой формой. Значения ниже
# применяются только когда сценарий не назвал своего.
const ACCEPT_RTOL = 0.0
const ACCEPT_ATOL = 1.0E-6

# Разделы, которые обязаны отчитаться. Раздел, чей чанк упал, не оставляет ни
# одной записи, и его таблица просто исчезает из документа — без этого перечня
# исчезновение ничем себя не выдаёт.
const ACC_REQUIRED = ["API-JOURNAL", "PKG-TEST", "VAL-INIT", "VAL-MM", "VAL-BE",
                      "VAL-SPSS", "CONCLUSION"]
const ACC_COUNT_EXEMPT = Set(["PKG-TEST", "CONCLUSION"])

################################################################################
#                                  запись
################################################################################

struct AccRow
    scenario::String
    kind::String            # "comparison" | "outcome"
    quantity::String
    variant::String
    value::Float64
    reference::Float64
    difference::Float64
    relerr::Float64
    limit::Float64
    atol::Float64
    rtol::Float64
    evidence::String        # "external" | "analytic" | "internal" | "outcome"
    what::String
    status::String
end

const ACCEPTANCE = AccRow[]

"""
    acceptance_record(scenario, quantity, variant, value, reference; atol, rtol, evidence)

Записать одно сравнение и вернуть `"PASS"` или `"FAIL"`.
"""
function acceptance_record(scenario, quantity, variant, value, reference;
                           atol = ACCEPT_ATOL, rtol = ACCEPT_RTOL,
                           evidence = "external")
    v, r = float(value), float(reference)
    d    = abs(v - r)
    lim  = rtol * abs(r) + atol
    ok   = isfinite(d) && d <= lim
    push!(ACCEPTANCE, AccRow(string(scenario), "comparison", string(quantity),
          string(variant), v, r, d, iszero(r) ? NaN : d / abs(r), lim, atol, rtol,
          string(evidence), "", ok ? "PASS" : "FAIL"))
    ok ? "PASS" : "FAIL"
end

"""
    acceptance_mark(scenario, ok, what)

Записать исход, который не является сравнением с числом: результат прогона,
выполнение свойства, факт того, что раздел отчитался.
"""
function acceptance_mark(scenario, ok::Bool, what; evidence = "outcome")
    push!(ACCEPTANCE, AccRow(string(scenario), "outcome", "", "", NaN, NaN, NaN,
          NaN, NaN, NaN, NaN, string(evidence), string(what), ok ? "PASS" : "FAIL"))
    ok
end

acc_rows(scenario) = filter(r -> r.scenario == string(scenario), ACCEPTANCE)

"""
    acceptance_note(scenario)

Строка под таблицу раздела: сколько сравнений сделано и сколько не прошло.
"""
function acceptance_note(scenario)
    rs = acc_rows(scenario)
    isempty(rs) && return "Scenario $(scenario) did not report."
    cmp  = count(r -> r.kind == "comparison", rs)
    bad  = count(r -> r.status == "FAIL", rs)
    out  = filter(r -> r.kind == "outcome", rs)
    s = "Comparisons: $(cmp). Recorded outcomes: $(length(out)). Failed: $(bad)."
    for r in out
        s *= "\n\n" * r.status * ": " * r.what
    end
    s
end

################################################################################
#                      тестсет, который считает, а не падает
################################################################################
# Категории валидации уже утверждают всё сами, своими `@test`. Отчёту нужны не
# новые сравнения, а исход: сколько проверок прошло и какие нет. Обычный
# тестсет на первом же падении бросает исключение, Weave проглатывает его, и
# раздел исчезает. Этот тип считает и записывает исход, а вложенные в него
# штатные тестсеты отдают свои результаты наверх, как они это и делают, когда
# у них есть родитель.

mutable struct AccTestSet <: Test.AbstractTestSet
    description::String
    scenario::String
    toplevel::Bool
    pass::Int
    fail::Int
    err::Int
    broken::Int
    failures::Vector{String}
end

# `@testset` без явного типа наследует тип объемлющего тестсета, поэтому каждый
# вложенный тестсет включаемого файла приходит сюда тоже. Своей строки в сводке
# он не получает: иначе сводка из перечня разделов отчёта превратилась бы в
# перечень внутренних тестсетов. Он берёт имя раздела у родителя и отдаёт ему
# свои счётчики. Родитель на момент вызова конструктора уже в стеке — макрос
# сначала создаёт тестсет, потом кладёт его.
function AccTestSet(desc::AbstractString; scenario = nothing)
    if isnothing(scenario)
        p = Test.get_testset_depth() > 0 ? Test.get_testset() : nothing
        isa(p, AccTestSet) ?
            AccTestSet(string(desc), p.scenario, false, 0, 0, 0, 0, String[]) :
            AccTestSet(string(desc), string(desc), true, 0, 0, 0, 0, String[])
    else
        AccTestSet(string(desc), string(scenario), true, 0, 0, 0, 0, String[])
    end
end

_accbrief(t) = first(split(replace(sprint(show, t), r"\s+" => " "), " Stacktrace"))

Test.record(ts::AccTestSet, t::Test.Pass)   = (ts.pass   += 1; t)
Test.record(ts::AccTestSet, t::Test.Broken) = (ts.broken += 1; t)
Test.record(ts::AccTestSet, t::Test.Fail)   =
    (ts.fail += 1; length(ts.failures) < 50 && push!(ts.failures, _accbrief(t)); t)
Test.record(ts::AccTestSet, t::Test.Error)  =
    (ts.err  += 1; length(ts.failures) < 50 && push!(ts.failures, _accbrief(t)); t)

# Вложенный тестсет приходит сюда целиком, когда заканчивается. Свой тип несёт
# готовые счётчики; штатный приходится разбирать рекурсивно, потому что
# вложение произвольной глубины.
function Test.record(ts::AccTestSet, child::AccTestSet)
    ts.pass += child.pass; ts.fail += child.fail
    ts.err  += child.err;  ts.broken += child.broken
    for f in child.failures; length(ts.failures) < 50 && push!(ts.failures, f); end
    child
end

function Test.record(ts::AccTestSet, child::Test.AbstractTestSet)
    _accwalk!(ts, child)
    child
end

function _accwalk!(ts::AccTestSet, child::Test.AbstractTestSet)
    isa(child, AccTestSet) && return Test.record(ts, child)
    hasproperty(child, :results) || return ts
    for r in child.results
        if isa(r, Test.Pass);        ts.pass   += 1
        elseif isa(r, Test.Broken);  ts.broken += 1
        elseif isa(r, Test.Fail);    ts.fail   += 1
            length(ts.failures) < 50 && push!(ts.failures, _accbrief(r))
        elseif isa(r, Test.Error);   ts.err    += 1
            length(ts.failures) < 50 && push!(ts.failures, _accbrief(r))
        elseif isa(r, Test.AbstractTestSet); _accwalk!(ts, r)
        end
    end
    # Штатный тестсет держит прошедшие проверки счётчиком, а не списком, когда
    # их много: без этого `pass` вышел бы нулевым на всей категории.
    isa(child, Test.DefaultTestSet) && hasproperty(child, :n_passed) &&
        (ts.pass += child.n_passed)
    ts
end

function Test.finish(ts::AccTestSet)
    if ts.toplevel
        acceptance_mark(ts.scenario, ts.fail == 0 && ts.err == 0,
            @sprintf("%s: %d passed, %d failed, %d errored, %d broken",
                     ts.description, ts.pass, ts.fail, ts.err, ts.broken))
        for f in ts.failures
            acceptance_mark(ts.scenario, false, "failed: " * f)
        end
    end
    Test.get_testset_depth() > 0 && Test.record(Test.get_testset(), ts)
    ts
end

"""
    acceptance_run(scenario, description) do ... end

Выполнить блок под счётным тестсетом. Исключение, вылетевшее из блока, тоже
записывается исходом: прерванный прогон — это не отсутствие результата.
"""
function acceptance_run(f, scenario, description)
    try
        Test.@testset AccTestSet scenario=string(scenario) "$description" begin
            f()
        end
    catch err
        acceptance_mark(scenario, false, "$description: run aborted — " *
            first(split(sprint(showerror, err), "\n")))
    end
    nothing
end

################################################################################
#                       журнал проверок API и словарь
################################################################################

const _ACC_CACHE = Dict{String,DataFrame}()

function _acc_csv(path)
    haskey(_ACC_CACHE, path) && return _ACC_CACHE[path]
    _ACC_CACHE[path] = CSV.read(path, DataFrame)
end

"""
    journal()

Журнал проверок `test.jl`: по строке на проверку. Отчёт читает свежую копию из
OUTDIR — её прогон пакета кладёт рядом с артефактами отчёта.
"""
journal() = _acc_csv(outpath("testlog.csv"))

"""
    acceptance_reset!()

Очистить записи приёмки и кэш CSV. Нужна внешней проверке вердикта: она грузит
этот файл после прогона отчёта и должна начинать с чистого журнала ACCEPTANCE.
"""
acceptance_reset!() = (empty!(ACCEPTANCE); empty!(_ACC_CACHE); nothing)

"""
    dictionary()

Словарь эталонов: по строке на (ключ, индекс).
"""
dictionary() = _acc_csv(joinpath(ACC_REFDIR, "values.csv"))

models_csv()  = _acc_csv(joinpath(ACC_REFDIR, "models.csv"))
effects_csv() = _acc_csv(joinpath(ACC_REFDIR, "effects.csv"))

_s(x) = ismissing(x) ? "" : string(x)

# Род утверждения: что именно проверка устанавливает. Собственные значения пакета
# и внешние эталоны стоят в журнале рядом, и без этой таблицы отчёт выглядел бы
# так, будто все проверки имеют одинаковое доказательное значение.
const ACC_ORIGIN = [
 ("своё",      "metida",   "A dictionary reference that is the package's own value, carried forward. Establishes that the behaviour has not changed and **nothing more**."),
 ("внешнее",   "spss",     "A dictionary reference taken from IBM SPSS Statistics 28: agreement with an independent implementation."),
 ("вычислено", "relation", "A relation between two quantities computed in the same run: `aic = -2logml + 2p`, the ordering of two intervals, two routes to one number. No stored constant, so nothing can go stale."),
 ("свойство",  "property", "A claim with nothing to compare against: `isposdef`, symmetry, rank, a row count, a flag for non-estimability."),
 ("поведение", "nowarn",   "The call completes with no error and no warning."),
 ("поведение", "warn",     "The call emits a warning containing a given text."),
 ("поведение", "throws",   "The call throws an exception of a given type."),
]

"""
    journal_origin_table()

Журнал по роду утверждения: сколько записей и что каждый род устанавливает.
"""
function journal_origin_table()
    j = journal()
    df = DataFrame("Kind" => String[], "Source" => String[], "Records" => Int[],
                   "What it establishes" => String[])
    for (origin, source, meaning) in ACC_ORIGIN
        n = count(i -> _s(j.origin[i]) == origin && _s(j.source[i]) == source, 1:nrow(j))
        n == 0 && continue
        push!(df, (origin, source, n, meaning))
    end
    push!(df, ("total", "", nrow(j), ""))
    df
end

# Заголовки разделов API в журнале русские: так они стоят в test.jl. Отчёт —
# документ англоязычный, поэтому для печати берётся карта. Карта только
# отображающая: номер и смысл раздела те же, сверять её с журналом не нужно,
# а раздела, которого в ней нет, печатается как есть.
const ACC_SECTION_EN = Dict(
 "Publick API basic tests / 1. Конструирование модели"                  => "1. Model construction",
 "Publick API basic tests / 2. Подгонка: значения REML и ML"             => "2. Fitting: REML and ML values",
 "Publick API basic tests / 3. Внутренние величины REML"                 => "3. Internal REML quantities",
 "Publick API basic tests / 4. Интерфейс StatsAPI / StatsBase"           => "4. StatsAPI / StatsBase interface",
 "Publick API basic tests / 5. Матрицы модели"                           => "5. Model matrices",
 "Publick API basic tests / 6. Инференс: DF, контрасты, тип III"         => "6. Inference: DF, contrasts, Type III",
 "Publick API basic tests / 7. Link-функции и стратегии первого шага"    => "7. Link functions and first-step strategies",
 "Publick API basic tests / 8. Потоки и воспроизводимость"               => "8. Threads and reproducibility",
 "Publick API basic tests / 9. Веса наблюдений"                          => "9. Observation weights",
 "Publick API basic tests / 10. Краевые случаи"                          => "10. Edge cases",
 "Publick API basic tests / 11. Логирование и отображение"               => "11. Logging and display",
 "Publick API basic tests / 12. Обработка ошибок"                        => "12. Error handling",
 "Publick API basic tests / 13. Симуляция и ресемплинг"                  => "13. Simulation and resampling",
 "Publick API basic tests / 14. Предельные средние: lsmeans и emmeans"   => "14. Marginal means: lsmeans and emmeans",
)

"""
    journal_section_table(; prefix = nothing)

Журнал по секциям в порядке прохождения. `prefix` оставляет только секции,
начинающиеся с него.
"""
function journal_section_table(; prefix = nothing)
    j = journal()
    secs = String[]
    for s in _s.(j.section)
        isempty(s) && continue
        (isnothing(prefix) || startswith(s, prefix)) || continue
        s in secs || push!(secs, s)
    end
    df = DataFrame("Section" => String[], "Records" => Int[], "Passed" => Int[],
                   "Failed" => Int[])
    for s in secs
        idx = findall(i -> _s(j.section[i]) == s, 1:nrow(j))
        push!(df, (get(ACC_SECTION_EN, s, replace(s, r"^Publick API basic tests / " => "")), length(idx),
                   count(i -> _s(j.status[i]) == "pass", idx),
                   count(i -> _s(j.status[i]) != "pass", idx)))
    end
    df
end

"""
    dictionary_source_table()

Словарь по источнику эталона.
"""
function dictionary_source_table()
    d = dictionary()
    df = DataFrame("Source" => String[], "Keys" => Int[], "Rows" => Int[],
                   "What it is" => String[])
    meaning = Dict(
      "metida"       => "A value of the package itself, fixed as a regression reference",
      "spss"         => "IBM SPSS Statistics 28",
      "mixedmodels"  => "MixedModels.jl, in the same run",
      "publication"  => "A published table")
    for g in groupby(d, :source)
        src = _s(g.source[1])
        push!(df, (src, length(unique(g.key)), nrow(g), get(meaning, src, "")))
    end
    sort!(df, "Rows", rev = true)
    push!(df, ("total", length(unique(d.key)), nrow(d), ""))
    df
end

"""
    api_name_table(mod)

Публичные имена модуля и число записей журнала, в которых проверка названа по
этому имени. Имя, у которого записей нет, в колонке «Где ещё» получает
пояснение, если его проверяет другой файл.
"""
function api_name_table(mod)
    j     = journal()
    funcs = _s.(j.func)
    blob  = join(funcs, "\n") * "\n" * join(_s.(j.expr), "\n")
    elsewhere = Dict(
      "ACOV" => "test_acov_band_block.jl", "BAND" => "test_acov_band_block.jl",
      "SPEXP" => "test.jl, Spatial section", "SPGAU" => "test.jl, Spatial section",
      "SPPOW" => "test.jl, Spatial section", "RawCoding" => "test_new_structures.jl",
      "bootstrap" => "test.jl §13, recorded under `confint`",
      "coeftable" => "test.jl §4, recorded under `coef`; regressions.jl",
      "vmatrix!" => "test.jl §5, recorded under `vmatrix`",
      "ARH" => "models.csv: 4 models", "CSH" => "models.csv: 19 models")
    df = DataFrame("Name" => String[], "Records" => Int[], "Covered elsewhere" => String[])
    for n in sort(string.(names(mod)))
        n == string(nameof(mod)) && continue
        c = count(==(n), funcs)
        push!(df, (n, c, c > 0 ? "" :
                   get(elsewhere, n, occursin(n, blob) ? "in check expressions" : "—")))
    end
    df
end

"""
    structure_table()

Структуры ковариации по спецификациям моделей в `effects.csv`.
"""
function structure_table()
    e = effects_csv()
    df = combine(groupby(e, :structure), nrow => :n)
    sort!(df, :n, rev = true)
    rename!(df, :structure => "Structure", :n => "Effects")
    df[!, "Structure"] = _s.(df[!, "Structure"])
    push!(df, ("total", sum(df[!, "Effects"])))
    df
end

"""
    dataset_table()

Наборы данных по спецификациям моделей.
"""
function dataset_table()
    m = models_csv()
    df = combine(groupby(m, :dataset), nrow => :n)
    sort!(df, :n, rev = true)
    rename!(df, :dataset => "Dataset", :n => "Models")
    df[!, "Dataset"] = [isempty(x) ? "(not recorded)" : x for x in _s.(df[!, "Dataset"])]
    push!(df, ("total", sum(df[!, "Models"])))
    df
end

################################################################################
#                               сводка и вердикт
################################################################################

"""
    acceptance_summary_table()

Разделы отчёта, число сравнений и число непрошедших исходов. Обязательный
раздел без записей показан как НЕ ОТЧИТАЛСЯ.
"""
function acceptance_summary_table()
    df = DataFrame("Scenario" => String[], "Comparisons" => Any[], "Outcomes" => Any[],
                   "Failed" => Any[], "Status" => String[])
    seen = String[]
    for r in ACCEPTANCE; r.scenario in seen || push!(seen, r.scenario); end
    for s in vcat(seen, [x for x in ACC_REQUIRED if !(x in seen)])
        rs = acc_rows(s)
        if isempty(rs)
            push!(df, (s, "—", "—", "—", "NOT REPORTED")); continue
        end
        bad = count(r -> r.status == "FAIL", rs)
        push!(df, (s, count(r -> r.kind == "comparison", rs),
                   count(r -> r.kind == "outcome", rs), bad,
                   bad == 0 ? "PASS" : "FAIL"))
    end
    df
end

# Непрошедшие строки журнала проверок: журнал пишется и тогда, когда всё
# прошло, поэтому пустой список — это утверждение, а не отсутствие данных.
function journal_failures()
    j = journal()
    idx = findall(i -> _s(j.status[i]) != "pass", 1:nrow(j))
    DataFrame("Section" => [_s(j.section[i]) for i in idx],
              "Check" => [_s(j.description[i]) for i in idx],
              "Key" => [_s(j.key[i]) for i in idx],
              "Expected" => [_s(j.expected[i]) for i in idx],
              "Actual" => [_s(j.actual[i]) for i in idx],
              "Tolerance" => [_s(j.atol[i]) for i in idx],
              "Source" => [_s(j.file[i]) * ":" * _s(j.line[i]) for i in idx])
end

"""
    acceptance_journal_block()

Всё, что не прошло приёмку: строки журнала проверок и собственные записи
отчёта. Пустой блок означает, что не прошло ничего.
"""
function acceptance_journal_block()
    jf  = journal_failures()
    bad = filter(r -> r.status == "FAIL", ACCEPTANCE)
    miss = [s for s in ACC_REQUIRED if isempty(acc_rows(s))]
    s = ""
    s *= "The API check journal. " * (nrow(jf) == 0 ?
         "None of its $(nrow(journal())) records failed." :
         "$(nrow(jf)) of $(nrow(journal())) records failed:") * "\n\n"
    nrow(jf) > 0 && (s *= acceptance_md(jf) * "\n\n")
    s *= "The report's own records. " * (isempty(bad) ?
         "None of its $(length(ACCEPTANCE)) records failed." :
         "$(length(bad)) of $(length(ACCEPTANCE)) records failed:") * "\n\n"
    for r in bad
        s *= r.scenario * " — " * (r.kind == "outcome" ? r.what :
             @sprintf("%s (%s): %.10g against %.10g, difference %.3g, limit %.3g",
                      r.quantity, r.variant, r.value, r.reference, r.difference, r.limit)) * "\n"
    end
    isempty(bad) || (s *= "\n")
    s *= "Required scenarios. " * (isempty(miss) ?
         "All $(length(ACC_REQUIRED)) reported." :
         "Did not report: " * join(miss, ", ") * ".")
    s
end

"""
    acceptance_md(df)

Напечатать DataFrame таблицей markdown.

Своя печать, а не `Latexify.mdtable`: та оборачивает каждую ячейку в `\$…\$`,
и колонка с пояснением уходит в математический режим. Заодно таблицы доходят
до документа, даже если отображающий пакет не загрузился.
"""
function acceptance_md(df::DataFrame)
    cols = names(df)
    s = "| " * join(cols, " | ") * " |\n|" * repeat("---|", length(cols)) * "\n"
    for r in eachrow(df)
        s *= "| " * join([replace(string(r[c]), "|" => "\\|") for c in cols], " | ") * " |\n"
    end
    s
end

function acceptance_texescape(value)
    text = string(value)
    escaped = string(mapfoldl(
        char -> get(Dict(
            '\\' => "\\textbackslash{}", '{' => "\\{", '}' => "\\}",
            '_' => "\\_", '&' => "\\&", '%' => "\\%", Char(36) => "\u0024",
            '#' => "\\#", '^' => "\\^{}", '~' => "\\~{}", '|' => "\\textbar{}",
        ), char, string(char)),
        *,
        string(value),
        init = "",
    ))
    if occursin(r"^[A-Za-z][A-Za-z0-9]*(?:\\?_[A-Za-z0-9]+)+$", text) ||
            occursin(r"^[A-Z][A-Za-z]{15,}$", text)
        return "\\seqsplit{" * escaped * "}"
    end
    return escaped
end

function acceptance_tex(df::DataFrame)
    weights = map(names(df)) do name
        lowered = lowercase(name)
        if any(token -> occursin(token, lowered), ["formula", "description", "what", "expr", "call"])
            return 2.4
        elseif any(token -> occursin(token, lowered), ["section", "check", "name", "model", "structure", "source"])
            return 1.4
        end
        return 0.75
    end
    widths = 15.5 .* weights ./ sum(weights)
    io = IOBuffer()
    println(io, "\\footnotesize\\sloppy\\setlength{\\tabcolsep}{2pt}")
    println(io, "\\begin{longtable}{", join(["p{$(round(width, digits = 2))cm}" for width in widths], ""), "}")
    header = join(["\\textbf{$(acceptance_texescape(name))}" for name in names(df)], " & ")
    println(io, header, " \\\\")
    println(io, "\\endfirsthead")
    println(io, header, " \\\\")
    println(io, "\\endhead")
    for row in eachrow(df)
        println(io, join([acceptance_texescape(row[name]) for name in names(df)], " & "), " \\\\")
    end
    println(io, "\\end{longtable}")
    return String(take!(io))
end

function model_specs_tex(df::DataFrame)
    io = IOBuffer()
    for row in eachrow(df)
        id = acceptance_texescape(row.model_id)
        println(io, "\\subsection*{", id, "}")
        println(io, "\\sloppy\\setlength{\\tabcolsep}{2pt}")
        println(io, "\\begin{longtable}{p{1.8cm}p{22.4cm}}")
        println(io, "\\textbf{Field} & \\textbf{Value} \\\\")
        println(io, "\\endfirsthead")
        println(io, "\\textbf{Field} & \\textbf{Value} \\\\")
        println(io, "\\endhead")
        for name in names(df)
            println(io, acceptance_texescape(name), " & ", acceptance_texescape(row[name]), " \\\\")
        end
        println(io, "\\end{longtable}")
    end
    return String(take!(io))
end

function known_defects()
    return DataFrame(
        "Defect" => [
            "coeftable and confint have different defaults",
            "TOEPH off-diagonal covariance of covariance parameters",
            "Satterthwaite DF at the rho = 1 boundary",
            "Kenward–Roger F statistics differ from SPSS for s10_linc",
            "Kenward–Roger does not reproduce the SPSS boundary DF of 14",
        ],
        "Source" => [
            "test/regressions.jl",
            "docs/validation/validation_spss.jl §3",
            "docs/validation/validation_spss.jl §5",
            "docs/validation/validation_spss.jl §7",
            "docs/validation/validation_spss.jl §7",
        ],
        "Reported as" => [
            "compatibility decision / 0.17", "expected mismatch (verified)", "NaN policy (simulation verified)",
            "expected mismatch (mmrm identity verified)", "expected mismatch (nonconverged SPSS)",
        ],
        "Impact" => [
            "Optional ddf = :satter is available; the z default remains in the 0.17 series",
            "Expected mismatch: full ForwardDiff verifies W; SPSS disagreement is documented, not a Metida failure",
            "Estimated correlation boundary returns NaN Satterthwaite DF; 238000 confirm replicates selected NAN_POLICY, and downstream APIs propagate unavailable inference",
            "D2Phi identity holds within 5e-14 after reference conversion; SPSS adjusted covariance differs and is recorded as an expected mismatch",
            "Non-convergence is a property of the model and data; boundary DF = 14 is not used to calibrate the algorithm",
        ],
    )
end

"""
    acceptance_verdict()

`(ok, текст)`. Отрицательный вердикт даётся, если не прошла строка журнала,
не прошла запись отчёта или обязательный раздел не отчитался.
"""
function acceptance_verdict()
    jbad = nrow(journal_failures())
    jn   = nrow(journal())
    abad = count(r -> r.status == "FAIL", ACCEPTANCE)
    miss = [s for s in ACC_REQUIRED if isempty(acc_rows(s))]
    ok   = jbad == 0 && abad == 0 && isempty(miss) && jn > 0
    txt  = ok ?
      "VERDICT: ACCEPTED. API check journal: $(jn) records, 0 failed. " *
      "The report's own records: $(length(ACCEPTANCE)), 0 failed. " *
      "Required scenarios: $(length(ACC_REQUIRED)), all reported." :
      "VERDICT: NOT ACCEPTED. API check journal: $(jn) records, $(jbad) " *
      "failed. The report's own records: $(length(ACCEPTANCE)), $(abad) failed. " *
      "Scenarios that did not report: " *
      (isempty(miss) ? "none" : join(miss, ", ")) * ". Every item is listed below."
    (ok, txt)
end

acceptance_conclusion_text() = last(acceptance_verdict())

"""
    acceptance_write_journal()

Положить рядом с отчётом полный лог приёмки и журнал расхождений, чтобы их
можно было прочитать, не открывая PDF.
"""
function acceptance_write_journal()
    isdir(OUTDIR) || mkpath(OUTDIR)
    full = DataFrame(scenario = [r.scenario for r in ACCEPTANCE],
                     kind = [r.kind for r in ACCEPTANCE],
                     quantity = [r.quantity for r in ACCEPTANCE],
                     variant = [r.variant for r in ACCEPTANCE],
                     value = [r.value for r in ACCEPTANCE],
                     reference = [r.reference for r in ACCEPTANCE],
                     difference = [r.difference for r in ACCEPTANCE],
                     relerr = [r.relerr for r in ACCEPTANCE],
                     limit = [r.limit for r in ACCEPTANCE],
                     evidence = [r.evidence for r in ACCEPTANCE],
                     what = [r.what for r in ACCEPTANCE],
                     status = [r.status for r in ACCEPTANCE])
    CSV.write(outpath("validation_acceptance.tsv"), full; delim = '\t')
    div = vcat(journal_failures(),
               DataFrame("Section" => [r.scenario for r in ACCEPTANCE if r.status == "FAIL"],
                         "Check" => [r.kind == "outcome" ? r.what : r.quantity
                                     for r in ACCEPTANCE if r.status == "FAIL"],
                         "Key" => ["" for r in ACCEPTANCE if r.status == "FAIL"],
                         "Expected" => [r.kind == "outcome" ? "" : string(r.reference)
                                        for r in ACCEPTANCE if r.status == "FAIL"],
                         "Actual" => [r.kind == "outcome" ? "" : string(r.value)
                                      for r in ACCEPTANCE if r.status == "FAIL"],
                         "Tolerance" => [r.kind == "outcome" ? "" : string(r.limit)
                                         for r in ACCEPTANCE if r.status == "FAIL"],
                         "Source" => ["the report" for r in ACCEPTANCE if r.status == "FAIL"]))
    CSV.write(outpath("validation_divergences.tsv"), div; delim = '\t')
    (outpath("validation_acceptance.tsv"),
     outpath("validation_divergences.tsv"))
end

"""
    acceptance_verdict_from_files(; acc, div, log)

Тот же вердикт, но по файлам, которые написал отчёт. Weave собирает документ в
своей песочнице, и её состояние до вызывающего процесса не доходит — а вердикт
должен проверяться снаружи, потому что внутри чанка исключение проглатывается.
"""
function _acc_schema_error(a, j, meta)
    required_meta = Set(["git_sha", "git_dirty", "julia", "project", "docs_project", "dependencies", "unix_time"])
    Set(_s.(meta.key)) == required_meta || return "run metadata schema mismatch"
    gitsha = _s(meta.value[findfirst(==("git_sha"), meta.key)])
    occursin(r"^[0-9a-f]{40}$", gitsha) || return "invalid or missing git SHA"
    _s(meta.value[findfirst(==("git_dirty"), meta.key)]) in ("true", "false") ||
        return "invalid git dirty flag"
    isempty(strip(_s(meta.value[findfirst(==("julia"), meta.key)]))) && return "missing Julia version"
    _s(meta.value[findfirst(==("project"), meta.key)]) == ValidationPaths.PROJECT_ROOT ||
        return "acceptance files come from a different project root"
    _s(meta.value[findfirst(==("docs_project"), meta.key)]) == ValidationPaths.DOCS_ROOT ||
        return "acceptance files come from a different docs project"
    _s(meta.value[findfirst(==("dependencies"), meta.key)]) == "unavailable" &&
        return "dependency provenance unavailable"
    timevalue = try
        parse(Float64, _s(meta.value[findfirst(==("unix_time"), meta.key)]))
    catch
        NaN
    end
    isfinite(timevalue) || return "invalid run timestamp"
    for name in [:scenario, :kind, :quantity, :variant, :what, :status]
        name in propertynames(a) || return "acceptance TSV lacks $name"
    end
    for name in [:section, :status]
        name in propertynames(j) || return "API journal lacks $name"
    end
    allowed = Set(["PASS", "FAIL", "SKIP", "ERROR"])
    all(x -> _s(x) in allowed, a.status) || return "unknown acceptance status"
    all(x -> _s(x) in ("comparison", "outcome"), a.kind) || return "unknown acceptance record kind"
    seen = Set(_s.(a.scenario))
    all(x -> x in ACC_REQUIRED, seen) || return "unexpected scenario in acceptance TSV"
    seen == Set(ACC_REQUIRED) || return "required scenarios missing: $(join(setdiff(ACC_REQUIRED, seen), ", "))"
    tuples = [Tuple(r) for r in eachrow(select(a, :scenario, :kind, :quantity, :variant, :what))]
    length(unique(tuples)) == length(tuples) || return "duplicate acceptance records"
    any(x -> _s(x) == "SKIP", a.status) && return "SKIP is not admissible for required evidence"
    for r in eachrow(a)
        field = _s(r.kind) == "comparison" ? r.quantity : r.what
        isempty(strip(_s(field))) && return "empty $(_s(r.kind)) acceptance record"
    end
    for scenario in ACC_REQUIRED
        scenario in ACC_COUNT_EXEMPT && continue
        rows = filter(r -> _s(r.scenario) == scenario, eachrow(a))
        substantive = any(r -> _s(r.kind) == "comparison" ||
            occursin(r"[1-9][0-9]* passed", _s(r.what)), rows)
        substantive || return "no substantive assertions in $scenario"
    end
    nrow(j) > 0 || return "API journal is empty"
    all(x -> _s(x) == "pass", j.status) || return "non-pass status in API journal"
    return nothing
end

function acceptance_verdict_from_files(;
        acc = outpath("validation_acceptance.tsv"),
        log = outpath("testlog.csv"))
    isfile(acc) || return (false, "VERDICT: NOT ACCEPTED. The report wrote no " *
        "acceptance log: $(acc) is missing, so no chapter reported.")
    isfile(log) || return (false, "VERDICT: NOT ACCEPTED. The API check journal " *
        "$(log) is missing: the test suite did not run.")
    meta_path = joinpath(dirname(acc), "run-metadata.tsv")
    isfile(meta_path) || return (false, "VERDICT: NOT ACCEPTED. Run metadata missing: $meta_path")
    a = CSV.read(acc, DataFrame; delim = '\t')
    j = CSV.read(log, DataFrame)
    meta = CSV.read(meta_path, DataFrame; delim = '\t')
    schema_error = _acc_schema_error(a, j, meta)
    schema_error === nothing || return (false, "VERDICT: NOT ACCEPTED. $schema_error")
    abad = count(i -> _s(a.status[i]) != "PASS", 1:nrow(a))
    jbad = count(i -> _s(j.status[i]) != "pass", 1:nrow(j))
    seen = Set(_s.(a.scenario))
    miss = [s for s in ACC_REQUIRED if !(s in seen)]
    ok   = abad == 0 && jbad == 0 && isempty(miss) && nrow(j) > 0
    txt  = ok ?
      "VERDICT: ACCEPTED. API check journal: $(nrow(j)) records, 0 failed. " *
      "Acceptance log: $(nrow(a)) records, 0 failed. Required scenarios: " *
      "$(length(ACC_REQUIRED)), all reported." :
      "VERDICT: NOT ACCEPTED. API check journal: $(nrow(j)) records, $(jbad) " *
      "failed. Acceptance log: $(nrow(a)) records, $(abad) failed. Scenarios that " *
      "did not report: " * (isempty(miss) ? "none" : join(miss, ", ")) * "."
    (ok, txt)
end
