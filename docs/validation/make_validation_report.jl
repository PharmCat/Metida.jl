################################################################################
#                      СБОРКА ВАЛИДАЦИОННОГО ОТЧЁТА
#
# Запуск:
#
#   julia --project=docs docs/validation/make_validation_report.jl [md|html|pdf]
#
# Формат по умолчанию — md (github). HTML идёт через pandoc (md2html), а PDF —
# напрямую через Weave LaTeX2PDF (kind = "md2pdf") и XeLaTeX, без pandoc и без
# pandoc_options: md2pdf использует локальный шаблон docs/validation/md2pdf.tpl
# (копия шаблона Weave с fontspec и шрифтами DejaVu для кириллицы) и дважды
# запускает xelatex. Чего не хватает из окружения PDF, preflight проверяет до очистки
# OUTDIR и до начала работы, а не посреди weave. Окружению Julia нужны: Metida,
# Weave, CSV, DataFrames, PrettyTables, Test и то, что требуют категории
# валидации — MixedModels для категории 1. Отчёт собирается и при неполном
# окружении: раздел, чей чанк упал, записывается непрошедшим, а не исчезает, и
# вердикт выходит отрицательным.
#
# Порядок работы:
#
#   1. Очистка ТОЛЬКО OUTDIR (ValidationPaths): внешние эталоны и исходники
#      не трогаются.
#   2. PKG-TEST: Pkg.test(Metida) в отдельном процессе Julia с
#      METIDA_VALIDATION_JOURNAL=<OUTDIR>/testlog.csv, консольный лог — в
#      pkg-test.log, результат — в pkg-test.status. Падение прогона не
#      прерывает остальное: отрицательная запись сценария PKG-TEST достаточна.
#   3. Weave: validation_report.jmd → OUTDIR.
#   4. Вердикт снаружи: acceptance_verdict_from_files() по написанным файлам
#      (Weave проглатывает исключения чанков, поэтому внутренний вердикт не
#      смог бы остановить сборку) и сверка с текстом отчёта.
#
# VALIDATION_STRICT=false (по умолчанию strict) подавляет остановку по
# отрицательному вердикту и оставляет отчёт для разбора. На журналы переменная
# не влияет: они пишутся в любом случае. Ошибка Weave/LaTeX в non-strict
# оставляет диагностический validation_report.md с текстом ошибки и явной
# отметкой, что PDF не создан.
################################################################################

using Weave, Pkg, CSV, DataFrames

include(joinpath(@__DIR__, "paths.jl"))
using .ValidationPaths

const OUTDIR = ValidationPaths.OUTDIR
const PROJECT_ROOT = ValidationPaths.PROJECT_ROOT
const DOCS_ROOT = ValidationPaths.DOCS_ROOT
const outpath = ValidationPaths.outpath

const JMD = joinpath(@__DIR__, "validation_report.jmd")
const PDF_TEMPLATE = joinpath(@__DIR__, "md2pdf.tpl")

const PDF_LATEX_CMD = ["xelatex", "-shell-escape", "-halt-on-error"]

# Пакеты из локального PDF_TEMPLATE и стиля подсветки Highlights (listings,
# upquote) плюс точные файлы шрифтов DejaVu, которые задаёт этот шаблон.
const PDF_TEX_FILES = [
    "article.cls",
    "geometry.sty",
    "fontspec.sty",
    "longtable.sty",
    "unicode-math.sty",
    "latinmodern-math.otf",
    "amsmath.sty",
    "bm.sty",
    "graphicx.sty",
    "microtype.sty",
    "hyperref.sty",
    "listings.sty",
    "upquote.sty",
    "DejaVuSerif.ttf",
    "DejaVuSerif-Bold.ttf",
    "DejaVuSerif-Italic.ttf",
    "DejaVuSerif-BoldItalic.ttf",
    "DejaVuSans.ttf",
    "DejaVuSans-Bold.ttf",
    "DejaVuSans-Oblique.ttf",
    "DejaVuSans-BoldOblique.ttf",
    "DejaVuSansMono.ttf",
    "DejaVuSansMono-Bold.ttf",
    "DejaVuSansMono-Oblique.ttf",
    "DejaVuSansMono-BoldOblique.ttf",
    "booktabs.sty",
    "pdflscape.sty",
    "calc.sty",
    "array.sty",
    "seqsplit.sty",
]

"""
    preflight(kind::String; latex_cmd=PDF_LATEX_CMD, which=Sys.which)

Проверить зависимости до очистки `OUTDIR`: `github` — без проверок, `md2html` —
pandoc, `md2pdf` — именно xelatex, kpsewhich и файлы `PDF_TEX_FILES`.
Возвращает `latex_cmd` для `md2pdf` или `nothing` для остальных форматов.
"""
function preflight(
    kind::String;
    latex_cmd=PDF_LATEX_CMD,
    which=Sys.which,
)
    kind == "github" && return nothing
    if kind == "md2html"
        pandoc = which("pandoc")
        if pandoc === nothing
            error("формат html требует pandoc, а его нет в PATH")
        end
        println("preflight: pandoc = ", pandoc)
        return nothing
    end
    kind == "md2pdf" || error("неизвестный вид отчёта для preflight: $kind")
    pandoc = which("pandoc")
    if pandoc === nothing
        error("для преобразования traceability.md в LaTeX нужен pandoc, а его нет в PATH")
    end
    engine = which("xelatex")
    if engine === nothing
        error("формат pdf собирается через XeLaTeX (md2pdf), а xelatex нет в PATH")
    end
    kpsewhich = which("kpsewhich")
    if kpsewhich === nothing
        error("для проверки LaTeX-пакетов формата pdf нужен kpsewhich, а его нет в PATH")
    end
    missing = String[]
    for name in PDF_TEX_FILES
        found = strip(read(`$kpsewhich $name`, String))
        isempty(found) && push!(missing, name)
    end
    if !isempty(missing)
        error("для pdf не найдены файлы LaTeX: " * join(missing, ", ") *
              "; установите недостающие пакеты TinyTeX (tlmgr install ...)")
    end
    println("preflight: xelatex = ", engine, "; kpsewhich = ", kpsewhich,
            "; pandoc = ", pandoc, "; проверено файлов LaTeX: ", length(PDF_TEX_FILES))
    return String[latex_cmd...]
end

"""
    is_valid_pdf(path::AbstractString)

Проверить артефакт PDF: файл существует, непустой, начинается с `%PDF-` и имеет
`%%EOF` в последнем килобайте. Бинарный PDF построчно как текст не читается.
"""
function is_valid_pdf(path::AbstractString)
    isfile(path) || return false
    filesize(path) > 0 || return false
    return open(path, "r") do io
        header = String(read(io, 5))
        header == "%PDF-" || return false
        seekend(io)
        size = position(io)
        count = min(size, 1024)
        seek(io, size - count)
        tail = String(read(io, count))
        return occursin("%%EOF", tail)
    end
end

"""
    latex_log_tail(logpath::AbstractString; maxlines::Int=40)

Вернуть последние `maxlines` непустых строк лога LaTeX для диагностики падения.
"""
function latex_log_tail(logpath::AbstractString; maxlines::Int=40)
    isfile(logpath) || return "Лог LaTeX не найден: $logpath"
    lines = filter(line -> !isempty(strip(line)), readlines(logpath))
    isempty(lines) && return "Лог LaTeX пуст: $logpath"
    lastidx = length(lines)
    firstidx = max(1, lastidx - maxlines + 1)
    return join(lines[firstidx:lastidx], "\n")
end

function latex_error_details(
    outdir::AbstractString,
    weaveerr::AbstractString;
    basename::AbstractString="validation_report",
)
    texpath = joinpath(outdir, basename * ".tex")
    logpath = joinpath(outdir, basename * ".log")
    texnote = isfile(texpath) ? "" : " (не создан)"
    lognote = isfile(logpath) ? "" : " (не создан)"
    return string(
        "Weave/LaTeX завершился ошибкой: ", weaveerr, "\n",
        "TeX: ", texpath, texnote, "\n",
        "Log: ", logpath, lognote, "\n",
        "Последние содержательные строки лога LaTeX:\n",
        latex_log_tail(logpath),
    )
end

"""
    report_matches(doctype::AbstractString, expected::AbstractString; outdir=OUTDIR)

Для `pdf` проверить сам PDF через `is_valid_pdf` и искать `expected` в
`validation_report.tex`; для остальных форматов искать в файле отчёта.
"""
function report_matches(
    doctype::AbstractString,
    expected::AbstractString;
    outdir::AbstractString=OUTDIR,
)
    if doctype == "pdf"
        pdfpath = joinpath(outdir, "validation_report.pdf")
        texpath = joinpath(outdir, "validation_report.tex")
        pdfok = is_valid_pdf(pdfpath)
        pdfok || println("СВЕРКА: PDF отсутствует или некорректен: ", pdfpath)
        if !isfile(texpath)
            println("СВЕРКА: не найден исходник отчёта: ", texpath)
            return false
        end
        textmatch = occursin(expected, read(texpath, String))
        return pdfok && textmatch
    end
    ext = doctype == "md" ? "md" : doctype
    report = joinpath(outdir, "validation_report." * ext)
    textmatch = isfile(report) && occursin(expected, read(report, String))
    if !textmatch
        println("СВЕРКА: в ", report, " не найдено «", expected, "»" *
                (isfile(report) ? "" : " — файла нет"))
    end
    return textmatch
end

function report_kind(doctype::AbstractString)
    if doctype == "pdf"
        return "md2pdf"
    elseif doctype == "html"
        return "md2html"
    elseif doctype == "md"
        return "github"
    end
    error("неизвестный формат: $doctype (ожидается md, pdf или html)")
end

function write_run_metadata()
    gitsha = try
        chomp(read(`git -c safe.directory=$PROJECT_ROOT rev-parse HEAD`, String))
    catch
        "unknown"
    end
    dirty = try
        !success(`git -c safe.directory=$PROJECT_ROOT diff --quiet`)
    catch
        true
    end
    dependencies = try
        deps = Pkg.dependencies()
        join(sort(["$name=$(info.version)" for (name, info) in deps]), ";")
    catch
        "unavailable"
    end
    rows = DataFrame(key = ["git_sha", "git_dirty", "julia", "project", "docs_project",
                            "dependencies", "unix_time"],
        value = [gitsha, string(dirty), string(VERSION), PROJECT_ROOT, DOCS_ROOT,
            dependencies, string(time())])
    CSV.write(outpath("run-metadata.tsv"), rows; delim = '\t')
end

function main(args=ARGS)
    doctype = length(args) >= 1 ? args[1] : "md"
    kind = report_kind(doctype)
    strict = get(ENV, "VALIDATION_STRICT", "true") != "false"

    # Preflight идёт до очистки OUTDIR, чтобы дырявое окружение стоило дёшево.
    latex_cmd = preflight(kind)

    # Очистка только OUTDIR: эталоны (REFDIR), исходники тестов и документация
    # не затрагиваются.
    isdir(OUTDIR) && rm(OUTDIR; recursive=true)
    mkpath(OUTDIR)
    write_run_metadata()

    # PKG-TEST: отдельный процесс Julia с журналом в OUTDIR/testlog.csv.
    pkglog = outpath("pkg-test.log")
    pkgstatus = outpath("pkg-test.status")
    pkgok = open(pkglog, "w") do io
        cmd = setenv(
            `$(Base.julia_cmd()) --project=$PROJECT_ROOT -e 'import Pkg; Pkg.test("Metida")'`,
            "METIDA_VALIDATION_JOURNAL" => outpath("testlog.csv"),
        )
        try
            run(pipeline(cmd; stdout=io, stderr=io))
            true
        catch err
            println(io, "\nPKG-TEST aborted: ", sprint(showerror, err))
            false
        end
    end
    write(pkgstatus, pkgok ? "true" : "false")
    println("PKG-TEST: ", pkgok ? "passed" : "failed", " (log: ", pkglog, ")")

    tracestatus = outpath("traceability.status")
    traceok = open(outpath("traceability.log"), "w") do io
        tracejl = joinpath(@__DIR__, "traceability.jl")
        cmd = `$(Base.julia_cmd()) --project=$DOCS_ROOT $tracejl`
        try
            run(pipeline(cmd; stdout=io, stderr=io))
            true
        catch err
            println(io, "\nTraceability generation aborted: ", sprint(showerror, err))
            false
        end
    end
    write(tracestatus, traceok ? "true" : "false")
    println("TRACEABILITY: ", traceok ? "generated" : "failed")
    if kind == "md2pdf" && traceok
        pandoc = Sys.which("pandoc")
        trace_md = outpath("traceability.md")
        trace_tex = outpath("traceability.tex")
        run(`$pandoc --from=markdown --to=latex --output=$trace_tex $trace_md`)
        tex = read(trace_tex, String)
        tex = replace(tex, "\\def\\LTcaptype{none}" => "\\def\\LTcaptype{}")
        tex = replace(tex, "\\begin{minipage}[b]{\\linewidth}\\raggedright" => "")
        tex = replace(tex, "\\end{minipage}" => "")
        for pattern in [r"\b[A-Za-z][A-Za-z0-9]*(?:\\?_[A-Za-z0-9]+)+\b", r"\b[A-Z][A-Za-z]{15,}\b"]
            tex = replace(tex, pattern => id -> "\\seqsplit{$id}")
        end
        tex = "\\scriptsize\\sloppy\n" * tex
        write(trace_tex, tex)
    end

    # md2pdf собирается LaTeX2PDF без pandoc с локальным шаблоном PDF_TEMPLATE;
    # pandoc_options и TOC для PDF не задаются. Для md2html pandoc_options
    # оставлен пустым, как и раньше.
    pandoc_options = String[]
    println("сборка: ", JMD, " → ", OUTDIR, " [", kind, "]")
    ENV["METIDA_VALIDATION_KIND"] = kind
    try
        if kind == "md2pdf"
            weave(
                JMD;
                doctype=kind,
                out_path=OUTDIR,
                latex_cmd,
                pandoc_options,
                template=PDF_TEMPLATE,
                keep_unicode=true,
            )
        else
            weave(JMD; doctype=kind, out_path=OUTDIR, pandoc_options)
        end
    catch err
        weaveerr = sprint(showerror, err)
        details = if doctype == "pdf"
            latex_error_details(OUTDIR, weaveerr)
        else
            "Weave завершился ошибкой: " * weaveerr
        end
        println(stderr, details)
        if strict
            rethrow()
        end
        diag = joinpath(OUTDIR, "validation_report.md")
        note = "Сборка Weave/LaTeX упала. PDF не создан; ниже диагностика ошибки."
        write(
            diag,
            "# Metida validation report — BUILD FAILED\n\n" * note * "\n\n" *
            "## Ошибка Weave/LaTeX\n\n```\n" * details * "\n```\n\n" *
            "## PKG-TEST\n\n" * (pkgok ? "passed" : "failed") *
            " (см. pkg-test.log)\n",
        )
        println("weave упал, non-strict: диагностический отчёт без PDF — ", diag)
    end

    # Вердикт снаружи и сверка с текстом отчёта.
    include(joinpath(@__DIR__, "acceptance.jl"))
    Base.invokelatest(acceptance_reset!)
    ok, txt = Base.invokelatest(acceptance_verdict_from_files)
    println("\n", "="^78, "\n", txt, "\n", "="^78)

    expected = ok ? "VERDICT: ACCEPTED" : "VERDICT: NOT ACCEPTED"
    textmatch = report_matches(doctype, expected)

    if (!ok || !textmatch) && strict
        error("валидационный отчёт не принят; " *
              "VALIDATION_STRICT=false оставит его для разбора")
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
