# Лёгкие проверки драйвера отчёта и smoke md2pdf (XeLaTeX) без Pkg.test и
# без полного отчёта. Запуск из корня проекта при настроенном PATH:
#   julia --project=docs docs/validation/test_make_validation_report.jl

using Test
using Weave

include(joinpath(@__DIR__, "make_validation_report.jl"))
include(joinpath(@__DIR__, "acceptance.jl"))

@testset "make_validation_report preflight and pdf checks" begin
    @test preflight("github") === nothing
    @test preflight("md2html") === nothing
    cmd = preflight("md2pdf")
    @test cmd == PDF_LATEX_CMD
    @test report_kind("pdf") == "md2pdf"
    @test report_kind("md") == "github"
    @test report_kind("html") == "md2html"
    @test_throws ErrorException report_kind("docx")

    no_pandoc = name -> name == "pandoc" ? nothing : Sys.which(name)
    @test_throws ErrorException preflight("md2html"; which=no_pandoc)
    no_xe = name -> name == "xelatex" ? nothing : Sys.which(name)
    @test_throws ErrorException preflight("md2pdf"; which=no_xe)

    mktempdir() do dir
        fake = joinpath(dir, "kpsewhich")
        write(fake, "#!/bin/sh\nif [ \"\$1\" = \"microtype.sty\" ]; then exit 0; fi\nexec $(Sys.which("kpsewhich")) \"\$@\"\n")
        chmod(fake, 0o755)
        fake_which = name -> name == "kpsewhich" ? fake : Sys.which(name)
        err = try
            preflight("md2pdf"; which=fake_which)
            nothing
        catch caught
            caught
        end
        @test err isa ErrorException
        @test occursin("microtype.sty", sprint(showerror, err))
    end

    mktempdir() do dir
        @test !is_valid_pdf(joinpath(dir, "missing.pdf"))
        fakepdf = joinpath(dir, "fake.pdf")
        write(fakepdf, "not a pdf")
        @test !is_valid_pdf(fakepdf)
        write(fakepdf, "%PDF-1.7\n...\n%%EOF\n")
        @test is_valid_pdf(fakepdf)
    end
end

@testset "Weave md2pdf smoke (XeLaTeX)" begin
    mktempdir() do dir
        jmd = joinpath(dir, "validation_report.jmd")
        write(
            jmd,
            """
            ---
            title: "Проба отчёта"
            ---

            Кириллический абзац: проверка русского текста, тире —, короткого тире – и «кавычек».

            | Имя | Значение |
            |:----|---------:|
            | Альфа | 1.5 |
            | Бета | 2.0 |

            ```julia
            include("/home/dev/metida/docs/validation/acceptance.jl")
            println("Результат чанка: ", 40 + 2)
            println("Кириллица в моноширинном: русский текст")
            display("text/latex", acceptance_tex(known_defects()))
            ```
            """,
        )
        latex_cmd = preflight("md2pdf")
        @test isfile(PDF_TEMPLATE)
        out = weave(jmd; doctype="md2pdf", out_path=dir, latex_cmd, template=PDF_TEMPLATE)
        @test isfile(out)
        @test is_valid_pdf(joinpath(dir, "validation_report.pdf"))
        @test report_matches("pdf", "Результат чанка: 42"; outdir=dir)
        @test !report_matches("pdf", "VERDICT: NOT ACCEPTED"; outdir=dir)
        @test occursin("Альфа", read(joinpath(dir, "validation_report.tex"), String))
        @test occursin("\\begin{longtable}", read(joinpath(dir, "validation_report.tex"), String))
        @test occursin(
            "Кириллица в моноширинном: русский текст",
            read(joinpath(dir, "validation_report.tex"), String),
        )
        smoke_log = read(joinpath(dir, "validation_report.log"), String)
        @test !occursin("Missing character", smoke_log)
    end

    mktempdir() do dir
        tpl_src = read(PDF_TEMPLATE, String)
        broken_use = "\\usepackage{no_such_pkg_12345}\n\\begin{document}"
        broken_tpl = replace(tpl_src, "\\begin{document}" => broken_use)
        tpl = joinpath(dir, "broken.tpl")
        write(tpl, broken_tpl)
        jmd = joinpath(dir, "broken.jmd")
        write(jmd, "---\ntitle: \"Битая фикстура\"\n---\n\nТекст.\n")
        latex_cmd = preflight("md2pdf")
        err = try
            weave(jmd; doctype="md2pdf", out_path=dir, latex_cmd, template=tpl)
            nothing
        catch caught
            caught
        end
        @test err !== nothing
        @test !is_valid_pdf(joinpath(dir, "broken.pdf"))
        details = latex_error_details(dir, sprint(showerror, err); basename="broken")
        @test occursin("broken.log", details)
        @test occursin("broken.tex", details)
        @test occursin("no_such_pkg_12345", details)
    end
end
