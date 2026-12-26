using Documenter, Metida
#using DocumenterLaTeX

makedocs(
    modules = [Metida],
    sitename = "Metida.jl",
    authors = "Vladimir Arnautov",
    repo = "https://github.com/PharmCat/Metida.jl",
    pages = [
        "Home" => "index.md",
        "User guide" => [
        "First step" => "instanduse.md",
        "Examples" => "examples.md",
        "Custom structures" => "custom.md",
        "Bioequivalence" => "bioequivalence.md",
        "NLopt" => "nlopt.md",
        "CUDA" => "cuda.md",
        "F.A.Q." => "faq.md",
        ],
        "REML Details" => "details.md",
        "DF Details" => "degrees_of_freedom.md",
        "Bootstrap" => "boot.md",
        "Bootstrap CI study" => "bootstrap_ci_research.md",
        "Multiple imputation" => "mi.md",
        "Multiple imputation study" => "multiple_imputation.md",
        "Benchmark" => "bench.md",
        "Validation" => "validation.md",
        "Traceability" => "traceability.md",
        "API" => "api.md",
        "Citation & Reference" => "ref.md",
    ],
    checkdocs = :exports
)
#=
makedocs(format = DocumenterLaTeX.LaTeX(),
modules = [Metida],
sitename = "Metida.jl",
authors = "Vladimir Arnautov",
pages = [
    "Home" => "index.md",
    "User guide" => [
    "First step" => "instanduse.md",
    "Examples" => "examples.md",
    "Bioequivalence" => "bioequivalence.md",
    "NLopt" => "nlopt.md",
    "CUDA" => "cuda.md",
    "F.A.Q." => "faq.md",
    ],
    "Details" => "details.md",
    "Benchmark" => "bench.md",
    "Validation" => "validation.md",
    "API" => "api.md",
    "Citation & Reference" => "ref.md",
],
)
=#
deploydocs(repo = "github.com/PharmCat/Metida.jl.git", push_preview = true,
)
