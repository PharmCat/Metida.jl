module ValidationPaths

const ROOT = @__DIR__
const PROJECT_ROOT = normpath(joinpath(ROOT, "..", ".."))
const TEST_ROOT = joinpath(PROJECT_ROOT, "test")
const REFDIR = joinpath(TEST_ROOT, "references")
const DOCS_ROOT = joinpath(PROJECT_ROOT, "docs")
const DEVDOCS_ROOT = joinpath(PROJECT_ROOT, "devdocs")
const VALIDATION_SCRIPTS_ROOT = joinpath(DEVDOCS_ROOT, "scripts", "validation")
const OUTDIR = let outdir = get(ENV, "METIDA_VALIDATION_OUT", joinpath(ROOT, "output"))
    normpath(isabspath(outdir) ? outdir : joinpath(PROJECT_ROOT, outdir))
end

outpath(parts...) = joinpath(OUTDIR, parts...)

end
