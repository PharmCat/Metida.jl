# Validation

Validation answers one question: do Metida's numbers agree with an outside
reference. This is what separates it from the functional tests
(`test/runtests.jl`), which check that the API does what it says and compare
against Metida's own values.

The full programme registry is [`devdocs/VALIDATION-REGISTRY.md`](https://github.com/PharmCat/Metida.jl/blob/master/devdocs/VALIDATION-REGISTRY.md);
this page only tells you how to run validation and read its results. The
name-by-name answer to "where is this checked, and against what" is the
[Traceability](traceability.md) page.

## Categories

Validation has three categories, differing by reference and task:

| Category | Runner file | Reference | Scope |
|---|---|---|---|
| `mm` | `docs/validation/validation_mm.jl` | MixedModels.jl, computed live in the same run, and SPSS | REML and fixed/random parameters for public datasets |
| `be` | `docs/validation/validation_be.jl` | SPSS, and Schütz et al. 2020 for the intervals | bioequivalence datasets |
| `spss` | `docs/validation/validation_spss.jl` | SPSS | covariance-parameter inference |

In the `mm` category the MixedModels.jl comparison is live: both packages fit
the same model in the same run, so there is no constant to go stale. Where a
covariance structure cannot be written in MixedModels.jl (`CS`, `CSH`, `ARH`,
`ARMA`, `AR`), the reference is SPSS.

Evidence sources: external numbers (SPSS, SAS, MixedModels.jl, publications)
live in `test/references` — the single dictionary of reference values; they
are external anchors and are not adjusted to Metida's output.

## Running validation

From the repository root, with the `docs` project:

```bash
julia --project=docs docs/validation/validation.jl mm     # category mm
julia --project=docs docs/validation/validation.jl be      # category be
julia --project=docs docs/validation/validation.jl spss    # category spss
julia --project=docs docs/validation/validation.jl all     # all categories
```

A standalone BE run prints detailed ASCII tables by default. Set
`METIDA_BE_VERBOSE=false` to suppress that diagnostic output without changing
the checks or the resulting `dftable` and `citable`. The full report uses this
mode and renders both result tables as LaTeX instead of embedding their ASCII
representation in the executive summary.

The full validation report (package tests plus the woven report and the
acceptance verdict) is built by:

```bash
julia --project=docs docs/validation/make_validation_report.jl md
```

## PDF report

The main document is generated directly by Weave and XeLaTeX. Pandoc is used
only to convert the generated traceability matrix to LaTeX.
The local `docs/validation/md2pdf.tpl` template uses DejaVu fonts and Latin
Modern Math. PDF preflight checks all required fonts and LaTeX files; the
corresponding TinyTeX packages are `microtype`, `listings`, `upquote`,
`unicode-math`, `dejavu`, `booktabs`, `pdflscape`, `tools`, and `seqsplit`.
With the user installation under `~/.local/bin`, run:

```bash
export PATH="$HOME/.local/bin:$PATH"
METIDA_VALIDATION_OUT=docs/validation/output/pdf \
  julia --project=docs docs/validation/make_validation_report.jl pdf
```

The separate output directory preserves the accepted Markdown report.
The `.tex` and `.log` files remain next to the PDF for diagnostics.

All output — report, logs, journals, traceability matrix — is written to
`docs/validation/output` and is not committed.

The traceability matrix for the manual is generated separately:

```bash
julia --project=docs docs/validation/traceability.jl --write
```

## PDF presentation audit

`ACCEPTED` is a statistical and execution verdict, not a certificate of readable
layout. Before accepting a PDF for release, inspect both `validation_report.tex`
and `validation_report.log` in addition to the TSV journals:

* the verdict and all seven required scenarios agree with
  `validation_acceptance.tsv`, and `validation_divergences.tsv` contains only
  its header when there are no divergences;
* there are no `Missing character`, `Undefined control sequence`, invalid math
  mode messages, raw Markdown table separators, or unbalanced `landscape`
  environments;
* every `Overfull \hbox` is reviewed; anything wider than 20 pt is a release
  blocker rather than acceptable noise;
* all pages are reviewed on a contact sheet, with full-size checks of the
  executive summary, wide tables, model cards, Cyrillic text, and page breaks.

These presentation checks are a release audit, not another numerical reference.
The strict driver checks execution and the acceptance verdict; it does not
replace visual inspection.

## Strict and non-strict runs

By default the report driver is strict: a negative acceptance verdict stops
the build with an error. Setting `VALIDATION_STRICT=false` suppresses the stop
and leaves the report on disk for analysis:

```bash
VALIDATION_STRICT=false julia --project=docs docs/validation/make_validation_report.jl md
```

Journals are written either way; the variable only affects whether a negative
verdict is fatal.

## Reading the results

A `@test_broken` result marks a known, registered defect: the check fails
today and that is expected. It must not be counted against the package, but
an unexpected *pass* of a broken test means the underlying defect was fixed
and the registry entry needs to be reviewed.

Infrastructure errors are a different thing: a missing runner file, a chunk
exception, or a failed category run. They say nothing about the numbers —
they mean the validation contour itself did not execute, and the verdict is
negative until the contour runs.

Note on SPSS evidence: a `.sps` syntax file in the repository records the
commands that were submitted; by itself it is not proof of an executed SPSS
run. Quoted SPSS numbers are accepted only together with the corresponding
output (as done for the bioequivalence datasets, where the output document is
kept alongside the syntax).
