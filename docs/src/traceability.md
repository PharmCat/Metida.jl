# Traceability

For every public name, covariance structure and reported quantity: where it is
checked, and against what. The tables are generated from the test sources by
`docs/validation/traceability.jl`; the prose around them is written by hand.

Two kinds of check, and they answer different questions.

  * **Functional** - the API does what it says. The comparison is against
    Metida's own values and against analytically known results, so a passing
    functional test says nothing about agreement with other software.
  * **Validation** - the value is compared with an outside reference: IBM SPSS
    Statistics, MixedModels.jl computed in the same run, or a published table.

| Tag | File | Kind | Reference |
|---|---|---|---|
| `test` | `test/test.jl` | functional | Metida's own values |
| `acov` | `test/test_acov_band_block.jl` | functional | Metida's own values |
| `newstr` | `test/test_rtoe.jl` | functional | equivalences between structures |
| `regr` | `test/regressions.jl` | functional | fixed defects, guarded |
| `val-mm` | `docs/validation/validation_mm.jl` | validation | MixedModels.jl (same run), IBM SPSS |
| `val-be` | `docs/validation/validation_be.jl` | validation | IBM SPSS, and Schütz et al. 2020 for the intervals |
| `val-spss` | `docs/validation/validation_spss.jl` | validation | IBM SPSS, covariance-parameter inference |

All three validation categories run from `docs/validation/validation.jl` and
from the report driver, independently of the functional `Pkg.test()` suite.

Reading a cell:

  * `test`×22 - 22 testsets of `test.jl` exercise the name.
  * `val-mm` §1,5,7 - in sections 1, 5 and 7 of that file the value is
    compared with the outside reference. Section numbers are the numbered
    testsets, which the files print as they run.
  * `val-spss` §4! - among those comparisons is one held open as a recorded
    disagreement. The "Recorded disagreements" table below lists them.
  * `val-be` with no section - validated there, but that file's testsets carry
    no numbers, so there is nothing to point at more precisely than the file.
  * `val-spss`\* - the file exercises the name, but nothing there compares its
    value with the reference. Preconditions (`isfitted`), structural checks
    (term names, the shape of a contrast matrix) and setup are of this kind.
  * `test`\* - in a functional column the star means the name occurs only in
    setup, never inside an assertion of that file.
  * `-` - not present in files of that kind.

A comparison counts as external only if the assertion carries the reference:
a tolerance constant (`SPSS_ATOL`, `SPSS_PRINT`), a field of the reference
record (`r.reml`, `r.est`, `r.se`), a reference vector (`REMLS_REF_B`,
`REMLS_REF_C`, `PUBLISHED_LCI`, `PUBLISHED_UCI`), or
the marker `# ref SPSS` where the reference stands as a literal. For structures and
datasets the rule is different, because they never appear inside an assertion:
the section counts if a model built with that structure, or on that dataset, is
the one being compared.

For the exact testsets behind any cell:

```
julia --project=docs docs/validation/traceability.jl --raw
```

By default the page is written to `docs/validation/output/traceability.md`
(`OUTDIR` from `paths.jl`). Regenerate the Documenter page after changing the
test layout (overwrites `docs/src/traceability.md`, so it is never the default):

```
julia --project=docs docs/validation/traceability.jl --write
```


## Public API

Exported names, by area. Non-exported names that the tests use
(`milmm`, `miboot`, `MILMM`) appear in the Quantities table instead.


### Model specification

| Name | Functional | Validation | Reference |
|---|---|---|---|
| `@covstr` | `test`×46, `acov`×6, `newstr`×6, `regr`×16 | `val-mm`\*, `val-be`\*, `val-spss`\* | - |
| `@formula` | `test`×45, `acov`×6, `newstr`×6, `regr`×16 | `val-mm`\*, `val-be`\*, `val-spss`\* | - |
| `@lmmformula` | `test`×4 | - | - |
| `AbstractCovarianceType` | `test`×2\* | - | - |
| `AbstractCovmatMethod` | - | - | - |
| `CovarianceType` | `test`×2 | - | - |
| `LMM` | `test`×45, `acov`×6, `newstr`×6, `regr`×16 | `val-mm`\*, `val-be`\*, `val-spss`\* | - |
| `MetidaModel` | - | - | - |
| `RawCoding` | `test`\* | - | - |
| `VarEffect` | `test`×46, `acov`×6, `newstr`×6, `regr`×16 | `val-mm`\*, `val-be`\*, `val-spss`\* | - |

### Fitting

| Name | Functional | Validation | Reference |
|---|---|---|---|
| `fit` | `test`×2, `regr`\* | - | - |
| `fit!` | `test`×49, `acov`×2\*, `newstr`×3\*, `regr`×27\* | `val-mm`\*, `val-be`\*, `val-spss`\* | - |
| `getlog` | `test`×2, `regr`×2 | - | - |

### Objective function

| Name | Functional | Validation | Reference |
|---|---|---|---|
| `loglikelihood` | `test` | - | - |
| `logml` | `test` | - | - |
| `logreml` | `test`×2 | - | - |
| `m2logml` | `test` | - | - |
| `m2logreml` | `test`×40, `acov`×5, `newstr`×9, `regr`×5 | `val-mm`, `val-be`, `val-spss` §1,5,6 | MixedModels.jl, IBM SPSS |

### Estimates

| Name | Functional | Validation | Reference |
|---|---|---|---|
| `coef` | `test`×13, `regr`×6 | `val-mm`\*, `val-be`\* | - |
| `coefnames` | `test`, `regr` | `val-spss`\* | - |
| `coeftable` | `test`, `newstr`, `regr`×2 | - | - |
| `confint` | `test`×7, `newstr`, `regr`×5 | `val-be`\* | - |
| `stderror` | `test`×9, `newstr`, `regr`×5 | `val-mm`\*, `val-be`\*, `val-spss` §4 | IBM SPSS |
| `theta` | `test`×10, `acov`, `newstr`×3, `regr`×10 | `val-mm`\*, `val-spss` §2,5,6 | IBM SPSS |
| `thetalength` | `test`×3, `acov`×4, `newstr`×5, `regr`×3 | `val-spss` §2 | IBM SPSS |
| `vcov` | `test`×3, `regr`×2 | `val-spss`\* | - |

### Model summary

| Name | Functional | Validation | Reference |
|---|---|---|---|
| `aic` | `test`, `newstr`, `regr` | - | - |
| `aicc` | `test` | - | - |
| `bic` | `test` | - | - |
| `caic` | `test` | - | - |
| `crossmodelmatrix` | `test` | - | - |
| `dof` | `test`, `acov`, `newstr`×2, `regr` | - | - |
| `dof_residual` | `test`×2 | - | - |
| `isfitted` | `test`×4, `newstr`×4, `regr`×3 | `val-spss`\* | - |
| `islinear` | `test` | - | - |
| `modelmatrix` | `test`×2, `regr`×2 | `val-spss`\* | - |
| `nblocks` | `test`×3, `newstr`×2, `regr` | - | - |
| `nobs` | `test`×5, `newstr`, `regr`×4 | - | - |
| `predict` | `test`×2 | - | - |
| `rankx` | `test`×5, `regr`×8 | `val-spss`\* | - |
| `residuals` | `test`×2 | - | - |
| `response` | `test` | - | - |
| `responsename` | `test` | - | - |

### Matrices

| Name | Functional | Validation | Reference |
|---|---|---|---|
| `g_shrinkage` | `test`×2 | - | - |
| `gmatrix` | `test`×2 | - | - |
| `raneff` | `test`×7, `newstr` | - | - |
| `raneff_table` | `test`×3 | - | - |
| `rmatrix` | `test`, `acov`×2, `newstr`×3, `regr` | - | - |
| `vmatrix!` | `test`\* | - | - |

### Inference

| Name | Functional | Validation | Reference |
|---|---|---|---|
| `contrast` | `test`×2, `regr`×2 | - | - |
| `dof_contain` | `test`, `regr` | - | - |
| `dof_satter` | `test`×14, `newstr`, `regr`×9 | `val-be`\*, `val-spss` §4 | IBM SPSS |
| `estimate` | `test`×4, `regr`×3 | `val-spss`\* | - |
| `lcontrast` | `test`×3, `regr`×4 | `val-spss`\* | - |
| `typeiii` | `test`×8, `newstr`, `regr`×4 | `val-spss` §4,5 | IBM SPSS |

### Simulation

| Name | Functional | Validation | Reference |
|---|---|---|---|
| `bootstrap` | `test`×2, `regr`×3 | - | - |
| `rand` | `test`×3, `newstr`, `regr`×4 | - | - |
| `rand!` | `test`×2 | - | - |

### Other

| Name | Functional | Validation | Reference |
|---|---|---|---|
| `calibrated_bootstrap` | - | - | - |
| `dof_kr` | `test` | `val-spss`\* | - |
| `impute` | - | - | - |
| `indirect_bootstrap` | - | - | - |
| `pool` | - | - | - |
| `vcov_kr` | `test` | `val-spss`\* | - |

## Covariance structures

Side: where the structure may be used, from its own docstring - not from
the tests. A section number here means a model built with that structure
was compared with the reference in that section.

| Structure | Side | Functional | Validation | Reference |
|---|---|---|---|---|
| `SI` | random, repeated | `test`×10, `acov`×2, `regr`×2 | `val-mm`, `val-be`, `val-spss`\* | MixedModels.jl, IBM SPSS, Schütz et al. 2020 |
| `DIAG` | random, repeated | `test`×24, `acov`×5, `newstr`, `regr`×12 | `val-be`, `val-spss` §1–6,8 | IBM SPSS, Schütz et al. 2020 |
| `CS` | random, repeated | `test`×4, `acov`×2, `newstr`×2 | `val-mm`\* | - |
| `CSH` | random, repeated | `test`×17, `acov`×3, `newstr`×3, `regr`×7 | `val-mm`\*, `val-be`, `val-spss` §1–5 | IBM SPSS, Schütz et al. 2020 |
| `AR` | random, repeated | `test`×5, `acov`×5, `newstr` | `val-spss` §1–4 | IBM SPSS |
| `ARH` | random, repeated | `test`×4, `acov`×2, `newstr`×2 | `val-mm`\* | - |
| `ARMA` | random, repeated | `test`×4 | `val-mm`\* | - |
| `TOEP` | random, repeated | `test`×2, `newstr`×11, `regr` | `val-spss` §1–4 | IBM SPSS |
| `TOEPP` | random, repeated | `test`×3, `newstr`×6, `regr` | - | - |
| `TOEPH` | random, repeated | `test`×2, `newstr`×11, `regr` | `val-spss` §1–4! | IBM SPSS |
| `TOEPHP` | random, repeated | `test`×3, `acov`, `newstr`×6, `regr` | - | - |
| `UN` | random, repeated | `test`×7, `acov`, `newstr`×5, `regr` | `val-spss` §1–4 | IBM SPSS |
| `ACOV` | repeated | `test`, `acov`×5 | - | - |
| `BAND` | repeated | `acov`×2, `newstr` | - | - |
| `SWC` | repeated | `test` | - | - |
| `SPEXP` | random, repeated | `test`×2 | - | - |
| `SPPOW` | random, repeated | `test`, `acov` | - | - |
| `SPGAU` | random, repeated | `test` | - | - |
| `SPEXPD` | random, repeated | `test` | - | - |
| `SPPOWD` | random, repeated | `test` | - | - |
| `SPGAUD` | random, repeated | `test` | - | - |

### Constructor aliases

Long constructor names and their short aliases. The functional tests assert
that both forms produce the same type; validation uses the short form.

| Constructor | Short name | Functional |
|---|---|---|
| `Autoregressive` | `AR` | `test` |
| `HeterogeneousAutoregressive` | `ARH` | `test` |
| `AutoregressiveMovingAverage` | `ARMA` | `test` |
| `CompoundSymmetry` | `CS` | `test` |
| `HeterogeneousCompoundSymmetry` | `CSH` | `test` |
| `Diag` | `DIAG` | `test` |
| `ScaledIdentity` | `SI` | `test` |
| `SpatialExponential` | `SPEXP` | `test` |
| `SpatialGaussian` | `SPGAU` | `test` |
| `SpatialPower` | `SPPOW` | `test` |
| `ScaledWeightedCov` | `SWC` | - |
| `Toeplitz` | `TOEP` | `test` |
| `HeterogeneousToeplitz` | `TOEPH` | `test` |
| `HeterogeneousToeplitzParameterized` | `TOEPHP` | `test` |
| `ToeplitzParameterized` | `TOEPP` | `test` |
| `Unstructured` | `UN` | `test` |

## Options

Keyword arguments, and where they are exercised. The `fit!` list is read
from `src/fit.jl`, so a new keyword cannot go missing from this table. An
option is not a value, so there is nothing of its own to compare and the
star is left off: a section number here means the option name stands in
the compared call itself, and a blank means it does not - the option may
still have been set on the model that section compares.

| Option | Where | Functional | Validation |
|---|---|---|---|
| `solver` | `fit!` | - | - |
| `verbose` | `fit!` | `test`×4, `regr`×4 | - |
| `varlinkf` | `fit!` | `test`×3, `newstr` | - |
| `rholinkf` | `fit!` | `test`×5, `newstr` | - |
| `aifirst` | `fit!` | `test`×2, `regr` | - |
| `aifmax` | `fit!` | - | - |
| `g_tol` | `fit!` | - | - |
| `x_tol` | `fit!` | - | - |
| `f_tol` | `fit!` | - | - |
| `hes` | `fit!` | `test`×2, `newstr`×4, `regr`×3 | - |
| `init` | `fit!` | `test`×4 | - |
| `io` | `fit!` | `test`×16, `acov`×2, `newstr`×3, `regr`×10 | - |
| `time_limit` | `fit!` | - | - |
| `iterations` | `fit!` | `regr` | - |
| `refitinit` | `fit!` | `test` | - |
| `optmethod` | `fit!` | `test`×2 | - |
| `rhotol` | `fit!` | `acov` | - |
| `singtol` | `fit!` | - | - |
| `maxthreads` | `fit!` | `test`×4, `newstr`, `regr`×3 | - |
| `random` | `LMM` | `test`×37, `acov`, `newstr`, `regr`×15 | - |
| `repeated` | `LMM` | `test`×28, `acov`×6, `newstr`×6, `regr`×6 | - |
| `wts` | `LMM` | `test`, `newstr`, `regr` | - |
| `contrasts` | `typeiii`, `lcontrast` | `regr`×3 | `val-spss` §4,5 |
| `ddf` | `confint`, `typeiii`, `contrast` | `test`×3, `newstr`, `regr`×2 | - |
| `level` | `confint` | `test`×3 | - |
| `method` | `confint` of a bootstrap result | `test`×2 | - |
| `n` | `bootstrap` | `test`×2, `regr`×3 | - |
| `double` | `bootstrap` | `test`, `regr` | - |
| `rng` | `bootstrap` | `test`×2, `regr`×3 | - |
| `outer` | `calibrated_bootstrap` | - | - |
| `inner` | `calibrated_bootstrap` | - | - |
| `maxiter` | `indirect_bootstrap` | - | - |
| `rtol` | `indirect_bootstrap` | - | - |
| `method` | `impute` | - | - |
| `burnin` | `impute` | - | - |
| `maxit` | `impute` | - | - |
| `thin` | `impute` | - | - |
| `predictors` | `impute` | - | - |

With no coverage at all: `solver`, `aifmax`, `g_tol`, `x_tol`, `f_tol`, `time_limit`, `singtol`, `outer`, `inner`, `maxiter`, `rtol`, `method`, `burnin`, `maxit`, `thin`, `predictors`.
`solver` needs MetidaNLopt.jl or MetidaCu.jl, which are separate packages and
not in this test environment. The rest of the uncovered list are optimizer
controls: nothing asserts what changing a tolerance or an iteration limit does
to the result.


## Quantities

What is compared, rather than which function is called. `_spW` is a helper
in `validation_spss.jl`, not public API. A row that groups several names is
marked from the strongest of them; the Public API table above says which of
them carries the comparison.

| Quantity | Names | Functional | Validation | Reference |
|---|---|---|---|---|
| -2logREML | `m2logreml`, `logreml` | `test`×40, `acov`×5, `newstr`×9, `regr`×5 | `val-mm`, `val-be`, `val-spss` §1,5,6 | MixedModels.jl, IBM SPSS |
| log ML and -2logML | `logml`, `m2logml`, `loglikelihood` | `test`×2 | - | - |
| Covariance parameters θ | `theta` | `test`×10, `acov`, `newstr`×3, `regr`×10 | `val-mm`\*, `val-spss` §2,5,6 | IBM SPSS |
| SE of covariance parameters | - | - | `val-spss` §2 | IBM SPSS |
| W = 2H⁻¹ | `_spW` | - | `val-spss` §2,3 | IBM SPSS |
| Fixed effects β | `coef` | `test`×13, `regr`×6 | `val-mm`\*, `val-be`\* | - |
| SE and vcov of β | `stderror`, `vcov` | `test`×10, `newstr`, `regr`×5 | `val-mm`\*, `val-be`\*, `val-spss` §4 | IBM SPSS |
| Confidence interval for β | `confint` | `test`×7, `newstr`, `regr`×5 | `val-be`\* | - |
| Satterthwaite DF | `dof_satter` | `test`×14, `newstr`, `regr`×9 | `val-be`\*, `val-spss` §4 | IBM SPSS |
| Containment DF | `dof_contain` | `test`, `regr` | - | - |
| Type III F | `typeiii` | `test`×8, `newstr`, `regr`×4 | `val-spss` §4,5 | IBM SPSS |
| Contrasts and estimable fn. | `contrast`, `lcontrast`, `estimate` | `test`×6, `regr`×6 | `val-spss`\* | - |
| Least-squares means (§8) | `lsmeans`, `emmeans` | `test`, `regr`×3 | `val-spss` §8 | IBM SPSS |
| Information criteria | `aic`, `bic`, `aicc`, `caic` | `test`, `newstr`, `regr` | - | - |
| G matrix | `gmatrix` | `test`×2 | - | - |
| R matrix | `rmatrix` | `test`, `acov`×2, `newstr`×3, `regr` | - | - |
| V matrix | `vmatrix`, `vmatrix!` | `test`×2, `newstr` | `val-spss`\* | - |
| Random effects (BLUP) | `raneff`, `raneff_table`, `g_shrinkage` | `test`×7, `newstr` | - | - |
| Predictions and residuals | `predict`, `residuals` | `test`×2 | - | - |
| Model dimensions | `nobs`, `dof`, `dof_residual`, `rankx`, `nblocks`, `thetalength` | `test`×10, `acov`×4, `newstr`×6, `regr`×11 | `val-spss` §2 | IBM SPSS |
| Simulation and bootstrap | `bootstrap`, `rand`, `rand!` | `test`×4, `newstr`, `regr`×7 | - | - |
| Multiple imputation | `MILMM`, `milmm`, `miboot` | `test` | - | - |

## SPSS runs, category 3

The eight models behind sections 0-4 of `validation_spss.jl`. Sections 5
and 6 build their own models: the ρ = 1 boundary and a rank-deficient fit.
Section 7 checks the Kenward-Roger implementation and keeps unresolved SPSS parity cases visible.
`!` marks a run that carries a recorded disagreement.

| Run | SPSS model | Dataset | Structure | SPSS −2logREML | Checked in | Open |
|---|---|---|---|---|---|---|
| `SP_DF0_DIAG` | df0 random DIAG(formulation\|subject) | `df0` | `DIAG` | 16.24111 | §0–4,7 |  |
| `SP_SLEEP_VC` | sleepstudy random DIAG(1 + Days\|Subject)  [COVTYPE(VC)] | `sleepstudy` | `DIAG` | 1743.66930 | §0–4,7 |  |
| `SP_SLEEP_UN` | sleepstudy random UN(1 + Days\|Subject) | `sleepstudy` | `UN` | 1743.62827 | §0–4,7 |  |
| `SP_FT_AR` | 1fptime DIAG(factor\|subject&factor) / AR(1\|subject&factor) | `ftdf` | `DIAG`, `AR` | 1312.96663 | §0–4,7 |  |
| `SP_DD_TOEP` | devday TOEP(device\|subj&day)  [COVTYPE(TP)] | `devday` | `TOEP` | 1032.51291 | §0–4,7 |  |
| `SP_DD_TOEPH` | devday TOEPH(device\|subj&day)  [COVTYPE(TPH)] | `devday` | `TOEPH` | 989.00218 | §0–4 | ! |
| `SP_DD_CSH` | devday CSH(device\|subj&day)  [COVTYPE(CSH)] | `devday` | `CSH` | 999.49713 | §0–4 |  |
| `SP_DD_UN` | devday UN(device\|subj&day)  [COVTYPE(UN)] | `devday` | `UN` | 986.81263 | §0–4 |  |

## Recorded disagreements

Every assertion in the validation files that is held open with
`@test_broken` rather than hidden behind a loose tolerance. A `!` above
points at comparisons that disagree with a reference. Kenward-Roger
is implemented; the s10_linc F statistics and boundary DF of 14 are
documented expected mismatches. Boundary Satterthwaite follows a
simulation-verified NaN policy rather than reproducing SPSS 13.24997.
Only assertions listed below remain open.

| File | Section | Assertion held open |
|---|---|---|

## Datasets

`dfrds` is a local name used by two files for different data: 
`csv/berds2x2/rds1.csv` in `test.jl`, `csv/berds/rds1`…`rds30.csv` in
`validation_be.jl`.

| Dataset | Functional | Validation | Reference |
|---|---|---|---|
| `devday` | `test`, `acov`, `newstr`×2, `regr` | `val-spss` §1–4 | IBM SPSS |
| `df0` | `test`×19, `acov`, `newstr`×3, `regr`×10 | `val-spss` §1–5,8 | IBM SPSS |
| `df0m` | `test`×2 | - | - |
| `df1` | `test`×2, `regr`×4 | `val-spss`\* | - |
| `dfrds` | `test` | `val-be` | IBM SPSS, Schütz et al. 2020 |
| `dfrdsfda` | `test`×3, `regr`×2 | `val-spss` §6 | IBM SPSS |
| `ftdf` | `test`×5 | `val-spss` §1–4 | IBM SPSS |
| `ftdf2` | `test`×5 | - | - |
| `ftdf3` | `test`×14, `acov`×5, `newstr`×2, `regr` | - | - |
| `rep_missing` | `test` | - | - |
| `sleepstudy` | `test`×2 | `val-mm`, `val-spss` §1–4 | MixedModels.jl, IBM SPSS |
| `spatdf` | `test` | - | - |

## Not compared with an external reference

Complement of the tables above, derived the same way: nothing in a
validation file compares these with an outside value.

**Names.** `@covstr`, `@formula`, `@lmmformula`, `AbstractCovarianceType`, `AbstractCovmatMethod`, `CovarianceType`, `LMM`, `MetidaModel`, `RawCoding`, `VarEffect`, `aic`, `aicc`, `bic`, `bootstrap`, `caic`, `calibrated_bootstrap`, `coef`, `coefnames`, `coeftable`, `confint`, `contrast`, `crossmodelmatrix`, `dof`, `dof_contain`, `dof_kr`, `dof_residual`, `estimate`, `fit`, `fit!`, `g_shrinkage`, `getlog`, `gmatrix`, `impute`, `indirect_bootstrap`, `isfitted`, `islinear`, `lcontrast`, `loglikelihood`, `logml`, `logreml`, `m2logml`, `modelmatrix`, `nblocks`, `nobs`, `pool`, `predict`, `rand`, `rand!`, `raneff`, `raneff_table`, `rankx`, `residuals`, `response`, `responsename`, `rmatrix`, `vcov`, `vcov_kr`, `vmatrix!`

**Structures.** `SI`, `CS`, `ARH`, `ARMA`, `TOEPP`, `TOEPHP`, `ACOV`, `BAND`, `SWC`, `SPEXP`, `SPPOW`, `SPGAU`, `SPEXPD`, `SPPOWD`, `SPGAUD`

**Quantities.** log ML and -2logML; Fixed effects β; Confidence interval for β; Containment DF; Contrasts and estimable fn.; Information criteria; G matrix; R matrix; V matrix; Random effects (BLUP); Predictions and residuals; Simulation and bootstrap; Multiple imputation

### What that list means

Some of it is covered through an equivalence, some of it is an open item.

  * `logreml` and `loglikelihood` are fixed transforms of `-2logREML`, and
    `test.jl` asserts the relations on the same fit, so the validated quantity
    is the objective function itself. `logml` and `m2logml` are a different
    objective: ML, not REML, and no outside reference is quoted for it.
  * `aic`, `bic`, `aicc`, `caic` are functions of `-2logREML` and the parameter
    count. `test.jl` pins fixed values for all four and asserts the relation
    itself for `aic` (`aic == -2logREML + 2 * thetalength`).
  * `TOEPP(p)` and `TOEPHP(p)` at full order equal `TOEP` and `TOEPH`, which
    `test_rtoe.jl` asserts and `validation_spss.jl` validates against
    SPSS. For `p` below the full order there is no outside reference.
  * `gmatrix`, `rmatrix`, `vmatrix!` are the parts V is built from and `raneff`
    is computed from V. They are validated only through what V produces: the
    objective function, the estimates and their standard errors.
  * `ACOV`, `BAND`, `SWC` and the spatial structures have no outside reference
    quoted. This is an open item, listed in
    [`devdocs/VALIDATION-REGISTRY.md`](https://github.com/PharmCat/Metida.jl/blob/master/devdocs/VALIDATION-REGISTRY.md)
    section 1.5.
  * `dof_contain` has no outside reference. Containment degrees of freedom are
    defined by the rule the software implements, so a reference value would
    have to come with the rule it was computed under.
  * `lcontrast` builds the estimable functions. Its matrices are asserted
    against what the Type III rule prescribes (Goodnight 1980) - an analytic
    reference rather than another program's output - and the `F` and degrees of
    freedom they produce are compared with SPSS in `val-spss` §4. `contrast`
    takes an `L` the user supplies, so it has no matrix of its own to compare.
  * `lsmeans` and `emmeans` build `L` for least-squares means and are compared
    with SPSS output in `val-spss` §8: the main-effects means, the interaction
    cells, the factor-by-covariate case and the missing-data cells, plus the
    `at` (covariate value) and `pairwise` options. `§8` in the tables points at
    that section of `validation_spss.jl`; the SPSS side lives in
    `spss/lsmeans_run.sps`, and the Metida numbers behind it in
    `references/lsmeans_probe.csv` (regenerated by `lsmeans_probe.jl`).
  * Constructors, front ends and predicates - `LMM`, `VarEffect`, `@covstr`,
    `fit!`, `isfitted`, `coefnames` - are not quantities. They are exercised in
    every validated model, and a wrong result in any of them would move the
    values that are compared. `@lmmformula` and `coeftable` appear in no
    validation file at all: they are covered by the functional suite only.
  * `bootstrap`, `rand`, `rand!` and multiple imputation are simulation
    machinery: they are checked for internal consistency and for reproducibility
    under a fixed seed, which is what can be asserted about them.

