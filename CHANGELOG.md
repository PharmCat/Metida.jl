v0.17.7
  * added studentized bootstrap-t confidence intervals for fixed-effect coefficients while retaining the legacy :bp default
  * added experimental calibrated_bootstrap with nested coverage calibration and indirect_bootstrap with simulation-based bias correction
  * added explicit bootstrap boundary, failed-fit, calibration-limit and insufficient-replicate status handling with reproducible RNG
  * fixed bootstrap confint deletion of failed replicates with delrml = true
  * added raneff_table and conditional/marginal predict and residuals for fitted observations
  * added g_shrinkage for empirical component-wise variance shrinkage of random-effect BLUPs
  * Satterthwaite DDF now return NaN at an estimated correlation boundary after independent simulation rejected the constrained alternative
  * confidence intervals propagate unavailable SE/DDF as (NaN, NaN) instead of constructing an invalid t distribution
  * clarified the resolved-diagnostics testset name and documented nonconverged SPSS boundary KR residual DF as an expected mismatch
  * final REML evaluation errors are now recorded through the caller's io/verbose logging path without changing numerical results
  * added MetidaBase 0.16 compatibility and direct Tables/CPUSummary dependencies after removal of transitive APIs
  * delegated compact and borderless table rendering to MetidaBase 0.16 show_table with byte-identical output
  * retained the previous renderers as a fallback for MetidaBase 0.11-0.15

v0.17.6
  * added a narrow categorical contrasts compatibility shim and verified StatsModels 0.7.3-0.7.10 with CategoricalArrays 1
  * made CategoricalArrays a direct runtime dependency and removed its transitive import from MetidaBase
  * normalized scalar coefficient names at the StatsModels boundary without changing numerical paths
  * removed obsolete Effects.jl/TableRegressionModel wrapper remnants; EffectsCoding remains supported
  * added MetidaBase 0.15 compatibility, verified with CategoricalArrays 1.1.1 and PrettyTables 3.5.1
  * retained MetidaBase 0.14.1 compatibility and unchanged text output; both full test configurations pass
  * moved project development guides to devdocs and standardized the package changelog as CHANGELOG.md

v0.17.5
  * removed Metida's use of transitive MetidaBase PrettyTables imports
  * preserved compact and borderless text output with internal renderers and byte-for-byte regression checks

v0.17.4
  * coeftable supports explicit Satterthwaite, containment, residual and Kenward–Roger DDF; the z default remains for 0.17 compatibility
  * the provided-beta inference path now shares the block Cholesky kernel with REML
  * Hessian diagnostics identify non-identifiable covariance directions, including lazy inference after fit!(hes = false)
  * Kenward–Roger covariance and DDF are available through vcov_kr, dof_kr and ddf = :kr; unresolved SPSS parity cases remain registered
  * TOEPH off-diagonal W is independently verified by full ForwardDiff; the SPSS disagreement is recorded as an expected mismatch instead of a broken Metida check
  * the Kenward–Roger second-derivative identity is verified for s10_linc; the SPSS adjusted-covariance difference is recorded as an expected mismatch rather than an implementation defect
  * LSMeans covariate and interaction references are imported from the full SPSS 28 run at binary precision; the corresponding broken marker is resolved
  * rank-deficient LSMeans contrasts are evaluated in the retained basis, so QR pivot choice no longer changes estimability or standard errors across platforms
  * the supplied-beta REML and ML criteria are documented and pinned by algebraic identities without changing their numerical paths
  * Documenter cross-references use documented canonical covariance constructors and the BAND modifier is included in the API manual

v0.14.4
  * optimizations
  
v0.14.3
  * reml function for nlopt
  * separate functions for forward diff
  * minor changes in covstr struct
  * remove syrkblas keyword
  * more Optim methods
  * analytical gradient was tested (commented code, no significant performance until @threads not implemented)
  * LBFGS > BFGS
  * spatial data
  * minor changes

v0.14.2
  * minor optimizations and changes
  * potential bug fix

v0.14.1
  * docs
  * test
  * minor optimization
  * internal structure changes
  * responce name
  * raneff initial realization
  * bootstrap changes (output, two-stage botstrap, api)

v0.14
  * lmmformula
  * Unstructured Covariance (UN)
  * initial functions for analytical gradient vector
  * docs

v0.13
  * Bootstrap
  * MI
  * Changes in types
  * ModelResult changes
  * other changes

v0.12.4
  * optimization
  * random vectors
  * estimates

v0.12.3
  * minor fix

v0.12.2
  * SPPOW
  * SPGAU
  * export spatials
  * θ₂ check in reml
  * better error handling
  * experimental: random data
  * test
  * docs

v0.12.1
  * fix SPEXP satter dof
  * julia 1.7 support
  * minor changes
  * docs

v0.12
  * remake custom types
  * dispatch used
  * changes in printing
  * docs

v0.11.1
  * optimizations
  * fix potential bug

v0.11.0
  * rename anova to typeiii
  * New keywords for fit
  * Threads with Polyester
  * `estimate()` function
  * sweep logdet round-off error correction (negative values)
  * minor output changes
  * varlink function - square and identity
  * fix contrast construction for model with no intercept
  * experimental contrast function
  * C gradient in ModelResult
  * docs
  * test
  * drop missings

v0.10.1
  * MetidaBase 4.0

v0.10.0
  * MetidaBase for abstract types
  * contain DF closer to the truth
  * minor changes

v0.9.2
  * z matrix for random effect
  * contain ddf experimental
  * Experimental Spatial Exponential repeated structure

v0.9.1
  * update deps
  * anova table (experimental)

v0.9.0
  * remove redundant code
  * change in nlopt solver keyword handling

v0.8.0
  * BLAS syrk REML keyword
  * documentation fix
  * set_zero_subnormals remove from REML function

v0.7.1
  * change error handling in REML
  * change rho initial
  * score / ai opt function
  * F value (test)
  * C matrix - pinv to inv
  * minor Show bugfix
  * changes in tests - stable models used
  * export StatsBase methods
  * documentation

v0.7.0
  * optimizations
  * dof_satter multidim method
  * lcontrast
  * add test
  * documentation

v0.6.2
  * minor changes in validation report

v0.6.1
  * add methods for dof_satter
  * add settings for fit!
  * add confint
  * first step scoring
  * initial values minor changes
  * validation & documentation

v0.6.0
  * rho link change
  * TOEPH
  * TOEPHP
  * Rename methods for custom covariance type
  * validation & documentation


v0.5.1
  * dof_satter fix
  * AbstractLMMDataBlocks type

v0.5.0
  * data views structure
  * api changes

v0.4.0
  * Toeplitz
  * ToeplitzParameterized
  * CustomCovarianceType

v0.3.1
  * export fix
  * doc fix

v0.3.0
  * effect model remake
  * subject keyword removed
  * vcov matrix block factor get from all subjects crossing
  * changes in syntaxes
  * less default var effects
  * documentation

v0.2.5
  * hessian isposdef fix
  * check det(G)
  * docs

v0.2.4
  * minor optimizations
  * docs remake
  * split test and validation
  * new test datasets

- 0.2.3
  * FullDummyCoding fix
  * FunctionTerm fix
  * test
  * docs

- 0.2.2
  * random effect zero fix
  * ai-like algo fix
  * dof-satter
  * ranx
  * rholinkf
  * docs

- 0.2.1
  * StatsBase methods
  * ARMA
  * docs

- 0.2.0
  * many changes in VarianceType, covariance structure
  * code cleaning
  * change methods names
  * rmatrix / gmatrix
  * StatsBase methods
  * test and other

- 0.1.13

  * output fix
  * prepare to MetidaNLopt, MetidaCu
  * docs
  * logs
  * code cosmetic
  * fix export
  * coverage

- 0.1.12

- 0.1.11

- 0.1.10

- 0.1.9
  Experimental part completed

- 0.1.0
  Initial
