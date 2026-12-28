# Multiple imputation: conditional Gaussian and MICE

## Scientific correction

The previous conditional Gaussian implementation computed the conditional mean with the wrong sign. The correct conditional mean is

```math
E(x_{miss}\mid x_{obs}=a)=\mu_1+\Sigma_{12}\Sigma_{22}^{-1}(a-\mu_2).
```

A scalar regression test verifies mean `6` rather than the former `−6`. Conditional covariance remains

```math
\Sigma_{miss\mid obs}=\Sigma_{11}-\Sigma_{12}\Sigma_{22}^{-1}\Sigma_{21}.
```

The observed covariance block is inverted through a checked Cholesky solve. Singular blocks fail explicitly rather than being regularized silently.

## Conditional backend

For each subject, `V_i=Z_iG_iZ_i'+R_i` determines the conditional Gaussian distribution of missing responses. Fully observed subjects use the marginal distribution. Observed cells are preserved, and the original model is not modified.

Independent conditional draws are the default. `refine = true` enables iterative imputation/refit refinement with a separate stopping rule; this is a stochastic-EM-style refinement, not an MCMC burn-in or posterior sampler.

## MICE backend

For every incomplete variable, MICE fits a conditional model using the other model variables and, where applicable, subject indicators or a Gaussian random-intercept model. Continuous variables use a Bayesian Gaussian linear model or predictive mean matching. Binary variables use logistic models, and unordered categorical variables use multinomial logit models. Categorical outputs are restricted to the original levels.

The default sequence is:

1. Initialize missing cells using marginal means or modes.
2. Run independent imputation chains, each with `burnin + maxit` conditional updates.
3. Keep every `thin`-th imputed dataset.
4. Refit the LMM on each completed dataset.
5. Check chain means, finite values, level consistency, and fit status.

A chain is marked `:not_converged` when the relative change between the first and second halves of its mean exceeds `convergence_tol`. Additional statuses include `:boundary`, `:fit_failure`, `:invalid_imputation`, and `:nonestimable`.

## Pooling

For `m` completed fits:

```math
\bar\beta=\frac1m\sum_j\widehat\beta_j,\qquad
\bar U=\frac1m\sum_j\widehat{\operatorname{Var}}(\widehat\beta_j),
```

```math
B=\frac1{m-1}\sum_j(\widehat\beta_j-\bar\beta)^2,\qquad
T=\bar U+(1+1/m)B.
```

Barnard–Rubin degrees of freedom combine the Rubin small-sample DDF with the observed-data DDF. With complete-data residual DDF `\nu_0`,

```math
r=(1+1/m)B/\bar U,\qquad
\nu_{old}=(m-1)(1+1/r)^2,\qquad
\lambda=(1+1/m)B/T,
```

```math
\nu_{obs}=\frac{\nu_0+1}{\nu_0+3}\nu_0(1-\lambda),\qquad
\nu=\frac{\nu_{old}\nu_{obs}}{\nu_{old}+\nu_{obs}}.
```

`confint` uses the corresponding `t_\nu` quantile. The limiting cases `m = 1` and `B = 0` use `\nu = \nu_{obs}`; infinite old and observed components reduce to the finite component. Rank-deficient coefficients retain `coef = 0`, `SE = NaN`, and `CI = (NaN, NaN)`.

## Validation

`docs/validation/multiple_imputation.jl` implements `selftest`, `external`, `pilot`, `confirm`, and `verify`. Raw data, fit summaries, diagnostics, and metadata are written to ignored `docs/validation/output/multiple_imputation`.

The external check compares pooled estimates, standard errors, and Barnard–Rubin DDF with R `mice::pool`, using Bayesian normal imputation in both implementations. Remaining differences between conditional chains and RNG streams are recorded as `EXPECTED_MISMATCH` when a tolerance is exceeded. Simulation scenarios cover MCAR, MAR, MNAR sensitivity, response-only and response+covariate missingness, nonmonotone missingness in balanced repeated measurements, `G = 6, 12, 24`, ICC `0.1, 0.5, 0.9`, zero random variance, heavy-tailed errors, and heteroskedasticity. MNAR is a sensitivity scenario, not a claim that MICE is valid for that mechanism.

Long simulations and MCMC are not part of `Pkg.test()`. The standard test suite covers conditional moments, MICE behavior, Rubin pooling, RNG, and failure contracts. NUTS Bayesian MI is postponed and is not part of this implementation.

## Validation results

### External agreement

The aligned Julia/R check used 1000 Bayesian-normal imputations and the same predictor formulas. All checks passed: the maximum absolute pooled-estimate difference was `0.00441` (tolerance `0.1`), the maximum symmetric standard-error ratio was `1.0204` (tolerance `1.1`), and the maximum symmetric Barnard–Rubin DDF ratio was `1.0700` (tolerance `1.1`). The external gate in `verification_gates.csv` is `PASS`.

### Confirmatory simulation

The confirm phase used 2000 replicates per primary scenario and 1000 for the MNAR sensitivity scenario, with 20 imputations, five burn-in iterations, and ten post-burn-in updates per chain. Coverage is calculated among replicates with an available finite 95% interval; availability is reported separately. Width is the mean interval width for each method.

| Scenario | N | Conditional coverage | MICE coverage | Conditional availability | MICE availability | Width, conditional / MICE |
|---|---:|---:|---:|---:|---:|---:|
| `mcar_n6` | 2000 | 0.939 | 0.929 | 0.951 | 0.899 | 1.698 / 1.752 |
| `mcar_n12` | 2000 | 0.955 | 0.940 | 0.996 | 0.946 | 1.195 / 1.233 |
| `mcar_n24` | 2000 | 0.957 | 0.945 | 1.000 | 0.943 | 0.831 / 0.842 |
| `mar_n12` | 2000 | 0.977 | 0.906 | 0.994 | 0.925 | 1.579 / 1.765 |
| `response_only_n12` | 2000 | 0.941 | 0.941 | 0.997 | 0.943 | 1.102 / 1.125 |
| `icc10_n12` | 2000 | 0.951 | 0.944 | 0.732 | 0.665 | 1.006 / 1.065 |
| `icc90_n12` | 2000 | 0.958 | 0.946 | 1.000 | 0.981 | 1.348 / 1.394 |
| `t5_n12` | 2000 | 0.950 | 0.934 | 0.990 | 0.937 | 1.181 / 1.224 |
| `hetero_n12` | 2000 | 0.929 | 0.935 | 0.941 | 0.881 | 1.796 / 1.968 |
| `zero_n12` | 2000 | 0.955 | 0.943 | 0.484 | 0.438 | 0.953 / 1.010 |
| `mnar_n12` | 1000 | 0.929 | 0.840 | 0.996 | 0.879 | 1.583 / 2.722 |

MICE did not show uniformly better coverage than conditional Gaussian imputation. Its MAR coverage was below nominal in this design, and its MNAR sensitivity result was clearly inadequate, as expected when the missingness assumptions are violated. The zero-random-variance scenario had low availability for both methods, so its conditional coverage is not sufficient evidence for routine use. Both methods remain `EXPERIMENTAL`; these results do not establish a new production default.

Raw replicates, metadata, `summary.csv`, `decision.csv`, and `verification_gates.csv` are retained under `docs/validation/output/multiple_imputation`. The generated output is reproducible with the validation script but is not included in the package source delivery.
