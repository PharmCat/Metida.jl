# Bootstrap confidence intervals for small samples: methods, implementation, and results

This document describes a study of intervals for a scalar fixed effect in a Gaussian linear mixed model. The main question is which bootstrap variant provides valid coverage when the number of independent subjects is small, rather than merely producing a shorter interval.

## Production API

The recommended production interval for fixed-effect coefficients is `confint(br; method = :studentized)` after `bootstrap(...; double = false)`. For `double = true`, the same method remains experimental. The previous `method = :bp` is retained for compatibility.

`calibrated_bootstrap` implements classical double bootstrap with nested coverage calibration, while `indirect_bootstrap` implements simulation-based bias correction. Both are experimental and are not special defaults for small samples. Their `:boundary`, `:fit_failure`, `:insufficient_replicates`, `:calibration_limit`, and `:nonestimable` statuses produce `(NaN, NaN)` and are displayed by `show`.

Production validation is implemented in `docs/validation/bootstrap_ci_production.jl` with `selftest`, `external`, `pilot`, `confirm`, and `verify` modes. Decisions and numerical results are recorded in `verification_gates.csv` and `decision.csv` after the corresponding stage completes.

## 1. Model and common notation

For subject `i=1,\ldots,G`:

```math
y_i=X_i\beta+Z_i u_i+\varepsilon_i,\qquad
u_i\sim(0,G_i),\quad \varepsilon_i\sim(0,R_i),
```

```math
V_i=\operatorname{Var}(y_i)=Z_iG_iZ_i'+R_i.
```

Covariance parameters are denoted by `\theta`. In Metida, variance components are represented by standard deviations `\sigma`, not variances `\sigma^2`. The target is `\psi=c'\beta`, where `c` selects the treatment/formulation contrast. For fixed `\theta`:

```math
\widehat\beta=C(\theta)\sum_i X_i'V_i^{-1}y_i,\qquad
C(\theta)=\left(\sum_iX_i'V_i^{-1}X_i\right)^{-1},
```

```math
\widehat{\operatorname{SE}}(\widehat\psi)=\sqrt{c'C(\widehat\theta)c},\qquad
T=\frac{\widehat\psi-\psi}{\widehat{\operatorname{SE}}(\widehat\psi)}.
```

All bootstrap fits use REML. Let `q_\alpha` be the empirical `\alpha` quantile of `T^*`. Then:

```math
CI_{1-\alpha}=\left[
\widehat\psi-q_{1-\alpha/2}\widehat{SE},
\widehat\psi-q_{\alpha/2}\widehat{SE}
\right].
```

A point estimate alone does not establish interval quality. The study evaluates coverage, both tail errors, length, availability, and failures.

## 2. Parametric bootstrap

### 2.1. Parametric bootstrap-t, `pb_t`

**Implementation.** After fitting, set `\widehat G_i=G_i(\widehat\theta)` and `\widehat R_i=R_i(\widehat\theta)`. For each replicate `b=1,\ldots,B`:

```math
u_i^{*(b)}\sim N(0,\widehat G_i),\qquad
\varepsilon_i^{*(b)}\sim N(0,\widehat R_i),
```

```math
y_i^{*(b)}=X_i\widehat\beta+Z_i u_i^{*(b)}+\varepsilon_i^{*(b)}.
```

The model is refitted, producing `\widehat\psi^{*(b)}` and `SE^{*(b)}`. The pivot is:

```math
T^{*(b)}=\frac{\widehat\psi^{*(b)}-\widehat\psi}{SE^{*(b)}}.
```

Its quantiles enter the common studentized interval.

**Rationale.** Under a correctly specified parametric model, the bootstrap reproduces the estimator distribution, including uncertainty from estimating `\theta`. Studentization often improves the order of the coverage error relative to a simple percentile interval under regularity conditions. This is an asymptotic property, not a small-sample guarantee: covariance boundaries, few subjects, and misspecification can invalidate it.

**Study implementation.** `research/bootstrap_ci/methods.jl`: `ri_samples`, `ri_t_result`; repeated implementation: `metida_methods.jl`: `repeated_samples`, `repeated_t_result`.

### 2.2. Percentile and basic, `pb_percentile`, `pb_basic`

The same `\widehat\psi^{*(b)}` are used without studentization:

```math
CI_{\mathrm{percentile}}=
\left[q_{\alpha/2}(\widehat\psi^*),q_{1-\alpha/2}(\widehat\psi^*)\right],
```

```math
CI_{\mathrm{basic}}=
\left[2\widehat\psi-q_{1-\alpha/2}(\widehat\psi^*),
2\widehat\psi-q_{\alpha/2}(\widehat\psi^*)\right].
```

**Rationale.** The percentile interval reflects the shape of the bootstrap distribution, while the basic interval reflects its displacement from the original estimate. They can be useful under skewness and bias, but they do not account for changing SE across replicates and usually have less accurate coverage.

**Study implementation.** `percentile_interval`, `basic_interval` in `methods.jl`.

### 2.3. BCa, `pb_bca`

BCa applies bias correction `z_0` and acceleration `a`. A finite-count-stabilized variant is used:

```math
z_0=\Phi^{-1}\left(\frac{\#\{\widehat\psi^*<\widehat\psi\}+0,5}{B+1}\right).
```

Let `\widehat\psi_{(-i)}` be the estimate after deleting subject `i`, and `\bar\psi_{(\cdot)}` the mean jackknife estimate:

```math
a=\frac{\sum_i(\bar\psi_{(\cdot)}-\widehat\psi_{(-i)})^3}
{6\left[\sum_i(\bar\psi_{(\cdot)}-\widehat\psi_{(-i)})^2\right]^{3/2}}.
```

For `z_\alpha=\Phi^{-1}(\alpha)`, the adjusted quantile probability is:

```math
\alpha_{\mathrm{adj}}=\Phi\left(z_0+
\frac{z_0+z_\alpha}{1-a(z_0+z_\alpha)}\right).
```

The interval uses the corresponding quantiles of `\widehat\psi^*`.

**Rationale.** BCa accounts for bias and nonconstant skewness and has a high asymptotic order of accuracy under regularity. With few subjects, the jackknife is unstable, and covariance boundaries can make the correction extreme or undefined.

**Study implementation.** `bca_interval`, `ri_jackknife`, `repeated_jackknife`; entire subjects, not individual observations, are deleted.

## 3. Two-stage parametric Metida scheme, `metida2s_t`, `metida2s_percentile`

This is the current `Metida.bootstrap(..., double=true)` algorithm, not classical double bootstrap.

**Stage I.** Generate `B` datasets from the fitted LMM and store `\widehat\theta^{*(b)}` after each fit.

**Stage II.** For every `\widehat\theta^{*(b)}`, generate one dataset:

```math
y_i^{**(b)}\sim N\left(X_i\widehat\beta,
V_i(\widehat\theta^{*(b)})\right).
```

Refit it and use `\widehat\psi^{**(b)}` and `SE^{**(b)}` for studentized or percentile intervals.

**Rationale.** The scheme propagates covariance-parameter uncertainty into the second stage. With one second-stage sample per `\theta^*`, it remains a particular two-stage algorithm; it does not perform the coverage calibration used in classical double bootstrap.

**Study implementation.** `ri_metida_two_stage`; the actual Metida path is `repeated_two_stage` in `metida_methods.jl`.

## 4. Residual / semiparametric two-stage bootstrap, `residual_t`, `residual_percentile`

First compute BLUP random effects and conditional residuals:

```math
\widetilde u_i=\widehat G_iZ_i'\widehat V_i^{-1}(y_i-X_i\widehat\beta),
```

```math
\widetilde e_i=y_i-X_i\widehat\beta-Z_i\widetilde u_i.
```

Whiten the residuals to preserve `R_i`:

```math
\widehat R_i=L_iL_i',\qquad
\widetilde\eta_i=L_i^{-1}\widetilde e_i.
```

Center and scale the `\widetilde u_i` to fitted `G`; center and scale pooled `\widetilde\eta` to unit variance. Resample random-effect vectors by subject and innovations from the pooled set with replacement:

```math
y_i^*=X_i\widehat\beta+Z_i u_i^*+L_i\eta_i^*.
```

Refit each replicate and use studentized or percentile intervals.

**Rationale.** The hierarchy and fitted covariance are preserved while the error distribution becomes empirical rather than normal. With few subjects, the empirical random-effect distribution is itself unstable, and BLUP shrinkage distorts its variance; scaling only partly compensates for this.

**Study implementation.** `ri_residual` in `fast_core.jl`; `repeated_residual_source`, `repeated_residual_response` in `metida_methods.jl`.

## 5. Two-stage wild bootstrap, `wild_rademacher_t`, `wild_webb_t`

### 5.1. Null restriction

For `\psi_0` (zero in the simulations), compute a restricted estimate with the same `\widehat\theta`:

```math
\widehat\beta_0=\widehat\beta-
\widehat C c(c'\widehat C c)^{-1}(c'\widehat\beta-\psi_0).
```

Compute `\widetilde u_{i0}` and whitened residuals `\widetilde\eta_{i0}` from this restricted fit.

### 5.2. Weights and generation

Independent subject weights `w_i` and observation weights `v_{ij}` satisfy `E(w)=E(v)=0` and `Var(w)=Var(v)=1`. Generate:

```math
y_i^0=X_i\widehat\beta_0+
Z_i(w_i\widetilde u_{i0})+
L_i(v_i\odot\widetilde\eta_{i0}),
```

where `\odot` denotes the componentwise product.

Rademacher:

```math
w=\pm1\quad\text{with probability }1/2.
```

Webb weights, each with probability `1/6`:

```math
\left\{-\sqrt{3/2},-1,-\sqrt{1/2},
\sqrt{1/2},1,\sqrt{3/2}\right\}.
```

### 5.3. Interval

Because data are generated under `H_0`, the pivot is centered on `\psi_0`, not on unrestricted `\widehat\psi`:

```math
T^*=\frac{\widehat\psi^*-\psi_0}{SE^*}.
```

Its quantiles are used to invert the studentized interval. This distinction is required: centering on `\widehat\psi` creates artificial displacement. That error was detected during the pilot, corrected, and all wild results were recomputed with the same seeds.

**Rationale.** Wild weights do not require normal errors and retain the fitted residual shapes. Rademacher gives a symmetric distribution; Webb assigns more weight to the tails and can help with very few clusters. A finite set of possible weights, BLUP shrinkage, and covariance misspecification limit accuracy at small `G`.

**Study implementation.** `ri_wild`, `ri_weight`; `repeated_wild_response`. Rademacher was additionally checked by exhaustive enumeration on a small example. This two-stage LMM variant is not identical to the econometric wild cluster bootstrap in `boottest`.

## 6. Cluster/case bootstrap, `cluster_t`, `cluster_percentile`

Entire subjects are resampled with replacement. Every duplicated subject receives a new identifier so that the model treats it as an independent cluster. All `X_i,y_i` and the within-subject structure are preserved. The model is refitted and studentized or percentile intervals are used.

**Rationale.** With independent identically distributed clusters and `G\to\infty`, the method nonparametrically reproduces between-cluster variability. With few subjects, the number of unique subjects is small, the distribution is coarsely discrete, and some categorical terms disappear. Such replicates count as failures and enter availability.

**Study implementation.** `ri_cluster`; `repeated_cluster_data`. Model-construction and optimizer errors are not silently discarded.

## 7. Classical double bootstrap, `double_t`

This is nested studentized-interval calibration, distinct from `metida2s`.

1. Generate outer sample `b=1,\ldots,B_1` from the original fitted model and fit it, obtaining `\widehat\psi_b^*` and `SE_b^*`.
2. Generate `B_2` inner samples from each outer fit and construct inner bootstrap-t intervals for each candidate `\alpha`.
3. On a 30-point log-spaced grid `[0,001;0,4]`, estimate how often each inner interval covers the original `\widehat\psi`, which is the true value in the outer world.
4. Select `\alpha^*` giving outer coverage `0.95`. Apply it to the outer pivot:

```math
T_b^*=\frac{\widehat\psi_b^*-\widehat\psi}{SE_b^*}.
```

**Rationale.** The second level estimates the coverage error of the first bootstrap and can improve its order. The cost is `B_1B_2` fits per dataset and additional Monte Carlo error in calibration. Grid limits and plateaus are stored in `adjusted_alpha` and `status`.

**Study implementation.** `ri_double_bootstrap`; `repeated_double` was implemented, but the repeated confirm was not run because of its cost. The main budget was `B_1=199`, `B_2=99`; sensitivity used `399×199`.

## 8. Indirect inference / simulation-based bias correction, `indirect_t`

Let `\gamma` be the target coefficient in the simulation model, and `\bar\psi^*(\gamma)` the mean estimator over `B` parametric samples with fixed fitted `\widehat\theta`. Iterate:

```math
\gamma_{k+1}=\gamma_k+
\left(\widehat\psi-\bar\psi^*(\gamma_k)\right).
```

The goal is to find `\gamma_\infty` for which the simulated mean matches the observed estimate. Stop when the update is at most `0,001\,SE`, with at most three iterations. Generate a new sample at `\gamma_\infty`:

```math
T^*=\frac{\widehat\psi^*-\gamma_\infty}{SE^*}.
```

The resulting quantiles enter the studentized interval for the observed `\widehat\psi`. The full correction `\gamma_\infty-\widehat\psi`, iteration count, and calibration status are stored.

**Rationale.** Indirect inference tunes generator parameters so that an auxiliary statistic matches the observed one. This removes estimator bias relative to the simulation DGP. For a linear fixed effect in a correctly specified LMM, the estimator is usually unbiased, so a large improvement should not be expected. Only the target coefficient was calibrated; covariance parameters stayed fitted, making this a limited exploratory variant.

**Study implementation.** `indirect_fit` in `indirect.jl`; `repeated_indirect_fit` in `indirect_repeated.jl`.

## 9. Analytical references

Satterthwaite and Kenward–Roger were used as references, not as bootstrap candidates:

```math
CI=\widehat\psi\pm t_{1-\alpha/2,\nu}\widehat{SE}.
```

For Satterthwaite, `\nu` is estimated using derivatives of `c'C(\theta)c` and the inverse REML Hessian `A`:

```math
\nu=\frac{2(c'C(\widehat\theta)c)^2}{g'Ag},\qquad
g=\nabla_\theta(c'C(\theta)c).
```

KR uses adjusted covariance and corresponding denominator degrees of freedom. Implementation: `ri_analytic` in `methods.jl` and `analytic_reference.jl`.

REB0/REB1/REB2 were run only in R `lmeresampler` for external comparison. There was no corresponding Julia candidate in the ranking, so REB is excluded from conclusions about the best method.

## 10. Simulation programme

### 10.1. Random-intercept core

The data-generating model is:

```math
y_{ij}=\beta_0+\beta_1 treatment_{ij}+u_i+\varepsilon_{ij},
\qquad \beta_0=\beta_1=0,
```

```math
\sigma_e=1,\qquad
\sigma_u=\sqrt{\frac{ICC}{1-ICC}}.
```

Treatment alternates within each subject, with the initial level determined by subject number. Baseline `m=4`, independent subjects `G=6,12,24`; `G=48` is a reference.

Primary scenarios:

- normal `G=6,12,24`, `ICC=0,5`;
- `ICC=0,1` and `0,9` at `G=12`;
- standardized `t_5` at `G=6,12`;
- centered lognormal with unit variance;
- `0,9N(0,1)+0,1N(0,25)`, scaled by the mixture SD `\sqrt{3,4}`;
- deterministic unbalanced design with two to four observations;
- heteroskedastic residuals depending on treatment and normalized to RMS=1;
- boundary `\sigma_u=0`.

Secondary scenarios: `G=48`, `m=2`, and `m=8`.

### 10.2. Repeated/crossover

The model is `var ~ sequence + period + formulation`, with CSH random effects and DIAG repeated errors. Parameters:

```math
\theta=(0,4555843;\ 0,3676562;\ \rho;\ 0,1436824;\ 0,2056574).
```

Scenarios use `G=6,12,24` and `\rho=0,8,0,99,1,0`; true fixed effects are zero. The main contrast is formulation.

### 10.3. Fast REML for random intercept

For `V_i=\sigma_e^2(I+\delta J_{m_i})`, `\delta=\sigma_u^2/\sigma_e^2`:

```math
A(\delta)=\sum_i\left(X_{ci}'X_{ci}+
\frac{m_i\bar x_i\bar x_i'}{1+m_i\delta}\right),
```

```math
q(\delta)=q_w+\sum_i\frac{m_i\bar y_i^2}{1+m_i\delta}
-b(\delta)'\widehat\beta(\delta).
```

The profile estimate is `\widehat\sigma_e^2=q/(N-p)`, and the one-dimensional criterion is optimized over `\delta` by Brent's method:

```math
(N-p)\log\widehat\sigma_e^2+
\sum_i\log(1+m_i\delta)+\log\det A(\delta).
```

Sufficient statistics are computed once per dataset. Implementation: `ri_fit` in `fast_core.jl`; it was checked against Metida, MixedModels.jl, and R/lme4 and does not modify the package.

### 10.4. Budgets and reproducibility

| Stage | Outer datasets `N` | Bootstrap |
|---|---:|---:|
| Pilot | 500 per scenario | `B=199`; double `99×49` |
| Confirm primary | 10 000 | `B=999` |
| Confirm secondary | 2 000 | `B=999` |
| Classical double confirm | 2 000 on three normal scenarios | `199×99` |
| Nonnested sensitivity | 2 000 on `G=6,12` | `B=1999` |
| Double sensitivity | 500 on `G=6,12` | `399×199` |
| Repeated pilot | 500 on each of 9 scenarios | `B=199` |

Dataset seed: `offset + scenario_index×1_000_000 + replicate`; pilot and confirm use different offsets. Every method receives the same outer dataset. Raw CSV stores estimate, SE, endpoints, coverage, both tail errors, width, availability, failures, boundary, runtime, and calibration parameters. Resume retains only complete replicates.

### 10.5. Metrics and selection rule

- empirical coverage and a two-sided 95% Wilson CI;
- `P(\psi<lower)` and `P(\psi>upper)`;
- mean and median length;
- availability, outer/bootstrap failures, boundary rate, runtime;
- paired differences against `pb_t` on common datasets with Holm correction.

The working zone is availability ≥99%, coverage `[0,94;0,96]`, and each tail error `[0,02;0,03]`. The primary ranking is the worst absolute coverage error across primary scenarios. Differences smaller than Monte Carlo uncertainty are not declared victories.

## 11. Implementation checks

1. **Numerical self-tests, 44/44 PASS:** REML against Metida and MixedModels.jl, restricted `\beta_0`, Webb moments, generator moments, studentized endpoints, alpha calibration, unbalanced generation, indirect inference.
2. **Exhaustive enumeration:** all Rademacher weights were enumerated on a small example; mean response matched the restricted mean.
3. **Independent R oracle:** observed `\beta`, SE, `\sigma_u`, and `\sigma_e` matched `lme4`; parametric and case bootstrap passed prespecified distributional gates against `lmeresampler` with 2000 replicates. Wild differs as expected: the study variant is null-imposed, while the R variant is unrestricted.
4. **Mutation checks, 6/6 PASS:** shrinking CI reduces coverage, dropping replicates reduces availability, and coverage inversion is detected by paired analysis.
5. **Raw gates:** no duplicates, consistent coverage, lengths, tails, and calibrated alpha range; 90/90 on confirm and 54/54 on combined repeated.
6. **Standard `Pkg.test()`: PASS**, including regression guards, acceptance, and Aqua.
7. **Defect review:** the pilot detected incorrect wild-pivot centering. After changing it to `(β^*−β_0)/SE^*`, regression checks were added and all wild rows were recomputed with the same seeds.

## 12. Results and conclusions

### 12.1. Main conclusion

For the fixed treatment effect in a Gaussian random-intercept LMM, the practical choice in this study is **parametric bootstrap-t (`pb_t`)**. **Residual/semiparametric bootstrap-t (`residual_t`)** performed almost identically.

Only these two methods satisfied every prespecified working-zone requirement across all 12 primary scenarios. Their worst coverage errors were `0,0087` and `0,0090`; the `0,0003` difference does not support declaring a winner.

On the three normal scenarios `G=6,12,24`, Rademacher and Webb wild-t were formally slightly better by worst-case error (`0,0071` and `0,0078` versus `0,0085` for `pb_t`), but paired comparisons with `pb_t` after Holm correction did not establish an advantage. Wild-t is therefore a reasonable alternative, not a proven winner.

`indirect_t` behaved almost like `pb_t` and showed no advantage. Classical double bootstrap was more expensive and wider, with coverage `0,962` at `G=24`; it is not recommended as a default. Percentile, basic, BCa, and cluster/case bootstrap substantially undercovered at small `G`.

### 12.2. Normal random-intercept scenarios

| Scenario | Method | N | Coverage | 95% Wilson CI | Lower | Upper | Width |
|---|---|---|---|---|---|---|---|
| ri_n6_normal_i50 | pb_t | 10000 | 0.9415 | [0.9367; 0.9459] | 0.0292 | 0.0293 | 1.576 |
| ri_n6_normal_i50 | residual_t | 10000 | 0.9418 | [0.9370; 0.9462] | 0.0289 | 0.0293 | 1.578 |
| ri_n6_normal_i50 | wild_rademacher_t | 10000 | 0.9429 | [0.9382; 0.9473] | 0.0281 | 0.0290 | 1.572 |
| ri_n6_normal_i50 | wild_webb_t | 10000 | 0.9422 | [0.9375; 0.9466] | 0.0284 | 0.0294 | 1.567 |
| ri_n6_normal_i50 | indirect_t | 10000 | 0.9415 | [0.9367; 0.9459] | 0.0291 | 0.0294 | 1.576 |
| ri_n6_normal_i50 | double_t | 2000 | 0.9495 | [0.9390; 0.9583] | 0.0285 | 0.0220 | 1.765 |
| ri_n12_normal_i50 | pb_t | 10000 | 0.9494 | [0.9449; 0.9535] | 0.0267 | 0.0239 | 1.073 |
| ri_n12_normal_i50 | residual_t | 10000 | 0.9484 | [0.9439; 0.9526] | 0.0270 | 0.0246 | 1.074 |
| ri_n12_normal_i50 | wild_rademacher_t | 10000 | 0.9490 | [0.9445; 0.9531] | 0.0270 | 0.0240 | 1.070 |
| ri_n12_normal_i50 | wild_webb_t | 10000 | 0.9467 | [0.9421; 0.9509] | 0.0276 | 0.0257 | 1.069 |
| ri_n12_normal_i50 | indirect_t | 10000 | 0.9484 | [0.9439; 0.9526] | 0.0267 | 0.0249 | 1.073 |
| ri_n12_normal_i50 | double_t | 2000 | 0.9520 | [0.9417; 0.9605] | 0.0280 | 0.0200 | 1.170 |
| ri_n24_normal_i50 | pb_t | 10000 | 0.9480 | [0.9435; 0.9522] | 0.0260 | 0.0260 | 0.740 |
| ri_n24_normal_i50 | residual_t | 10000 | 0.9479 | [0.9434; 0.9521] | 0.0262 | 0.0259 | 0.741 |
| ri_n24_normal_i50 | wild_rademacher_t | 10000 | 0.9478 | [0.9433; 0.9520] | 0.0266 | 0.0256 | 0.740 |
| ri_n24_normal_i50 | wild_webb_t | 10000 | 0.9473 | [0.9427; 0.9515] | 0.0265 | 0.0262 | 0.740 |
| ri_n24_normal_i50 | indirect_t | 10000 | 0.9470 | [0.9424; 0.9512] | 0.0265 | 0.0265 | 0.741 |
| ri_n24_normal_i50 | double_t | 2000 | 0.9620 | [0.9527; 0.9695] | 0.0230 | 0.0150 | 0.800 |

Double has `N=2_000`; all other rows have `N=10_000`. At `G=24`, the positive coverage difference between double and `pb_t` remained significant after Holm correction (`p=0,030`), consistent with overcoverage and greater width.

### 12.3. Ranking across all primary scenarios

| Method | Complete | Working zone | Max abs error | Mean abs error | Width | Min availability |
|---|---|---|---|---|---|---|
| pb_t | yes | yes | 0.0087 | 0.0038 | 1.087 | 1.0000 |
| residual_t | yes | yes | 0.0090 | 0.0038 | 1.086 | 1.0000 |
| indirect_t | yes | no | 0.0088 | 0.0041 | 1.087 | 1.0000 |
| metida2s_t | yes | no | 0.0101 | 0.0044 | 1.084 | 1.0000 |
| wild_webb_t | yes | no | 0.0106 | 0.0052 | 1.074 | 1.0000 |
| wild_rademacher_t | yes | no | 0.0110 | 0.0044 | 1.076 | 1.0000 |
| pb_basic | yes | no | 0.0306 | 0.0147 | 1.030 | 1.0000 |
| pb_percentile | yes | no | 0.0309 | 0.0144 | 1.030 | 1.0000 |
| pb_bca | yes | no | 0.0346 | 0.0203 | 1.035 | 1.0000 |
| metida2s_percentile | yes | no | 0.0359 | 0.0171 | 1.018 | 1.0000 |
| residual_percentile | yes | no | 0.0371 | 0.0187 | 1.012 | 1.0000 |
| cluster_t | yes | no | 0.0568 | 0.0333 | 1.097 | 1.0000 |
| cluster_percentile | yes | no | 0.0675 | 0.0400 | 0.989 | 1.0000 |
| double_t | no | no | — | — | — | 0.0000 |

`double_t` is incomplete in this table because it ran only on three normal scenarios; its comparison is shown separately below.

`indirect_t` formally missed the working zone only because its upper-tail error in the heteroskedastic scenario was `0,0304` against the `0,03` threshold. Its coverage and width are almost identical to `pb_t`; this does not indicate a practically important deterioration.

### 12.4. Ranking on the three normal scenarios that included double

| Method | Working zone | Max abs error | Mean abs error | Width |
|---|---|---|---|---|
| wild_rademacher_t | yes | 0.0071 | 0.0034 | 1.127 |
| wild_webb_t | yes | 0.0078 | 0.0046 | 1.125 |
| residual_t | yes | 0.0082 | 0.0040 | 1.131 |
| pb_t | yes | 0.0085 | 0.0037 | 1.130 |
| indirect_t | yes | 0.0085 | 0.0044 | 1.130 |
| metida2s_t | no | 0.0101 | 0.0044 | 1.125 |
| double_t | no | 0.0120 | 0.0048 | 1.245 |
| pb_basic | no | 0.0306 | 0.0165 | 1.059 |
| pb_percentile | no | 0.0309 | 0.0171 | 1.059 |
| pb_bca | no | 0.0342 | 0.0195 | 1.064 |
| metida2s_percentile | no | 0.0359 | 0.0202 | 1.042 |
| residual_percentile | no | 0.0371 | 0.0216 | 1.040 |
| cluster_t | no | 0.0507 | 0.0275 | 1.133 |
| cluster_percentile | no | 0.0675 | 0.0409 | 1.022 |

### 12.5. Robustness: coverage in nonstandard scenarios

| Scenario | Method | Coverage | Lower | Upper | Width |
|---|---|---|---|---|---|
| ri_n12_normal_i10 | pb_t | 0.9484 | 0.0255 | 0.0261 | 0.896 |
| ri_n12_normal_i10 | residual_t | 0.9473 | 0.0263 | 0.0264 | 0.896 |
| ri_n12_normal_i10 | wild_rademacher_t | 0.9451 | 0.0272 | 0.0277 | 0.882 |
| ri_n12_normal_i10 | wild_webb_t | 0.9458 | 0.0271 | 0.0271 | 0.881 |
| ri_n12_normal_i10 | indirect_t | 0.9473 | 0.0263 | 0.0264 | 0.896 |
| ri_n12_normal_i90 | pb_t | 0.9443 | 0.0288 | 0.0269 | 1.147 |
| ri_n12_normal_i90 | residual_t | 0.9455 | 0.0278 | 0.0267 | 1.147 |
| ri_n12_normal_i90 | wild_rademacher_t | 0.9432 | 0.0286 | 0.0282 | 1.144 |
| ri_n12_normal_i90 | wild_webb_t | 0.9418 | 0.0295 | 0.0287 | 1.143 |
| ri_n12_normal_i90 | indirect_t | 0.9447 | 0.0284 | 0.0269 | 1.147 |
| ri_n6_t5_i50 | pb_t | 0.9452 | 0.0274 | 0.0274 | 1.532 |
| ri_n6_t5_i50 | residual_t | 0.9460 | 0.0278 | 0.0262 | 1.527 |
| ri_n6_t5_i50 | wild_rademacher_t | 0.9439 | 0.0283 | 0.0278 | 1.508 |
| ri_n6_t5_i50 | wild_webb_t | 0.9436 | 0.0284 | 0.0280 | 1.502 |
| ri_n6_t5_i50 | indirect_t | 0.9450 | 0.0279 | 0.0271 | 1.531 |
| ri_n12_t5_i50 | pb_t | 0.9511 | 0.0241 | 0.0248 | 1.055 |
| ri_n12_t5_i50 | residual_t | 0.9502 | 0.0239 | 0.0259 | 1.054 |
| ri_n12_t5_i50 | wild_rademacher_t | 0.9491 | 0.0243 | 0.0266 | 1.045 |
| ri_n12_t5_i50 | wild_webb_t | 0.9470 | 0.0260 | 0.0270 | 1.044 |
| ri_n12_t5_i50 | indirect_t | 0.9513 | 0.0241 | 0.0246 | 1.055 |
| ri_n12_lognormal_i50 | pb_t | 0.9530 | 0.0240 | 0.0230 | 0.940 |
| ri_n12_lognormal_i50 | residual_t | 0.9510 | 0.0255 | 0.0235 | 0.928 |
| ri_n12_lognormal_i50 | wild_rademacher_t | 0.9456 | 0.0270 | 0.0274 | 0.882 |
| ri_n12_lognormal_i50 | wild_webb_t | 0.9451 | 0.0280 | 0.0269 | 0.884 |
| ri_n12_lognormal_i50 | indirect_t | 0.9517 | 0.0250 | 0.0233 | 0.940 |
| ri_n12_contaminated_i50 | pb_t | 0.9445 | 0.0280 | 0.0275 | 0.997 |
| ri_n12_contaminated_i50 | residual_t | 0.9430 | 0.0287 | 0.0283 | 0.988 |
| ri_n12_contaminated_i50 | wild_rademacher_t | 0.9390 | 0.0310 | 0.0300 | 0.963 |
| ri_n12_contaminated_i50 | wild_webb_t | 0.9394 | 0.0315 | 0.0291 | 0.963 |
| ri_n12_contaminated_i50 | indirect_t | 0.9455 | 0.0277 | 0.0268 | 0.997 |
| ri_n12_unbalanced_i50 | pb_t | 0.9476 | 0.0265 | 0.0259 | 1.189 |
| ri_n12_unbalanced_i50 | residual_t | 0.9465 | 0.0267 | 0.0268 | 1.190 |
| ri_n12_unbalanced_i50 | wild_rademacher_t | 0.9465 | 0.0258 | 0.0277 | 1.180 |
| ri_n12_unbalanced_i50 | wild_webb_t | 0.9464 | 0.0262 | 0.0274 | 1.179 |
| ri_n12_unbalanced_i50 | indirect_t | 0.9460 | 0.0262 | 0.0278 | 1.189 |
| ri_n12_heteroskedastic_i50 | pb_t | 0.9413 | 0.0292 | 0.0295 | 1.068 |
| ri_n12_heteroskedastic_i50 | residual_t | 0.9410 | 0.0297 | 0.0293 | 1.066 |
| ri_n12_heteroskedastic_i50 | wild_rademacher_t | 0.9460 | 0.0264 | 0.0276 | 1.097 |
| ri_n12_heteroskedastic_i50 | wild_webb_t | 0.9446 | 0.0273 | 0.0281 | 1.094 |
| ri_n12_heteroskedastic_i50 | indirect_t | 0.9412 | 0.0284 | 0.0304 | 1.067 |
| ri_n12_zero_random | pb_t | 0.9518 | 0.0252 | 0.0230 | 0.836 |
| ri_n12_zero_random | residual_t | 0.9522 | 0.0249 | 0.0229 | 0.836 |
| ri_n12_zero_random | wild_rademacher_t | 0.9514 | 0.0248 | 0.0238 | 0.824 |
| ri_n12_zero_random | wild_webb_t | 0.9519 | 0.0246 | 0.0235 | 0.824 |
| ri_n12_zero_random | indirect_t | 0.9523 | 0.0252 | 0.0225 | 0.836 |

### 12.6. Repeated/crossover pilot

| Method | Working zone | Max abs error | Mean abs error | Width | Min availability |
|---|---|---|---|---|---|
| wild_rademacher_t | no | 0.0342 | 0.0158 | 0.320 | 0.9980 |
| residual_t | no | 0.0342 | 0.0140 | 0.321 | 0.9980 |
| pb_t | no | 0.0362 | 0.0163 | 0.318 | 0.9980 |
| indirect_t | no | 0.0363 | 0.0156 | 0.317 | 0.9960 |
| metida2s_t | no | 0.0382 | 0.0145 | 0.317 | 0.9940 |
| metida2s_percentile | no | 0.0482 | 0.0210 | 0.296 | 0.9940 |
| wild_webb_t | no | 0.0562 | 0.0185 | 0.317 | 0.9980 |
| pb_basic | no | 0.0602 | 0.0294 | 0.283 | 0.9980 |
| pb_percentile | no | 0.0622 | 0.0272 | 0.283 | 0.9980 |
| pb_bca | no | 0.0702 | 0.0312 | 0.284 | 0.9980 |
| residual_percentile | no | 0.0863 | 0.0356 | 0.270 | 0.9980 |
| cluster_t | no | 0.1023 | 0.0419 | 0.323 | 0.9980 |
| cluster_percentile | no | 0.1664 | 0.0744 | 0.247 | 0.9980 |

Here `N=500`, so this ranking is preliminary. Rademacher, residual-t, parametric-t, and indirect-t are close; at `G=6`, every method showed substantial coverage or tail errors. Nested double was not run for repeated because of its computational cost.

### 12.7. Analytical reference, `N=500`

| Scenario | Method | N | Coverage | Lower | Upper | Width |
|---|---|---|---|---|---|---|
| ri_n6_normal_i50 | analytic_satter | 500 | 0.9300 | 0.0300 | 0.0400 | 1.478 |
| ri_n6_normal_i50 | analytic_kr | 500 | 0.9460 | 0.0240 | 0.0300 | 1.589 |
| ri_n12_normal_i50 | analytic_satter | 500 | 0.9420 | 0.0320 | 0.0260 | 1.033 |
| ri_n12_normal_i50 | analytic_kr | 500 | 0.9460 | 0.0300 | 0.0240 | 1.070 |
| ri_n24_normal_i50 | analytic_satter | 500 | 0.9520 | 0.0240 | 0.0240 | 0.733 |
| ri_n24_normal_i50 | analytic_kr | 500 | 0.9540 | 0.0240 | 0.0220 | 0.745 |

KR is competitive on normal random-intercept scenarios, but this reference has a smaller `N` and is not included in the overall confirm ranking.

### 12.8. Sensitivity to the number of bootstrap replicates

- For nonnested methods, increasing `B=999 → 1999` changed coverage on common datasets by at most **0.0035**.
- For classical double, changing `199×99 → 399×199` changed coverage by at most **0.0040**, while the largest mean absolute change in the two endpoints was **0.253**.

Nonnested coverage is stable. For double, endpoints and width depend noticeably on the nested Monte Carlo budget even when coverage is stable.

### 12.9. Scope limitations

The conclusions concern a scalar fixed effect in a Gaussian LMM and the investigated sizes and distributions. They do not extend to variance components, random-effect predictions, GLMMs, or other estimands. Wild bootstrap was used in a specific two-stage null-imposed form; other implementations can behave differently. REB was included only as an R-oracle sensitivity and not in the Julia-candidate ranking. Repeated/crossover requires a larger confirm before a practical recommendation.
