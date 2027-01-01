# Multiple imputation

`impute` supports two backends for a fitted linear mixed model:

- `:conditional`: corrected one-step conditional Gaussian imputation;
- `:mice`: iterative fully conditional specification for response and covariates.

The conditional mean is

```math
E(x_{miss}\mid x_{obs}=a)=\mu_1+\Sigma_{12}\Sigma_{22}^{-1}(a-\mu_2),
```

with conditional covariance

```math
\Sigma_{miss\mid obs}=\Sigma_{11}-\Sigma_{12}\Sigma_{22}^{-1}\Sigma_{21}.
```

Use `burnin` for MICE. For `:conditional`, independent draws are the default;
`refine = true` enables a separate iterative imputation/refit refinement and is
not a Markov-chain burn-in. `pool` applies Rubin rules and Barnard–Rubin degrees
of freedom. `miboot` remains experimental and does not replace pooled inference.
Each returned imputation owns its model journal: `result.lmm[i].log` records the
fit and resulting θ for that imputation and is not overwritten by later fits.

## Conditional Gaussian imputation

### Metida.milmm

```@docs
Metida.milmm
```

### Metida.miboot

```@docs
Metida.miboot
```

## MICE and pooling

[`Metida.impute`](@ref) and [`Metida.pool`](@ref) provide the newer API, including
burn-in, PMM, user-specified predictors, convergence status, and confidence intervals.
See [Multiple imputation study](multiple_imputation.md) for the procedure and validation.
