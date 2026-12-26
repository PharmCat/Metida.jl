# Parametric bootstrap

### Metida.bootstrap
```@docs
Metida.bootstrap
```

### Metida.nvar
```@docs
Metida.nvar
```

### Metida.tvar
```@docs
Metida.tvar
```

### Metida.straps
```@docs
Metida.straps
```

### Metida.sdstraps
```@docs
Metida.sdstraps
```

### Metida.thetastraps
```@docs
Metida.thetastraps
```

## Recommended studentized interval

For fixed-effect coefficients, use `method = :studentized`:

```julia
br = Metida.bootstrap(lmm; n = 1999, double = false, del = false)
confint(br; method = :studentized)
```

The same method is available experimentally for the current two-stage scheme:

```julia
br2 = Metida.bootstrap(lmm; n = 999, double = true, del = false)
confint(br2; method = :studentized)
```

The previous `method = :bp` is retained for compatibility.

## Calibrated double bootstrap (experimental)

[`Metida.calibrated_bootstrap`](@ref) performs nested coverage calibration and differs from the current `double = true` algorithm.

## Indirect bootstrap (experimental)

[`Metida.indirect_bootstrap`](@ref) performs iterative simulation-based bias correction.

## Small-sample interval study

[Methods, mathematical notation, implementation, simulation programme, and results](bootstrap_ci_research.md).
