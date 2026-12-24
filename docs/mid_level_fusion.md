# Mid-level fusion

Each source is first summarized by a few scores, and a single model is fitted to the scores of all sources. The general
aspects, such as arguments, optimization and results, are described in [Data fusion](fusion.md).

```text
xrf (100 x 700) --PLS, 5 latent variables--> 5 scores --+
                                                        +--> 100 x 8 --fused_preprocessing--> final model
nir (100 x 300) --PLS, 3 latent variables--> 3 scores --+
```

```python
from auto_datafusion import MidLevelFusion, SourceSpec, make_multisource_regression

data = make_multisource_regression(
    n_samples=130,
    sources=[SourceSpec("xrf", n_features=60, kind="counts"), SourceSpec("nir", n_features=40)],
    random_state=0,
)
X_cal = {name: table[:100] for name, table in data.X.items()}
X_test = {name: table[100:] for name, table in data.X.items()}
y_cal, y_test = data.y[:100], data.y[100:]

settings = {"random_state": 0, "verbose": 0}
result = MidLevelFusion(**settings).run(X_cal, y_cal, X_test, y_test)
print(result.n_components)                          # number of scores of each source
print(result["xrf", "nir"].model.features)          # xrf:LV1, xrf:LV2, ..., nir:LV1, ...
```

## Step by step

Consider 100 samples, XRF with 700 channels and NIR with 300:

1. **One PLS per source.** The number of latent variables with the smallest RMSECV is selected for each source separately,
   from 1 to 10. Suppose 5 for XRF and 3 for NIR.
2. **Scores.** Each PLS converts its source into scores, the coordinates of the samples on the latent variables. XRF becomes
   a matrix of 100 × 5 and NIR one of 100 × 3.
3. **Fused matrix.** The scores are placed side by side: 100 × 8.
4. **Scaling.** `fused_preprocessing`, by default `AutoScaler()`, gives the same variance to all scores.
5. **Final model.** By default, a linear regression with 8 coefficients and an intercept.

The PLS models are the individual models of the sources (`result["xrf"]`) and the number of latent variables is not searched
again in the combinations.

## Final model

| `model` | How it uses the scores |
|---|---|
| `MLRRegressor()`, the default | one coefficient for each score |
| `PLSRegressor()` | summarizes scores that carry the same information in different sources |
| `SVMRegressor()` | allows curved relations between scores and `y` |
| `RFRegressor()` | creates rules such as "if LV1 of XRF > 2"; does not predict values outside the range of calibration |

`MLRRegressor` needs fewer scores than samples. The number of scores is known only after the PLS models are optimized. If the
limit is exceeded, a warning is issued, the combination is registered in `result.failures` and the others continue.

## The scores are learned again in each fold

PLS uses `y` to find the latent variables. Scores computed once, with all samples, hence already contain information about
the samples that are going to be left out. The cross-validation would then be optimistic.

This library fits the PLS of each source **again within each fold**, only with the training samples of that fold, keeping
the number of latent variables. The next table shows the difference. The target consists of **random numbers**, without any
relation to the data. A correct validation has to find an R2 close to zero or negative. The sources have 300 variables and
80 samples, and the experiment was repeated with eight datasets.

<!-- table: mid_random -->

| The scores are learned | Mean R2 | Smallest | Largest |
| --- | --- | --- | --- |
| once, with all samples (incorrect) | 0.45 | 0.03 | 0.96 |
| again within each fold (this library) | -0.05 | -0.19 | 0.11 |

<!-- end of table -->

The number of latent variables itself was chosen with all calibration samples. As in any cross-validation that is not
nested, the RMSECV of the selected number is slightly optimistic. The unbiased estimate is that of the
[test set](concepts.md#not-nested).

## Why there is no `oof` at this level

The high level offers the option [`oof`](high_level_fusion.md#held-out-predictions-step-by-step), in which the final model
is trained with held-out values. It would not be suitable for scores.

Predictions of different folds measure the same quantity, `y`, and may be placed in the same column. **Scores do not.** Each
fold has its own PLS, with its own axes: the second latent variable of one fold is not the second one of another. A column
with held-out scores would mix different quantities, and the final model would then receive new data on yet another set of
axes.

The table shows the median correlation between the scores of a PLS fitted to all samples and the held-out scores of the same
samples, in eight synthetic datasets:

<!-- table: mid_axes -->

| LV1 | LV2 | LV3 | LV4 | LV5 | LV6 |
| --- | --- | --- | --- | --- | --- |
| 0.99 | 0.81 | 0.55 | 0.33 | 0.35 | 0.14 |

<!-- end of table -->

The first latent variable is almost the same in all folds. From the second onwards, the meaning of the column changes
progressively.

The protection that the mid level needs is another one, described in the previous section: the scores are learned again
within each fold when the error is measured.

## Preprocessing

| Argument | Where it acts |
|---|---|
| `preprocessing` | on each source, before the PLS that provides the scores |
| `preprocessing` of the model given in `extractor` | on the same source, after the previous one |
| `fused_preprocessing` | on the scores |

PLS centers the data by itself, but does not scale them. Unlike what occurs at the low level, a scaling step such as
`PoissonScaler` is preserved, because it acts within the PLS of its source:

```python
from auto_datafusion import AutoScaler, PLSRegressor, PoissonScaler, SNV

fusion = MidLevelFusion(
    extractor={"xrf": PLSRegressor(), "nir": PLSRegressor(preprocessing=AutoScaler())},
    preprocessing={"xrf": PoissonScaler(), "nir": SNV()},     # NIR: first SNV, then AutoScaler
    **settings,
)
print(fusion.run(X_cal, y_cal).n_components)
```

## Another interval of latent variables

The interval belongs to the `space` of the tuner, and applies to all PLS models of the fusion:

```python
from auto_datafusion import Tuner

wider = MidLevelFusion(tuner=Tuner(space={"PLSRegressor": {"n_components": (1, 15)}}), **settings)
print(wider.run(X_cal, y_cal).n_components)
```

To use numbers that you already know, turn the search off for PLS with an empty entry. Each source then uses the number of its
own model:

```python
known = MidLevelFusion(
    extractor={"xrf": PLSRegressor(4), "nir": PLSRegressor(3)},
    tuner=Tuner(space={"PLSRegressor": {}}),
    **settings,
)
print(known.run(X_cal, y_cal).n_components)         # {'xrf': 4, 'nir': 3}
```

## Interpretation

```python
model = result["xrf", "nir"].model

table = model.features.assign(coefficient=model.estimator_.coef_)
print(table)                                                      # one coefficient per latent variable

loadings = model.source_models_["xrf"].estimator_.x_loadings_     # 60 channels x latent variables
vip = model.source_models_["xrf"].vip_scores()                    # relevant channels of XRF
```

With `RFRegressor` as the final model, use `model.estimator_.feature_importances_` instead of the coefficients. To obtain the
contribution of each original channel to the final prediction, use [SHAP with `join`](fusion.md#join-and-shap).

## Other extractors

Any model of the package that implements `transform` may be given in `extractor`. PLS is currently the only one. See
[Architecture](architecture.md#extending-the-package) to add another.
