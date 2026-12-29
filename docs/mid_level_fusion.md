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
print(result.n_scores)                              # number of scores of each source
print(result["xrf", "nir"].model.features)          # xrf:LV1, xrf:LV2, ..., nir:LV1, ...
```

## Step by step

Consider 100 samples, XRF with 700 channels and NIR with 300:

1. **One extractor per source**, by default a PLS. The number of latent variables with the smallest RMSECV is selected for each
   source separately, from 1 to 10, with 5 folds. Suppose 5 for XRF and 3 for NIR.
2. **Scores.** Each PLS converts its source into scores, the coordinates of the samples on the latent variables. XRF becomes
   a matrix of 100 × 5 and NIR one of 100 × 3.
3. **Fused matrix.** The scores are placed side by side: 100 × 8.
4. **Scaling.** `fused_preprocessing`, by default `AutoScaler()`, gives the same variance to all scores.
5. **Final model.** By default, a linear regression with 8 coefficients and an intercept.

The extractor of a source is trained once, and the number of latent variables is not searched again in the combinations. Steps 1 and 2
are described in the next section, and step 5 in [Final model](#final-model).

## The extractor

The extractor is an analysis of its own, whose only purpose is to summarize each source in a few columns that retain what is relevant
to `y`. What suits this purpose may differ from what suits the final model, so that the extractor may have settings of its own, given
with `PLSExtractor`.

### The defaults

**Without any instruction, the extractor follows the same defaults as any other PLS of the package:**

| Setting | Default |
|---|---|
| Numbers of latent variables tried | **1 to 10**, all of them |
| Criterion | **RMSECV**: the number with the smallest value is selected |
| Folds | **5**, the same ones used by the sources and the combinations |
| Scaling by the PLS | none (`scale=False`) |

`MidLevelFusion()`, `MidLevelFusion(extractor=PLSExtractor())` and `MidLevelFusion(extractor=PLSRegression(scale=False))` are hence the
same analysis.

### Up to three PLS models

A mid-level fusion may contain PLS models with three different roles. Most doubts about the settings are solved by knowing which one
is meant:

```text
xrf --> extractor --> scores --+
                               +--> final model --> result["xrf", "nir"]
nir --> extractor --> scores --+

xrf --> source on its own ------------------------> result["xrf"]     without fusion, for comparison
nir --> source on its own ------------------------> result["nir"]
```

| Role | Purpose | Settings | Where to see it |
|---|---|---|---|
| **Extractor**, one per source | provides the scores | `PLSExtractor`; what it does not declare follows the fusion | `result.extractors["xrf"]`, `result.n_scores` |
| **Source on its own**, one per source | states the error without fusion, with which the fusions are compared | the `tuner` of the fusion | `result["xrf"]`, rows `source` of the ranking |
| **Final model**, one per combination, only if `model` is a PLS | predicts `y` from the scores | the `tuner` of the fusion | `result["xrf", "nir"]` |

By default, the extractor and the source on its own are **the same model**, trained once.
[They become two](#the-source-on-its-own) when the extractor has settings of its own.

### How to give settings to the extractor

Everything is optional in `PLSExtractor(n_components, criterion, cv, preprocessing, scale)`. In most cases, only the first argument is
necessary, and the others keep the defaults above:

| You write | Latent variables of the extractor |
|---|---|
| `PLSExtractor((1, 15))` | interval: the best number from 1 to 15 |
| `PLSExtractor([2, 4, 6])` | options: the best of these three |
| `PLSExtractor(6)` | always 6, without a search |
| `{"xrf": PLSExtractor((1, 15)), "nir": PLSExtractor(3)}` | one instruction per source; all sources must be present |

```python
from auto_datafusion import PLSExtractor
from sklearn.cross_decomposition import PLSRegression

fusion = MidLevelFusion(
    model=PLSRegression(scale=False),                                      # final model: 1 to 10
    extractor={"xrf": PLSExtractor((1, 15)), "nir": PLSExtractor(3)},
    **settings,
)
separate = fusion.run(X_cal, y_cal, X_test, y_test)

print(separate.n_scores)                                       # NIR: 3
print(separate.extractors["xrf"].search_history)               # 15 numbers, from 1 to 15
print(separate["xrf", "nir"].best_params)                      # latent variables of the final model
```

The messages show the extractors separately, and the ranking states the number of scores of each source in the column `source_models`.

### Where each setting comes from

Each setting is decided **separately**, by the first of these places that states it:

| Setting | 1. Extractor | 2. Fusion | 3. Default |
|---|---|---|---|
| Latent variables | `PLSExtractor((1, 15))` | entry `"PLSRegression"` in the `space` of the tuner | 1 to 10 |
| Criterion | `criterion="maecv"` | `Tuner(criterion=...)` | RMSECV |
| Folds that select the latent variables | `cv=10` | `cv` of `MidLevelFusion` | 5 |
| Scaling by the PLS | `scale=True` | entry `"PLSRegression"` in the `space` of the tuner | `False` |

If only the interval is declared, the criterion and the folds are thus still those of the fusion. The strategy of the tuner, such as
`GeneticSearch()`, does not matter to the extractor: all numbers of latent variables are always tried.

The next table shows the outcome when **the final model is also a PLS**, the case in which the settings are most easily confused.
"Same" means that the source on its own is the extractor itself.

<!-- cases of the extractor -->

| `extractor` | `tuner` | Extractor | Source on its own | Final model |
|---|---|---|---|---|
| omitted | omitted | 1 to 10 | same | 1 to 10 |
| `PLSExtractor((1, 15))` | omitted | 1 to 15 | 1 to 10 | 1 to 10 |
| `PLSExtractor([2, 4, 6])` | omitted | 2, 4 or 6 | 1 to 10 | 1 to 10 |
| `PLSExtractor(6)` | omitted | 6 | 1 to 10 | 1 to 10 |
| omitted | `Tuner(space={"PLSRegression": {"n_components": (1, 3)}})` | 1 to 3 | same | 1 to 3 |
| `PLSExtractor((1, 15))` | `Tuner(space={"PLSRegression": {"n_components": (1, 3)}})` | 1 to 15 | 1 to 3 | 1 to 3 |
| `PLSExtractor(6)` | `Tuner(space={"PLSRegression": {"n_components": (1, 3)}})` | 6 | 1 to 3 | 1 to 3 |
| omitted | `Tuner(space={"PLSRegression": {}})` | 2, with a warning | same | number of `model` |
| `PLSExtractor((1, 15))` | `Tuner(space={"PLSRegression": {}})` | 1 to 15 | same | number of `model` |
| `PLSExtractor(6)` | `Tuner(space={"PLSRegression": {}})` | 6 | same | number of `model` |
| omitted | `None` | 2, with a warning | same | number of `model` |
| `PLSExtractor((1, 15))` | `None` | 1 to 15 | same | number of `model` |
| `PLSExtractor(6)` | `None` | 6 | same | number of `model` |

- "Number of `model`" is what you write in the final model, such as 3 in `MidLevelFusion(model=PLSRegression(3, scale=False))`.
- The final model never tries more latent variables than the scores that it receives. If the interval is larger, it is reduced.
- With `tuner=None`, only what is declared in the extractor is optimized. If nothing is declared either, the extractor uses 2 latent variables,
  the default of scikit-learn, with a warning.
- With another final model, such as `LinearRegression()` or `SVR()`, the first two columns of results are the same.

> **The source on its own follows the tuner.** An interval written for the final model, such as `(1, 3)` in the table, hence also limits
> the PLS with which the fusions are compared.

### Criterion and folds of the extractor

Both are RMSECV and the 5 folds of the fusion unless you write something else. To change them for all models, use the fusion:
`MidLevelFusion(cv=10, tuner=Tuner(criterion="maecv"))`. To change them **only for the extractor**, declare them in it:

```python
fusion = MidLevelFusion(extractor=PLSExtractor((1, 15), criterion="maecv", cv=10), **settings)
special = fusion.run(X_cal, y_cal)

print(special.extractors["xrf"].search_history.columns.tolist())      # n_components, maecv, fold_sd
print(special.ranking[["combination", "n_folds", "RMSE_cv"]])         # still 5 folds and RMSECV
```

- They act **only on the choice of the number of latent variables**. The errors of the ranking always come from the folds of the fusion.
  Otherwise, the models of the ranking would have been evaluated with different samples.
- They need something to choose. With a fixed number, such as `PLSExtractor(6, cv=10)`, they have no effect, and a warning says so.
- They are seldom necessary. In 600 synthetic datasets, selecting the latent variables by MAECV with 10 folds changed the numbers, but the
  error with new samples remained about the same (from -0.4 % to +2.4 % on average, according to the type of data).

### Replicates and folds

If the samples were measured more than once, all measurements of a sample must be [in the same fold](concepts.md#replicates). The
fusion receives the folds, and the extractor follows them without any other instruction:

```python
import numpy as np
from sklearn.model_selection import PredefinedSplit

sample = np.repeat(np.arange(50), 2)                             # 50 samples, each one measured twice
folds = PredefinedSplit(sample % 5)                              # both measurements in the same fold
grouped = MidLevelFusion(extractor=PLSExtractor((1, 15)), cv=folds, **settings)
```

An integer in the extractor, such as `PLSExtractor((1, 15), cv=10)`, is **refused** in this case, because random folds would separate the
measurements of a sample. To use other folds in the extractor, give another splitter that keeps them together.

### The source on its own

The ranking compares each fusion with the best source on its own (`improvement_pct`). The comparison is fair only if the source is
represented by a good individual model.

If the extractor declares its latent variables, criterion or folds, it is no longer necessarily such a model. An extractor fixed at 8
latent variables may provide useful scores and, at the same time, be a poor regression model of its source. For this reason, **a
separate PLS is then optimized by the tuner** for each source, with the preprocessing and the scaling of the extractor. It takes no
part in the fusions.

The table shows the average gain in relation to the best source, in 20 synthetic datasets of each type, if the reference were the
extractor itself and with the separate reference:

<!-- table: extractor_reference -->

| Sources | Extractor | Gain over the extractor itself | Gain over the separate reference (this library) |
| --- | --- | --- | --- |
| little noise | `PLSExtractor((5, 15))` | +59.5 % | +57.9 % |
| little noise | `PLSExtractor(8)` | +62.7 % | +54.5 % |
| much noise | `PLSExtractor((5, 15))` | +14.0 % | +0.4 % |
| much noise | `PLSExtractor(8)` | +17.4 % | -8.8 % |

<!-- end of table -->

With little noise, both references lead to the same conclusion. With much noise, they do not: an extractor fixed at 8 latent variables would
seem to improve the best source by 17 %, although the fusion is 9 % **worse** than a good PLS of that source. The separate reference shows it.

- `result["xrf"]` is always the source on its own, and `result.extractors["xrf"]` is always the extractor. If the extractor has no
  settings of its own, both are the same model.
- With `tuner=None`, or with an empty entry for PLS, nothing optimizes a separate reference. The extractor is then the reference as well.
- The separate reference adds one optimization per source, that is, 5 fits of PLS, one per fold.

### Which interval to use

Start with the default. The next table contains the average of 20 synthetic datasets of each type, with three sources, 100 calibration
samples and `LinearRegression()` as the final model. The errors are divided by the standard deviation of `y`:

<!-- table: extractor_interval -->

| Extractor | Little noise: LVs per source | Little noise: RMSECV | Little noise: RMSEP | Much noise: LVs per source | Much noise: RMSECV | Much noise: RMSEP |
| --- | --- | --- | --- | --- | --- | --- |
| 1 to 3 | 2.4 | 0.481 | 0.455 | 1.4 | 0.721 | 0.735 |
| **1 to 10**, the default | 3.0 | 0.424 | 0.413 | 1.4 | 0.721 | 0.735 |
| 1 to 15 | 3.0 | 0.424 | 0.413 | 1.4 | 0.721 | 0.735 |
| 5 to 15 | 5.2 | 0.320 | 0.327 | 5.0 | 0.829 | 0.799 |
| 8, fixed | 8.0 | 0.346 | 0.308 | 8.0 | 0.905 | 0.871 |

<!-- end of table -->

- **Raising only the upper limit changed nothing.** The extractor selects the number with the smallest RMSECV of the source on its own, which did
  not exceed 10 here. An interval such as `(1, 15)` is useful only if the numbers selected with the default are close to 10.
- **With little noise, more scores helped.** Requiring at least 5 reduced the RMSEP from 0.413 to 0.327. Part of what a source knows is only
  useful together with the other sources, and is lost if the source is optimized on its own.
- **With much noise, more scores harmed.** The same interval increased the RMSEP from 0.735 to 0.799, and 8 fixed latent variables to 0.871,
  because the additional scores contain mainly noise.
- In both types of data, the RMSECV of the fusion indicated correctly whether the default or the interval from 5 to 15 was better.

To decide with your own data, compare the **RMSECV of the fusions**, and never the error of the test set:

```python
options = {"1 to 10": PLSExtractor(), "1 to 15": PLSExtractor((1, 15)), "5 to 15": PLSExtractor((5, 15))}
for label, extractor in options.items():
    tried = MidLevelFusion(extractor=extractor, **settings).run(X_cal, y_cal)
    print(label, tried.n_scores, round(tried.best.metrics.at["cv", "RMSE"], 3))
```

These data have little noise, and the third option has the smallest RMSECV.

### Common mistakes

| You write | What happens | What to write |
|---|---|---|
| `extractor=PLSRegression(6, scale=False)` | the 6 is ignored, with a warning, because the tuner optimizes PLS | `PLSExtractor(6)` |
| `extractor=PLSRegression(2, scale=False)` | the 2 is ignored **without a warning**, because it is the default of scikit-learn and cannot be told apart | `PLSExtractor(2)` |
| `extractor=PLSRegression(scale=False)` with `space={"PLSRegression": {"n_components": (1, 15)}}` | the interval applies to the extractor, to the source on its own **and** to a final PLS | `PLSExtractor((1, 15))` |
| `extractor=Tuner(...)`, or a list | error | one `PLSExtractor`, or a dictionary with one per source |
| `space={"PLSExtractor": ...}` | error: `space` refers to models | the interval in the extractor itself |
| `model=PLSExtractor()`, `Tuner(PLSExtractor())` | error: it contains settings and is not a model | `PLSRegression(scale=False)` |

## Final model

| `model` | How it uses the scores |
|---|---|
| `LinearRegression()`, the default | one coefficient for each score |
| `PLSRegression(scale=False)` | summarizes scores that carry the same information in different sources |
| `SVR()` | allows curved relations between scores and `y` |
| `RandomForestRegressor()` | creates rules such as "if LV1 of XRF > 2"; does not predict values outside the range of calibration |

`LinearRegression` needs fewer scores than samples. The number of scores is known only after the PLS models are optimized. If the
limit is exceeded, a warning is issued, the combination is registered in `result.failures` and the others continue. The same occurs if a final
PLS with a fixed number of latent variables, such as `PLSRegression(5, scale=False)` with `tuner=None`, receives fewer scores than this number.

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
| `preprocessing` | on each source, before the extractor |
| `preprocessing` of the extractor | on the same source, after the previous one |
| `fused_preprocessing` | on the scores |

The default extractor centers the data by itself, but does not scale them. Unlike what occurs at the low level, a scaling step such as
`PoissonScaler` is preserved, because it acts within the PLS of its source. With `PLSExtractor(scale=True)`, which
[autoscales the variables](models.md#plsregression-autoscales-the-variables), it would be canceled, with a warning.

```python
from auto_datafusion import AutoScaler, PoissonScaler, SNV

fusion = MidLevelFusion(
    extractor={"xrf": PLSExtractor(), "nir": PLSExtractor(preprocessing=AutoScaler())},
    preprocessing={"xrf": PoissonScaler(), "nir": SNV()},     # NIR: first SNV, then AutoScaler
    **settings,
)
print(fusion.run(X_cal, y_cal).n_scores)
```

A step common to all sources, or that you consider part of the data, belongs to `preprocessing`. A step that exists only for the
extractor belongs to it. The separate reference, if there is one, receives both.

## Interpretation

```python
from auto_datafusion import vip_scores

model = result["xrf", "nir"].model

table = model.features.assign(coefficient=model.estimator_.coef_)
print(table)                                                      # one coefficient per latent variable

loadings = model.source_models_["xrf"].estimator_.x_loadings_     # 60 channels x latent variables
vip = vip_scores(model.source_models_["xrf"])                     # relevant channels of XRF
```

With `RandomForestRegressor` as the final model, use `model.estimator_.feature_importances_` instead of the coefficients. To
obtain the contribution of each original channel to the final prediction, use [SHAP with `join`](fusion.md#join-and-shap).

## Other extractors

Any regressor with the method `transform` may be given in `extractor`. PLS is the recommended one, and the only one of scikit-learn that gives
several scores for a single target. Others need a small class, such as this principal component regression. They follow the tuner, through
the entry of their class in `space`:

```python
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression


class PCR(RegressorMixin, BaseEstimator):
    """Principal component regression."""

    def __init__(self, n_components=2):
        self.n_components = n_components

    def fit(self, X, y):
        self.pca_ = PCA(self.n_components).fit(X)
        self.regression_ = LinearRegression().fit(self.pca_.transform(X), y)
        return self

    def transform(self, X):
        return self.pca_.transform(X)

    def predict(self, X):
        return self.regression_.predict(self.transform(X))


from auto_datafusion import Tuner

tuner = Tuner(space={"PCR": {"n_components": (1, 10)}})
print(MidLevelFusion(extractor=PCR(), tuner=tuner, **settings).run(X_cal, y_cal).n_scores)
```

The [profile of a model](models.md#profile-of-a-model) makes the entry in `space` unnecessary.
