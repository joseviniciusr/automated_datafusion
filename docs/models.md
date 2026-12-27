# Models

All models share the same interface: `fit(X, y)`, `predict(X)` and `evaluate(X, y, ddof=1)`. Their
`preprocessing` argument accepts `None`, one step or a list [in the order of
execution](preprocessing.md#order-of-the-steps).

| | `PLSRegressor` | `SVMRegressor` | `RFRegressor` | `MLRRegressor` |
|---|---|---|---|---|
| Relationship | linear | linear or nonlinear | nonlinear | linear |
| [Affected by the scale of `X`](#effect-of-scaling) | yes | yes | practically no | no |
| Main hyperparameters | `n_components` | `kernel`, `C`, `epsilon`, `gamma` | `max_features`, `min_samples_leaf`, `max_depth` | none |
| Number of variables | any | any | any | fewer than samples |
| Speed | very fast | fast | slower | immediate |
| Interpretation | scores, VIP, explained variance | limited | through `estimator_` | coefficients |

The fitted scikit-learn object is always available in `estimator_`.

## PLS

```python
from auto_datafusion import AutoScaler, PLSRegressor, load_recipe

data = load_recipe("reference_linear")
X, y = data.X["source_2"], data.y

pls = PLSRegressor(n_components=4, preprocessing=AutoScaler()).fit(X, y)
scores = pls.transform(X)              # 120 samples x 4 latent variables
vip = pls.vip_scores()                 # one value per variable
print(pls.explained_variance())        # percentages for X and y
```

- Variables with VIP above 1 are usually regarded as relevant.
- The cumulative explained variance of `y` equals 100 times the calibration `R2`.
- `X` is always centered by the algorithm. It is scaled only if you request a scaling step.
- `predict_components(X)` returns the predictions with 1, 2, ... latent variables.

## SVM

```python
from auto_datafusion import SVMRegressor

svm = SVMRegressor(kernel="rbf", C=10, epsilon=0.1, preprocessing=AutoScaler()).fit(X, y)
print(svm.evaluate(X, y).RMSE)
```

- `C` and `epsilon` are in the unit of `y`: errors smaller than `epsilon` are ignored.
- `gamma` depends on the scale of the preprocessed `X`.
- `max_iter` limits the iterations of the solver. If a `ConvergenceWarning` appears, the fit was interrupted,
  usually because `C` is very large or the data were not scaled.
- **During an optimization**, this warning states how many fits were interrupted, for example `(issued 27 times during the
  search)`. They are usually those of candidates with the linear kernel and a large `C`. Such candidates are compared by the
  error that they reached, and the others are not affected. What matters is the selected model: `model.estimator_.fit_status_`
  is 0 if its fit was completed. To avoid the warning, restrict the search to the other
  kernel: `space={**SVMRegressor.default_space(), "kernel": "rbf"}`.

## Random forest

```python
from auto_datafusion import RFRegressor

forest = RFRegressor(n_estimators=100, random_state=0).fit(X, y)
importances = forest.estimator_.feature_importances_
```

- More trees do not cause overfitting; they only take longer. For this reason, `n_estimators` is not part of
  the default search.
- Set `random_state` to obtain the same forest again.

**`max_features`** is the number of variables examined in each split. An integer is the number itself, and a fraction is multiplied by
the number of variables and rounded down, with a minimum of 1. Hence `1` means **one** variable and `1.0`, the default, **all** of them.
Tables and messages preserve this difference.

With few variables, different fractions correspond to the same number:

| Variables | `0.05` | `0.3` | `0.5` | `1.0` |
|---|---|---|---|---|
| 2 | 1 | 1 | 1 | 2 |
| 3 | 1 | 1 | 1 | 3 |
| 4 | 1 | 1 | 2 | 4 |
| 20 | 1 | 6 | 10 | 20 |

The default interval, from 0.05 to 0.5, therefore has no effect with 2 or 3 variables, as in a final forest that joins the predictions of
2 or 3 sources. The other hyperparameters are optimized normally, and a message states the situation. To compare different forests, write
integers: `space={**RFRegressor.default_space(), "max_features": [1, 2]}`.

## Multiple linear regression

```python
from auto_datafusion import MLRRegressor

first_channels = X.iloc[:, :5]                    # 120 samples x 5 variables
mlr = MLRRegressor().fit(first_channels, y)
print(mlr.estimator_.intercept_, mlr.estimator_.coef_)
```

- It has an intercept and no restriction on the coefficients. There are no hyperparameters.
- It needs fewer variables than samples. With more variables, infinitely many solutions fit the data exactly, and an error
  suggests PLS.
- Its main use is as the final model of [data fusion](fusion.md): a few scores (mid level) or predictions (high level).

## Effect of scaling

Autoscaling is frequent before SVM and rare before RF. The reason lies in how each model uses the numbers:

| Model | How it uses the data | Effect of autoscaling |
|---|---|---|
| SVM | compares samples by adding all channels, so that those with larger numbers dominate | important when the channels have different scales |
| PLS | looks for the largest covariance with `y`, in which channels with larger variance have more influence | changes the model; it may help or not, and is a choice |
| RF | examines one channel at a time, with questions such as "is channel 5 > 120?" | practically none |
| MLR | the coefficients compensate for any scale | none |

If channel 5 is divided by 10, the question of the forest becomes "is channel 5 > 12?" and separates **the same samples**.
Only the order of the values within each channel matters, and autoscaling does not change it. Small differences may occur
only from rounding, in samples that lie exactly on a division.

The table shows the RMSEP divided by the standard deviation of `y`, as the average of four synthetic datasets. Each channel was
multiplied by a random factor between 0.01 and 100.

<!-- table: scaling -->

| Model | Without autoscaling | With autoscaling |
| --- | --- | --- |
| SVM | 0.304 | 0.272 |
| PLS | 0.303 | 0.265 |
| RF | 0.501 | 0.501 |

<!-- end of table -->

- **Autoscaling a forest is allowed** and harmless. This is why the default `fused_preprocessing=AutoScaler()` of data fusion
  is also kept with RF.
- The above applies to steps that act **column by column**: autoscaling, Pareto, Poisson, min-max and centering. `SNV`, `MSC`
  and derivatives combine channels of the same sample, change the order of the values and hence affect the forest as well,
  for better or worse.
