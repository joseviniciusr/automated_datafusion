# Models

All models share the same interface: `fit(X, y)`, `predict(X)` and `evaluate(X, y, ddof=1)`. Their
`preprocessing` argument accepts `None`, one step or a list [in the order of
execution](preprocessing.md#order-of-the-steps).

| | `PLSRegressor` | `SVMRegressor` | `RFRegressor` | `MLRRegressor` |
|---|---|---|---|---|
| Relationship | linear | linear or nonlinear | nonlinear | linear |
| [Affected by the scale of `X`](#effect-of-scaling) | yes | yes | practically no | no |
| Optimized by default | `n_components` | `kernel`, `C`, `epsilon`, `gamma` | `max_features`, `min_samples_leaf`, `max_depth` | nothing |
| Number of variables | any | any | any | fewer than samples |
| Speed | very fast | fast | slower | immediate |
| Interpretation | scores, VIP, explained variance | limited | through `estimator_` | coefficients |

Every model accepts **all parameters** of the corresponding scikit-learn estimator, which are listed in
[All parameters](#all-parameters). The fitted scikit-learn object is always available in `estimator_`.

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
- `X` is always centered by the algorithm. It is scaled only if you request it.

**`scale=True` or `AutoScaler()`?** Both divide each variable by its standard deviation and give the same predictions, scores, VIP
and explained variances:

```python
import numpy as np

option = PLSRegressor(n_components=4, scale=True).fit(X, y)
print(np.allclose(option.predict(X), pls.predict(X)))          # True
```

`AutoScaler()` is recommended because it is a visible step, whose position among the others is explicit. `scale=True` always acts
after all steps of `preprocessing`. Using both is harmless but redundant. `scale=True` also divides `y`, which changes nothing in the
result: the predictions return to the original unit.

## SVM

```python
from auto_datafusion import SVMRegressor

svm = SVMRegressor(kernel="rbf", C=10, epsilon=0.1, preprocessing=AutoScaler()).fit(X, y)
print(svm.evaluate(X, y).RMSE)
```

- `C` and `epsilon` are in the unit of `y`: errors smaller than `epsilon` are ignored.
- `gamma` depends on the scale of the preprocessed `X`.
- `max_iter` limits the iterations of the solver. If a `ConvergenceWarning` appears, the fit was interrupted,
  usually because `C` is very large or the data were not scaled. The limit of 100 000 prevents a candidate from occupying the
  computer for hours. `SVMRegressor(max_iter=-1)` removes it, as in scikit-learn.
- `kernel` also accepts a function that receives two matrices and returns their products. Define it with `def` in a file `.py` that can
  be imported. A `lambda` works in an individual model, but it cannot be saved nor used in the sources of `HighLevelFusion`.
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
- **`criterion` of the forest is not that of the tuner.** `RFRegressor(criterion="absolute_error")` defines how each tree is divided,
  whereas `Tuner(criterion="maecv")` defines how models are compared.
- **`n_jobs` exists in the forest and in the tuner**, and does not change the result. In an optimization, prefer
  `Tuner(..., n_jobs=-1)`, which trains several candidates at the same time. `RFRegressor(n_jobs=-1)` is useful for a single large
  forest. With both, the two levels compete for the same cores.
- `max_samples`, the part of the samples that each tree receives, requires `bootstrap=True`.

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

- By default, it has an intercept and no restriction on the coefficients, and nothing is optimized.
- `MLRRegressor(positive=True)` does not allow negative coefficients. As the final model of a high-level fusion, it gives
  [weights that are not negative](high_level_fusion.md#weights).
- It needs fewer variables than samples. With more variables, infinitely many solutions fit the data exactly, and an error
  suggests PLS.
- Its main use is as the final model of [data fusion](fusion.md): a few scores (mid level) or predictions (high level).

## All parameters

The constructors have the names, the meaning and, with two exceptions, the default values of scikit-learn. All of them may also be
written in the [`space`](tuning.md#any-other-hyperparameter) of a tuner, except `random_state` and `preprocessing`.

| Use | Meaning |
|---|---|
| default | optimized when `space` is omitted |
| space | optimized if `space` contains an interval or a list |
| single value | accepted in `space` only as a single value |
| technical | does not change the predictions, only how they are computed; comparing its values causes a warning |
| – | not accepted in `space` |

The type states how an interval is read: `real` is continuous, `integer` contains whole numbers, `number` follows the
[rule of the number and the fraction](tuning.md#number-or-fraction), and `options` requires a list.

Technical parameters do not appear in tables, messages and names of models, so that `RFRegressor(n_jobs=4)` is not taken for another
model. All values used are stored in `result.metadata["parameters"]`.

### PLSRegressor

| Parameter | Default | Type | Use | Meaning |
|---|---|---|---|---|
| `n_components` | `2` | integer | default | number of latent variables |
| `scale` | `False` | options | single value | divides the variables and the target by their standard deviations |
| `max_iter` | `500` | integer | technical | limit of iterations, of which a single target needs only one |
| `tol` | `1e-06` | real | technical | tolerance of these iterations |
| `copy` | `True` | options | technical | copies the data inside scikit-learn; your data are never modified |

### SVMRegressor

| Parameter | Default | Type | Use | Meaning |
|---|---|---|---|---|
| `kernel` | `'rbf'` | options | default | shape of the relationship: `rbf`, `linear`, `poly`, `sigmoid` or a function |
| `C` | `1.0` | real | default | penalty of the errors |
| `epsilon` | `0.1` | real | default | error that is not penalized |
| `gamma` | `'scale'` | real | default | reach of each sample; not used by the linear kernel |
| `degree` | `3` | integer | space | degree of the `poly` kernel |
| `coef0` | `0.0` | real | space | constant of the `poly` and `sigmoid` kernels |
| `tol` | `0.001` | real | space | precision at which the solver stops |
| `shrinking` | `True` | options | space | heuristic that may accelerate the solver |
| `max_iter` | `100000` | integer | space | limit of iterations; `-1` removes it |
| `cache_size` | `200` | real | technical | memory for the kernel, in MB |
| `verbose` | `False` | options | technical | messages of the solver |

### RFRegressor

| Parameter | Default | Type | Use | Meaning |
|---|---|---|---|---|
| `n_estimators` | `100` | integer | space | number of trees |
| `max_depth` | `None` | integer | default | maximum depth of each tree |
| `min_samples_split` | `2` | number | space | samples needed to divide a node |
| `min_samples_leaf` | `1` | number | default | samples that each leaf must keep |
| `max_features` | `1.0` | number | default | variables examined in each division |
| `bootstrap` | `True` | options | space | whether each tree receives a random draw of the samples |
| `random_state` | `None` | – | – | seed |
| `criterion` | `'squared_error'` | options | space | error that each division reduces: `squared_error`, `absolute_error` or `poisson` |
| `min_weight_fraction_leaf` | `0.0` | real | space | minimum fraction of the samples that each leaf must keep |
| `max_leaf_nodes` | `None` | integer | space | maximum number of leaves |
| `min_impurity_decrease` | `0.0` | real | space | smallest gain that justifies a division, in the squared unit of `y` |
| `max_samples` | `None` | number | space | samples that each tree receives |
| `ccp_alpha` | `0.0` | real | space | pruning: penalty of each leaf, in the squared unit of `y` |
| `monotonic_cst` | `None` | options | space | for each variable, 1 if the prediction can only increase with it, -1 if it can only decrease, 0 if free |
| `oob_score` | `False` | options | technical | evaluation with the samples that each tree did not receive, in `estimator_.oob_score_` |
| `n_jobs` | `None` | integer | technical | threads of the forest |
| `verbose` | `0` | integer | technical | messages of scikit-learn |
| `warm_start` | `False` | options | technical | no effect, since each fit creates a new forest |

### MLRRegressor

| Parameter | Default | Type | Use | Meaning |
|---|---|---|---|---|
| `positive` | `False` | options | space | forbids negative coefficients |
| `fit_intercept` | `True` | options | space | whether there is an intercept |
| `tol` | `1e-06` | real | space | ignores directions of `X` that are almost redundant; not used with `positive=True` |
| `copy_X` | `True` | options | technical | copies the data inside scikit-learn; your data are never modified |
| `n_jobs` | `None` | integer | technical | threads; no effect with a single target |

### Differences from scikit-learn

| Parameter | scikit-learn | Here | Reason |
|---|---|---|---|
| `scale` of `PLSRegressor` | `True` | `False` | scaling is a choice of preprocessing, which should be visible and may be harmful, as in many spectra |
| `max_iter` of `SVMRegressor` | `-1`, no limit | `100000` | one difficult candidate could otherwise take hours |

### Version of scikit-learn

The package accepts **`scikit-learn>=1.9,<1.10`**, and `requirements.txt` contains the exact version used during the development. To
see the installed version:

```python
import sklearn

print(sklearn.__version__)
```

The range is short on purpose. The constructors list the parameters of scikit-learn one by one, and a new version may add, remove or
reinterpret some of them. Two examples of version 1.9: `max_samples` started to accept fractions above 1.0, and `tol` of the linear
regression, which had no effect on common matrices, started to have one. The same script could therefore give different results without
any message.

- `pip install` respects the range. With `--no-deps`, it is not verified, but `pip check` states any conflict.
- With a later version, a new parameter would not be accepted here, and a removed one would cause an error in the first fit.
- A test compares the tables above, the constructors and the installed scikit-learn. The steps to accept a new version are in
  [Architecture](architecture.md#accepting-a-new-version-of-scikit-learn).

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
