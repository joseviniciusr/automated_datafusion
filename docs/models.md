# Models

The models are those of scikit-learn, or any other with the same methods. The package does not create models: it optimizes, evaluates and
fuses the ones that you give it.

- **PLS, SVM and random forest** are the main models. They have default intervals of optimization, and most tests of the package use them.
- **Multiple linear regression** is the default final model of the mid-level and high-level fusions.
- **Any other regressor** goes through the same pipelines, as described in [Other models](#other-models).

## A model and its preprocessing

`Regressor(model, preprocessing)` joins a model to the steps that precede it. The steps are `None`, one step or a list
[in the order of execution](preprocessing.md#order-of-the-steps), and are learned again within each fold.

```python
from auto_datafusion import AutoScaler, Regressor, SNV, load_recipe
from sklearn.cross_decomposition import PLSRegression
from sklearn.svm import SVR

data = load_recipe("reference_linear")
X, y = data.X["source_2"], data.y

svm = Regressor(SVR(C=10), [SNV(), AutoScaler()]).fit(X, y)
print(svm.evaluate(X, y).RMSE)
print(svm.C, svm.estimator_.support_.size)      # hyperparameter; attribute of the fitted scikit-learn object
```

**Without preprocessing, give the model itself**, everywhere: `Tuner(SVR())`, `fit_report(SVR(C=10), X, y)`,
`LowLevelFusion(model=SVR())`.

| Method or attribute of `Regressor` | Content |
|---|---|
| `fit(X, y)`, `predict(X)` | training and prediction, preprocessing included |
| `evaluate(X, y, ddof=1)` | [figures of merit](metrics.md) |
| `transform(X)` | scores, if the model computes them, as PLS does |
| `default_space()` | default intervals of optimization; empty if there are none |
| `hyperparameters()` | names and values of all hyperparameters |
| `estimator_` | the fitted object of scikit-learn |

Give an instance, `SVR()`, and not the class, `SVR`. Classes, classifiers, a tuner within a `Regressor` and objects without the
necessary methods are refused before any training, with an explanation.

## `PLSRegression()` autoscales the variables

**In scikit-learn, the default value of `scale` is `True`**: `PLSRegression()` divides each variable by its standard deviation. In spectra,
this gives the same weight to noise and to signal, and may be harmful.

| Written | Autoscales the columns |
|---|---|
| `PLSRegression()` | yes |
| `PLSRegression(scale=False)` | no |
| nothing: default PLS of `LowLevelFusion`, `MidLevelFusion` and `HighLevelFusion` | no |

The package never changes this value, and shows it in all tables and messages. If it undoes a scaling that you chose, a warning says so:

```python
import warnings

from auto_datafusion import ParetoScaler, fit_report

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    fit_report(Regressor(PLSRegression(4), ParetoScaler()), X, y, random_state=0)
print(caught[0].message)      # The scaling of ParetoScaler has no effect: PLSRegression(scale=True) gives ...
```

**`scale=True` or `AutoScaler()`?** Both give the same predictions, scores, VIP and explained variances:

```python
import numpy as np

visible = Regressor(PLSRegression(4, scale=False), AutoScaler()).fit(X, y)
internal = PLSRegression(4, scale=True).fit(X, y)
print(np.allclose(visible.predict(X), internal.predict(X)))      # True
```

`AutoScaler()` is recommended, because it is a visible step whose position among the others is explicit. `scale=True` always acts after all
steps of `preprocessing`. Using both is harmless but redundant.

## Comparison of the main models

| | `PLSRegression` | `SVR` | `RandomForestRegressor` | `LinearRegression` |
|---|---|---|---|---|
| Relationship | linear | linear or nonlinear | nonlinear | linear |
| [Affected by the scale of `X`](#effect-of-scaling) | yes | yes | practically no | no |
| Optimized by default | `n_components` | `kernel`, `C`, `epsilon`, `gamma` | `max_features`, `min_samples_leaf`, `max_depth` | nothing |
| Number of variables | any | any | any | fewer than samples |
| Speed | very fast | fast | slower | immediate |
| Interpretation | scores, VIP, explained variance | limited | importances | coefficients |

All hyperparameters of these classes are listed in [All parameters](#all-parameters).

## PLS

```python
from auto_datafusion import explained_variance, vip_scores

pls = Regressor(PLSRegression(n_components=4, scale=False), AutoScaler()).fit(X, y)
scores = pls.transform(X)                  # 120 samples x 4 latent variables
vip = vip_scores(pls)                      # one value per variable
print(explained_variance(pls, X, y))       # percentages for X and y
```

- Variables with VIP above 1 are usually regarded as relevant.
- `explained_variance` needs the calibration data, which the model does not store. Other data are refused. The cumulative explained
  variance of `y` equals 100 times the calibration `R2`.
- Both functions also accept a `PLSRegression` fitted directly and a tuner whose model is PLS, and refuse any other model.
- `X` is always centered by the algorithm.

## SVM

```python
from auto_datafusion import Tuner

tuner = Tuner(Regressor(SVR(), AutoScaler()), random_state=0, verbose=0).fit(X, y)
print(tuner.best_params_, tuner.best_model_.max_iter)
```

- `C` and `epsilon` are in the unit of `y`: errors smaller than `epsilon` are ignored.
- `gamma` depends on the scale of the preprocessed `X`.
- `max_iter` limits the iterations of the solver. If a `ConvergenceWarning` appears, the fit was interrupted, usually because `C` is very
  large or the data were not scaled. scikit-learn sets no limit, and a single unfavorable candidate might occupy the computer for hours.
  **During a search**, the package therefore uses 100 000, unless you write another value:

  | Written | Limit used |
  |---|---|
  | `SVR()` with a tuner | 100 000 |
  | `SVR(max_iter=5000)` with a tuner | 5 000 |
  | `max_iter` in `space`, whatever the constructor | that of `space`; `-1` removes the limit |
  | `SVR()` without a tuner | none, as in scikit-learn |

  `SVR(max_iter=-1)` is identical to `SVR()`, so that it is not possible to know that it was written. To search without a limit, write
  `"max_iter": -1` in `space`.
- **To use the optimized model elsewhere, take `tuner.best_model_`.** `best_params_` contains only what was searched. `SVR(**best_params_)`
  has no limit of iterations, and hence is a different model if the fit of the winner was interrupted.
- `kernel` also accepts a function that receives two matrices and returns their products. Define it with `def` in a file `.py` that can
  be imported. A `lambda` works in all pipelines, but a result that contains it cannot be saved.
- **During an optimization**, this warning states how many fits were interrupted, for example `(issued 27 times during the
  search)`. They are usually those of candidates with the linear kernel and a large `C`. Such candidates are compared by the
  error that they reached, and the others are not affected. What matters is the selected model: `model.estimator_.fit_status_`
  is 0 if its fit was completed. To avoid the warning, restrict the search to the other
  kernel: `space={**Regressor(SVR()).default_space(), "kernel": "rbf"}`.

## Random forest

```python
from sklearn.ensemble import RandomForestRegressor

forest = Tuner(RandomForestRegressor(n_estimators=30), search=None, random_state=0, verbose=0)
importances = forest.fit(X.iloc[:, :20], y).best_model_.estimator_.feature_importances_
```

- More trees do not cause overfitting; they only take longer. For this reason, `n_estimators` is not part of
  the default search.
- Set `random_state` to obtain the same forest again.
- **`criterion` of the forest is not that of the tuner.** `RandomForestRegressor(criterion="absolute_error")` defines how each tree is
  divided, whereas `Tuner(criterion="maecv")` defines how models are compared.
- **`n_jobs` exists in the forest and in the tuner**, and does not change the result. In an optimization, prefer
  `Tuner(..., n_jobs=-1)`, which trains several candidates at the same time. `RandomForestRegressor(n_jobs=-1)` is useful for a single
  large forest. With both, the two levels compete for the same cores.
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
integers: `space={**Regressor(RandomForestRegressor()).default_space(), "max_features": [1, 2]}`.

## Multiple linear regression

```python
from sklearn.linear_model import LinearRegression

first_channels = X.iloc[:, :5]                    # 120 samples x 5 variables
mlr = fit_report(LinearRegression(), first_channels, y, random_state=0).model
print(mlr.estimator_.intercept_, mlr.estimator_.coef_)
```

- By default, it has an intercept and no restriction on the coefficients, and nothing is optimized.
- `LinearRegression(positive=True)` does not allow negative coefficients. As the final model of a high-level fusion, it gives
  [weights that are not negative](high_level_fusion.md#weights).
- It needs fewer variables than samples. With more variables, infinitely many solutions fit the data exactly, and an error
  suggests PLS.
- Its main use is as the final model of [data fusion](fusion.md): a few scores (mid level) or predictions (high level).

## Other models

A regressor is accepted in every argument that receives a model if it has the methods `fit`, `predict`, `get_params` and `set_params`, as all
those of scikit-learn, XGBoost and LightGBM do. With `transform` as well, it may be the
[extractor](mid_level_fusion.md#other-extractors) of a mid-level fusion. `PLSExtractor` and `PCRExtractor` are not models: they only contain the
[settings of the extractor](mid_level_fusion.md#the-extractor).

```python
from auto_datafusion import HighLevelFusion, RandomSearch
from sklearn.linear_model import Ridge

ridge = Tuner(
    Regressor(Ridge(), AutoScaler()),
    space={"alpha": (0.01, 100, "log")},
    search=RandomSearch(20),
    random_state=0,
    verbose=0,
).fit(X, y)
print(ridge.best_params_)

result = HighLevelFusion(
    source_models=[PLSRegression(scale=False), Regressor(Ridge(), AutoScaler())],
    tuner=Tuner(space={"Ridge": {"alpha": (0.01, 100, "log")}}, search=RandomSearch(20)),
    random_state=0,
    verbose=0,
).run(data.X, y)
print(result.source_selection[["source", "model", "RMSE_cv", "selected"]])
```

**Such a model has no default intervals**, because the package does not know which ones are suitable for it:

| Where | Written | Response |
|---|---|---|
| `Tuner(Ridge())` | no `space` | error, which lists the numeric hyperparameters and shows how to write `space` |
| fusion | `Ridge()`, absent from `space` | trained with the default values of the library, with a warning; the other models are optimized normally |
| fusion | `Ridge(alpha=10)`, absent from `space` | trained with `alpha=10`, without a warning |
| fusion | `Ridge` in `space` | what it contains is optimized |

### A model within another

The hyperparameters of the inner model have names with two underscores, as in scikit-learn. The usual example is `TransformedTargetRegressor`,
which standardizes `y` and returns the predictions to the original unit. Neural networks (`MLPRegressor`) usually need it, and it makes the
hyperparameters of robust regressions independent of the unit of `y`:

```python
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import HuberRegressor
from sklearn.preprocessing import StandardScaler

standardized = TransformedTargetRegressor(HuberRegressor(max_iter=1000), transformer=StandardScaler())
tuner = Tuner(
    Regressor(standardized, AutoScaler()),
    space={"regressor__alpha": (1e-4, 1, "log")},
    search=RandomSearch(5),
    random_state=0,
    verbose=0,
).fit(X, y)
print(tuner.best_params_)
```

- In a fusion, the name in `space` is that of the outer class: `{"TransformedTargetRegressor": {"regressor__alpha": ...}}`. **Two different
  models within the same outer class have the same name**, and therefore share a single entry of `space`. To give each one its own
  intervals, run two fusions.
- Steps within a `Pipeline` of scikit-learn are part of the model. They are executed correctly, but the
  [list of preprocessing steps](preprocessing.md#messages-about-the-steps) shows only `Pipeline`. Write them in `preprocessing` to see them.

### Profile of a model

This section is an **advanced and optional** resource. The package knows more about the four main models than their methods tell: default
intervals, which hyperparameters identify them in a table and which values the size of the data allows. `PROFILES` associates each class with
such a `Profile`, and accepts new entries, which are valid for the current session:

```python
from auto_datafusion import PROFILES, Profile
from auto_datafusion.spaces import Real

PROFILES[Ridge] = Profile(space={"alpha": Real(0.01, 100, log=True, points=5)}, main=("alpha",))
print(Tuner(Ridge(), search=RandomSearch(5), random_state=0, verbose=0).fit(X, y).best_params_)      # no space
del PROFILES[Ridge]
```

| Field of `Profile` | Effect |
|---|---|
| `space` | default intervals; `space` is no longer necessary in the tuner |
| `n_iter` | number of candidates of the default random search |
| `main` | hyperparameters always shown in tables and messages |
| `technical` | hyperparameters that do not change the predictions |
| `fixed` | values used only during a search, as `max_iter` of `SVR` |
| `inactive` | which hyperparameters have no effect with the values of the others |
| `limits` | largest values that the size of the data allows; larger ones are removed from the interval |
| `exhaustive` | the space has a single integer, whose values are always all tried, which allows `one_standard_error` |
| `rescales`, `needs_variation`, `fewer_variables` | `scale=True` autoscales; constant data are refused; more variables than samples are refused |

## All parameters

These are the hyperparameters of the main models, with the names and default values of scikit-learn. All of them may be written in the
constructor and in the [`space`](tuning.md#any-other-hyperparameter) of a tuner, except `random_state`.

| Use | Meaning |
|---|---|
| default | optimized when `space` is omitted |
| space | optimized if `space` contains an interval or a list |
| single value | accepted in `space` only as a single value |
| technical | does not change the predictions, only how they are computed; comparing its values causes a warning |
| – | not accepted in `space` |

The type states how an interval is read: `real` is continuous, `integer` contains whole numbers, `number` follows the
[rule of the number and the fraction](tuning.md#number-or-fraction), and `options` requires a list. For any other model, the type is deduced from
the rules with which scikit-learn verifies its arguments or, in other libraries, from the default value. If this value is `None`, as is usual
in XGBoost, an interval written with integers contains integers.

Technical parameters do not appear in tables, messages and names of models, so that `RandomForestRegressor(n_jobs=4)` is not taken for
another model. All values used are stored in `result.metadata["parameters"]`.

### PLSRegression

| Parameter | Default | Type | Use | Meaning |
|---|---|---|---|---|
| `n_components` | `2` | integer | default | number of latent variables |
| `scale` | `True` | options | single value | divides the variables and the target by their standard deviations; see [above](#plsregression-autoscales-the-variables) |
| `max_iter` | `500` | integer | technical | limit of iterations, of which a single target needs only one |
| `tol` | `1e-06` | real | technical | tolerance of these iterations |
| `copy` | `True` | options | technical | copies the data inside scikit-learn; your data are never modified |

### SVR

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
| `max_iter` | `-1` | integer | space | limit of iterations; `-1` means none, except [during a search](#svm) |
| `cache_size` | `200` | real | technical | memory for the kernel, in MB |
| `verbose` | `False` | options | technical | messages of the solver |

### RandomForestRegressor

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
| `verbose` | `0` | options | technical | messages of scikit-learn |
| `warm_start` | `False` | options | technical | no effect, since each fit creates a new forest |

### LinearRegression

| Parameter | Default | Type | Use | Meaning |
|---|---|---|---|---|
| `positive` | `False` | options | space | forbids negative coefficients |
| `fit_intercept` | `True` | options | space | whether there is an intercept |
| `tol` | `1e-06` | real | space | ignores directions of `X` that are almost redundant; not used with `positive=True` |
| `copy_X` | `True` | options | technical | copies the data inside scikit-learn; your data are never modified |
| `n_jobs` | `None` | integer | technical | threads; no effect with a single target |

### Version of scikit-learn

The package accepts **`scikit-learn>=1.9,<1.10`**, and `requirements.txt` contains the exact version used during the development. To
see the installed version:

```python
import sklearn

print(sklearn.__version__)
```

The range is short on purpose, because a new version may add, remove or reinterpret hyperparameters. Two examples of version 1.9:
`max_samples` started to accept fractions above 1.0, and `tol` of the linear regression, which had no effect on common matrices, started to
have one. The same script could therefore give different results without any message.

- `pip install` respects the range. With `--no-deps`, it is not verified, but `pip check` states any conflict.
- Tests compare the tables above, the profiles of the main models and the installed scikit-learn. The steps to accept a new version are in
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
