# Tuning

`Tuner` finds the hyperparameters with the smallest cross-validation error and fits the final model with all
calibration samples. The notebook on [individual models](../examples/01_individual_models.ipynb) shows the three strategies and the search
space in practice.

```python
from auto_datafusion import AutoScaler, RandomSearch, Regressor, Tuner, load_recipe
from sklearn.svm import SVR

data = load_recipe("reference_linear")
X, y = data.X["source_2"], data.y

tuner = Tuner(
    Regressor(SVR(), AutoScaler()),
    search=RandomSearch(n_iter=20),
    space={**Regressor(SVR()).default_space(), "kernel": "rbf"},      # fixed kernel; C, epsilon and gamma are optimized
    criterion="rmsecv",
    cv=5,
    random_state=0,
    verbose=0,
)
tuner.fit(X[:90], y[:90])
print(tuner.best_params_, tuner.best_score_)
print(tuner.search_history_.sort_values("rmsecv").head())
```

## Which strategy to use

| Strategy | PLS | SVM | RF |
|---|---|---|---|
| `search=None` | exhaustive, 10 candidates | random, 60 candidates | random, 30 candidates |
| `RandomSearch` | replaced by the exhaustive search | recommended | recommended |
| `GridSearch` | recommended | [default grid](#default-grid), 60 candidates | [default grid](#default-grid), 16 candidates |
| `GeneticSearch` | replaced by the exhaustive search | for a finer search | possible, but slow |

`LinearRegression` optimizes nothing by default: use it directly, without a tuner. Its options, such as non-negative coefficients, are
compared if `space` contains them, e.g. `space={"positive": [True, False]}`.

[Any other model](models.md#other-models) uses the strategies of the SVM, but requires `space`, because the package has no default intervals for it.

**PLS optimizes only the number of latent variables.** Trying all values is fast and cannot miss
the best one, whereas a random or genetic search could only repeat or skip values. If one of them is
requested, the exhaustive search is executed and a `UserWarning` explains the replacement. The strategy
actually used is stored in `tuner.search_used_`. Each number is fitted separately in each fold: 10 numbers and 5 folds require 50 fits.

### One standard error rule

By default, the number of latent variables with the **smallest RMSECV** is selected. The difference between the smallest value and its
neighbors, however, is often smaller than the uncertainty of the RMSECV itself, which depends on how the samples were divided into
folds. The rule of one standard error selects the **simplest model that cannot be distinguished from the best one**. It is
turned off by default:

```python
from auto_datafusion import GridSearch
from sklearn.cross_decomposition import PLSRegression

rule = Tuner(PLSRegression(scale=False), search=GridSearch(one_standard_error=True), random_state=1, verbose=0)
rule.fit(X[:80], y[:80])
print(rule.best_params_)                                            # {'n_components': 1}
print(rule.search_history_[["n_components", "rmsecv", "fold_sd"]])  # the numbers of the table below
```

How it works, with the values of this example:

1. Each number of latent variables is evaluated by cross-validation, which gives its RMSECV and one RMSE per fold.
2. `fold_sd` is the standard deviation of the RMSE of the folds.
3. The smallest RMSECV is found: 1.321, with 2 latent variables.
4. Its standard error is `fold_sd / √(number of folds)` = 0.177 / √5 = 0.079.
5. The limit is the sum of both: 1.321 + 0.079 = 1.400.
6. The **smallest number of latent variables whose RMSECV does not exceed the limit** is selected: 1.

<!-- table: one_se_example -->

| Latent variables | RMSECV | `fold_sd` | RMSECV up to 1.400 |  |
| --- | --- | --- | --- | --- |
| 1 | 1.327 | 0.239 | yes | selected by the rule |
| 2 | 1.321 | 0.177 | yes | smallest RMSECV |
| 3 | 1.333 | 0.138 | yes |  |
| 4 | 1.343 | 0.128 | yes |  |
| 5 | 1.379 | 0.169 | yes |  |
| 6 | 1.590 | 0.147 | no |  |

<!-- end of table -->

What changes in practice, in 72 divisions of the synthetic datasets into 70 % for calibration and 30 % for testing:

<!-- table: one_se_comparison -->

| Selection | Latent variables, mean | RMSEP / std(y), mean |
| --- | --- | --- |
| smallest RMSECV, the default | 3.5 | 0.736 |
| one standard error | 2.0 | 0.737 |
| difference |  | 0.002 ± 0.006 |

<!-- end of table -->

The rule removed more than one latent variable on average, and the error with new samples was practically the same. The models are
simpler to interpret, not more accurate.

- **When to use it:** if you will interpret loadings or VIP, or if the RMSECV decreases slowly and the minimum lies at a high number.
- **When not to use it:** if the smallest error is the priority. When the RMSECV of the folds varies a lot, the limit is high and the rule
  may select too few latent variables.
- **It is an approximation.** The folds share most of the training samples, so that their errors are not independent, and a deviation
  calculated from 5 values is imprecise.
- **It applies only to PLS**, in which the number of latent variables orders the models from the simplest to the most complex. An SVM or a
  forest has no such order, hence the option is an error in them.
- **In a data fusion**, it applies to every PLS that is optimized: sources, extractors and final model. The other models keep the smallest
  RMSECV. The choice between combinations also uses the smallest RMSECV.

The rule comes from [Breiman et al. (1984)](#references) and is discussed by [Hastie, Tibshirani and Friedman (2009)](#references).

## Search space

**The tuner decides whether a model is optimized; `space` decides what is optimized.**

| `space` | What is optimized | Other hyperparameters |
|---|---|---|
| omitted | the [default space](#default-space) | values of the model |
| `{"epsilon": (0.01, 1, "log")}` | only `epsilon` | values of the model |
| `{"epsilon": (0.01, 1, "log"), "C": 10}` | only `epsilon` | `C=10`; the others, values of the model |
| `{**Regressor(SVR()).default_space(), "kernel": "rbf"}` | the default space, except the kernel | `kernel="rbf"`; the others, values of the model |

"Values of the model" are those of the constructor, such as `SVR(C=10)`, and, if none was given, the default of
the library. The initial message states what is going to happen:

```text
[Tuner] Optimized: epsilon | fixed: kernel=rbf, C=10, gamma=scale
```

Four situations deserve attention:

- **Without `space`, a value of the constructor that belongs to the default space is ignored**, with a warning that shows how
  to keep it.
- **`C` and `epsilon` depend on the unit of `y`.** If one of them appears neither in a manual `space` nor in the constructor, the
  default of the library is used and a warning is issued.
- **A space without anything to optimize is an error**, since a model with fixed values does not need a tuner.
- **An SVM has a limit of 100 000 iterations during a search**, unless you write another one
  ([details](models.md#svm)).

Whenever a value that you wrote is not used, a warning states why and how to keep it. All situations, for all models and for data
fusion, are described in [What happens in each situation](#what-happens-in-each-situation).

### Notation

| Notation | Meaning |
|---|---|
| `(0.1, 100, "log")` | interval on a logarithmic scale |
| `(2, 10)` | interval |
| `["rbf", "linear"]` | list of options |
| `0.1` | fixed value |

Distributions of SciPy are accepted by `RandomSearch`, and dimensions of `sklearn_genetic.space` by
`GeneticSearch`.

### Any other hyperparameter

The default space contains only the hyperparameters that usually matter. **All the others of scikit-learn are accepted as well**, in the
constructor and in `space`, in individual models and in data fusion. The [tables of parameters](models.md#all-parameters) list them.

```python
from auto_datafusion import Regressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor

forest = RandomForestRegressor(n_estimators=20)
few = RandomSearch(5)

# Only what is written.
space = {"ccp_alpha": (0, 0.1), "max_samples": (0.5, 0.9), "criterion": "absolute_error"}
print(Tuner(forest, few, space, random_state=0, verbose=0).fit(X, y).best_params_)

# The default space and one more hyperparameter.
space = {**Regressor(RandomForestRegressor()).default_space(), "max_leaf_nodes": [None, 10, 20]}
print(Tuner(forest, few, space, random_state=0, verbose=0).fit(X, y).best_params_)

# PLS: the number of latent variables is optimized, and the others receive a single value.
space = {"n_components": (1, 15), "scale": False}
print(Tuner(PLSRegression(), space=space, random_state=0, verbose=0).fit(X, y).best_params_)
```

- **Names and values are verified by scikit-learn**, before any fit. A wrong name or value causes its own error, which lists what is
  accepted.
- **Combinations that scikit-learn refuses are discarded** during the search, with a warning that states the reason. An example is
  `max_samples` with `bootstrap=False`.
- **PLS compares only numbers of latent variables.** `scale` is a step of preprocessing. To compare scaled and unscaled data, fit one model
  with each option.
- **Technical parameters**, such as `n_jobs`, do not change the predictions. They are accepted, but comparing them causes a warning.
- `random_state` and `preprocessing` are not accepted in `space`. Give them in the constructor.
- With `GridSearch`, continuous intervals of parameters outside the default space must be written as lists.

More hyperparameters do not necessarily give a better model. With the same number of candidates, a larger space is explored less densely
([details](decisions.md#search)).

### Number or fraction

Four hyperparameters of the random forest accept a number of samples or variables, or a fraction of them: `max_features`,
`max_samples`, `min_samples_leaf` and `min_samples_split`. The rule is that of scikit-learn: **an integer is a number, and a decimal is a
fraction**. It also applies to intervals:

| In `space` | Values tried |
|---|---|
| `"max_samples": (10, 50)` | 10, 11, ..., 50 samples |
| `"max_samples": (0.5, 1)` | from 50 % to 100 % of the samples; one decimal limit is enough |
| `"max_samples": (0, 1)` | fractions, since 0 is not a valid number of samples |
| `"max_features": [1, 1.0]` | one variable, and all variables |

In all other hyperparameters, how the limits are typed makes no difference: `"C": (1, 50)` is continuous, and `"max_depth": (2, 10)`
contains integers.

### Default space

| Model | Default space |
|---|---|
| PLS | `n_components` from 1 to 10, limited by the number of variables and by the size of the folds |
| SVM | `kernel` rbf or linear; `C` 0.1 to 100 × std(y); `epsilon` 0.01 to 0.5 × std(y); `gamma` 0.01 to 10 × 1/(p·Var(X)) |
| RF | `max_features` 0.05 to 0.5; `min_samples_leaf` 1 to 10; `max_depth` None, 4, 8 or 12 |
| any other | none: write `space`, or create a [profile](models.md#profile-of-a-model) |

`Regressor(SVR()).default_space()` returns these intervals as a dictionary, which can be modified. `gamma` is not searched when the
kernel is linear, because it has no effect.

### Intervals proportional to the data

`C` and `epsilon` have the unit of `y`, and `gamma` depends on the scale of `X`. An `epsilon` of 0.1 is
negligible for a target that varies by hundreds and excessive for one that varies by tenths. With
`scale_space_to_data=True`, the default, the **limits of the default intervals** are multiplied by:

- the standard deviation of the calibration `y`, for `C` and `epsilon`;
- `1 / (p Var(X))`, computed from the preprocessed `X` with `p` variables, for `gamma`.

If the standard deviation of `y` is 20, the default interval of `C` becomes 2 to 2000. The data are not
modified. Items copied from `default_space()` are multiplied as well, whereas intervals of your own are used literally.
The factors are stored in `tuner.space_scale_`.
With `scale_space_to_data=False`, the limits of `C` and `epsilon` are used without multiplication and
`gamma` ranges from 1e-5 to 1.

## Exhaustive search with SVM or RF

### Default grid

If no values are given, `GridSearch` uses the following ones. They are points at regular distances, on a logarithmic
scale, **within the default intervals**. The three strategies therefore explore the same region.

| Model | Hyperparameter | Values | Candidates |
|---|---|---|---|
| PLS | `n_components` | 1, 2, ..., 10 | 10 |
| SVM | `kernel` | `rbf`, `linear` | |
| | `C` | 0.1, 1, 10 and 100 × std(y) | |
| | `epsilon` | 0.01, 0.07 and 0.5 × std(y) | |
| | `gamma` | 0.01, 0.1, 1 and 10 × 1/(p·Var(X)) | 60 |
| RF | `max_features` | 5 %, 11 %, 23 % and 50 % of the variables | |
| | `min_samples_leaf` | 1, 2, 5 and 10 | |
| | `max_depth` | unlimited | 16 |

Reasons for these values:

- **Multiplicative steps.** [Hsu, Chang and Lin](#references) found that sequences of `C` and `gamma` that grow
  exponentially are a practical method to identify good values. Their example covers a wider range. Here it is narrower,
  because the values are already proportional to the data.
- **60 candidates for SVM, not 96.** The linear kernel does not use `gamma`, and candidates that would give the same model are
  evaluated only once. This is also the number of candidates of the random search, which makes the two comparable.
- **Forest without a limit of depth.** `min_samples_leaf` already controls the size of the trees. The value 5 is included for
  being the usual default in regression, whereas the usual default of `max_features`, one third of the variables, lies within
  the interval ([Probst et al., 2019](#references)).
- **`n_estimators` is not in the grid.** The number of trees is not a parameter to be tuned: it should only be sufficiently
  high (same reference).

```python
from auto_datafusion import GridSearch

svm = Regressor(SVR(), AutoScaler())
grid = Tuner(svm, search=GridSearch(), random_state=0, verbose=0).fit(X[:90], y[:90])
print(len(grid.search_history_))          # 60 candidates
```

### Values of your own

| In `space` | `GridSearch` tries |
|---|---|
| omitted, or an item of `default_space()` | the default grid |
| `"C": [1, 10, 50]` | exactly these values |
| `"C": (1, 50, "log")` | 4 points of this interval, as many as the default grid has for `C` |
| `"n_components": (1, 20)` | all integers |
| continuous interval without a default number of points, such as `tol` | error before training, which requests a list |

```python
grid = Tuner(
    svm,
    search=GridSearch(),
    space={"kernel": "rbf", "C": [1, 10, 100], "epsilon": [0.1, 0.3], "gamma": "scale"},
    random_state=0,
    verbose=0,
).fit(X[:90], y[:90])
print(len(grid.search_history_))          # 6 combinations
```

## Verifications before training

Everything that can be verified is verified before the first fit, in `Tuner` and in `fit_report`:

1. settings: criterion, folds, options of the strategy;
2. calibration data: format, missing values, indexes of `X` and `y`;
3. test set, in `fit_report`: the same columns in the same order, missing values, size and index of `y_test`;
4. preprocessing: steps that are incompatible with the data or with the test set;
5. hyperparameters: fixed values, **every option of the lists** and the limits of the intervals, according to the rules of
   scikit-learn itself.

An impossible value is hence reported immediately, not after a long search:

```python
try:
    Tuner(svm, space={"kernel": ["rbf", "lin"]}, verbose=0).fit(X[:90], y[:90])
except ValueError as error:
    print(error)          # ... no model was fitted. The 'kernel' parameter ... Got 'lin' instead.
```

## One tuner for several models

In [data fusion](fusion.md#optimization), a single `Tuner` **without a model** serves all models of the fusion, and its
`space` has one entry per model, to which the same rule applies. Outside a fusion, the model is required. The outcome of each
configuration is listed in [Fusion with a tuner and with `space`](#fusion-with-a-tuner-and-with-space). Only the extractor of the mid level
may have [settings of its own](#extractor-of-the-mid-level), which prevail over the tuner.

**The entries have the name of the class**, such as `SVR` or `PLSRegression`. A name that belongs to no model of the fusion has one of two
answers:

| Name in `space` | Response |
|---|---|
| very similar to a model of the fusion (`Rigde`), or a common abbreviation (`SVM`, `RF`) | error, which suggests the correct name |
| any other | warning, because the same tuner may serve fusions with different models |

## Fitted attributes

| Attribute | Content |
|---|---|
| `best_model_` | final model, fitted with all calibration samples |
| `best_params_`, `best_score_` | hyperparameters **selected by the search** and their RMSECV or MAECV; fixed ones are not included |
| `cv_predictions_` | held-out prediction of each calibration sample |
| `search_history_` | table of all candidates |
| `search_used_`, `stop_reason_` | strategy executed and why it ended |
| `space_`, `space_scale_` | search space used and factors applied to it |
| `folds_`, `random_state_` | folds and seed |
| `optimizer_` | original object of the genetic search |

## Practical notes

- `n_jobs=-1` uses all processor cores. The result does not change.
- Ctrl+C always interrupts the search.
- Candidates that fail are discarded, and a warning states how many and why. An error is raised only if all of
  them fail.
- Warnings repeated by many candidates are merged into one with the number of occurrences.
- Messages use the standard `logging` module, logger `auto_datafusion`.

## What happens in each situation

This section lists, case by case, what is optimized, which values are used and how the package responds. Every numbered case is
executed by the tests, which compare the outcome with the table.

The cases assume 100 calibration samples and 5 folds. `X` has 20 variables, unless the case states another number. In the
fusions, the source `xrf` has 20 variables and `nir` has 12.

| Response | When | With `verbose=0` |
|---|---|---|
| – | the request is used as it was written | |
| message | the package describes a decision of its own, taken by default | not shown |
| **warning** | something that you wrote is ignored, replaced or reduced, or nobody chose a value that matters | shown |
| **error** | the request is impossible or ambiguous; no model is fitted | shown |

Each warning is issued once per execution and points to your line of code. The texts are shortened in the tables; the complete
explanations, with the solutions, are in [the list of warnings](#list-of-warnings).

### Where each value comes from

The first rule that applies defines the value of a hyperparameter:

1. **Without a tuner**, that is, a model given directly to `fit_report`, or `tuner=None` in a fusion: the value of the constructor, such
   as `SVR(C=10)`. If it was not given, the default of the library.
2. **With a tuner and without `space`**: the default space is optimized. Everything else comes from the constructor.
3. **With a tuner and with `space`**: only what is written in `space`. An interval or a list is optimized, a single value is fixed,
   and everything else comes from the constructor.

There is one exception, which comes before these rules: what [`PLSExtractor` or `PCRExtractor`](mid_level_fusion.md#the-extractor) declares for
the extractor of the mid level prevails over the tuner. The cases are in [Extractor of the mid level](#extractor-of-the-mid-level).

| Model | Default space | Default search | Default of the library |
|---|---|---|---|
| PLS | `n_components` from 1 to 10 | all values | `n_components=2` |
| SVM | `kernel`, `C`, `epsilon`, `gamma` | random, 60 candidates | `kernel="rbf"`, `C=1`, `epsilon=0.1`, `gamma="scale"` |
| RF | `max_features`, `min_samples_leaf`, `max_depth` | random, 30 candidates | `n_estimators=100`, `max_features=1.0`, `min_samples_leaf=1`, `max_depth=None` |
| MLR | – | – | – |

The principal component regression of `PCRExtractor`, whose entry in `space` is `PCR`, follows the row of PLS, with principal components
instead of latent variables. [Other models](#models-without-a-default-space) have no default space.

A data fusion contains up to four choices. The first and the third are independent searches: what was selected for a source is not
searched again in the combinations. At the mid level, the model of each source is the extractor.

| Order | What is chosen | With `tuner=None` |
|---|---|---|
| 1 | hyperparameters of the model of each source | does not occur, except for what is declared in `PLSExtractor` or `PCRExtractor` |
| 2 | best candidate of each source, if `source_models` is a list | **occurs** |
| 3 | hyperparameters of the final model, in each combination | does not occur |
| 4 | best combination | **occurs** |

### Individual model without a tuner

```python
from auto_datafusion import fit_report
from sklearn.svm import SVR

fit_report(SVR(C=10, epsilon=0.2), X, y)
```

| # | Model | Values used | Response |
|---|---|---|---|
| 1 | `PLSRegression(4, scale=False)` | `n_components=4` | – |
| 2 | `PLSRegression(scale=False)` | `n_components=2` | **warning**: `PLSRegression is going to use n_components=2, the default of the library` |
| 3 | `PLSRegression(50, scale=False)` | – | **error**: `n_components=50, but its maximum is 20` |
| 4 | `SVR(C=10, epsilon=0.2)` | `C=10`, `epsilon=0.2`, `kernel="rbf"`, `gamma="scale"`, `max_iter=-1` | – |
| 5 | `SVR(C=10)` | `C=10`, `epsilon=0.1` | **warning**: `SVR is going to use epsilon=0.1, the default of the library` |
| 6 | `SVR()` | `C=1`, `epsilon=0.1` | **warning**: `SVR is going to use C=1, epsilon=0.1, the default of the library` |
| 7 | `SVR(kernel="linear", C=10, epsilon=0.2, gamma=0.5)` | `C=10`, `epsilon=0.2` | **warning**: `gamma=0.5 set in SVR has no effect with kernel=linear` |
| 8 | `SVR(C=10, epsilon=0.2, degree=5)` | `C=10`, `epsilon=0.2` | **warning**: `degree=5 set in SVR has no effect with kernel=rbf` |
| 9 | `RandomForestRegressor()` | `n_estimators=100`, `max_features=1.0`, `min_samples_leaf=1`, `max_depth=None` | – |
| 10 | `RandomForestRegressor(max_depth=5)` | `max_depth=5`, `n_estimators=100` | – |
| 11 | `LinearRegression()` | – | – |

The random forest does not cause a warning because its default values are usually adequate and do not depend on the unit of `y`, unlike
those of PLS and SVM.

### Individual model with a tuner and without `space`

```python
fit_report(Tuner(SVR(C=10)), X, y)
```

| # | Model | Optimized | Values used | Response |
|---|---|---|---|---|
| 12 | `PLSRegression(scale=False)` | `n_components`, 1 to 10 | – | – |
| 13 | `PLSRegression(scale=False)`, 6 variables | `n_components`, 1 to 6 | – | message: `n_components was limited to 6` |
| 14 | `PLSRegression(4, scale=False)` | `n_components`, 1 to 10 | – | **warning**: `n_components=4 set in PLSRegression will be ignored` |
| 15 | `SVR()` | `kernel`, `C`, `epsilon`, `gamma` | – | – |
| 16 | `SVR(C=10)` | `kernel`, `C`, `epsilon`, `gamma` | – | **warning**: `C=10 set in SVR will be ignored` |
| 17 | `SVR(tol=0.01)` | `kernel`, `C`, `epsilon`, `gamma` | `tol=0.01` | – |
| 18 | `SVR(degree=5)` | `kernel`, `C`, `epsilon`, `gamma` | – | **warning**: `degree=5 set in SVR has no effect with kernel=rbf or linear` |
| 19 | `RandomForestRegressor()` | `max_features`, `min_samples_leaf`, `max_depth` | `n_estimators=100` | – |
| 20 | `RandomForestRegressor(n_estimators=300)` | `max_features`, `min_samples_leaf`, `max_depth` | `n_estimators=300` | – |
| 21 | `RandomForestRegressor(max_depth=5)` | `max_features`, `min_samples_leaf`, `max_depth` | – | **warning**: `max_depth=5 set in RandomForestRegressor will be ignored` |
| 22 | `RandomForestRegressor()`, 3 variables | `max_features`, `min_samples_leaf`, `max_depth` | – | message: `with 3 columns, all values of max_features in the space are equivalent to max_features=1` |
| 23 | `LinearRegression()` | – | – | **error**: `LinearRegression optimizes no hyperparameter by default` |

### Individual model with a tuner and with `space`

```python
fit_report(Tuner(SVR(C=10), space={"epsilon": (0.01, 1, "log")}), X, y)
```

**SVM**

| # | Model | `space` | Optimized | Values used | Response |
|---|---|---|---|---|---|
| 24 | `SVR(C=10)` | `{"epsilon": (0.01, 1, "log")}` | `epsilon` | `C=10`, `kernel="rbf"` | – |
| 25 | `SVR()` | `{"epsilon": (0.01, 1, "log")}` | `epsilon` | `C=1`, `kernel="rbf"` | **warning**: `SVR is going to use C=1, the default of the library` |
| 26 | `SVR()` | `{"epsilon": (0.01, 1, "log"), "C": 10}` | `epsilon` | `C=10` | – |
| 27 | `SVR(C=5)` | `{"epsilon": (0.01, 1, "log"), "C": 10}` | `epsilon` | `C=10` | **warning**: `C=5 set in SVR will be replaced by C=10, fixed in space` |
| 28 | `SVR(C=5, epsilon=0.2)` | `{"C": (1, 100, "log")}` | `C` | `epsilon=0.2` | **warning**: `C=5 set in SVR will be ignored, because space optimizes C` |
| 29 | `SVR()` | `{"kernel": ["rbf", "linear"]}` | `kernel` | `C=1`, `epsilon=0.1` | **warning**: `SVR is going to use C=1, epsilon=0.1, the default of the library` |
| 30 | `SVR(epsilon=0.2)` | `{"kernel": ["linear"], "C": [1, 10, 100]}` | `C` | `kernel="linear"`, `epsilon=0.2` | message: `all 3 combinations of the space, fewer than` |
| 31 | `SVR()` | `{**Regressor(SVR()).default_space(), "kernel": "rbf"}` | `C`, `epsilon`, `gamma` | `kernel="rbf"` | – |
| 32 | `SVR()` | `{**Regressor(SVR()).default_space(), "kernel": "linear"}` | `C`, `epsilon` | `kernel="linear"` | message: `without effect: gamma` |
| 33 | `SVR(kernel="linear")` | `{"C": (1, 100, "log"), "epsilon": 0.2, "gamma": (0.01, 1)}` | `C` | `kernel="linear"`, `epsilon=0.2` | **warning**: `The space of the tuner contains gamma, which has no effect on SVR with kernel=linear` |
| 34 | `SVR(kernel="linear")` | `{"gamma": (0.01, 1)}` | – | – | **error**: `There is nothing to be optimized: gamma has no effect with the other values` |
| 35 | `SVR()` | `{"C": 10}` | – | – | **error**: `There is nothing to be optimized: space contains only fixed values` |
| 36 | `SVR()` | `{}` | – | – | **error**: `There is nothing to be optimized: space is empty` |
| 37 | `SVR()` | `{"c": (1, 10)}` | – | – | **error**: `Invalid parameter 'c' for estimator SVR()` |

A list with a single option is a fixed value.

**PLS**

| # | Model | `space` | Optimized | Response |
|---|---|---|---|---|
| 38 | `PLSRegression(scale=False)` | `{"n_components": (1, 20)}` | `n_components`, 1 to 20 | – |
| 39 | `PLSRegression(scale=False)` | `{"n_components": [2, 4, 6]}` | `n_components`, 2 to 6 | – |
| 40 | `PLSRegression(scale=False)` | `{"n_components": (1, 30)}` | `n_components`, 1 to 20 | **warning**: `n_components was limited to 20` |
| 41 | `PLSRegression(scale=False)` | `{"n_components": (30, 40)}` | – | **error**: `No value of n_components is possible: its maximum is 20` |
| 42 | `PLSRegression(4, scale=False)` | `{"n_components": (1, 5)}` | `n_components`, 1 to 5 | **warning**: `n_components=4 set in PLSRegression will be ignored, because space optimizes n_components` |
| 43 | `PLSRegression(scale=False)` | `{"n_components": 4}` | – | **error**: `use PLSRegression(n_components=4) directly, without a tuner` |
| 44 | `PLSRegression(scale=False)` | `{}` | – | **error**: `use PLSRegression directly, without a tuner` |

**RF and MLR**

| # | Model | `space` | Optimized | Values used | Response |
|---|---|---|---|---|---|
| 45 | `RandomForestRegressor(min_samples_leaf=3)` | `{"max_features": (0.1, 1.0)}` | `max_features` | `min_samples_leaf=3` | – |
| 46 | `RandomForestRegressor(min_samples_leaf=3)` | `{"max_features": (0.1, 1.0), "min_samples_leaf": 5}` | `max_features` | `min_samples_leaf=5` | **warning**: `min_samples_leaf=3 set in RandomForestRegressor will be replaced by min_samples_leaf=5` |
| 47 | `RandomForestRegressor(max_depth=5)` | `{"max_depth": [4, 8, None], "min_samples_leaf": (1, 10)}` | `max_depth`, `min_samples_leaf` | `max_features=1.0` | **warning**: `max_depth=5 set in RandomForestRegressor will be ignored, because space optimizes max_depth` |
| 48 | `RandomForestRegressor()` | `{**Regressor(RandomForestRegressor()).default_space(), "n_estimators": (50, 300)}` | `max_features`, `min_samples_leaf`, `max_depth`, `n_estimators` | – | – |
| 49 | `RandomForestRegressor()` | `{**Regressor(RandomForestRegressor()).default_space(), "max_depth": 4}` | `max_features`, `min_samples_leaf` | `max_depth=4` | – |
| 50 | `RandomForestRegressor()`, 3 variables | `{"max_features": (0.1, 0.5), "max_depth": [4, 8]}` | `max_features`, `max_depth` | – | **warning**: `RandomForestRegressor: with 3 columns, all values of max_features in the space are equivalent to max_features=1` |
| 51 | `RandomForestRegressor()`, 3 variables | `{"max_features": [1, 2, 3]}` | `max_features` | – | message: `all 3 combinations of the space, fewer than` |
| 52 | `LinearRegression()` | `{"C": 10}` | – | – | **error**: `Invalid parameter 'C' for estimator LinearRegression()` |

### Strategy of an individual model

```python
fit_report(Tuner(SVR(epsilon=0.2), search=RandomSearch(20), space={"C": [1, 10, 50]}), X, y)
```

| # | Model | `search` | `space` | Candidates | Response |
|---|---|---|---|---|---|
| 53 | `PLSRegression(scale=False)` | `RandomSearch()` | omitted | 10 | **warning**: `PLSRegression optimizes only n_components, an integer, so RandomSearch was replaced` |
| 54 | `PLSRegression(scale=False)` | `GeneticSearch()` | omitted | 10 | **warning**: `PLSRegression optimizes only n_components, an integer, so GeneticSearch was replaced` |
| 55 | `PLSRegression(scale=False)` | `GridSearch(one_standard_error=True)` | omitted | 10 | – |
| 56 | `SVR()` | `GridSearch(one_standard_error=True)` | omitted | – | **error**: `one_standard_error requires a model that searches a single integer, such as the number of latent variables of PLSRegression` |
| 57 | `SVR()` | omitted | omitted | 60 | – |
| 58 | `RandomForestRegressor()` | omitted | omitted | 30 | – |
| 59 | `RandomForestRegressor()` | `RandomSearch()` | omitted | 60 | – |
| 60 | `SVR()` | `GridSearch()` | omitted | 60 | – |
| 61 | `RandomForestRegressor()` | `GridSearch()` | omitted | 16 | – |
| 62 | `SVR(epsilon=0.2)` | `GridSearch()` | `{"C": (1, 50, "log")}` | 4 | – |
| 63 | `SVR(epsilon=0.2)` | `RandomSearch(20)` | `{"C": [1, 10, 50]}` | 3 | **warning**: `RandomSearch(n_iter=20) is going to evaluate only 3 candidates of SVR` |
| 64 | `SVR(epsilon=0.2)` | `RandomSearch()` | `{"C": [1, 10, 50]}` | 3 | message: `all 3 combinations of the space, fewer than n_iter=60` |

`RandomSearch()` always means 60 candidates. The 30 candidates of the random forest apply only if `search` is omitted.

### Fusion without optimization

```python
from auto_datafusion import HighLevelFusion, LowLevelFusion
from sklearn.cross_decomposition import PLSRegression
from sklearn.svm import SVR

sources = {"xrf": X, "nir": data.X["source_1"]}
models = {"xrf": SVR(C=10, epsilon=0.2), "nir": PLSRegression(3, scale=False)}
HighLevelFusion(source_models=models, tuner=None).run(sources, y)
```

| # | Fusion | Values used | Response |
|---|---|---|---|
| 65 | `LowLevelFusion(PLSRegression(4, scale=False), tuner=None)` | sources: `n_components=4`; fusion: `n_components=4` | – |
| 66 | `LowLevelFusion(tuner=None)` | sources: `n_components=2`; fusion: `n_components=2` | **warning**: `PLSRegression (model) is going to use n_components=2, the default of the library` |
| 67 | `MidLevelFusion(tuner=None)` | sources: `n_components=2` | **warning**: `PLSRegression (extractor) is going to use n_components=2, the default of the library` |
| 68 | `HighLevelFusion(tuner=None)` | sources: `n_components=2` | **warning**: `PLSRegression (source_models) is going to use n_components=2, the default of the library` |
| 69 | `LowLevelFusion(SVR(), tuner=None)` | sources: `C=1`, `epsilon=0.1`; fusion: `C=1`, `epsilon=0.1` | **warning**: `SVR (model) is going to use C=1, epsilon=0.1, the default of the library` |
| 70 | `LowLevelFusion(SVR(kernel="linear", C=10, epsilon=0.2, gamma=0.5), tuner=None)` | fusion: `C=10`, `epsilon=0.2` | **warning**: `gamma=0.5 set in SVR (model) has no effect with kernel=linear` |
| 71 | `LowLevelFusion(RandomForestRegressor(), tuner=None)` | fusion: `n_estimators=100`, `max_features=1.0` | – |
| 72 | `MidLevelFusion(extractor=PLSRegression(4, scale=False), tuner=None)` | sources: `n_components=4` | – |
| 73 | `MidLevelFusion(extractor=PCRExtractor(4), tuner=None)` | sources: `n_components=4` | – |
| 74 | `HighLevelFusion(source_models={"xrf": SVR(C=10, epsilon=0.2), "nir": PLSRegression(3, scale=False)}, tuner=None)` | xrf: `C=10`, `epsilon=0.2`; nir: `n_components=3` | – |
| 75 | `HighLevelFusion(source_models=[PLSRegression(3, scale=False), SVR(C=10, epsilon=0.2)], tuner=None)` | sources: 4 candidates compared, 2 per source | – |
| 76 | `HighLevelFusion(source_models=[PLSRegression(3, scale=False), SVR(C=10)], tuner=None)` | sources: 4 candidates compared, 2 per source | **warning**: `SVR (source_models[1]) is going to use epsilon=0.1, the default of the library` |
| 77 | `HighLevelFusion(PLSRegression(4, scale=False), PLSRegression(3, scale=False), tuner=None)` | – | **error**: `PLSRegression received n_components=4, but its maximum is 2` |

`False` has the same effect as `None`. With a list in `source_models`, the candidate with the smallest RMSECV of each source is still
selected, although no hyperparameter is optimized.

### Fusion with a tuner and without `space`

```python
HighLevelFusion(RandomForestRegressor(), {"xrf": SVR(), "nir": PLSRegression(scale=False)}, tuner=Tuner())
```

`Tuner()` is the default, so that it may be omitted.

| # | Fusion | Optimized | Response |
|---|---|---|---|
| 78 | `LowLevelFusion()` | sources: `n_components`, 1 to 10; fusion: `n_components`, 1 to 10 | – |
| 79 | `LowLevelFusion(SVR())` | sources: `kernel`, `C`, `epsilon`, `gamma`; fusion: `kernel`, `C`, `epsilon`, `gamma` | – |
| 80 | `LowLevelFusion(RandomForestRegressor())` | sources: `max_features`, `min_samples_leaf`, `max_depth`; fusion: `max_features`, `min_samples_leaf`, `max_depth` | – |
| 81 | `LowLevelFusion(LinearRegression())` | sources: nothing; fusion: nothing | – |
| 82 | `MidLevelFusion()` | sources: `n_components`, 1 to 10; fusion: nothing | – |
| 83 | `MidLevelFusion(SVR())` | sources: `n_components`, 1 to 10; fusion: `kernel`, `C`, `epsilon`, `gamma` | – |
| 84 | `MidLevelFusion(PLSRegression(scale=False))` | sources: `n_components`, 1 to 10; fusion: `n_components` | message: `n_components is limited by the size of the data to` |
| 85 | `HighLevelFusion()` | sources: `n_components`, 1 to 10; fusion: nothing | – |
| 86 | `HighLevelFusion(SVR(), SVR())` | sources: `kernel`, `C`, `epsilon`, `gamma`; fusion: `kernel`, `C`, `epsilon`, `gamma` | – |
| 87 | `HighLevelFusion(RandomForestRegressor(), {"xrf": SVR(), "nir": PLSRegression(scale=False)})` | xrf: `kernel`, `C`, `epsilon`, `gamma`; nir: `n_components`; fusion: `max_features`, `min_samples_leaf`, `max_depth` | message: `with 2 columns (xrf+nir), all values of max_features in the space are equivalent to max_features=1` |
| 88 | `HighLevelFusion(source_models=[PLSRegression(scale=False), SVR(), RandomForestRegressor()])` | sources: 6 searches, 3 per source; fusion: nothing | – |
| 89 | `HighLevelFusion(PLSRegression(scale=False))` | sources: `n_components`, 1 to 10; fusion: `n_components`, 1 to 2 | message: `n_components is limited by the size of the data to 2 for xrf+nir` |
| 90 | `MidLevelFusion(extractor=PLSRegression(4, scale=False))` | sources: `n_components`, 1 to 10; fusion: nothing | **warning**: `n_components=4 set in PLSRegression (extractor) will be ignored` |
| 91 | `HighLevelFusion(source_models={"xrf": SVR(C=10), "nir": PLSRegression(scale=False)})` | xrf: `kernel`, `C`, `epsilon`, `gamma`; nir: `n_components`; fusion: nothing | **warning**: `C=10 set in SVR (source_models['xrf']) will be ignored` |
| 92 | `LowLevelFusion(RandomForestRegressor(max_depth=5))` | fusion: `max_features`, `min_samples_leaf`, `max_depth` | **warning**: `max_depth=5 set in RandomForestRegressor (model) will be ignored` |
| 93 | `HighLevelFusion(source_models=[PLSRegression(3, scale=False), PLSRegression(4, scale=False)])` | – | **error**: `Candidates 1 and 2 of source_models are the same model (PLSRegression)` |
| 94 | `LowLevelFusion(tuner=Tuner(PLSRegression(scale=False)))` | – | **error**: `tuner contains a model (PLSRegression)` |
| 95 | `LowLevelFusion(tuner=Tuner(cv=3))` | – | **error**: `cv=3 was set in the tuner, but it belongs to LowLevelFusion` |

### Fusion with a tuner and with `space`

`space` has one entry per model class, which applies to all models of that class, in the sources and in the combinations. To use
different values in each source, write them in the constructors and leave the hyperparameter out of `space`, as in the third case of the
table. The extractor of the mid level is a single one for all sources, with [settings of its own](#extractor-of-the-mid-level).

```python
LowLevelFusion(SVR(), tuner=Tuner(space={"SVR": {"C": (1, 100, "log"), "epsilon": (0.01, 1, "log")}}))
```

| # | Fusion | `space` | Optimized | Values used | Response |
|---|---|---|---|---|---|
| 96 | `LowLevelFusion(SVR())` | `{"SVR": {"C": (1, 100, "log"), "epsilon": (0.01, 1, "log")}}` | sources: `C`, `epsilon`; fusion: `C`, `epsilon` | fusion: `kernel="rbf"` | – |
| 97 | `LowLevelFusion(SVR())` | `{"SVR": {**Regressor(SVR()).default_space(), "kernel": "rbf"}}` | sources: `C`, `epsilon`, `gamma`; fusion: `C`, `epsilon`, `gamma` | fusion: `kernel="rbf"` | – |
| 98 | `HighLevelFusion(source_models={"xrf": SVR(C=10), "nir": SVR(C=50)})` | `{"SVR": {"epsilon": (0.01, 1, "log")}}` | sources: `epsilon`; fusion: nothing | xrf: `C=10`; nir: `C=50` | – |
| 99 | `HighLevelFusion(source_models={"xrf": SVR(C=10), "nir": SVR(C=50)})` | `{"SVR": {"C": 10, "epsilon": (0.01, 1, "log")}}` | sources: `epsilon`; fusion: nothing | xrf: `C=10`; nir: `C=10` | **warning**: `C=50 set in SVR (source_models['nir']) will be replaced by C=10, fixed in space for every SVR of the fusion` |
| 100 | `LowLevelFusion(SVR(C=5, epsilon=0.2))` | `{"SVR": {"C": (1, 100, "log")}}` | sources: `C`; fusion: `C` | fusion: `epsilon=0.2` | **warning**: `C=5 set in SVR (model) will be ignored, because space optimizes C` |
| 101 | `LowLevelFusion(SVR(epsilon=0.2))` | `{"SVR": {"C": 10}}` | sources: nothing; fusion: nothing | fusion: `C=10`, `epsilon=0.2` | **warning**: `SVR will not be optimized, because its space contains only fixed values` |
| 102 | `LowLevelFusion(SVR(C=5, epsilon=0.2))` | `{"SVR": {}}` | sources: nothing; fusion: nothing | fusion: `C=5`, `epsilon=0.2` | – |
| 103 | `LowLevelFusion(SVR())` | `{"SVR": {}}` | sources: nothing; fusion: nothing | fusion: `C=1`, `epsilon=0.1` | **warning**: `SVR (model) is going to use C=1, epsilon=0.1, the default of the library` |
| 104 | `LowLevelFusion(SVR(kernel="linear", C=10, epsilon=0.2))` | `{"SVR": {"gamma": (0.01, 1)}}` | sources: nothing; fusion: nothing | fusion: `C=10`, `epsilon=0.2` | **warning**: `The space of the tuner contains gamma, which has no effect on SVR (model) with kernel=linear, so nothing will be optimized in this model` |
| 105 | `LowLevelFusion()` | `{"PLSRegression": {"n_components": (1, 20)}}` | xrf: `n_components`, 1 to 20; nir: `n_components`, 1 to 12; fusion: `n_components`, 1 to 20 | – | **warning**: `PLSRegression: n_components is limited by the size of the data to 12 for nir` |
| 106 | `LowLevelFusion()` | `{"PLSRegression": {"n_components": 3}}` | sources: nothing; fusion: nothing | sources: `n_components=3`; fusion: `n_components=3` | – |
| 107 | `HighLevelFusion(PLSRegression(scale=False))` | `{"PLSRegression": {"n_components": 3}}` | – | – | **error**: `accepts at most 2` |
| 108 | `MidLevelFusion(extractor=PLSRegression(4, scale=False))` | `{"PLSRegression": {}}` | sources: nothing; fusion: nothing | sources: `n_components=4` | – |
| 109 | `MidLevelFusion()` | `{"PLSRegression": {}}` | sources: nothing; fusion: nothing | sources: `n_components=2` | **warning**: `PLSRegression (extractor) is going to use n_components=2, the default of the library` |
| 110 | `HighLevelFusion(source_models=[PLSRegression(3, scale=False), PLSRegression(4, scale=False)])` | `{"PLSRegression": {}}` | sources: nothing; fusion: nothing | sources: 4 candidates compared, 2 per source | – |
| 111 | `LowLevelFusion(RandomForestRegressor(min_samples_leaf=3))` | `{"RandomForestRegressor": {"min_samples_leaf": 5, "max_depth": [4, 8]}}` | sources: `max_depth`; fusion: `max_depth` | fusion: `min_samples_leaf=5` | **warning**: `min_samples_leaf=3 set in RandomForestRegressor (model) will be replaced by min_samples_leaf=5` |
| 112 | `HighLevelFusion(SVR())` | `{"SVR": {"C": (1, 100, "log"), "epsilon": (0.01, 1, "log")}}` | sources: `n_components`, 1 to 10; fusion: `C`, `epsilon` | fusion: `kernel="rbf"` | message: `default space, because the space of the tuner has no entry for PLSRegression` |
| 113 | `HighLevelFusion(RandomForestRegressor())` | `{"RandomForestRegressor": {}}` | sources: `n_components`, 1 to 10; fusion: nothing | fusion: `n_estimators=100`, `max_features=1.0` | message: `default space, because the space of the tuner has no entry for PLSRegression` |
| 114 | `HighLevelFusion(RandomForestRegressor(), LinearRegression())` | `{"RandomForestRegressor": {"max_features": (0.1, 0.5), "max_depth": [4, 8]}}` | sources: nothing; fusion: `max_features`, `max_depth` | – | **warning**: `RandomForestRegressor: with 2 columns (xrf+nir), all values of max_features in the space are equivalent to max_features=1` |
| 115 | `LowLevelFusion()` | `{"SVR": {"C": (1, 10)}}` | sources: `n_components`, 1 to 10; fusion: `n_components`, 1 to 10 | – | **warning**: `The space of the tuner mentions SVR, which is not used in this fusion` |
| 116 | `LowLevelFusion(SVR())` | `{"C": (1, 10)}` | – | – | **error**: `the space of the tuner is separated by model` |
| 117 | `LowLevelFusion(SVR())` | `{}` | – | – | **error**: `The space of the tuner is empty, which does not state what to optimize in a data fusion` |

### Strategy of a fusion

```python
HighLevelFusion(SVR(), tuner=Tuner(search=RandomSearch(20)))
```

| # | Fusion | Optimized | Response |
|---|---|---|---|
| 118 | `LowLevelFusion(tuner=Tuner(search=RandomSearch()))` | sources: `n_components`, 1 to 10; fusion: `n_components`, 1 to 10 | **warning**: `RandomSearch has no effect in this fusion, since PLSRegression always tries all numbers of latent variables` |
| 119 | `LowLevelFusion(LinearRegression(), tuner=Tuner(search=RandomSearch()))` | sources: nothing; fusion: nothing | **warning**: `RandomSearch has no effect in this fusion, since no model is optimized` |
| 120 | `LowLevelFusion(SVR(C=10, epsilon=0.2), tuner=Tuner(search=GridSearch(), space={"SVR": {}}))` | sources: nothing; fusion: nothing | **warning**: `GridSearch has no effect in this fusion, since no model is optimized` |
| 121 | `HighLevelFusion(SVR(), tuner=Tuner(search=RandomSearch(20)))` | sources: `n_components`, 1 to 10; fusion: `kernel`, `C`, `epsilon`, `gamma` | message: `PLSRegression: all numbers of latent variables are tried; RandomSearch applies to SVR` |
| 122 | `LowLevelFusion(SVR(epsilon=0.2), tuner=Tuner(search=RandomSearch(20), space={"SVR": {"C": [1, 10]}}))` | sources: `C`; fusion: `C` | **warning**: `RandomSearch(n_iter=20) is going to evaluate only 2 candidates of SVR` |
| 123 | `LowLevelFusion(tuner=Tuner(search=GridSearch(one_standard_error=True)))` | sources: `n_components`, 1 to 10; fusion: `n_components`, 1 to 10 | – |
| 124 | `HighLevelFusion(SVR(), tuner=Tuner(search=GridSearch(one_standard_error=True)))` | sources: `n_components`, 1 to 10; fusion: `kernel`, `C`, `epsilon`, `gamma` | message: `one_standard_error applies to PLSRegression; SVR: the candidate with the smallest error is selected` |
| 125 | `LowLevelFusion(SVR(), tuner=Tuner(search=GridSearch(one_standard_error=True)))` | – | **error**: `GridSearch(one_standard_error=True) applies only to the number of latent variables` |

### Hyperparameters outside the default space

Every parameter of scikit-learn follows the rules above ([explanation](#any-other-hyperparameter)).

```python
fit_report(Tuner(RandomForestRegressor(), space={"ccp_alpha": (0, 0.1), "max_samples": (0.5, 0.9)}), X, y)
```

| # | Model | `space` | Optimized | Values used | Response |
|---|---|---|---|---|---|
| 126 | `RandomForestRegressor()` | `{"ccp_alpha": (0, 0.1), "max_samples": (0.5, 0.9)}` | `ccp_alpha`, `max_samples` | `n_estimators=100` | – |
| 127 | `RandomForestRegressor()` | `{**Regressor(RandomForestRegressor()).default_space(), "max_leaf_nodes": [None, 10, 20]}` | `max_features`, `min_samples_leaf`, `max_depth`, `max_leaf_nodes` | – | – |
| 128 | `RandomForestRegressor(n_jobs=2)` | `{"max_samples": (0, 1), "criterion": "absolute_error"}` | `max_samples` | `n_jobs=2`, `criterion="absolute_error"` | – |
| 129 | `RandomForestRegressor()` | `{"max_depth": (2, 8), "n_jobs": [1, 2]}` | `max_depth`, `n_jobs` | – | **warning**: `The space of the tuner optimizes n_jobs, which does not change the predictions of RandomForestRegressor` |
| 130 | `RandomForestRegressor()` | `{"bootstrap": [True, False], "max_samples": (0.5, 0.9)}` | `bootstrap`, `max_samples` | – | **warning**: `... candidates failed and were discarded. First failure: bootstrap=False` |
| 131 | `RandomForestRegressor()` | `{"alpha": (0, 1)}` | – | – | **error**: `Invalid parameter 'alpha' for estimator RandomForestRegressor()` |
| 132 | `RandomForestRegressor()` | `{"criterion": ["squared_error", "x"]}` | – | – | **error**: `The 'criterion' parameter of RandomForestRegressor must be ... Got 'x' instead` |
| 133 | `RandomForestRegressor()` | `{"random_state": [1, 2]}` | – | – | **error**: `'random_state' cannot be part of space: a seed is not a hyperparameter` |
| 134 | `PLSRegression()` | omitted | `n_components`, 1 to 10 | `scale=True` | – |
| 135 | `PLSRegression()` | `{"n_components": (1, 15), "scale": False}` | `n_components`, 1 to 15 | `scale=False` | – |
| 136 | `PLSRegression(scale=False)` | `{"n_components": (1, 15), "scale": [True, False]}` | – | – | **error**: `PLSRegression optimizes only n_components, so 'scale' must have a single value in space` |
| 137 | `PLSRegression(scale=False)` | `{"scale": True}` | – | – | **error**: `There is nothing to be optimized: space contains only fixed values` |
| 138 | `LinearRegression()` | `{"positive": [True, False]}` | `positive` | `fit_intercept=True` | message: `all 2 combinations of the space, fewer than` |

In a random forest, integers are numbers and decimals are fractions ([explanation](#number-or-fraction)):

| # | Model | `search` | `space` | Candidates | Response |
|---|---|---|---|---|---|
| 139 | `RandomForestRegressor()` | `GridSearch()` | `{"min_samples_leaf": (1, 5)}` | 5 | – |
| 140 | `RandomForestRegressor()` | `GridSearch()` | `{"max_features": (0.1, 1)}` | 4 | – |
| 141 | `RandomForestRegressor()` | `GridSearch()` | `{"max_features": [1, 1.0]}` | 2 | – |

In a fusion, linear regression is optimized only if `space` contains it:

| # | Fusion | `space` | Optimized | Values used | Response |
|---|---|---|---|---|---|
| 142 | `HighLevelFusion()` | `{"LinearRegression": {"positive": [True, False]}}` | sources: `n_components`, 1 to 10; fusion: `positive` | – | message: `default space, because the space of the tuner has no entry for PLSRegression` |
| 143 | `HighLevelFusion()` | `{"LinearRegression": {"positive": True}}` | sources: `n_components`, 1 to 10; fusion: nothing | fusion: `positive=True` | message: `default space, because the space of the tuner has no entry for PLSRegression` |
| 144 | `HighLevelFusion()` | `{"LinearRegression": {"C": 10}}` | – | – | **error**: `Invalid parameter 'C' for estimator LinearRegression()` |
| 145 | `MidLevelFusion(extractor=PLSRegression())` | `{"PLSRegression": {"n_components": (1, 5)}}` | sources: `n_components`, 1 to 5; fusion: nothing | sources: `scale=True` | – |
| 146 | `LowLevelFusion()` | `{"PLSRegression": {"scale": True}}` | sources: nothing; fusion: nothing | sources: `n_components=2`, `scale=True` | **warning**: `PLSRegression will not be optimized, because its space contains only fixed values` |
| 147 | `LowLevelFusion(RandomForestRegressor())` | `{"RandomForestRegressor": {"ccp_alpha": (0, 0.1), "n_jobs": [1, 2]}}` | sources: `ccp_alpha`, `n_jobs`; fusion: `ccp_alpha`, `n_jobs` | – | **warning**: `The space of the tuner optimizes n_jobs, which does not change the predictions of RandomForestRegressor (model)` |

### Limit of iterations of SVM

`max_iter=100000` applies only to a search in which nobody wrote another value ([reason](models.md#svm)).

| # | Model | `space` | Optimized | Values used | Response |
|---|---|---|---|---|---|
| 148 | `SVR()` | omitted | `kernel`, `C`, `epsilon`, `gamma` | `max_iter=100000` | – |
| 149 | `SVR(max_iter=5000)` | omitted | `kernel`, `C`, `epsilon`, `gamma` | `max_iter=5000` | – |
| 150 | `SVR()` | `{"C": (0.1, 10, "log"), "epsilon": 0.5, "max_iter": -1}` | `C` | `max_iter=-1` | – |
| 151 | `SVR(max_iter=5000)` | `{"C": (0.1, 10, "log"), "epsilon": 0.5, "max_iter": 2000}` | `C` | `max_iter=2000` | **warning**: `max_iter=5000 set in SVR will be replaced by max_iter=2000, fixed in space` |

Without a tuner there is no limit, as in case 4. In a fusion, an SVM that is not optimized has no limit either:

| # | Fusion | `space` | Optimized | Values used | Response |
|---|---|---|---|---|---|
| 152 | `LowLevelFusion(SVR())` | omitted | sources: `kernel`, `C`, `epsilon`, `gamma`; fusion: `kernel`, `C`, `epsilon`, `gamma` | sources: `max_iter=100000`; fusion: `max_iter=100000` | – |
| 153 | `LowLevelFusion(SVR(C=10, epsilon=0.2))` | `{"SVR": {}}` | sources: nothing; fusion: nothing | sources: `max_iter=-1`; fusion: `max_iter=-1` | – |

### Models without a default space

Any other regressor is optimized only if `space` contains it ([explanation](models.md#other-models)).

```python
from sklearn.linear_model import Ridge

fit_report(Tuner(Ridge(), space={"alpha": (0.01, 100, "log")}), X, y)
```

| # | Model | `space` | Optimized | Values used | Response |
|---|---|---|---|---|---|
| 154 | `Ridge()` | omitted | – | – | **error**: `Ridge optimizes no hyperparameter by default. State in space what to optimize` |
| 155 | `Ridge(alpha=10)` | omitted | – | – | **error**: `Ridge optimizes no hyperparameter by default. State in space what to optimize` |
| 156 | `Ridge()` | `{"alpha": (0.01, 100, "log")}` | `alpha` | `fit_intercept=True` | – |
| 157 | `Ridge(alpha=10)` | `{"alpha": (0.01, 100, "log")}` | `alpha` | – | **warning**: `alpha=10 set in Ridge will be ignored, because space optimizes alpha` |
| 158 | `TransformedTargetRegressor(Ridge(), transformer=StandardScaler())` | `{"regressor__alpha": (0.01, 100, "log")}` | `regressor__alpha` | – | – |

In a fusion, the other models are optimized normally:

| # | Fusion | `space` | Optimized | Values used | Response |
|---|---|---|---|---|---|
| 159 | `LowLevelFusion(Ridge())` | omitted | sources: nothing; fusion: nothing | fusion: `alpha=1.0` | **warning**: `Ridge (model) is not going to be optimized, because the package has no default space for it` |
| 160 | `LowLevelFusion(Ridge(alpha=10))` | omitted | sources: nothing; fusion: nothing | fusion: `alpha=10` | – |
| 161 | `LowLevelFusion(Ridge())` | `{"Ridge": {}}` | sources: nothing; fusion: nothing | fusion: `alpha=1.0` | – |
| 162 | `LowLevelFusion(Ridge())` | `{"Ridge": {"alpha": (0.01, 100, "log")}}` | sources: `alpha`; fusion: `alpha` | – | – |
| 163 | `HighLevelFusion(source_models={"xrf": Ridge(), "nir": PLSRegression(scale=False)})` | omitted | xrf: nothing; nir: `n_components`, 1 to 10; fusion: nothing | xrf: `alpha=1.0` | **warning**: `Ridge (source_models['xrf']) is not going to be optimized, because the package has no default space for it` |
| 164 | `LowLevelFusion(Ridge())` | `{"Rigde": {"alpha": (0.01, 100, "log")}}` | – | – | **error**: `mentions 'Rigde', which is not a model of this fusion. Did you mean 'Ridge'?` |
| 165 | `LowLevelFusion(SVR())` | `{"SVM": {"C": (1, 10)}}` | – | – | **error**: `mentions 'SVM', which is not a model of this fusion. Did you mean 'SVR'?` |

### Preprocessing steps

What the messages and the warnings mean is explained in [Preprocessing](preprocessing.md#messages-about-the-steps).

| # | Model | Response |
|---|---|---|
| 166 | `Regressor(PLSRegression(scale=False), [SNV(), AutoScaler()])` | – |
| 167 | `Regressor(PLSRegression(), ParetoScaler())` | **warning**: `The scaling of ParetoScaler has no effect: PLSRegression(scale=True) gives all columns the same variance` |
| 168 | `Regressor(PLSRegression(scale=False), [ParetoScaler(), AutoScaler()])` | message: `ParetoScaler() has no effect, because of the steps that follow it` |
| 169 | `Regressor(PLSRegression(scale=False), [AutoScaler(), SNV()])` | message: `AutoScaler() is partly undone by the steps that follow it` |

| # | Fusion | Response |
|---|---|---|
| 170 | `HighLevelFusion(source_models=Regressor(PLSRegression(scale=False), AutoScaler()), preprocessing=SNV())` | – |
| 171 | `HighLevelFusion(source_models=Regressor(PLSRegression(scale=False), SNV()), preprocessing=SNV())` | **warning**: `SNV() is executed twice in xrf, nir: once from preprocessing and once from the model given in source_models` |
| 172 | `HighLevelFusion(preprocessing=[SNV(), SNV()])` | message: `SNV() is executed twice, and only the first time changes the data` |
| 173 | `LowLevelFusion(preprocessing=ParetoScaler())` | **warning**: `The scaling of ParetoScaler (xrf, nir) has no effect: the AutoScaler of fused_preprocessing gives all columns the same variance` |
| 174 | `MidLevelFusion(extractor=PLSRegression(), preprocessing=ParetoScaler())` | **warning**: `The scaling of ParetoScaler (xrf, nir) has no effect: PLSRegression(scale=True) gives all columns the same variance` |

### Extractor of the mid level

`PLSExtractor` and `PCRExtractor` state how the scores of the sources are obtained, and follow the same rules. **What the extractor declares
prevails over the tuner; what it does not declare follows the fusion.** With nothing declared anywhere, it tries 1 to 10 components and selects
them by RMSECV with 5 folds, separately for each source. The page about the mid level [explains each setting](mid_level_fusion.md#the-extractor).

```python
from auto_datafusion import MidLevelFusion, PCRExtractor

MidLevelFusion(extractor=PCRExtractor((1, 15), criterion="maecv"))
```

In the table, "sources" are the extractors, which are also the models of the sources on their own (`result["xrf"]`), with which the fusions
are compared. In `space`, the entry of `PLSExtractor` is `PLSRegression`, and that of `PCRExtractor` is `PCR`.

| # | Fusion | `space` | Optimized | Values used | Response |
|---|---|---|---|---|---|
| 175 | `MidLevelFusion(extractor=PLSExtractor())` | omitted | sources: `n_components`, 1 to 10; fusion: nothing | sources: `scale=False` | – |
| 176 | `MidLevelFusion(extractor=PCRExtractor())` | omitted | sources: `n_components`, 1 to 10; fusion: nothing | – | – |
| 177 | `MidLevelFusion(extractor=PLSExtractor((1, 12)))` | omitted | sources: `n_components`, 1 to 12; fusion: nothing | – | – |
| 178 | `MidLevelFusion(extractor=PCRExtractor((1, 12)))` | omitted | sources: `n_components`, 1 to 12; fusion: nothing | – | – |
| 179 | `MidLevelFusion(extractor=PLSExtractor([2, 4, 6]))` | omitted | sources: `n_components`, 2 to 6 | – | – |
| 180 | `MidLevelFusion(extractor=PLSExtractor(4))` | omitted | sources: nothing | sources: `n_components=4` | – |
| 181 | `MidLevelFusion(extractor=PCRExtractor(4))` | omitted | sources: nothing | sources: `n_components=4` | – |
| 182 | `MidLevelFusion(extractor=PLSExtractor(criterion="maecv", cv=10))` | omitted | sources: `n_components`, 1 to 10 | – | – |
| 183 | `MidLevelFusion(extractor=PCRExtractor(criterion="maecv", cv=10))` | omitted | sources: `n_components`, 1 to 10 | – | – |
| 184 | `MidLevelFusion(PLSRegression(scale=False), PLSExtractor((1, 12)))` | `{"PLSRegression": {"n_components": (1, 3)}}` | sources: `n_components`, 1 to 12; fusion: `n_components`, 1 to 3 | – | – |
| 185 | `MidLevelFusion(PLSRegression(scale=False), PLSExtractor(4))` | `{"PLSRegression": {"n_components": (1, 3)}}` | sources: nothing; fusion: `n_components`, 1 to 3 | sources: `n_components=4` | – |
| 186 | `MidLevelFusion(PLSRegression(3, scale=False), PLSExtractor((1, 12)))` | `{"PLSRegression": {}}` | sources: `n_components`, 1 to 12; fusion: nothing | fusion: `n_components=3` | – |
| 187 | `MidLevelFusion(extractor=PCRExtractor())` | `{"PCR": {"n_components": (1, 5)}}` | sources: `n_components`, 1 to 5 | – | – |
| 188 | `MidLevelFusion(PLSRegression(scale=False), PCRExtractor())` | `{"PLSRegression": {"n_components": (1, 3)}}` | sources: `n_components`, 1 to 10; fusion: `n_components`, 1 to 3 | – | message: `default space, because the space of the tuner has no entry for PCR` |
| 189 | `MidLevelFusion(SVR(), PLSExtractor((1, 12)))` | `{"SVR": {"C": (1, 100, "log"), "epsilon": 0.5}}` | sources: `n_components`, 1 to 12; fusion: `C` | fusion: `epsilon=0.5` | – |
| 190 | `MidLevelFusion(extractor=PLSExtractor((1, 12)), tuner=None)` | omitted | sources: `n_components`, 1 to 12; fusion: nothing | – | – |
| 191 | `MidLevelFusion(PLSRegression(3, scale=False), PCRExtractor((1, 12)), tuner=None)` | omitted | sources: `n_components`, 1 to 12; fusion: nothing | fusion: `n_components=3` | – |
| 192 | `MidLevelFusion(extractor=PLSExtractor(2), tuner=None)` | omitted | sources: nothing | sources: `n_components=2` | – |
| 193 | `MidLevelFusion(extractor=PLSExtractor(), tuner=None)` | omitted | sources: nothing | sources: `n_components=2` | **warning**: `PLSRegression (extractor) is going to use n_components=2, the default of the library` |
| 194 | `MidLevelFusion(extractor=PCRExtractor(), tuner=None)` | omitted | sources: nothing | sources: `n_components=2` | **warning**: `PCR (extractor) is going to use n_components=2, the default of the library` |
| 195 | `MidLevelFusion(extractor=PLSExtractor(4, cv=10))` | omitted | sources: nothing | sources: `n_components=4` | **warning**: `cv declared in PLSExtractor (extractor) has no effect, because its number of latent variables is not searched` |
| 196 | `MidLevelFusion(extractor=PCRExtractor(4, criterion="maecv"))` | omitted | sources: nothing | sources: `n_components=4` | **warning**: `criterion declared in PCRExtractor (extractor) has no effect, because its number of principal components is not searched` |
| 197 | `MidLevelFusion(extractor=PLSExtractor((1, 15)))` | omitted | xrf: `n_components`, 1 to 15; nir: `n_components`, 1 to 12 | – | **warning**: `PLSExtractor: n_components is limited by the size of the data to 12 for nir` |
| 198 | `MidLevelFusion(extractor=PCRExtractor((1, 15)))` | omitted | xrf: `n_components`, 1 to 15; nir: `n_components`, 1 to 12 | – | **warning**: `PCRExtractor: n_components is limited by the size of the data to 12 for nir` |
| 199 | `MidLevelFusion(extractor=PLSExtractor(4))` | `{"PLSRegression": {"n_components": 3}}` | sources: nothing; fusion: nothing | sources: `n_components=4` | **warning**: `The space of the tuner gives n_components to PLSRegression, but no model of this fusion uses it, because the extractor declares its own` |
| 200 | `MidLevelFusion(extractor=PCRExtractor((1, 12)))` | `{"PCR": {"n_components": (1, 5)}}` | sources: `n_components`, 1 to 12; fusion: nothing | – | **warning**: `The space of the tuner gives n_components to PCR, but no model of this fusion uses it, because the extractor declares its own` |
| 201 | `MidLevelFusion(extractor=PLSExtractor(scale=True))` | `{"PLSRegression": {"n_components": (1, 5), "scale": False}}` | sources: `n_components`, 1 to 5 | sources: `scale=True` | **warning**: `The space of the tuner gives scale to PLSRegression, but no model of this fusion uses it, because the extractor declares its own` |
| 202 | `MidLevelFusion(extractor=PLSRegression(6, scale=False))` | omitted | sources: `n_components`, 1 to 10 | – | **warning**: `n_components=6 set in PLSRegression (extractor) will be ignored, because the tuner optimizes ... PLSExtractor(6)` |
| 203 | `MidLevelFusion(extractor=PLSRegression(2, scale=False))` | omitted | sources: `n_components`, 1 to 10 | – | – |
| 204 | `MidLevelFusion(SVR(), PCRExtractor(), tuner=Tuner(search=RandomSearch(20)))` | omitted | sources: `n_components`, 1 to 10; fusion: `kernel`, `C`, `epsilon`, `gamma` | – | message: `PCR: all numbers of principal components are tried; RandomSearch applies to SVR` |
| 205 | `MidLevelFusion(extractor=PCRExtractor(), tuner=Tuner(search=GridSearch(one_standard_error=True)))` | omitted | sources: `n_components`, 1 to 10; fusion: nothing | – | – |
| 206 | `MidLevelFusion(extractor=PLSExtractor(15))` | omitted | – | – | **error**: `source 'nir', PLSExtractor: n_components=15 is too large: this source has 12 columns and accepts at most 12 latent variables` |
| 207 | `MidLevelFusion(extractor=PCRExtractor(15))` | omitted | – | – | **error**: `source 'nir', PCRExtractor: n_components=15 is too large: this source has 12 columns and accepts at most 12 principal components` |
| 208 | `MidLevelFusion(extractor=PCRExtractor(0.95))` | omitted | – | – | **error**: `A proportion of explained variance is not accepted` |
| 209 | `MidLevelFusion(extractor={"xrf": PLSExtractor((1, 15)), "nir": PLSExtractor(3)})` | omitted | – | – | **error**: `extractor accepts a single extractor, used for all sources` |
| 210 | `MidLevelFusion(extractor=PLSExtractor(cv=10), cv=KFold(5))` | omitted | – | – | **error**: `cv=10 divides the samples at random, but the fusion received folds of its own` |
| 211 | `MidLevelFusion(extractor=PCRExtractor())` | `{"PCRExtractor": {"n_components": (1, 15)}}` | – | – | **error**: `The space of the tuner mentions 'PCRExtractor', but it is separated by model class. Give the settings of the extractor in its own argument` |
| 212 | `MidLevelFusion(extractor=Tuner(space={"n_components": (1, 15)}))` | omitted | – | – | **error**: `extractor received a Tuner. Give the settings of the extractor in PLSExtractor` |
| 213 | `LowLevelFusion(PLSExtractor())` | omitted | – | – | **error**: `model: PLSExtractor is not a model` |
| 214 | `HighLevelFusion(source_models=PCRExtractor(4))` | omitted | – | – | **error**: `source_models: PCRExtractor is not a model` |

Without instructions for it, `PLSRegression(2, scale=False)` cannot be told apart from `PLSRegression(scale=False)`
([why](#limits-of-the-explanations)), so that the 2 is ignored without a warning. `PLSExtractor(2)` has no such limit.

### Steps in each source, or in all columns

By default, each source goes through the steps of `fused_preprocessing` by itself. With `fused_per_source=False`, the steps receive all columns
together. The page about fusion [explains the difference](fusion.md#fused_per_source-each-source-or-all-columns-together), and the messages state
the choice wherever it matters.

| # | Fusion | Response |
|---|---|---|
| 215 | `LowLevelFusion(fused_per_source=False)` | – |
| 216 | `LowLevelFusion(fused_preprocessing=FrobeniusScaler())` | message: `FrobeniusScaler() (each source separately)` |
| 217 | `LowLevelFusion(fused_preprocessing=FrobeniusScaler(), fused_per_source=False)` | **warning**: `FrobeniusScaler with fused_per_source=False divides all sources by the same number, so that they are not balanced` |
| 218 | `LowLevelFusion(fused_preprocessing=[FrobeniusScaler(), AutoScaler()], fused_per_source=False)` | message: `FrobeniusScaler() has no effect, because of the steps that follow it` |
| 219 | `LowLevelFusion(fused_preprocessing=[SavitzkyGolay(5, 2, deriv=1), AutoScaler()])` | message: `SavitzkyGolay(window_length=5, polyorder=2, deriv=1) (each source separately)` |
| 220 | `LowLevelFusion(fused_preprocessing=SNV(), fused_per_source=False)` | message: `SNV() (all columns together)` |
| 221 | `MidLevelFusion(extractor=PLSExtractor(4), fused_preprocessing=SavitzkyGolay(5, 2), fused_per_source=False)` | message: `SavitzkyGolay(window_length=5, polyorder=2) (all columns together)` |
| 222 | `MidLevelFusion(extractor=PLSExtractor(4), fused_preprocessing=SavitzkyGolay(5, 2))` | **error**: `source 'xrf', with 4 of the 8 columns: ... window_length=5 is larger than the number of variables, 4 ... use fused_per_source=False` |
| 223 | `HighLevelFusion(fused_preprocessing=SNV())` | **error**: `source 'xrf', with 1 of the 2 columns: ... SNV is computed along the variables of each spectrum ... use fused_per_source=False` |
| 224 | `HighLevelFusion(fused_preprocessing=SavitzkyGolay(3, 1), fused_per_source=False)` | **error**: `window_length=3 is larger than the number of variables, 2` |
| 225 | `LowLevelFusion(fused_preprocessing=SavitzkyGolay(10, 2))` | **error**: `window_length must be odd, got 10` |
| 226 | `LowLevelFusion(preprocessing={"nir": SavitzkyGolay(15, 2)})` | **error**: `source 'nir', PLSRegression: ... window_length=15 is larger than the number of variables, 12` |
| 227 | `LowLevelFusion(fused_preprocessing={"nir": SNV()})` | **error**: `Only the argument 'preprocessing' accepts one entry per source` |
| 228 | `LowLevelFusion(fused_per_source=None)` | **error**: `fused_per_source must be True` |

### List of warnings

The names of the models, the hyperparameters and the values are filled in according to your code. In a fusion, the argument that contains
the model is stated in parentheses, for example `SVR (source_models['nir'])`. The rules apply to every model.

| Warning | Why | How to avoid it | Cases |
|---|---|---|---|
| `... will be ignored, because the tuner optimizes` | the default space replaces a value of the constructor | write the value in `space`, start from `default_space()`, or do not optimize the model | 14, 16, 21, 90, 91, 92, 202 |
| `... will be ignored, because space optimizes` | an interval or a list of `space` replaces a value of the constructor | remove the hyperparameter from `space` or from the constructor | 28, 42, 47, 100, 157 |
| `... will be replaced by` | the constructor and `space` contain different values | write the value in only one place | 27, 46, 99, 111, 151 |
| `... is going to use ... the default of the library ... depend on the unit of y` | `C` and `epsilon` of SVM have the unit of `y`, and nobody chose them | optimize them or give your own values | 5, 6, 25, 29, 69, 76, 103 |
| `... is going to use n_components=... the default of the library` | nobody chose the number of latent variables of PLS, or of principal components of PCR | give the number or let the tuner choose it | 2, 66, 67, 68, 109, 193, 194 |
| `... set in ... no effect with` | another hyperparameter makes the value useless | remove it, or change the other one | 7, 8, 18, 70 |
| `The space of the tuner contains ... no effect on` | the same, for an item of `space` | remove it from `space` | 33, 104 |
| `n_components was limited to` | the folds or the variables are fewer than the interval that you wrote | reduce the interval | 40 |
| `n_components is limited by the size of the data to` | the same in a fusion, for the sources and combinations listed | reduce the interval, or accept the limits | 105, 197, 198 |
| `all values of max_features in the space are equivalent` | with few variables, all fractions correspond to the same number of variables ([explanation](models.md#random-forest)) | write integers, such as `[1, 2]` | 50, 114 |
| `RandomSearch(n_iter=...) is going to evaluate only` | the lists of `space` have fewer combinations than the candidates requested | give intervals or longer lists, or omit the number | 63, 122 |
| `... was replaced by an exhaustive GridSearch` | PLS always tries all values | omit `search` | 53, 54 |
| `... has no effect in this fusion, since` | the strategy was given, but nothing in the fusion uses it | omit `search`, or optimize a model that uses it | 118, 119, 120 |
| `... will not be optimized, because its space contains only fixed values` | an entry without an interval turns the search of the model off | start from `default_space()`, or give all values that matter | 101, 146 |
| `The space of the tuner optimizes ... not change the predictions of` | [technical parameters](models.md#all-parameters) change only how the calculation is made | give a single value, or remove them from `space` | 129, 147 |
| `... candidates failed and were discarded` | scikit-learn refused some combinations, for the reason stated | remove the incompatible options | 130 |
| `The space of the tuner mentions ... which is not used in this fusion` | the entry belongs to a model that is absent | remove it; it is harmless | 115 |
| `The space of the tuner gives ... but no model of this fusion uses it` | the extractor declares the item, which prevails over the tuner, and there is no other model of this class | remove it from `space`, or from the extractor | 199, 200, 201 |
| `... declared in ... has no effect, because its number of ... is not searched` | criterion and folds only select the number of components | declare the numbers to be tried, or remove them | 195, 196 |
| `... is not going to be optimized, because the package has no default space for it` | nobody chose its hyperparameters, and the package has no intervals to suggest | write its entry in `space`, or values in the constructor; an empty entry confirms the default values | 159, 163 |
| `The scaling of ... has no effect` | a later step or the model gives all columns the same variance | choose another `fused_preprocessing`, or `PLSRegression(scale=False)` | 167, 173, 174 |
| `... is executed twice in` | the same step was written in the fusion and in the model of the source | keep it in only one of them | 171 |
| `FrobeniusScaler with fused_per_source=False` | a single divisor for all columns keeps the proportion between the sources | omit `fused_per_source`, or choose another step | 217 |

### List of messages

They are shown with `verbose` equal to 1 or 2. In addition, the [list of the preprocessing steps](preprocessing.md#messages-about-the-steps) is
shown before every training.

| Message | What it states | Cases |
|---|---|---|
| `n_components was limited to` | the **default** interval was adapted to the data | 13 |
| `n_components is limited by the size of the data to` | the same in a fusion | 84, 89 |
| `all values of max_features in the space are equivalent` | the **default** interval has no effect with few variables; the other hyperparameters are optimized normally | 22, 87 |
| `without effect:` | an item of `space` does not apply to the kernel chosen; a warning is added if the item was not copied from `default_space()` | 32, 33 |
| `all ... combinations of the space, fewer than n_iter` | the lists of `space` have fewer combinations than the candidates of the search, and all of them are evaluated | 29, 30, 51, 63, 64, 138 |
| `default space, because the space of the tuner has no entry for` | a model absent from `space` is optimized with its default space | 112, 113, 115, 142, 143, 188 |
| `all numbers of ... are tried; ... applies to` | the strategy is used by the other models, not by PLS or PCR | 121, 204 |
| `one_standard_error applies to` | the option is used by PLS, not by the other models | 124 |
| `has no effect, because of` | the data that reach the model are the same without this step | 146, 168, 218 |
| `is partly undone by` | a later step removes what this one had done | 169 |
| `is executed twice, and` | the same step appears twice in a list | 172 |

### Limits of the explanations

- **A value equal to the default of the library is treated as if it had not been written**, because Python does not tell whether an
  argument was given. `PLSRegression(2, scale=False)` without a tuner therefore causes the same warning as `PLSRegression(scale=False)`. If the choice is
  deliberate, disregard it. In the extractor of the mid level, write `PLSExtractor(2)` or `PCRExtractor(2)`, which state that the number was
  chosen.
- The explanations never change a result. A request that causes a warning is executed exactly as the warning describes.
- To silence a warning that you have read and accepted, use the standard `warnings` module of Python:

```python
import warnings

warnings.filterwarnings("ignore", message="PLSRegression is going to use n_components=2")
fit_report(PLSRegression(2, scale=False), X, y)
```

## References

- L. Breiman, J. H. Friedman, R. A. Olshen, C. J. Stone. *Classification and Regression Trees*. Wadsworth (1984).
- T. Hastie, R. Tibshirani, J. Friedman. *The Elements of Statistical Learning*, 2nd ed., section 7.10. Springer (2009).
  [doi:10.1007/978-0-387-84858-7](https://doi.org/10.1007/978-0-387-84858-7)
- C.-W. Hsu, C.-C. Chang, C.-J. Lin. *A practical guide to support vector classification*. National Taiwan University.
  [PDF](https://www.csie.ntu.edu.tw/~cjlin/papers/guide/guide.pdf)
- P. Probst, M. N. Wright, A.-L. Boulesteix. Hyperparameters and tuning strategies for random forest. *WIREs Data Mining and
  Knowledge Discovery* (2019). [doi:10.1002/widm.1301](https://doi.org/10.1002/widm.1301)
