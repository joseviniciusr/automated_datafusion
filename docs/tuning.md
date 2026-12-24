# Tuning

`Tuner` finds the hyperparameters with the smallest cross-validation error and fits the final model with all
calibration samples.

```python
from auto_datafusion import AutoScaler, RandomSearch, SVMRegressor, Tuner, load_recipe

data = load_recipe("reference_linear")
X, y = data.X["source_2"], data.y

tuner = Tuner(
    SVMRegressor(preprocessing=AutoScaler()),
    search=RandomSearch(n_iter=20),
    space={**SVMRegressor.default_space(), "kernel": "rbf"},      # fixed kernel; C, epsilon and gamma are optimized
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

`MLRRegressor` has no hyperparameters, so there is nothing to optimize: use it directly, without a tuner.

**PLS has a single hyperparameter**, the number of latent variables. Trying all values is fast and cannot miss
the best one, whereas a random or genetic search could only repeat or skip values. If one of them is
requested, the exhaustive search is executed and a `UserWarning` explains the replacement. The strategy
actually used is stored in `tuner.search_used_`.

`GridSearch(one_standard_error=True)` selects the smallest number of latent variables whose RMSECV lies
within one standard error of the minimum.

## Search space

**The tuner decides whether a model is optimized; `space` decides what is optimized.**

| `space` | What is optimized | Other hyperparameters |
|---|---|---|
| omitted | the [default space](#default-space) | values of the model |
| `{"epsilon": (0.01, 1, "log")}` | only `epsilon` | values of the model |
| `{"epsilon": (0.01, 1, "log"), "C": 10}` | only `epsilon` | `C=10`; the others, values of the model |
| `{**SVMRegressor.default_space(), "kernel": "rbf"}` | the default space, except the kernel | `kernel="rbf"`; the others, values of the model |

"Values of the model" are those of the constructor, such as `SVMRegressor(C=10)`, and, if none was given, the default of
the library. The initial message states what is going to happen:

```text
[Tuner] Optimized: epsilon | fixed: kernel=rbf, C=10, gamma=scale
```

Three situations deserve attention:

- **Without `space`, a value of the constructor that belongs to the default space is ignored**, with a warning that shows how
  to keep it.
- **`C` and `epsilon` depend on the unit of `y`.** If one of them appears neither in a manual `space` nor in the constructor, the
  default of the library is used and a warning is issued.
- **A space without anything to optimize is an error**, since a model with fixed values does not need a tuner.

### Notation

| Notation | Meaning |
|---|---|
| `(0.1, 100, "log")` | interval on a logarithmic scale |
| `(2, 10)` | interval |
| `["rbf", "linear"]` | list of options |
| `0.1` | fixed value |

Distributions of SciPy are accepted by `RandomSearch`, and dimensions of `sklearn_genetic.space` by
`GeneticSearch`.

### Default space

| Model | Default space |
|---|---|
| PLS | `n_components` from 1 to 10, limited by the number of variables and by the size of the folds |
| SVM | `kernel` rbf or linear; `C` 0.1 to 100 × std(y); `epsilon` 0.01 to 0.5 × std(y); `gamma` 0.01 to 10 × 1/(p·Var(X)) |
| RF | `max_features` 0.05 to 0.5; `min_samples_leaf` 1 to 10; `max_depth` None, 4, 8 or 12 |

`SVMRegressor.default_space()` returns these intervals as a dictionary, which can be modified. `gamma` is not searched when the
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

svm = SVMRegressor(preprocessing=AutoScaler())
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
`space` has one entry per model, to which the same rule applies. Outside a fusion, the model is required.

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

## References

- C.-W. Hsu, C.-C. Chang, C.-J. Lin. *A practical guide to support vector classification*. National Taiwan University.
  [PDF](https://www.csie.ntu.edu.tw/~cjlin/papers/guide/guide.pdf)
- P. Probst, M. N. Wright, A.-L. Boulesteix. Hyperparameters and tuning strategies for random forest. *WIREs Data Mining and
  Knowledge Discovery* (2019). [doi:10.1002/widm.1301](https://doi.org/10.1002/widm.1301)
