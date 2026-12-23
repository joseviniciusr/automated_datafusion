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
    space={"kernel": "rbf", "C": (0.1, 100, "log")},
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
| `search=None` | exhaustive | random, 60 candidates | random, 30 candidates |
| `RandomSearch` | replaced by the exhaustive search | recommended | recommended |
| `GridSearch` | recommended | requires lists of values | requires lists of values |
| `GeneticSearch` | replaced by the exhaustive search | for a finer search | possible, but slow |

**PLS has a single hyperparameter**, the number of latent variables. Trying all values is fast and cannot miss
the best one, whereas a random or genetic search could only repeat or skip values. If one of them is
requested, the exhaustive search is executed and a `UserWarning` explains the replacement. The strategy
actually used is stored in `tuner.search_used_`.

`GridSearch(one_standard_error=True)` selects the smallest number of latent variables whose RMSECV lies
within one standard error of the minimum.

## Search space

| Notation | Meaning |
|---|---|
| `(0.1, 100, "log")` | interval on a logarithmic scale |
| `(2, 10)` | interval |
| `["rbf", "linear"]` | list of options |
| `0.1` | fixed value |

Hyperparameters that are not mentioned use the default interval:

| Model | Default space |
|---|---|
| PLS | `n_components` from 1 to 15, limited by the size of the folds |
| SVM | `kernel` rbf or linear; `C` 0.1 to 100 × std(y); `epsilon` 0.01 to 0.5 × std(y); `gamma` 0.01 to 10 × 1/(p·Var(X)) |
| RF | `max_features` 0.05 to 0.5; `min_samples_leaf` 1 to 10; `max_depth` None, 4, 8 or 12 |

A value set in the constructor of the model does **not** remove the hyperparameter from the search. To fix it,
include it in `space`. A warning reminds you when this happens.

Distributions of SciPy are accepted by `RandomSearch`, and dimensions of `sklearn_genetic.space` by
`GeneticSearch`.

### Intervals proportional to the data

`C` and `epsilon` have the unit of `y`, and `gamma` depends on the scale of `X`. An `epsilon` of 0.1 is
negligible for a target that varies by hundreds and excessive for one that varies by tenths. With
`scale_space_to_data=True`, the default, the **limits of the default intervals** are multiplied by:

- the standard deviation of the calibration `y`, for `C` and `epsilon`;
- `1 / (p Var(X))`, computed from the preprocessed `X` with `p` variables, for `gamma`.

If the standard deviation of `y` is 20, the default interval of `C` becomes 2 to 2000. The data are not
modified, and intervals given by you are used literally. The factors are stored in `tuner.space_scale_`.
With `scale_space_to_data=False`, the limits of `C` and `epsilon` are used without multiplication and
`gamma` ranges from 1e-5 to 1.

## Exhaustive search with SVM or RF

```python
from auto_datafusion import GridSearch

grid = Tuner(
    SVMRegressor(preprocessing=AutoScaler()),
    search=GridSearch(),
    space={"kernel": "rbf", "C": [1, 10, 100], "epsilon": [0.1, 0.3], "gamma": "scale"},
    random_state=0,
    verbose=0,
).fit(X[:90], y[:90])
print(len(grid.search_history_))          # 6 combinations
```

## Fitted attributes

| Attribute | Content |
|---|---|
| `best_model_` | final model, fitted with all calibration samples |
| `best_params_`, `best_score_` | selected hyperparameters and their RMSECV or MAECV |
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
