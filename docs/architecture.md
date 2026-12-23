# Architecture

```text
src/auto_datafusion/
  _validation.py      checks of X and y
  _logging.py         messages
  preprocessing.py    transformers and PreprocessingChain
  metrics.py          figures of merit
  tasks.py            rules of each type of problem: folds, criteria, metrics
  spaces.py           notation and conversion of search spaces
  models/             BaseModel, PLSRegressor, SVMRegressor, RFRegressor
  search.py           RandomSearch, GridSearch, GeneticSearch
  tuning.py           Tuner
  results.py          fit_report, ModelResult
  datasets.py         synthetic data
  recipes/            bundled recipes
```

## Dependencies between modules

Each layer uses only the ones above it:

```text
_validation, _logging
preprocessing, metrics, datasets
tasks, spaces
models
search
tuning
results
```

## Responsibilities

| Component | Decides | Does not know |
|---|---|---|
| Model | estimator, default space | how hyperparameters are searched |
| Strategy | which candidates are evaluated | the test set and the final fit |
| `Tuner` | sequence of the stages | details of each model or strategy |
| `TaskProfile` | folds, criteria and metrics of the task | which model is used |

## Extending the package

**Another model.** Create a subclass of `BaseModel` with the constructor, `parameter_kinds`, `default_space` and
`_make_estimator`. If its only hyperparameter is an integer whose candidates are nested, as in PLS, set
`exhaustive_search_only = True` and implement `predict_components`. Export it and add it to the lists of models
in `tests/test_models.py`.

**Another strategy.** Create a subclass of `SearchStrategy` with `describe` and `run`. Use
`evaluate_candidates` for the cross-validation.

**Classification.** Create a `TaskProfile` with stratified folds, criteria and metrics of classification and
return it in `get_task_profile` for classifiers. `Tuner` and `fit_report` need no new version, because they
identify the task from the model. The names `y_std` of the default spaces and the tolerance of the genetic
search refer to numerical targets and will need an equivalent.

**Data fusion.** The orchestrators will use `fit_report` as their only interface with the models: `metrics` for
the comparison of sources, `model.transform` for the scores of mid-level fusion, and `predictions` for
high-level fusion.

## Conventions

- Estimators follow the scikit-learn rules, which are verified by its official tests.
- Constructors only store arguments; validation takes place in `fit`.
- Names of learned attributes end with an underscore.
- Errors state what is wrong and how to correct it.
