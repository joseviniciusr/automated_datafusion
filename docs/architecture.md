# Architecture

```text
src/auto_datafusion/
  _validation.py      checks of X and y
  _logging.py         messages
  preprocessing.py    transformers and PreprocessingChain
  metrics.py          figures of merit
  tasks.py            rules of each type of problem: folds, criteria, metrics
  spaces.py           notation and conversion of search spaces
  models/             BaseModel, PLSRegressor, SVMRegressor, RFRegressor, MLRRegressor
  search.py           RandomSearch, GridSearch, GeneticSearch
  _notices.py         explanations of values that are not used as they were written
  tuning.py           Tuner
  results.py          fit_report, ModelResult
  fusion/
    base.py           BaseFusion: sequence of a fusion
    low.py            LowLevelFusion
    mid.py            MidLevelFusion
    high.py           HighLevelFusion
    model.py          FusedModel
    results.py        FusionResult, compare_levels
    _checks.py        verifications and list of mistakes
    _optimization.py  one tuner for all models
    _stages.py        calculations that precede the final model
    _run.py           state of one execution
  export.py           gather_results: tables of several results and CSV files
  datasets.py         synthetic data
  recipes/            bundled recipes
```

Modules whose names start with `_` are internal: they may change without notice.

## Dependencies between modules

Each layer uses only the ones above it:

```text
_validation, _logging
preprocessing, metrics, datasets
tasks, spaces
models
search
_notices
tuning
results
fusion
export
```

Only `export` depends on `fusion`, so the individual models can be used and tested without it.

## Responsibilities

| Component | Decides | Does not know |
|---|---|---|
| Model | estimator, default space | how hyperparameters are searched |
| Strategy | which candidates are evaluated | the test set and the final fit |
| `Tuner` | sequence of the stages | details of each model or strategy |
| `TaskProfile` | folds, criteria and metrics of the task | which model is used |
| `BaseFusion` | combinations, folds, order of the stages, failures | how each level describes a source |
| `SourceStage` | what each source delivers in each fold | the final model |
| `_notices` | which values were ignored, replaced or left at the default, and the text of the warning | where the model is; the fusion adds the argument |
| `gather_results` | how rows are identified and written | how anything was calculated |

## How a fusion is executed

The first three parts of a fusion are a transformer, `SourceStage`, which is given to the final model as its preprocessing step:

```text
final model
 |-- preprocessing: SourceStage
 |     |-- steps or model of each source        fitted again in each fold
 |     |-- fused_preprocessing                  fitted again in each fold
 |-- estimator_
```

`Tuner` and `fit_report` already learn the preprocessing again in each fold and propagate it to new data. The fusion inherits this
behavior instead of implementing its own cross-validation. The exception is the high level with `oof=True`, in which the final
model is trained with the table of held-out predictions.

`FitMemory` avoids repeated calculations: a source that is needed by several combinations or candidates, with the same training
samples, is fitted once. The entries are identified by the content of the data and exist only during `run`.

## Extending the package

**Another model.** Create a subclass of `BaseModel` that states:

| Item | Content |
|---|---|
| constructor | **every** parameter of the scikit-learn estimator, with the same names and defaults, and `preprocessing` |
| `parameter_kinds` | type of each parameter, except the seed: `real`, `integer`, `number` (number or fraction) or `categorical` |
| `main_parameters` | those that are always shown in the results |
| `technical_parameters` | those that do not change the predictions, such as `n_jobs` |
| `default_space` | what is optimized when `space` is omitted, and how many points of each interval `GridSearch` uses; it may be empty |
| `_make_estimator` | the scikit-learn estimator, usually `Estimator(**self._estimator_parameters())` |

The model may then be used at the three levels of fusion. If only one integer with few values should be searched, as in PLS, set
`exhaustive_search_only = True` and put it in `default_space`: all its values are tried, and the other parameters accept a single value
in `space`. The warnings about the values need no code: they follow the items above and, if they are
defined, `_inactive_parameters` (values without effect in combination with others) and `_effective_value` (values that are equivalent in
data with few variables). Export it, add it to the lists of models in `tests/test_models.py` and write its table in
[Models](models.md#all-parameters).

### Accepting a new version of scikit-learn

1. Install the new version in a separate environment and run `pytest`.
2. `test_constructors_contain_every_parameter_of_scikit_learn` lists each parameter that was added, removed or had its default changed.
   `test_every_parameter_reaches_scikit_learn` compares the predictions with those of scikit-learn, one parameter at a time.
3. Read the changelog of scikit-learn for the four estimators, since a parameter may keep its name and change its meaning.
4. Update the constructor, `parameter_kinds`, the docstring and the table in [Models](models.md#all-parameters).
5. If `tests/golden` changes, find out why before recording it again.
6. Extend the range in `pyproject.toml` and in [Models](models.md#version-of-scikit-learn), and the version in `requirements.txt`.

### Other extensions

**Another strategy.** Create a subclass of `SearchStrategy` with `describe` and `run`. Use
`evaluate_candidates` for the cross-validation.

**Classification.** Create a `TaskProfile` with stratified folds, criteria and metrics of classification and
return it in `get_task_profile` for classifiers. `Tuner` and `fit_report` need no new version, because they
identify the task from the model. The names `y_std` of the default spaces and the tolerance of the genetic
search refer to numerical targets and will need an equivalent.

**Another extractor of scores.** A model that implements `transform`, such as a principal component regression, may be given in
the argument `extractor` of `MidLevelFusion` without any other change. A test does so with a small example.

**Another scaling of the fused matrix.** Create a transformer with `fit` and `transform`. If it must act on each source separately,
as `FrobeniusScaler` does, define the class attribute `per_source = True`.

**Another type of fusion.** Create a subclass of `BaseFusion` that states what each source delivers (`_source_candidates`), how a
combination is verified without training (`_rehearse`) and how it is trained (`_fit`). Combinations, folds, messages, failures and
results are inherited.

## Conventions

- Estimators follow the scikit-learn rules, which are verified by its official tests.
- Constructors only store arguments; validation takes place in `fit`.
- Names of learned attributes end with an underscore.
- Errors state what is wrong and how to correct it.
