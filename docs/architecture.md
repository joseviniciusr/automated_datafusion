# Architecture

```text
src/auto_datafusion/
  _validation.py      checks of X and y
  _logging.py         messages
  _files.py           files that replace previous ones only when they are complete
  preprocessing.py    transformers and PreprocessingChain
  metrics.py          figures of merit
  tasks.py            rules of each type of problem: folds, criteria, metrics
  spaces.py           notation and conversion of search spaces
  models/
    base.py           Regressor: a model of any library and its preprocessing
    profiles.py       Profile, PROFILES: what the package knows about the main models
  interpretation.py   vip_scores, explained_variance: exclusive to PLS
  search.py           RandomSearch, GridSearch, GeneticSearch
  _steps.py           list of the preprocessing steps, with its notes and warnings
  _notices.py         explanations of values that are not used as they were written
  tuning.py           Tuner
  results.py          fit_report, ModelResult
  fusion/
    base.py           BaseFusion: sequence of a fusion
    low.py            LowLevelFusion
    mid.py            MidLevelFusion
    high.py           HighLevelFusion
    extractors.py     PLSExtractor and PCRExtractor: settings of the extractor of the mid level
    model.py          FusedModel
    results.py        FusionResult, compare_levels
    _checks.py        verifications and list of mistakes
    _optimization.py  what each model optimizes: extractor, tuner, default
    _stages.py        calculations that precede the final model
    _run.py           state of one execution
  export.py           gather_results: tables of several results and CSV files
  datasets.py         synthetic data
  recipes/            bundled recipes
```

Modules whose names start with `_` are internal: they may change without notice.

The folder `examples/` contains notebooks for users, and `tools/` contains the scripts that generate the tables and figures of `docs/`. They are
not part of the installed package.

## Dependencies between modules

Each layer uses only the ones above it:

```text
_validation, _logging, _files
preprocessing, metrics, datasets
tasks, spaces
models
interpretation, search
_steps, _notices
tuning
results
fusion
export
```

Only `export` depends on `fusion`, so the individual models can be used and tested without it.

## Responsibilities

| Component | Decides | Does not know |
|---|---|---|
| `Regressor` | order of the steps, training, prediction and verification of the model | what is specific to a model, and how hyperparameters are searched |
| `Profile` | default space and particularities of one class of model | everything else |
| Strategy | which candidates are evaluated | the test set and the final fit |
| `Tuner` | sequence of the stages | details of each model or strategy |
| `TaskProfile` | folds, criteria and metrics of the task | which model is used |
| `BaseFusion` | combinations, folds, order of the stages, failures | how each level describes a source |
| `SourceStage` | what each source delivers in each fold | the final model |
| `SharedTuner` | what is optimized in each model of a fusion: first what the extractor declares, then the tuner | how the data are obtained |
| `PLSExtractor`, `PCRExtractor` | nothing: they only contain what the user declared | how it is used |
| `_notices` | which values were ignored, replaced or left at the default, and the text of the warning | where the model is; the fusion adds the argument |
| `_steps` | what is said about the preprocessing steps | what is executed: it only describes |
| `gather_results` | how rows are identified and written | how anything was calculated |

## How a fusion is executed

The first three parts of a fusion are a transformer, `SourceStage`, which is given to the final model as its preprocessing step:

```text
final model
 |-- preprocessing: SourceStage
 |     |-- steps or model of each source        fitted again in each fold
 |     |-- fused_preprocessing                  fitted again in each fold, in each source or in all columns
 |-- estimator_
```

`Tuner` and `fit_report` already learn the preprocessing again in each fold and propagate it to new data. The fusion inherits this
behavior instead of implementing its own cross-validation. The exception is the high level with `oof=True`, in which the final
model is trained with the table of held-out predictions.

`FitMemory` avoids repeated calculations: a source that is needed by several combinations or candidates, with the same training
samples, is fitted once. The entries are identified by the content of the data and of the model, and exist only during `run`. A model
that contains a `lambda` cannot be identified, and is fitted again whenever it is needed.

Models are converted only when they are used: `as_model` places `SVR()` within a `Regressor` during the execution, and never in the
constructor, so that `clone` and `get_params` return what the user wrote.

## Extending the package

**Another model** needs no code. Any regressor with `fit`, `predict`, `get_params` and `set_params` is accepted
([Models](models.md#other-models)).

**Another model with a default space.** Add a `Profile` to `PROFILES`, in `models/profiles.py`. All its fields are optional:

| Field | Content |
|---|---|
| `space`, `n_iter` | what is optimized when `space` is omitted, how many points of each interval `GridSearch` uses, and how many candidates |
| `main`, `technical` | hyperparameters that are always shown, and those that do not change the predictions, such as `n_jobs` |
| `fixed` | values used only during a search, unless the user wrote another one |
| `inactive` | function that names the values without effect in combination with others |
| `limits`, `exhaustive` | largest value that the data allow; whether all values of a single integer are tried, as in PLS |
| `rescales`, `needs_variation`, `fewer_variables` | properties that are verified before the training |

The messages, warnings and verifications need no code: they follow these fields. Elsewhere, a model is mentioned by its name only as a default
of the fusions, in the weights of the high level (linear regression), in the abbreviations recognized in `space` and in `interpretation.py`
(PLS). Then add the model to the lists of
`tests/test_models.py` and write its table in [Models](models.md#all-parameters).

### Accepting a new version of scikit-learn

1. Install the new version in a separate environment and run `pytest`.
2. `test_table_of_parameters_equals_the_code` lists each parameter that was added, removed or had its default changed.
   `test_every_parameter_reaches_scikit_learn` compares the predictions with those of scikit-learn, one parameter at a time, and
   `test_individual_model_equals_the_pipeline_of_scikit_learn` does the same with the other regressors.
3. Read the changelog of scikit-learn for the four main models, since a parameter may keep its name and change its meaning.
4. Update the tables in [Models](models.md#all-parameters) and, if necessary, `models/profiles.py`.
5. If `tests/golden` changes, find out why before recording it again.
6. Extend the range in `pyproject.toml` and in [Models](models.md#version-of-scikit-learn), and the version in `requirements.txt`.

### Other extensions

**Another strategy.** Create a subclass of `SearchStrategy` with `describe` and `run`. Use
`evaluate_candidates` for the cross-validation.

**Classification.** Create a `TaskProfile` with stratified folds, criteria and metrics of classification and
return it in `get_task_profile` for classifiers. `Tuner` and `fit_report` need no new version, because they
identify the task from the model. The names `y_std` of the default spaces and the tolerance of the genetic
search refer to numerical targets and will need an equivalent.

**Another extractor of scores.** A regressor that implements `transform` may be given in the argument `extractor` of `MidLevelFusion`
without any other change ([example](mid_level_fusion.md#other-extractors)). It follows the tuner. If it needs settings that prevail over the
tuner, create a class beside `PCRExtractor`, in `fusion/extractors.py`, that contains only settings and creates its regressor in `_model`, include
it in `_CLASSES`, and give the regressor a `Profile`. `as_extractor` converts it to an internal `Extractor`: a `Regressor` with the dictionary
`declared`, which `SharedTuner` consults before the tuner.

**Another step for the fused matrix.** Create a transformer with `fit` and `transform`. It does not need to know the sources: with
`fused_per_source=True`, `apply_per_source` gives the whole list of steps to `PerSource`, which fits one `PreprocessingChain` for each source.
Steps that treat each column by itself are the same in both modes. Those of the package are listed in `_steps.py`, are executed only once, and
the messages do not mention the mode.

**Another type of fusion.** Create a subclass of `BaseFusion` that states what each source delivers (`_source_candidates`), how a
combination is verified without training (`_rehearse`) and how it is trained (`_fit`). Combinations, folds, messages, failures and
results are inherited.

## Changing the version

The version is defined only in `pyproject.toml`, and `auto_datafusion.__version__` is read from the installation.

1. Change `version` in `pyproject.toml` and write its section at the top of `CHANGELOG.md`.
2. Execute `python tools/update_version.py`, which writes the version in `CITATION.cff` and, with the current year, in the BibTeX entry of the
   README.
3. Execute `pip install --no-deps -e .`, so that the local installation has the new version.

The tests fail if one of these files has another version.

## Conventions

- Estimators follow the scikit-learn rules, which are verified by its official tests.
- Constructors only store arguments; validation takes place in `fit`.
- Names of learned attributes end with an underscore.
- Errors state what is wrong and how to correct it.
