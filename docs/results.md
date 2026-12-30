# Results

`fit_report` fits a model or tuner and returns a `ModelResult`.

```python
import pandas as pd
from auto_datafusion import Regressor, SNV, Tuner, fit_report, load_recipe
from sklearn.cross_decomposition import PLSRegression

data = load_recipe("reference_linear")
X, y = data.X["source_2"], pd.Series(data.y, name="clay")         # the name identifies the target

tuner = Tuner(Regressor(PLSRegression(scale=False), SNV()), random_state=0, verbose=0)
result = fit_report(tuner, X[:90], y[:90], X[90:], y[90:], source="nir")
print(result)                                                     # model, source, target, steps and metrics
```

The name of `y` and `source` are optional, but they identify the result when it is joined to others. The name may be that of a
Series or of the only column of a DataFrame.

| Attribute | Content |
|---|---|
| `metrics` | [figures of merit](metrics.md), rows `cal`, `cv` and `pred` |
| `predictions` | [one row per prediction](#predictions) |
| `model` | final model |
| `best_params` | hyperparameters selected by the search; empty without tuning |
| `search_history` | table of candidates; `None` without tuning |
| `metadata` | [everything that identifies the result](#where-each-information-is) |

The test set and all settings are [verified before the first fit](tuning.md#verifications-before-training).

### Predictions

| Column | Content |
|---|---|
| `sample` | label of the pandas index, or position when arrays are used |
| `position` | row of the sample in its set, from 0 |
| `set` | `cal`, `cv` or `pred` |
| `fold` | only in `cv`: fold, from 1, in which the sample was held out |
| `y_true`, `y_pred` | measured and predicted values |
| `residual` | `y_true - y_pred`, whose mean is the `Bias` |

### Where each information is

| Question | Where |
|---|---|
| What did the search select? | `best_params` |
| Which values does the model use, optimized or not? | `metadata["parameters"]` |
| What was optimized, within which limits, and what was fixed? | `metadata["space"]`, with the keys `searched` and `fixed`; `None` without a search |
| Which preprocessing, with which arguments? | `metadata["preprocessing"]`; in a fusion, `source_preprocessing`, `fused_preprocessing` and `fused_per_source` |
| What was predicted, from which source? | `metadata["target"]` and `metadata["combination"]` |
| How many variables? | `metadata["n_variables"]`, and `n_fused_variables` in a fusion |

The keys of `metadata` are always the same. Those that do not apply are `None`.

## Frequent tasks

```python
rmsep = result.metrics.loc["pred", "RMSE"]
test_rows = result.predictions.query("set == 'pred'")
```

- **Without a test set:** omit `X_test` and `y_test`; the row `pred` does not appear.
- **Unknown samples:** give only `X_test`; predictions are provided, without metrics.
- **Models without tuning:** `cv`, `random_state` and `verbose` are arguments of `fit_report`. With a tuner, they are
  defined in the tuner.
- **Silence:** `fit_report` lists the [preprocessing steps](preprocessing.md#messages-about-the-steps); `verbose=0` hides the list.
- **JSON:** `result.to_dict()` contains everything except the model, in basic Python types.

## Results of a data fusion

A fusion returns a `FusionResult`, which contains one `ModelResult`, identical to the one described above, for each source and
for each combination:

```python
from auto_datafusion import HighLevelFusion

cal = {name: table[:90] for name, table in data.X.items()}
fusion = HighLevelFusion(random_state=0, verbose=0).run(cal, y[:90])

fusion["source_2"].metrics                    # individual model
fusion["source_1", "source_2"].metrics        # fused model
fusion.ranking                                # all models, ordered by the RMSECV
```

All its attributes are described in [Data fusion](fusion.md#results).

## Tables for a paper

`gather_results` joins any number of results in two tables. Levels, targets and individual models may be mixed:

```python
from auto_datafusion import LowLevelFusion, gather_results

low = LowLevelFusion(random_state=0, verbose=0).run(cal, y[:90])
high_ph = HighLevelFusion(random_state=0, verbose=0).run(cal, (y[:90] / 10).rename("pH"))

tables = gather_results({"low": low, "high": fusion, "high, pH": high_ph, "pls": result})
print(tables)                                 # best model of each result
tables.ranking                                # one row per model
tables.predictions                            # one row per sample, model and set
tables.to_csv("results")
```

| File | One row per | Use |
|---|---|---|
| `ranking.csv` | model | tables of results |
| `predictions.csv` | sample, model and set | plots of predicted against measured values and of residuals |

The keys of the dictionary become the column `run`. Without a dictionary, `gather_results(low, fusion)` uses the level of each
fusion, or `individual` for `fit_report`. If two results could not be distinguished in this way, an error requests names.

The columns of `ranking` are those of the [ranking of a fusion](fusion.md#columns-of-the-ranking), with three additional ones:

| Column | Content |
|---|---|
| `run` | name of the result |
| `rank` | position of the model in its own execution; empty for individual results |
| `sample_set` | the same number for models of the same target with the same calibration and test samples |

**Joining is not comparing.** The function accepts different targets, samples and folds. Errors may be compared only between rows
with the same `target` and `sample_set`. To rank several fusions together, use [`compare_levels`](fusion.md#comparing-levels).

```python
clay = tables.ranking.query("target == 'clay'")
print(clay.pivot_table(index="combination", columns="run", values="RMSE_cv"))
```

### Options of `to_csv`

- **Excel in Portuguese** and other languages with a decimal comma: `tables.to_csv("results", sep=";", decimal=",")`.
- **Existing files are not replaced**, unless `overwrite=True` is given. In this case, they are replaced only when both new files are complete.
- The values are not rounded, and accents are recognized by Excel.
- `predictions.csv` contains the measured values of `y`. Consider this before sharing the file.

Weights, candidates, search histories and failures are not exported. To keep them, [save the result](#saving-and-loading)
itself.

## Saving and loading

```python
from auto_datafusion import load_result

result.save("pls.joblib")
restored = load_result("pls.joblib")
print(restored)
```

> **Security.** The file format is based on `pickle`, which can execute code when it is opened. Load only
> files from sources that you trust.

**A file with the same name is replaced**, with a warning. To keep both results, save each one with its own name. The previous file is replaced only
when the new one is complete: if the result cannot be saved, the disk is full or the execution is interrupted, it remains as it was.

- On Windows, a file that is open in another program cannot be replaced, and an error states it. The result remains in memory and may be saved with
  another name.
- A power failure during the operation may still cause losses. If the process is terminated by the operating system, a file whose name contains
  `.tmp` may remain in the folder, and can be deleted.

`load_result` opens the files of both `ModelResult` and `FusionResult`. A warning is issued if the versions of the
libraries differ from those used to save the file. For long-term storage, keep the original data and the settings in
`metadata`, from which the model can be fitted again.

**Functions of your own.** If a step or a model contains a function, the file stores its name, and not its code. Functions of SciPy or of a module
that can be imported pose no difficulty. A `lambda` has no name, and saving the result raises an error. A function written in a notebook is saved, but
the file cannot be loaded in another session, in which the function does not exist.
