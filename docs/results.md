# Results

`fit_report` fits a model or tuner and returns a `ModelResult`.

```python
import pandas as pd
from auto_datafusion import PLSRegressor, SNV, Tuner, fit_report, load_recipe

data = load_recipe("reference_linear")
X, y = data.X["source_2"], pd.Series(data.y, name="clay")         # the name identifies the target

tuner = Tuner(PLSRegressor(preprocessing=SNV()), random_state=0, verbose=0)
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
| Which preprocessing, with which arguments? | `metadata["preprocessing"]`; in a fusion, `source_preprocessing` and `fused_preprocessing` |
| What was predicted, from which source? | `metadata["target"]` and `metadata["combination"]` |
| How many variables? | `metadata["n_variables"]`, and `n_fused_variables` in a fusion |

The keys of `metadata` are always the same. Those that do not apply are `None`.

## Frequent tasks

```python
rmsep = result.metrics.loc["pred", "RMSE"]
test_rows = result.predictions.query("set == 'pred'")
result.metrics.to_csv("metrics.csv")
```

- **Without a test set:** omit `X_test` and `y_test`; the row `pred` does not appear.
- **Unknown samples:** give only `X_test`; predictions are provided, without metrics.
- **Models without tuning:** `cv` and `random_state` are arguments of `fit_report`. With a tuner, they are
  defined in the tuner.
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

## Saving and loading

```python
from auto_datafusion import load_result

result.save("pls.joblib")
restored = load_result("pls.joblib")
print(restored)
```

> **Security.** The file format is based on `pickle`, which can execute code when it is opened. Load only
> files from sources that you trust.

`load_result` opens the files of both `ModelResult` and `FusionResult`. A warning is issued if the versions of the
libraries differ from those used to save the file. For long-term storage, keep the original data and the settings in
`metadata`, from which the model can be fitted again.
