# Results

`fit_report` fits a model or tuner and returns a `ModelResult`.

```python
from auto_datafusion import PLSRegressor, SNV, Tuner, fit_report, load_recipe

data = load_recipe("reference_linear")
X, y = data.X["source_2"], data.y

tuner = Tuner(PLSRegressor(preprocessing=SNV()), random_state=0, verbose=0)
result = fit_report(tuner, X[:90], y[:90], X[90:], y[90:])
```

| Attribute | Content |
|---|---|
| `metrics` | [figures of merit](metrics.md), rows `cal`, `cv` and `pred` |
| `predictions` | one row per prediction: `sample`, `set`, `y_true`, `y_pred` |
| `model` | final model |
| `best_params` | selected hyperparameters; empty without tuning |
| `search_history` | table of candidates; `None` without tuning |
| `metadata` | settings, order of the preprocessing, seed, versions of the libraries |

`sample` contains the labels of the pandas index, or positions when arrays are used.

The test set and all settings are [verified before the first fit](tuning.md#verifications-before-training).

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
