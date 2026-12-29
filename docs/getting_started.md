# Getting started

This page goes from data to a validated and saved model. Installation is described in the
[README](../README.md). If you prefer to execute the code step by step, use the [example notebooks](index.md#example-notebooks).

## 1. Data

`X` contains one row per sample and one column per variable. `y` contains one value per sample. NumPy
arrays, pandas objects and lists are accepted. The example uses synthetic data:

```python
from auto_datafusion import load_recipe

data = load_recipe("reference_linear")
X, y = data.X["source_1"], data.y     # 120 samples x 700 channels of counts
```

### Your own files

Read them with pandas. If one of the columns identifies the samples, use it as the index:

```python
import pandas as pd

X.to_csv("spectra.csv", index_label="sample")               # only to have a file in this example
table = pd.read_csv("spectra.csv", index_col="sample")      # 120 samples x 700 channels
```

| Mistake | What happens |
|---|---|
| the column that identifies the samples was left among the variables | an error states its name; use `index_col` |
| the file has decimal commas | an error suggests `pd.read_csv(..., decimal=",")` |
| missing or infinite values | an error states how many there are, and the sample and variable of the first one |
| two columns have the same name | an error states which names are repeated |
| the samples of `X` and `y` are in a different order | an error, if both have an index; without an index, rows are paired by position |

The last verification prevents spectra from being paired with the reference values of other samples. It is only possible
because the index identifies them, so that it is worth keeping it in all tables.

If the same sample was measured more than once, read [Replicates](concepts.md#replicates) first: they require special
care in the division of the data, and this mistake cannot be detected automatically.

## 2. Calibration and test sets

The library does not split the data, because the choice depends on the experiment. Any method can be
used, such as `sklearn.model_selection.train_test_split` or Kennard-Stone (package `kennard-stone`).

```python
from sklearn.model_selection import train_test_split

X_cal, X_test, y_cal, y_test = train_test_split(X, y, test_size=0.25, random_state=0)
```

## 3. A model without optimization

```python
from auto_datafusion import PoissonScaler, Regressor
from sklearn.cross_decomposition import PLSRegression

model = Regressor(PLSRegression(n_components=3, scale=False), PoissonScaler())
model.fit(X_cal, y_cal)

predictions = model.predict(X_test)
metrics = model.evaluate(X_test, y_test)
print(metrics.RMSE, metrics.R2)
```

`Regressor` joins a model of scikit-learn to its preprocessing, whose parameters are learned in `fit` and reused in `predict`. Provide
the original data in both. Without preprocessing, the model itself is enough, e.g. `Tuner(SVR())`.

`scale=False` is written because `PLSRegression()` autoscales the variables by default, which would cancel the Poisson scaling
([details](models.md#plsregression-autoscales-the-variables)).

## 4. A model with optimized hyperparameters

```python
from auto_datafusion import AutoScaler, RandomSearch, Regressor, Tuner
from sklearn.svm import SVR

tuner = Tuner(
    Regressor(SVR(), AutoScaler()),
    search=RandomSearch(n_iter=20),
    random_state=0,
)
tuner.fit(X_cal, y_cal)

print(tuner.best_params_)
print(tuner.best_score_)              # RMSECV of the selected model
```

The tuner reports its progress:

```text
[Tuner] SVR | regression | 90 samples x 700 features
[Tuner] Preprocessing: AutoScaler() -> SVR
[Tuner] Optimized: kernel, C, epsilon, gamma
[Tuner] RandomSearch: 20 candidates x 5 folds = 100 fits | criterion: rmsecv
[Tuner]   10/20  best RMSECV ...  elapsed ...
```

Use `verbose=0` for silence and `verbose=2` to see each candidate. After fitting, a tuner is used like a
model, with `predict` and `evaluate`.

## 5. Complete report

`fit_report` fits the model or tuner and evaluates all sets at once:

```python
from auto_datafusion import fit_report, load_result

result = fit_report(tuner, X_cal, y_cal, X_test, y_test)
print(result.metrics)                 # rows cal, cv and pred
print(result.predictions.head())      # sample, set, fold, y_true, y_pred, residual, ...

result.save("svm.joblib")
restored = load_result("svm.joblib")
restored.model.predict(X_test)
```

## 6. Several sources

If the same samples were measured by several techniques, give all of them in a dictionary. All combinations are evaluated and
compared with each source alone:

```python
from auto_datafusion import HighLevelFusion

X_cal = {name: table[:90] for name, table in data.X.items()}      # {"source_1": ..., "source_2": ..., ...}
X_new = {name: table[90:] for name, table in data.X.items()}

fusion = HighLevelFusion(random_state=0).run(X_cal, y[:90], X_new, y[90:])
print(fusion)                         # ranking of all sources and combinations
fusion.predict(X_new)                 # best combination
```

## 7. Tables for a paper

`gather_results` joins any number of results, which receive names in a dictionary. `to_csv` writes one file with all models
and another with all predictions:

```python
from auto_datafusion import gather_results

tables = gather_results({"high level": fusion, "svm": result})
print(tables.ranking[["run", "combination", "model", "hyperparameters", "RMSE_cv"]])
tables.to_csv("results")              # ranking.csv and predictions.csv
```

If `y` is a named Series, such as `pd.Series(values, name="clay")`, all rows state the target. See
[Results](results.md#tables-for-a-paper).

## Next steps

- Read about the [three levels of data fusion](fusion.md).
- Choose [preprocessing steps and their order](preprocessing.md).
- Use [other models](models.md#other-models), such as those of scikit-learn, XGBoost or LightGBM.
- Define your own [search space](tuning.md).
- Try the [genetic search](genetic_search.md).
