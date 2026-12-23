# Getting started

This page goes from data to a validated and saved model. Installation is described in the
[README](../README.md).

## 1. Data

`X` contains one row per sample and one column per variable. `y` contains one value per sample. NumPy
arrays, pandas objects and lists are accepted. The example uses synthetic data:

```python
from auto_datafusion import load_recipe

data = load_recipe("reference_linear")
X, y = data.X["source_1"], data.y     # 120 samples x 700 channels of counts
```

To use your own data, read them with pandas. If both `X` and `y` are pandas objects, their indexes must
be equal and in the same order, otherwise an error is raised. This prevents spectra from being paired
with the reference values of other samples.

## 2. Calibration and test sets

The library does not split the data, because the choice depends on the experiment. Any method can be
used, such as `sklearn.model_selection.train_test_split` or Kennard-Stone (package `kennard-stone`).

```python
from sklearn.model_selection import train_test_split

X_cal, X_test, y_cal, y_test = train_test_split(X, y, test_size=0.25, random_state=0)
```

## 3. A model without optimization

```python
from auto_datafusion import PLSRegressor, PoissonScaler

model = PLSRegressor(n_components=3, preprocessing=PoissonScaler())
model.fit(X_cal, y_cal)

predictions = model.predict(X_test)
metrics = model.evaluate(X_test, y_test)
print(metrics.RMSE, metrics.R2)
```

Preprocessing belongs to the model: its parameters are learned in `fit` and reused in `predict`. Provide
the original data in both.

## 4. A model with optimized hyperparameters

```python
from auto_datafusion import AutoScaler, RandomSearch, SVMRegressor, Tuner

tuner = Tuner(
    SVMRegressor(preprocessing=AutoScaler()),
    search=RandomSearch(n_iter=20),
    random_state=0,
)
tuner.fit(X_cal, y_cal)

print(tuner.best_params_)
print(tuner.best_score_)              # RMSECV of the selected model
```

The tuner reports its progress:

```text
[Tuner] SVMRegressor | regression | 90 samples x 700 features
[Tuner] Preprocessing: AutoScaler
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
print(result.predictions.head())      # sample, set, y_true, y_pred

result.save("svm.joblib")
restored = load_result("svm.joblib")
restored.model.predict(X_test)
```

## Next steps

- Choose [preprocessing steps and their order](preprocessing.md).
- Define your own [search space](tuning.md).
- Try the [genetic search](genetic_search.md).
