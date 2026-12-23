# Models

All models share the same interface: `fit(X, y)`, `predict(X)` and `evaluate(X, y, ddof=1)`. Their
`preprocessing` argument accepts `None`, one step or a list [in the order of
execution](preprocessing.md#order-of-the-steps).

| | `PLSRegressor` | `SVMRegressor` | `RFRegressor` |
|---|---|---|---|
| Relationship | linear | linear or nonlinear | nonlinear |
| Sensitive to the scale of `X` | yes | yes | no |
| Main hyperparameters | `n_components` | `kernel`, `C`, `epsilon`, `gamma` | `max_features`, `min_samples_leaf`, `max_depth` |
| Speed | very fast | fast | slower |
| Interpretation | scores, VIP, explained variance | limited | through `estimator_` |

The fitted scikit-learn object is always available in `estimator_`.

## PLS

```python
from auto_datafusion import AutoScaler, PLSRegressor, load_recipe

data = load_recipe("reference_linear")
X, y = data.X["source_2"], data.y

pls = PLSRegressor(n_components=4, preprocessing=AutoScaler()).fit(X, y)
scores = pls.transform(X)              # 120 samples x 4 latent variables
vip = pls.vip_scores()                 # one value per variable
print(pls.explained_variance())        # percentages for X and y
```

- Variables with VIP above 1 are usually regarded as relevant.
- The cumulative explained variance of `y` equals 100 times the calibration `R2`.
- `X` is always centered by the algorithm. It is scaled only if you request a scaling step.
- `predict_components(X)` returns the predictions with 1, 2, ... latent variables.

## SVM

```python
from auto_datafusion import SVMRegressor

svm = SVMRegressor(kernel="rbf", C=10, epsilon=0.1, preprocessing=AutoScaler()).fit(X, y)
print(svm.evaluate(X, y).RMSE)
```

- `C` and `epsilon` are in the unit of `y`: errors smaller than `epsilon` are ignored.
- `gamma` depends on the scale of the preprocessed `X`.
- `max_iter` limits the iterations of the solver. If a `ConvergenceWarning` appears, the fit was interrupted,
  usually because `C` is very large or the data were not scaled.

## Random forest

```python
from auto_datafusion import RFRegressor

forest = RFRegressor(n_estimators=100, random_state=0).fit(X, y)
importances = forest.estimator_.feature_importances_
```

- More trees do not cause overfitting; they only take longer. For this reason, `n_estimators` is not part of
  the default search.
- Set `random_state` to obtain the same forest again.
