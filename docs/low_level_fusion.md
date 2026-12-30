# Low-level fusion

The variables of all sources are placed side by side, and a single model is fitted to the resulting matrix. The general
aspects, such as arguments, optimization and results, are described in [Data fusion](fusion.md).

```text
xrf (100 x 700) --preprocessing--> 700 columns --+
                                                 +--> 100 x 1000 --fused_preprocessing--> final model
nir (100 x 300) --preprocessing--> 300 columns --+
```

```python
from auto_datafusion import LowLevelFusion, SourceSpec, make_multisource_regression

data = make_multisource_regression(
    n_samples=130,
    sources=[SourceSpec("xrf", n_features=60, kind="counts"), SourceSpec("nir", n_features=40)],
    random_state=0,
)
X_cal = {name: table[:100] for name, table in data.X.items()}
X_test = {name: table[100:] for name, table in data.X.items()}
y_cal, y_test = data.y[:100], data.y[100:]

settings = {"random_state": 0, "verbose": 0}
result = LowLevelFusion(**settings).run(X_cal, y_cal, X_test, y_test)
print(result.ranking[["combination", "RMSE_cv", "RMSE_pred"]])
```

## Final model

| `model` | Remark |
|---|---|
| `PLSRegression(scale=False)` | the default; suited to many correlated variables |
| `SVR()` | nonlinear relations; needs variables of comparable scales |
| `RandomForestRegressor()` | nonlinear relations; the slowest, because the matrix is large |
| `LinearRegression()` | only with fewer variables than samples; otherwise an error is raised before training |
| [any other regressor](models.md#other-models) | optimized only if `space` has an entry for it |

## Scale of the sources

The number of counts of an XRF channel may be a thousand times larger than an absorbance. PLS and SVM would then see
almost only the XRF, whatever the relevance of the NIR. `fused_preprocessing` solves this problem.

| Option | What becomes equal | Consequence |
|---|---|---|
| `AutoScaler()`, the default | the variance of every **column** | small channels gain importance, noise included; a source with 700 columns still has more total variance than another with 300 |
| `FrobeniusScaler()` | the total variance of every **source** | sources have the same weight; the shape of each spectrum is preserved |
| `MinMaxScaler()` | the range of every column, from 0 to 1 | similar to autoscaling, but defined by the two extreme samples |
| `None` | nothing | the source with the largest numbers dominates PLS and SVM |

[Mishra et al. (2021)](#references) describe three stages in the preprocessing of several blocks of data. The first
corrects artifacts of each technique, such as noise and scattering. The second equalizes the variables within each block.
The third equalizes the blocks. Here, the first is the role of `preprocessing`, `AutoScaler` performs the second and
`FrobeniusScaler` performs the third.

The next table shows the effect on synthetic data: XRF-like counts with 400 channels and a second source with only 20
channels. The errors are the average of six datasets, divided by the standard deviation of `y`.

<!-- table: blocks -->

| `fused_preprocessing` | Variance of the source with 20 channels | RMSEP |
| --- | --- | --- |
| `AutoScaler()` (default) | 5 % | 0.450 |
| `FrobeniusScaler()` | 50 % | 0.275 |
| `None` | almost 0 % | 0.692 |

<!-- end of table -->

Without scaling, the second source is ignored. Autoscaling gives it the weight of 20 channels among 420.
`FrobeniusScaler` gives it half of the total. It is thus worth testing when the sources have **very different numbers of
channels**. In other cases the difference is usually small, and either option may be the best. With
[`fused_per_source=False`](fusion.md#fused_per_source-each-source-or-all-columns-together), a single divisor is used for all columns, and the
result is the same as without scaling. The next table shows it with three sources of 300, 200 and 50 channels, average of six datasets:

<!-- table: balancing -->

| `fused_preprocessing` | `fused_per_source` | Variance of XRF / NIR / VIS | RMSEP |
| --- | --- | --- | --- |
| `AutoScaler()` (default) | `True` or `False` | 55 / 36 / 9 % | 0.368 |
| `FrobeniusScaler()` | `True` | 33 / 33 / 33 % | 0.285 |
| `FrobeniusScaler()` | `False` | 100 / 0 / 0 % | 0.838 |
| `None` | `True` or `False` | 100 / 0 / 0 % | 0.838 |

<!-- end of table -->

### How the Frobenius scaling works

The Frobenius norm measures the size of a whole matrix by a single number. For a matrix centered on the means of its
$p$ columns, measured in $n$ samples:

$$\lVert X \rVert_F = \sqrt{\sum_{i=1}^{n}\sum_{j=1}^{p}(x_{ij} - \bar{x}_j)^2}$$

`FrobeniusScaler` divides the centered matrix by $\lVert X \rVert_F / \sqrt{n-1}$. The sum of the variances of all its
columns becomes exactly 1:

$$Z = \frac{X - \bar{x}}{s_F}, \qquad s_F = \frac{\lVert X \rVert_F}{\sqrt{n-1}}$$

Autoscaling uses one divisor per variable. Here there is **one divisor per source**, so that a large peak remains large and
a small one remains small.

**Example with three samples**, two XRF channels and three NIR channels:

| Sample | XRF | NIR |
|---|---|---|
| 1 | 100, 200 | 0.1, 0.5, 0.2 |
| 2 | 120, 260 | 0.3, 0.5, 0.3 |
| 3 | 140, 200 | 0.2, 0.8, 0.1 |

- **XRF:** the sum of the squared deviations is 3200, hence the norm is 56.57 and the divisor is
  56.57 / √2 = **40**.
- **NIR:** the sum is 0.10, hence the norm is 0.316 and the divisor is 0.316 / √2 = **0.224**.

| Share of the total variance | XRF | NIR |
|---|---|---|
| Without scaling | 99.997 % | 0.003 % |
| `AutoScaler()` | 40 % (2 of 5 columns) | 60 % (3 of 5 columns) |
| `FrobeniusScaler()` | 50 % | 50 % |

```python
import numpy as np
from auto_datafusion import FrobeniusScaler

xrf = np.array([[100, 200], [120, 260], [140, 200]])
scaler = FrobeniusScaler().fit(xrf)

print(scaler.scale_)                                         # 40.0
print(scaler.transform(xrf).var(axis=0, ddof=1).sum())       # 1.0
print(scaler.transform([[130, 200]]))                        # first channel: (130 - 120) / 40 = 0.25
```

In a fusion, `fused_per_source=True`, the default, applies the scaling to **each source separately**. With `False`, the whole
fused matrix is divided by a single number, which only changes the unit: the proportion between the sources remains the same, and a warning
says so. Outside a fusion, the matrix received is treated as one source.

## Steps that combine columns

Filters, scatter corrections, PCA and the selection of variables use several columns at the same time. By default, they are executed in each
source ([`fused_per_source`](fusion.md#fused_per_source-each-source-or-all-columns-together)).

**Filters.** No window contains channels of two sources:

```python
from auto_datafusion import AutoScaler, SavitzkyGolay

derivative = [SavitzkyGolay(11, 2, deriv=1), AutoScaler()]
smooth = LowLevelFusion(fused_preprocessing=derivative, **settings).run(X_cal, y_cal)
```

At this level, it is the same as writing the filter at the end of `preprocessing`. Use `preprocessing` if each technique needs its own window,
e.g. `preprocessing={"nir": SavitzkyGolay(11, 2, deriv=1)}`. The values of a derivative are small, so that it needs a scaling step afterwards.

**Selection of variables.** In this case, `False` may be the better choice. With `True`, the number `k` applies to each source; with `False`,
to the whole matrix:

```python
from sklearn.feature_selection import SelectKBest, f_regression

each_source = LowLevelFusion(fused_preprocessing=[AutoScaler(), SelectKBest(f_regression, k=20)], **settings)
all_columns = LowLevelFusion(
    fused_preprocessing=[AutoScaler(), SelectKBest(f_regression, k=40)], fused_per_source=False, **settings
)
print(all_columns.run(X_cal, y_cal).best.model.features["column"].tolist()[:2])         # fused:1, fused:2
```

The table compares 20 variables of each of three sources with 60 variables chosen among all of them. The errors are the average of 24
synthetic datasets, divided by the standard deviation of `y`:

<!-- table: selection -->

| RMSEP | 20 of each source (`True`) | 60 among all (`False`) |
| --- | --- | --- |
| the three sources are useful | 0.481 | 0.551 |
| one source has only noise | 0.504 | 0.406 |

<!-- end of table -->

If all sources are useful, a selection in all columns may exclude one of them. If one source has only noise, a selection in each source keeps 20
useless variables. Compare both by the RMSECV.

**Some steps in each source, others in all columns.** Write the former in `preprocessing`:

```python
from auto_datafusion import FrobeniusScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression

mixed = LowLevelFusion(
    LinearRegression(), preprocessing=FrobeniusScaler(), fused_preprocessing=PCA(4), fused_per_source=False, **settings
).run(X_cal, y_cal)
print(mixed.best.metadata["n_fused_variables"])          # 4
```

The other way is a `Pipeline` as the final model, which always receives all columns. It serves the three levels, and gives here the same
predictions:

```python
from sklearn.pipeline import make_pipeline

final = make_pipeline(PCA(4), LinearRegression())
piped = LowLevelFusion(final, fused_preprocessing=FrobeniusScaler(), **settings).run(X_cal, y_cal)
print(abs(piped.predict(X_cal) - mixed.predict(X_cal)).max())          # practically zero
```

## Scaling steps applied before the fusion

`AutoScaler` gives all columns the same variance. Any scale assigned to the columns beforehand is therefore lost, and a
warning is issued:

```python
import warnings
from auto_datafusion import PoissonScaler, SNV

steps = {"xrf": PoissonScaler(), "nir": SNV()}
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    LowLevelFusion(preprocessing=steps, **settings).run(X_cal, y_cal)
print(caught[0].message)       # The scaling of PoissonScaler (xrf) has no effect: ...
```

| Step in `preprocessing` | Preserved by the default `AutoScaler`? |
|---|---|
| `PoissonScaler`, `ParetoScaler`, `MinMaxScaler`, `FrobeniusScaler` | **no**: the result is the same as without them |
| `SNV`, `MSC`, derivatives, smoothing | yes, because they change the shape of each spectrum |

To preserve the scaling, choose another option for the fused matrix. The final model must not autoscale the columns either, which
`PLSRegression()` does and `PLSRegression(scale=False)`, the default, does not:

```python
fusion = LowLevelFusion(preprocessing=steps, fused_preprocessing=FrobeniusScaler(), **settings)
print(fusion.run(X_cal, y_cal).best_combination)
```

This applies only to the low level. At the other levels, the steps of each source act within the model of that source and
their effect is preserved.

## Cross-validation and new data

Means, deviations and norms are learned from data, [as in any preprocessing](preprocessing.md#in-cross-validation-and-in-the-final-model). For
this reason:

| Moment | What is learned | Where it is applied |
|---|---|---|
| Each fold | only from the training samples of the fold | training and held-out samples |
| Final model | from all calibration samples | calibration samples |
| New data | **nothing** | the stored values are used |

With the scaler above, a new sample with 130 counts becomes (130 − 120) / 40 = 0.25, using the mean and the divisor of
calibration. Computing them again from the new samples would place these samples on another scale, unknown to the model.

## Sources on their own

The individual models of this level use the same final model and the same steps as the combinations, `fused_preprocessing`
included. Otherwise, a fusion might seem advantageous only because it was scaled.

## Why there is no `oof` at this level

The columns are measured variables, not predictions. No model has learned them from `y`, so that there is no prediction to
be held out. See the [comparison of the three levels](high_level_fusion.md#why-only-the-high-level-has-this-option).

## Interpretation

The final model has one coefficient, loading or importance per variable of each source. The table `features` identifies
them:

```python
model = result["xrf", "nir"].model
table = model.features.assign(coefficient=model.estimator_.coef_.ravel())
print(table.groupby("source")["coefficient"].agg(lambda values: values.abs().sum()))
```

## References

- P. Mishra, J.-M. Roger, D. Jouan-Rimbaud-Bouveresse, A. Biancolillo, F. Marini, A. Nordon, D. N. Rutledge. Recent trends
  in multi-block data analysis in chemometrics for multi-source data integration. *TrAC Trends in Analytical Chemistry*
  137 (2021) 116206. [doi:10.1016/j.trac.2021.116206](https://doi.org/10.1016/j.trac.2021.116206)
