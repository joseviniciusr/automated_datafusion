# Preprocessing

## Available steps

| Class | Expression | Learned from calibration |
|---|---|---|
| `MeanCenter()` | $x - \bar{x}_j$ | mean of each variable |
| `AutoScaler(ddof=1)` | $x/s_j$, then centering | standard deviation; mean of the scaled variable |
| `ParetoScaler(center=True, ddof=1)` | $x/\sqrt{s_j}$, then centering | root of the standard deviation; mean of the scaled variable |
| `PoissonScaler(center=True)` | $x/\sqrt{\bar{x}_j}$, then centering | root of the mean; mean of the scaled variable |
| `MinMaxScaler()` | $(x - \min_j)/(\max_j - \min_j)$ | minimum and range of each variable |
| `FrobeniusScaler()` | $(x - \bar{x}_j)/s_F$, with $s_F = \lVert X - \bar{x} \rVert_F/\sqrt{n-1}$ | mean of each variable; a single scale for the whole matrix |
| `MSC(reference=None)` | $(x - a_i)/b_i$, from the regression $x_i = a_i + b_i \, x_{ref}$ | reference spectrum |
| `SNV(ddof=1)` | $(x - \bar{x}_i)/s_i$ | nothing |

Index *j* denotes a variable (column) and *i* a sample (row).

- **Counts** (XRF, gamma spectrometry): `PoissonScaler` makes the noise uniform among channels.
- **Scatter** (NIR and MIR of powders): `SNV` or `MSC` remove differences of gain and offset.
- **Variables with different units:** `AutoScaler`.
- **Values between 0 and 1:** `MinMaxScaler`. New samples may lie outside this interval, which is correct: the limits are those
  of calibration.
- **Blocks of data with different sizes:** `FrobeniusScaler` gives the whole matrix a total variance of 1 and preserves the
  differences between the variables. In a fusion, it is applied to each source separately. See the
  [numerical example](low_level_fusion.md#how-the-frobenius-scaling-works).

A channel that is constant in the calibration set becomes zero in all sets.

### Scaling and centering in the same step

Autoscaling, Pareto and Poisson scaling follow the same two stages: each variable is divided by its scale $d_j$, and the
calibration mean **of the scaled variable** is subtracted:

$$x' = \frac{x}{d_j} - c_j, \qquad c_j = \frac{\bar{x}_j}{d_j}$$

with $d_j = s_j$ (autoscaling), $\sqrt{s_j}$ (Pareto) or $\sqrt{\bar{x}_j}$ (Poisson). Both quantities are stored
in `scale_` and `center_`.

Many texts write autoscaling as $(x - \bar{x}_j)/s_j$. The two forms are algebraically the same. What must not be
done is to divide first and then subtract the mean of the **original** variable.

## Order of the steps

**The list is executed from left to right, exactly as written.** The library never sorts, removes or adds
steps.

```python
from auto_datafusion import AutoScaler, MeanCenter, SNV, SVMRegressor

model = SVMRegressor(preprocessing=[SNV(), MeanCenter()])     # first SNV, then MeanCenter
```

- In `fit`, step 1 learns from the original data, and step 2 learns from the **output of step 1**.
- In `predict`, the same steps are applied in the same order, with the values learned in `fit`.
- In cross-validation, the whole sequence is learned again in each fold.
- The same class may appear more than once; each occurrence is independent.

The order is recorded in `model.preprocessing_steps_`, in the messages of the tuner and in the metadata of
the results.

### The order matters

```python
import numpy as np
from auto_datafusion import load_recipe

data = load_recipe("reference_linear")
X, y = data.X["source_1"], data.y

first = SVMRegressor(preprocessing=[SNV(), MeanCenter()]).fit(X, y).predict(X)
second = SVMRegressor(preprocessing=[MeanCenter(), SNV()]).fit(X, y).predict(X)
print(np.abs(first - second).max())      # the predictions are different
```

### Recommended sequence

1. Steps that treat each sample by itself: smoothing, derivatives, `SNV`; also `MSC`.
2. Steps that treat each variable: `MeanCenter`, `AutoScaler`, `ParetoScaler`, `PoissonScaler`, `MinMaxScaler`.

### Sequences that are refused

Some orders have no mathematical meaning. They raise an error that names the step, instead of being
corrected silently:

| Sequence | Reason |
|---|---|
| `MeanCenter` or `AutoScaler`, then `PoissonScaler` | the means used for scaling are already zero |
| `MeanCenter` or `AutoScaler`, then `MSC` | the reference spectrum is zero |
| derivative, then `PoissonScaler` | derivatives have negative means |

```python
from auto_datafusion import PLSRegressor, PoissonScaler

try:
    PLSRegressor(preprocessing=[MeanCenter(), PoissonScaler()]).fit(X, y)
except ValueError as error:
    print(error)
```

The problem is recognized from the data that reach the step. Data that you centered beforehand are thus
detected as well.

## Several sources

In [data fusion](fusion.md), preprocessing takes place at two moments, both learned again within each fold:

| Argument | Applied to | Purpose |
|---|---|---|
| `preprocessing` | each source, before anything else | correct what is typical of the technique |
| `fused_preprocessing` | the fused matrix, before the final model | place the sources on comparable scales |

## Direct use

The classes follow the scikit-learn conventions and can be used without a model. Learn from calibration
and only apply to other data:

```python
scaler = AutoScaler()
X_cal = scaler.fit_transform(X[:90])
X_new = scaler.transform(X[90:])
```

## Steps from other libraries

Any scikit-learn transformer is accepted. Savitzky-Golay filtering comes from SciPy:

```python
from scipy.signal import savgol_filter
from sklearn.preprocessing import FunctionTransformer

derivative = FunctionTransformer(
    savgol_filter, kw_args={"window_length": 11, "polyorder": 2, "deriv": 1}
)
model = PLSRegressor(3, preprocessing=[derivative, MeanCenter()]).fit(X, y)
print(model.preprocessing_steps_)
```

In the results, the steps are written with the arguments that differ from the default ones, such as
`savgol_filter(window_length=11, polyorder=2, deriv=1) -> MeanCenter()`, so that two windows are never confused.
