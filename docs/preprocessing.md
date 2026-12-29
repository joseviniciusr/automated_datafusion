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
| `MSC(reference=None)` | $(x - a_i)/b_i$, from the regression $x_i = a_i + b_i x_{ref}$ | reference spectrum |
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
from auto_datafusion import AutoScaler, MeanCenter, Regressor, SNV
from sklearn.svm import SVR

model = Regressor(SVR(), [SNV(), MeanCenter()])     # first SNV, then MeanCenter
```

- In `fit`, step 1 learns from the original data, and step 2 learns from the **output of step 1**.
- In `predict`, the same steps are applied in the same order, with the values learned in `fit`.
- In cross-validation, the whole sequence is learned again in each fold.
- The same class may appear more than once; each occurrence is independent.

The order is recorded in `model.preprocessing_steps_`, in the metadata of the results and in the
[messages](#messages-about-the-steps) shown before the training.

### The order matters

```python
import numpy as np
from auto_datafusion import load_recipe

data = load_recipe("reference_linear")
X, y = data.X["source_1"], data.y

first = Regressor(SVR(), [SNV(), MeanCenter()]).fit(X, y).predict(X)
second = Regressor(SVR(), [MeanCenter(), SNV()]).fit(X, y).predict(X)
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
from auto_datafusion import PoissonScaler, Regressor
from sklearn.cross_decomposition import PLSRegression

try:
    Regressor(PLSRegression(scale=False), [MeanCenter(), PoissonScaler()]).fit(X, y)
except ValueError as error:
    print(error)
```

The problem is recognized from the data that reach the step. Data that you centered beforehand are thus
detected as well.

## Several sources

In [data fusion](fusion.md), preprocessing takes place at two moments, both learned again within each fold:

| Moment | Argument | Purpose |
|---|---|---|
| 1. each source | `preprocessing` of the fusion | correct what is typical of the technique |
| | then the steps of the extractor or model given in `extractor` or `source_models` | prepare the source for that model |
| 2. fused matrix | `fused_preprocessing` | place the sources on comparable scales |

The steps written in the fusion and those of the model of a source **add up**: none replaces the other.

## Messages about the steps

Since the steps may be written in several arguments, the package shows what is going to be executed before any model is trained. In this
example, the SVM of `xrf` has a step of its own:

```python
from auto_datafusion import HighLevelFusion

sources = {"xrf": X, "nir": data.X["source_2"], "vis": data.X["source_3"]}
crossed = HighLevelFusion(
    source_models={
        "xrf": Regressor(SVR(C=10, epsilon=0.2), AutoScaler()),
        "nir": PLSRegression(3, scale=False),
        "vis": PLSRegression(3, scale=False),
    },
    preprocessing={"xrf": PoissonScaler(), "nir": SNV(), "vis": SNV()},
    tuner=None,
    random_state=0,
).run(sources, y)
```

<!-- table: steps -->

```text
[HighLevelFusion] Preprocessing, in order of execution
[HighLevelFusion]   1. Each source, before its base model
[HighLevelFusion]      xrf: PoissonScaler() [preprocessing] -> AutoScaler() [source_models] -> SVR
[HighLevelFusion]      nir, vis: SNV() [preprocessing] -> PLSRegression
[HighLevelFusion]   2. Fused matrix, before the final model
[HighLevelFusion]      AutoScaler() [fused_preprocessing] -> LinearRegression
[HighLevelFusion]   Notes
[HighLevelFusion]      xrf: PoissonScaler() has no effect, because of the steps that follow it
```

<!-- end of table -->

- **Each line is read from left to right**, in the order of execution, and ends with the model that receives the data.
- **The name in brackets is the argument in which the step was written.** It separates what belongs to the fusion from what belongs to the
  model of a source.
- **Moments:** 1 is each source, separately, and 2 is the fused matrix. Sources with the same steps and the same model share a line. With a
  list in `source_models`, there is one line per candidate. At the low level, the sources evaluated on their own go through both moments.

`Tuner` and `fit_report` show a single line, such as `[Tuner] Preprocessing: SNV() -> AutoScaler() -> SVR`. `verbose=0` hides these messages.

### Notes

The notes at the end describe steps that may not do what was intended. They are obtained by applying the steps to the calibration data, with and
without each one, and hence serve any transformer. They never change what is executed.

| Note | Meaning | Example |
|---|---|---|
| `has no effect` | the data that reach the model are the same without the step | `ParetoScaler()`, then `AutoScaler()` |
| `is partly undone` | the step gave the columns mean 0 or equal deviations, and a later step removed this property | `AutoScaler()`, then `SNV()` |
| `is executed twice` | the same step, with the same arguments, appears more than once | `SNV()`, then `SNV()` |

At the mid and high levels, the fused matrix does not exist before the training. Its steps are examined with a simulated matrix.

### Warnings

Two situations cause a warning, which is shown even with `verbose=0`:

| Situation | Example |
|---|---|
| the same step comes from the fusion and from the model of the source, so that it is executed twice | `preprocessing=SNV()` and `source_models=Regressor(SVR(), SNV())` |
| a scaling chosen by you is canceled by a default step or by the model | `PoissonScaler()` before the [default `AutoScaler()` of the low level](low_level_fusion.md#scaling-steps-applied-before-the-fusion) or before [`PLSRegression()`](models.md#plsregression-autoscales-the-variables) |

```python
import warnings

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    HighLevelFusion(
        source_models=Regressor(SVR(C=10, epsilon=0.2), SNV()), preprocessing=SNV(), tuner=None, verbose=0
    ).run(sources, y)
print(caught[0].message)      # SNV() is executed twice in xrf, nir, vis: once from preprocessing and ...
```

**Is executing a step twice a problem?** It depends on the step. The table shows the error of a PLS with 4 latent variables:

<!-- table: repeated_steps -->

| Step | RMSECV, once | RMSECV, twice | Effect of the second time |
| --- | --- | --- | --- |
| `SNV()` | 1.4607 | 1.4607 | none |
| `MeanCenter()` | 1.3698 | 1.3698 | none |
| `AutoScaler()` | 1.3886 | 1.3886 | none |
| `MinMaxScaler()` | 1.4210 | 1.4210 | none |
| `FrobeniusScaler()` | 1.3698 | 1.3698 | none |
| `MSC()` | 1.4653 | 1.4664 | changes the model |
| smoothing (Savitzky-Golay) | 1.3674 | 1.3675 | changes the model |
| `ParetoScaler()` | 1.3637 | 1.3763 | changes the model |
| `PoissonScaler()` | 1.3693 | error | refused, because the means are already zero |

<!-- end of table -->

Where the second time changes the model, the preprocessing is no longer the one intended, even if the error changes little.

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
model = Regressor(PLSRegression(3, scale=False), [derivative, MeanCenter()]).fit(X, y)
print(model.preprocessing_steps_)
```

In the results, the steps are written with the arguments that differ from the default ones, such as
`savgol_filter(window_length=11, polyorder=2, deriv=1) -> MeanCenter()`, so that two windows are never confused.
