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
| `SavitzkyGolay(window_length, polyorder, deriv=0)` | $\sum_k w_k x_{i, j+k}$, a moving polynomial | nothing |

Index *j* denotes a variable (column) and *i* a sample (row).

- **Counts** (XRF, gamma spectrometry): `PoissonScaler` makes the noise uniform among channels.
- **Scatter** (NIR and MIR of powders): `SNV` or `MSC` remove differences of gain and offset.
- **Noise and baseline:** `SavitzkyGolay` smooths the spectra or calculates their derivatives ([explanation](#savitzky-golay-filter)).
- **Variables with different units:** `AutoScaler`.
- **Values between 0 and 1:** `MinMaxScaler`. New samples may lie outside this interval, which is correct: the limits are those
  of calibration.
- **Blocks of data with different sizes:** `FrobeniusScaler` gives the whole matrix a total variance of 1 and preserves the
  differences between the variables. In `fused_preprocessing`, it is applied to each source separately, unless
  [`fused_per_source=False`](fusion.md#fused_per_source-each-source-or-all-columns-together). See the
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
- In cross-validation, the whole sequence is [learned again in each fold](#in-cross-validation-and-in-the-final-model).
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

1. Steps that treat each sample by itself: `SavitzkyGolay`, `SNV`; also `MSC`.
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

## In cross-validation and in the final model

Many steps learn something from the samples: `AutoScaler` learns means and deviations, and `MSC` learns a reference spectrum. **The samples
that are going to be predicted never take part in this.** They are only transformed, with what was learned from the others.

Consider 100 calibration samples, 5 folds and 30 test samples:

| Moment | Learned from | Applied to |
|---|---|---|
| Fold 1 | the 80 training samples | these 80 samples and the 20 held-out ones |
| Folds 2 to 5 | the 80 training samples of each fold, from the beginning | these 80 samples and the 20 held-out ones |
| Final model | **all 100 calibration samples** | these 100 samples |
| Test and new samples | **nothing** | the values of the final model are used |

```text
each fold:     80 samples --learn--> mean, deviation --apply--> 80 samples --> fit the model
                                          |
                                          +-----------apply---> 20 samples --> predict them (RMSECV)

final model:  100 samples --learn--> mean, deviation --apply--> 100 samples --> fit the model
                                          |
                                          +-----------apply---> test and new samples --> predict them
```

The next table shows one channel of a synthetic source, with `[SNV(), AutoScaler()]`. The values change a little from fold to fold, because
the training samples are different:

<!-- table: fold_values -->

| After `SNV()` | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Final model |
| --- | --- | --- | --- | --- | --- | --- |
| mean | 0.2547 | 0.2478 | 0.2566 | 0.2609 | 0.2579 | 0.2556 |
| standard deviation | 0.0961 | 0.0959 | 0.1005 | 0.0997 | 0.0939 | 0.0972 |

<!-- end of table -->

- **The final model uses all calibration samples, and never the test set.** It is fitted after the cross-validation, with the hyperparameters
  that were chosen, and is the one that predicts new samples. The models of the folds serve only to measure the error.
- **With a tuner, the routine of the folds is repeated for each candidate.** The final model is fitted once, with the best one.
- **`SNV` and `SavitzkyGolay` learn nothing.** Each spectrum is treated by itself, so that their result is the same in all moments.
- **In data fusion, the same applies** to the steps of each source, to those of the fused matrix and to the
  [scores of the mid level](mid_level_fusion.md#what-happens-to-the-samples-left-out).

For this reason, give the original data to the library. If all samples are scaled together beforehand, the held-out ones have already
influenced the means and deviations ([data leakage](concepts.md#data-leakage)).

## Several sources

In [data fusion](fusion.md), preprocessing takes place at two moments, both learned again within each fold:

| Moment | Argument | Purpose |
|---|---|---|
| 1. each source | `preprocessing` of the fusion | correct what is typical of the technique |
| | then the steps of the extractor or model given in `extractor` or `source_models` | prepare the source for that model |
| 2. fused matrix | `fused_preprocessing`, in each source or in [all columns together](fusion.md#fused_per_source-each-source-or-all-columns-together) | place the sources on comparable scales |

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
- **At moment 2, `(each source separately)` or `(all columns together)`** follows the steps whose result depends on
  [`fused_per_source`](fusion.md#fused_per_source-each-source-or-all-columns-together), e.g.
  `FrobeniusScaler() (each source separately) [fused_preprocessing] -> PLSRegression`. The default `AutoScaler()` gives the same result in both cases,
  so that nothing is added to it.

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

Three situations cause a warning, which is shown even with `verbose=0`:

| Situation | Example |
|---|---|
| the same step comes from the fusion and from the model of the source, so that it is executed twice | `preprocessing=SNV()` and `source_models=Regressor(SVR(), SNV())` |
| a scaling chosen by you is canceled by a default step or by the model | `PoissonScaler()` before the [default `AutoScaler()` of the low level](low_level_fusion.md#scaling-steps-applied-before-the-fusion) or before [`PLSRegression()`](models.md#plsregression-autoscales-the-variables) |
| `FrobeniusScaler` receives all sources as if they were one, and does not balance them | `fused_preprocessing=FrobeniusScaler()` and `fused_per_source=False` |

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
| `SavitzkyGolay(11, 2)` | 1.3674 | 1.3675 | changes the model |
| `ParetoScaler()` | 1.3637 | 1.3763 | changes the model |
| `PoissonScaler()` | 1.3693 | error | refused, because the means are already zero |

<!-- end of table -->

Where the second time changes the model, the preprocessing is no longer the one intended, even if the error changes little.

## Savitzky-Golay filter

`SavitzkyGolay(window_length, polyorder, deriv=0)` smooths each spectrum or calculates its derivative. For each channel, a polynomial of order
`polyorder` is fitted to the `window_length` channels around it. The value of the polynomial at the central channel, or that of its
derivative, is the result. Each spectrum is treated by itself, and nothing is learned from the samples.

**Example.** With 5 channels and order 2, the fit is the same as a weighted sum with the weights (−3, 12, 17, 12, −3)/35:

| Channel | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| Measured | 10 | 12 | **20** | 14 | 11 | 10 | 9 |
| Smoothed | 9.17 | 14.71 | **16.83** | 15.54 | 11.09 | 9.34 | 9.31 |

Channel 3: (−3 × 10 + 12 × 12 + 17 × 20 + 12 × 14 − 3 × 11)/35 = 589/35 = 16.83.

```python
from auto_datafusion import SavitzkyGolay

print(SavitzkyGolay(5, 2).fit_transform([[10, 12, 20, 14, 11, 10, 9]]).round(2))
```

### Window and order

They have no default values, because the best ones depend on the width of the bands and on the noise. The table contains a narrow band of 7 channels
and a broad one of 35 channels (widths at half height), both with height 1:

<!-- table: filter_window -->

| Window | Order | Noise that remains | Height, narrow band | Height, broad band |
| --- | --- | --- | --- | --- |
| 5 | 2 | 70 % | 1.00 | 1.00 |
| 11 | 2 | 46 % | 0.93 | 1.00 |
| 21 | 2 | 33 % | 0.69 | 1.00 |
| 41 | 2 | 23 % | 0.39 | 0.97 |
| 21 | 4 | 41 % | 0.89 | 1.00 |

<!-- end of table -->

- **A longer window** removes more noise and flattens narrow bands.
- **A higher order** preserves narrow bands and removes less noise.
- **Derivatives** remove the baseline (`deriv=1`, a constant; `deriv=2`, also a slope), but amplify the noise. They need
  longer windows than smoothing.

Judge the window by the RMSECV, not by the calibration error: a derivative with a short window follows the noise, so that it may give the smallest
error in calibration and the largest one in cross-validation. The [notebook about individual models](../examples/01_individual_models.ipynb) shows
such a case.

### Ends of the spectrum

The first and the last channels have no complete window around them. They receive the values of the polynomial of the first and of the last
complete window. The spectrum keeps all its channels and their names. Smoothing the straight line 10, 11, ..., 21 should not change it. This
table, with window 5 and order 2, compares the options:

<!-- table: filter_ends -->

| Ends | Channel 1 | Channel 2 | Channel 11 | Channel 12 |
| --- | --- | --- | --- | --- |
| polynomial of the end window (`SavitzkyGolay`) | 10.00 | 11.00 | 20.00 | 21.00 |
| zeros beyond the ends | 7.60 | 11.77 | 21.89 | 15.43 |
| last value repeated | 10.17 | 10.91 | 20.09 | 20.83 |
| correct values | 10.00 | 11.00 | 20.00 | 21.00 |

<!-- end of table -->

The ends are less smoothed than the center. With window 5 and order 2, 94 % of the noise remains in the first channel, and 70 % in the central
ones.

### Unit of the derivative

The derivative is expressed **per channel**. If a signal increases 0.02 per channel and the channels are 2 nm apart, its derivative is 0.02 per
channel or 0.01 per nm. The shape is the same. For a figure in the physical unit, divide the first derivative by the distance between the
channels, and the second derivative by its square.

There is no argument for this distance (`delta` in SciPy). Without a scaling step, it would act as a hidden weight of the source in a low-level
fusion. The channels must be in order and equally spaced.

### Where to use it

It is accepted wherever a step is accepted:

```python
from auto_datafusion import FrobeniusScaler, LowLevelFusion, MidLevelFusion, PLSExtractor, Tuner, fit_report

derivative = SavitzkyGolay(11, 2, deriv=1)
nir = sources["nir"]

spectra = derivative.fit_transform(nir)                                              # for a figure
fit_report(Regressor(PLSRegression(3, scale=False), [SNV(), derivative, MeanCenter()]), nir, y, verbose=0)
Tuner(Regressor(PLSRegression(scale=False), [SNV(), derivative, MeanCenter()]), verbose=0).fit(nir, y)

steps = {"xrf": PoissonScaler(), "nir": [SNV(), derivative]}                         # each technique with its own steps
LowLevelFusion(preprocessing=steps, fused_preprocessing=FrobeniusScaler())
MidLevelFusion(preprocessing=steps)
MidLevelFusion(extractor=PLSExtractor(preprocessing=derivative))
HighLevelFusion(preprocessing=steps)
HighLevelFusion(source_models=Regressor(SVR(), [derivative, AutoScaler()]))
LowLevelFusion(fused_preprocessing=[derivative, AutoScaler()])                       # the same filter in all sources
```

| Where it is written | When |
|---|---|
| `Regressor(model, [...])` | a single source, with any model |
| `preprocessing={"nir": ...}` | the most common one in a fusion: each technique has its own filter |
| `extractor` or `source_models` | the filter belongs to the model of the source |
| `fused_preprocessing` | the same filter in all sources, or in all columns with [`fused_per_source=False`](fusion.md#fused_per_source-each-source-or-all-columns-together) |

- **At the mid and high levels, `fused_preprocessing` receives scores or predictions**, not spectra. The window must fit in the columns that each
  source delivers.
- **With `SNV` or `MSC`**, both orders are valid and give different results. With `MeanCenter`, the order is irrelevant. `PoissonScaler` is refused
  after a derivative.
- **At the low level, scale the sources after a derivative**, because its values are much smaller than those of the spectra.

### Choosing the window

The `Tuner` optimizes the hyperparameters of the model, not those of the preprocessing. Compare the windows by the RMSECV, never by the test set:

```python
for window in (5, 11, 21, 31):
    model = Regressor(PLSRegression(scale=False), [SavitzkyGolay(window, 2, deriv=1), MeanCenter()])
    print(window, Tuner(model, random_state=0, verbose=0).fit(nir, y).best_score_)
```

At the high level, a list of candidates does this for every source:

```python
windows = [Regressor(PLSRegression(scale=False), [SavitzkyGolay(w, 2, deriv=1), MeanCenter()]) for w in (5, 11, 21)]
chosen = HighLevelFusion(source_models=windows, random_state=0, verbose=0).run(sources, y)
print(chosen.source_selection[["source", "preprocessing", "RMSE_cv", "selected"]])
```

### Arguments that are refused

| Argument | Why | Correction |
|---|---|---|
| even window, such as 10 | it has no central channel, and the spectrum would be shifted by half a channel | 9 or 11 |
| `deriv` larger than `polyorder` | the derivative would be zero in all channels | increase `polyorder` |
| `polyorder` too large, such as 4 with 5 channels | the polynomial would pass through all points, without smoothing | reduce `polyorder` or increase the window |
| window longer than the spectrum | there is no complete window | reduce the window |
| 5.0, `True` or `"11"` | they are not integers | 5 or 11 |

## Direct use

The classes follow the scikit-learn conventions and can be used without a model. Learn from calibration
and only apply to other data:

```python
scaler = AutoScaler()
X_cal = scaler.fit_transform(X[:90])
X_new = scaler.transform(X[90:])
```

## Steps from other libraries

Any scikit-learn transformer is accepted. A function becomes a step with `FunctionTransformer`. In this example, the slope of each spectrum is
removed by a function of SciPy:

```python
from scipy.signal import detrend
from sklearn.preprocessing import FunctionTransformer

slope = FunctionTransformer(detrend, kw_args={"type": "linear"})
model = Regressor(PLSRegression(3, scale=False), [slope, MeanCenter()]).fit(X, y)
print(model.preprocessing_steps_)
```

### They must be consistent

Prefer the [steps of the package](#available-steps) whenever one of them serves the purpose: the tests of the project verify them. Steps from other
libraries, and those that you write, are accepted, but **the library does not verify whether they are consistent**. This is up to you.

**The rule: the result of a sample must not depend on the other samples that are given with it.** `FunctionTransformer` learns nothing from
calibration. A function that uses the mean of the samples received calculates another mean for each set of samples. Then:

- the same new sample receives a prediction when it is alone and another one when it is in a group;
- the RMSECV may be much smaller than the actual error, without any message, because held-out samples are also transformed in groups.

| Do not use | Reason | Use |
|---|---|---|
| `scale` of scikit-learn | calculates the mean and the deviation of the samples received | `AutoScaler()` |
| `medfilt` of SciPy with `kernel_size=5` | the window contains 5 channels **and 5 samples** | `kernel_size=(1, 5)` |
| `gaussian_filter` of SciPy | acts along the channels and along the samples | `gaussian_filter1d` |
| a function with `X.mean(axis=0)` or `X.max()` | values of the samples received | a class that learns them in `fit` |

The classes of scikit-learn, such as `StandardScaler` and `PCA`, follow the rule: they learn in `fit` and only apply in `transform`.

**Verify a function before using it.** Transform a group of samples, then one of them by itself, and compare:

```python
from scipy.ndimage import gaussian_filter1d
from sklearn.preprocessing import scale

for function, arguments in ((scale, {}), (gaussian_filter1d, {"sigma": 2})):
    step = FunctionTransformer(function, kw_args=arguments).fit(X[:90])
    together = step.transform(X[90:])                               # a group of samples
    alone = step.transform(X[90:91])                                # the first one of them, by itself
    print(function.__name__, np.allclose(alone, together[:1]))      # scale False, gaussian_filter1d True
```

**If you intend to save the results,** use functions that can be imported from a module. A result with a `lambda` cannot be saved, and one with a
function written in a notebook is saved, but cannot be loaded in another session ([saving and loading](results.md#saving-and-loading)).

### How they appear in the results

In the results, the steps are written with the arguments that differ from the default ones, such as
`detrend(type='linear') -> MeanCenter()` or `SavitzkyGolay(window_length=11, polyorder=2, deriv=1)`, so that two windows are never confused.
`FunctionTransformer(savgol_filter, kw_args={...})`, with the filter of SciPy, also works and gives the same values as `SavitzkyGolay`.
