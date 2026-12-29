# Synthetic data

`make_multisource_regression` generates several sources that describe the same samples, together with everything that is hidden in
real data: the concentrations, the positions of the peaks and the best possible R². This page explains how `X` and `y` are created, what
each argument does and which part of the package each difficulty tests.

- [Quick use](#quick-use)
- [The idea](#the-idea)
- [Samples and analytes](#samples-and-analytes)
- [What each source sees](#what-each-source-sees)
- [Interferents](#interferents)
- [The target](#the-target)
- [From the concentrations to the spectra](#from-the-concentrations-to-the-spectra)
- [What each difficulty tests](#what-each-difficulty-tests)
- [Choosing the arguments](#choosing-the-arguments)
- [Recipes and reproducibility](#recipes-and-reproducibility)
- [Limits](#limits)

To see the data in use, execute the [example notebooks](index.md#example-notebooks).

## Quick use

```python
from auto_datafusion import make_multisource_regression

data = make_multisource_regression(
    n_samples=100,
    sources=3,
    n_features=[700, 31, 300],
    kinds=["counts", "spectral", "spectral"],
    roles=["complementary", "complementary", "noise"],
    random_state=0,
)
print({name: block.shape for name, block in data.X.items()})
print(data.y.head())
print(data.truth.peaks["source_1"])
```

| Attribute | Content | Exists in real data? |
|---|---|---|
| `data.X` | dictionary with one table per source: samples in the rows, channels in the columns | yes |
| `data.y` | target, i.e. the property to be predicted | yes |
| `data.truth` | concentrations, coefficients, target without noise, analytes seen by each source and table of peaks | no |
| `data.recipe` | all arguments, from which the same data can be generated again | no |

For individual settings, give a list of `SourceSpec` instead of the number of sources:

```python
from auto_datafusion import SourceSpec

sources = [
    SourceSpec("xrf", 700, kind="counts", intensity=2000),
    SourceSpec("nir", 200, kind="spectral", noise=0.05, scatter=0.2),
    SourceSpec("nir_copy", 100, role="redundant", redundant_of="nir"),
]
data = make_multisource_regression(sources=sources, response="nonlinear", random_state=1)
```

## The idea

Imagine several jars of soil. All of them contain calcium, iron, clay and organic matter, in different amounts. Each jar is measured
with two instruments, and the purpose is to predict a fertility index from the measurements.

| In the laboratory | In the generator |
|---|---|
| a jar of soil | a **sample**: one row of the tables |
| calcium, iron, clay, ... | the **analytes** |
| the amount of calcium in one jar | a **concentration** $z$ |
| an instrument | a **source** |
| the fertility index | the **target** $y$ |
| the mark that a substance leaves in the measurement | a **peak** |
| something that appears in the measurement, but does not affect the index | an **interferent** |

The analogy only illustrates the ideas. In the code, the analytes have no chemical identity: they are columns of numbers with names such
as `shared_1`.

Seven rules summarize the generator:

1. Every sample contains **all** analytes. What changes from one sample to another is the amount of each one.
2. The target is a weighted sum of the contributions of **all** analytes.
3. Each source sees only **some** of the analytes.
4. In a source, each analyte that it sees and each interferent produces **one** peak.
5. The position and the width of a peak are the same in all samples. Only its **height** changes, with the concentration.
6. A spectrum is the **sum** of all peaks of the source and of a baseline, with the imperfections of a measurement.
7. `y` is never calculated from the spectra. `X` and `y` are related only because they come from the same concentrations.

![Flow of the generation: the concentrations lead to the target and, in each source, to the peaks of the analytes; these are added to the peaks of the interferents and to a baseline, and become a signal of the kind spectral or counts](images/synthetic_flow.png)

### The guiding example

The next sections follow a small dataset, with 5 samples and 2 sources, one of each kind:

```python
example = make_multisource_regression(
    n_samples=5, sources=2, n_features=[200, 300], kinds=["spectral", "counts"], random_state=0
)
```

### Notation

| Symbol | Meaning | Symbol | Meaning |
|---|---|---|---|
| $z_{ik}$ | concentration of the analyte $k$ in the sample $i$ | $h_{ik}$ | height of the peak $k$ in the sample $i$ |
| $c_k$ | coefficient of the analyte $k$ in `y` | $b(t)$ | baseline |
| $\mu_k$, $w_k$ | center and width of the peak $k$ | $g_i$, $o_i$ | gain and offset of the sample $i$ |
| $S_k(t)$ | shape of the peak $k$ | $I$ | `intensity` |

The axis $t$ goes from 0 to 1 along the spectrum and has no physical unit. A **channel** is one point of this axis, i.e. one column of `X`.

## Samples and analytes

The guiding example has 5 analytes, and each sample is hence defined by 5 numbers, stored in `example.truth.concentrations`:

<!-- table: synthetic_samples -->

| Sample | `shared_1` | `source_1_1` | `source_1_2` | `source_2_1` | `source_2_2` |
| --- | --- | --- | --- | --- | --- |
| S1 | -0.590 | 0.101 | -1.356 | 0.024 | 0.203 |
| S2 | 0.934 | -1.119 | 0.265 | -1.270 | -1.313 |
| S3 | 0.057 | -0.526 | -1.366 | -0.404 | -0.172 |
| S4 | 0.651 | 0.105 | 0.458 | -0.391 | 1.200 |
| S5 | 0.062 | 2.082 | -1.773 | -0.010 | -0.501 |

<!-- end of table -->

- **Each row** is the composition of a sample. S1 has little `shared_1`, very little `source_1_2` and almost average amounts of the others.
- **Each column** is the behavior of an analyte. `source_1_1` is low in S2 and very high in S5.

The concentrations are standardized: $z$ tells how far the sample is from the average amount, in standard deviations. All values are drawn
independently from a normal distribution:

$$z_{ik} \sim N(0, 1)$$

For an element with a mean of 20 mg/kg and a standard deviation of 5 mg/kg, for example, $z = -0.59$ would correspond to
$20 - 0.59 \times 5 \approx 17$ mg/kg. The generator does not make this conversion.

Three misinterpretations are common:

| It is not true that ... | Because ... |
|---|---|
| each sample contains one analyte | every sample contains all of them |
| $z = 0$ means that the analyte is absent | it means an average amount; a negative value is an amount below the average |
| the concentrations of a sample add up to 100 % | they are independent: more of one analyte does not mean less of another |

## What each source sees

An analyte is shared or unique according to **which sources see it**, not to the samples in which it is present:

- **shared** (`shared_1`, ...): seen by all complementary sources. `n_shared` defines how many there are.
- **unique** (`source_1_1`, `source_1_2`, ...): seen by a single complementary source. `n_unique` defines how many **each** source receives.

| Analyte | Present in all samples? | Seen by source 1? | Seen by source 2? | Part of `y`? |
|---|---|---|---|---|
| `shared_1` | yes | yes | yes | yes |
| `source_1_1`, `source_1_2` | yes | yes | – | yes |
| `source_2_1`, `source_2_2` | yes | – | yes | yes |

Source 1 is blind to `source_2_1` and `source_2_2`. They are in the jar and affect `y`, but leave no mark in the spectra of source 1. In the
analogy, iron could appear in both instruments, and clay in only one of them.

A shared analyte has a single concentration in each sample. The two sources show the same number in different ways, at another position
and with another scale, and it counts only once in `y`.

> The names are similar to those of the channels, but do not mean the same: `source_1_1` is an analyte, and `source_1_001` is the first
> channel of the source.

### Why this makes the fusion necessary

The number of analytes in `y` is

$$K = n_{shared} + n_{unique} \times (\text{number of complementary sources})$$

With a linear response, the part of the signal that a source can explain is known. It is the sum of the squared coefficients of the analytes
that it sees, divided by the sum of all of them:

```python
share = example.truth.coefficients**2 / (example.truth.coefficients**2).sum()
for source, analytes in example.truth.analytes.items():
    print(f"{source} sees {analytes}: at most {share[analytes].sum():.0%} of the signal")
```

Source 1 reaches 53 %, source 2 reaches 69 %, and both together reach 100 %. The two parts add up to more than 100 % because the shared
analyte counts in both. **No optimization of a single source can exceed its limit**, and this is what a fusion of complementary sources overcomes.

| Arguments | Effect |
|---|---|
| higher `n_unique` | each source is harder to replace, and the fusion gains more |
| higher `n_shared` | the sources are more similar, and the fusion gains less |
| `n_shared=0` | the sources have no information in common |
| `n_unique=0` | all sources see exactly the same analytes |

### Roles of the sources

The role decides which analytes a source sees. It does not affect the kind of signal: any role may be `spectral` or `counts`.

| Role | Analytes that it sees | In the analogy | What to expect from the fusion |
|---|---|---|---|
| `complementary` | the shared ones and `n_unique` of its own | an instrument that measures something the other one does not | improvement |
| `redundant` | the same as another source, given in `redundant_of` | another instrument, sensitive to the same substances | little gain |
| `noise` | none | an instrument that measures something unrelated to fertility | no gain, or a loss |

Only complementary sources **create** analytes and thereby take part in the equation of `y`. At least one source must have this role.

![Spectra of 60 samples in a complementary, a redundant and a noise source, colored by the concentration of shared_1. In the first two, the colors are ordered from light to dark at the peak of shared_1; in the noise source, they are mixed in all peaks](images/synthetic_roles.png)

Each line is a sample, and its color is the concentration of `shared_1`. Observe the dotted line: at the peak of this analyte, the colors are
ordered, i.e. the height of the signal reveals the concentration. Everywhere else, they are mixed.

- **A redundant source is not a copy of the spectra.** The analytes and their concentrations are the same, but the positions and widths of the
  peaks, the interferents and the noise are different. It may even have another number of channels and another kind of signal.
- **A noise source is not empty.** It has a baseline, noise and peaks as visible as the others, but all of them are interferents.

The table shows the part of `y` that a linear regression on the channels of the peaks explains, with 1000 samples and `r2_max=0.95`, as the
average of ten datasets:

<!-- table: synthetic_roles -->

| Sources | R², linear response | R², nonlinear response |
| --- | --- | --- |
| `a` (complementary) | 0.549 | 0.312 |
| `b` (complementary) | 0.606 | 0.442 |
| `noise` (noise) | 0.003 | 0.003 |
| `a` + `b` | 0.947 | 0.546 |
| `a` + `copy` (redundant) | 0.551 | 0.317 |
| `a` + `noise` | 0.550 | 0.314 |

<!-- end of table -->

Two complementary sources almost reach the limit of 0.95 when the response is linear. The redundant source and the noise source bring almost
nothing. There is an exception: when the channels are very noisy, a redundant source helps as a second measurement of the same analytes. With
`noise=1`, it increased the R² of `a` from 0.68 to 0.79 in the same test.

With few samples, a useless channel may be correlated with `y` by chance. With 100 samples, the highest correlation between `y` and one of the 200
channels of a noise source was 0.26, as the average of 20 datasets. This is why the package compares models by cross-validation.

## Interferents

An interferent is a peak that varies between samples without any effect on `y`, as the moisture of a soil could do. Each source receives
`n_interferents` of them, 3 by default, whatever its role. This number can be changed only in `SourceSpec`.

| | Analyte | Interferent |
|---|---|---|
| Has a level $z$ in each sample, drawn from $N(0, 1)$ | yes | yes |
| Produces a peak whose height follows $z$ | yes | yes |
| Is part of `y` | **yes** | **no** |
| May be seen by more than one source | yes | no: it is drawn within each source |
| Its level is available | in `truth.concentrations` | no |
| Its position is available | in `truth.peaks` | in `truth.peaks`, with `interferent=True` |

From the spectra alone, they cannot be distinguished. Names are repeated between the sources, but `interferent_1` of one source is unrelated to
`interferent_1` of another.

Their main effect is **overlap**. When an interferent is close to an analyte, both are added in the same channels, and the signal no longer
reflects only the analyte. The table shows the squared correlation between the channel of a peak and the concentration of its analyte:

<!-- table: synthetic_overlap -->

| Interferents | Broad peaks (0.05, the default) | Narrow peaks (0.02) |
| --- | --- | --- |
| 0 | 0.999 | 1.000 |
| 3 | 0.988 | 0.999 |
| 10 | 0.755 | 0.991 |

<!-- end of table -->

More interferents mean more peaks in the same space. Narrow peaks hardly touch each other and are therefore less affected.

## The target

The target of a sample depends only on its concentrations. Each one goes through a function $f_k$, is multiplied by the coefficient of the
analyte and is added to the others. A constant of 10 and a random error complete the sum:

$$s_i = 10 + \sum_k c_k f_k(z_{ik}) \qquad y_i = s_i + e_i$$

The coefficients $c_k$ are drawn between 0.7 and 1.3 and are the same for all samples. All of them are positive and similar, so that no analyte
dominates `y` or is negligible. The interferents are not part of the equation.

### Linear response

With `response="linear"`, the default, $f_k(z) = z$. The table shows from where the target of each sample of the guiding example comes:

<!-- table: synthetic_target -->

| Sample | Constant | `shared_1` | Analytes of source 1 | Analytes of source 2 | Signal s | Noise | y |
| --- | --- | --- | --- | --- | --- | --- | --- |
| S1 | 10 | -0.696 | -1.467 | +0.286 | 8.122 | +0.440 | 8.562 |
| S2 | 10 | +1.103 | -0.661 | -3.215 | 7.227 | +0.545 | 7.772 |
| S3 | 10 | +0.067 | -2.019 | -0.712 | 7.335 | +0.179 | 7.514 |
| S4 | 10 | +0.769 | +0.615 | +1.034 | 12.418 | -0.594 | 11.824 |
| S5 | 10 | +0.074 | -0.240 | -0.644 | 9.190 | -0.110 | 9.080 |

<!-- end of table -->

A model that has only source 1 does not know the column of source 2. In S2, this is precisely the part that decreases `y` the most.

### Nonlinear response

With `response="nonlinear"`, three functions are assigned to the analytes in turn, in the order of the columns of `truth.concentrations`:

| Analyte | $f(z)$ | Behavior | Can a linear model describe it? |
|---|---|---|---|
| 1st, 4th, 7th, ... | $z$ | proportional | yes |
| 2nd, 5th, 8th, ... | $(z^2 - 1)/\sqrt{2}$ | low and high amounts both increase `y` | no: the correlation between $z$ and $f(z)$ is zero |
| 3rd, 6th, 9th, ... | $\tanh(2z)$ | the effect saturates at low and high amounts | in great part: the correlation is 0.92 |

![Left: the three functions of the target, a straight line, a parabola and a saturating curve. Right: height of a peak as a function of the concentration, a straight line for spectral and a slightly curved line for counts](images/synthetic_functions.png)

The left panel shows these functions. The right one belongs to a later section, about the [height of the peaks](#height-of-the-peaks).

The spectra do not change with the response, only `y` does. The next table contains the R² of a linear regression that knows the **true
concentrations**, in 40 datasets with two sources:

<!-- table: synthetic_nonlinear -->

| `response` | Mean R² | Smallest | Largest |
| --- | --- | --- | --- |
| `"linear"` | 0.950 | 0.947 | 0.952 |
| `"nonlinear"` | 0.520 | 0.396 | 0.654 |

<!-- end of table -->

With a nonlinear response, a linear model remains far from `r2_max` even with perfect information about the samples. Each analyte is transformed on its
own: there are no interactions such as $z_1 z_2$. The parabola requires at least two analytes in total, and the saturation at least three.

### The error and `r2_max`

Reference values are never perfect. `r2_max` is the R² expected from a **perfect** model, one that knows $s$ exactly, and it defines the variance of
the error:

$$Var(e) = Var(s)\left(\frac{1}{R^2_{max}} - 1\right)$$

| `r2_max` | 1 | 0.99 | 0.95 (default) | 0.90 | 0.80 | 0.50 |
|---|---|---|---|---|---|---|
| Standard deviation of the error, relative to that of $s$ | 0 | 10 % | 23 % | 33 % | 50 % | 100 % |

The value is expected, not exact. In 200 datasets with `r2_max=0.95`, the R² of the perfect model was between 0.91 and 0.98 with 30 samples, and
between 0.94 and 0.96 with 1000. A result slightly above `r2_max` in a small test set is hence no reason for suspicion.

## From the concentrations to the spectra

### One peak per component

A **component** is any analyte that the source sees or any of its interferents. Each one produces a single Gaussian peak, with a value of 1 at its
center $\mu_k$:

$$S_k(t) = \exp\left(-\frac{(t - \mu_k)^2}{2 w_k^2}\right)$$

At a distance of $w_k$ from the center, 61 % of the height remains; at $2w_k$, 14 %; and at $3w_k$, 1 %. There is therefore no single channel "of the
analyte": several neighboring channels carry the same information.

![Three panels with the first source of the guiding example. The peak of shared_1 has the same position and width in all samples, and only its height varies; the six peaks have different orders of the samples; their sum with the baseline gives one curve per sample](images/synthetic_peaks.png)

The figure shows the first source of the guiding example, with two samples highlighted:

- **Panel 1.** The position identifies *which* analyte it is. The height tells *how much* of it there is.
- **Panel 2.** Each peak depends only on its own component. S2 has more `shared_1`, and S5 has more `source_1_1`.
- **Panel 3.** The instrument records only the sum. `shared_1` and the first interferent merged into a single hill, and a model has to separate them.

### Height of the peaks

The conversion of the concentration into height depends on the kind of source:

| Kind | Height | $z = -2$ | $z = -1$ | $z = 0$ | $z = 1$ | $z = 2$ |
|---|---|---|---|---|---|---|
| `spectral` | $h = 1 + 0.2 z$ | 0.60 | 0.80 | 1.00 | 1.20 | 1.40 |
| `counts` | $h = e^{0.25 z}$ | 0.61 | 0.78 | 1.00 | 1.28 | 1.65 |

In `counts`, the relation is slightly curved, even if the response is linear.

### Position and width

The positions are drawn at random, but two peaks never coincide. The interval from 0.05 to 0.95 is divided into as many equal slots as there are
peaks, $P$. Each component receives one slot, $\pi_k$, counted from 0, and its center moves at most a quarter of the slot from the middle:

$$\mu_k = 0.05 + 0.9 \frac{\pi_k + 0.5 + \delta_k}{P}, \qquad \delta_k \sim U(-0.25,\ 0.25)$$

The widths vary up to 30 % around `peak_width`, whose default is 0.05 for `spectral` and 0.01 for `counts`:

$$w_k = \max\left(\text{peak width} \times U(0.7,\ 1.3),\ \frac{0.6}{n_{features} - 1}\right)$$

The second term is a safety limit: with few channels, a very narrow peak could fall between two of them and vanish. In a source of `counts` with 31
channels, for example, the limit is larger than all widths drawn, and all peaks have a width of 0.02.

`truth.peaks` contains the result:

```python
print(example.truth.peaks["source_1"])
```

This table is the correct answer for methods that identify important variables. A good method should indicate channels close to the peaks of the
analytes. When there is overlap, however, a model may legitimately use the channels of an interferent, to discount its part.

### The kind `spectral`

It imitates visible and near-infrared spectra: broad peaks, a baseline that increases from 0.5 to 1.3 and noise of the same size in all channels.

$$p_i(t) = \sum_k (1 + 0.2 z_{ik}) S_k(t) + b(t), \qquad b(t) = 0.5 + 0.5 t + 0.3 t^2$$

$$x_i(t) = g_i p_i(t) + o_i + noise$$

![Four steps of one sample of the kind spectral: separate peaks, sum with the baseline, gain and offset, and normal noise](images/synthetic_spectral.png)

1. **Pure signal**, $p_i(t)$ (panels 1 and 2): the sum of all peaks, including those of the interferents, and of the baseline.
2. **Scattering** (panel 3). Two spectra of the same material may differ in intensity because of the size of the particles. The gain
   $g_i = \exp(\text{scatter} \cdot N(0, 1))$ multiplies the whole spectrum, and the offset $o_i = \text{scatter} \cdot N(0, 1)$ is added to it. With
   `scatter=0`, the default, neither exists.
3. **Noise** (panel 4). Each channel receives a normal error. `noise` is relative: 0.1 means 10 % of the typical variation between the pure spectra,
   not of the height of the signal.

As a verification, this is the value of one channel, `source_1_061` ($t = 0.3015$), in the sample S1 of the guiding example:

| Contribution | $z$ | Height | Shape at this channel | Height × shape |
|---|---|---|---|---|
| `shared_1` | -0.590 | 0.8820 | 0.9992 | 0.8814 |
| `interferent_1` | -0.546 | 0.8909 | 0.1426 | 0.1271 |
| `interferent_2` | -1.274 | 0.7452 | 0.0556 | 0.0414 |
| the other three peaks | | | almost 0 | almost 0 |
| baseline | | | | 0.6780 |
| **pure signal** | | | | **1.7279** |
| **measured**, with noise | | | | **1.7269** |

Only half of the value comes from the analyte. To isolate it, a model has to combine this channel with others.

### The kind `counts`

It imitates X-ray fluorescence and gamma-ray spectra, whose detectors **count events**. The values are hence whole numbers, never negative, and the
peaks are narrow. The baseline decreases along the axis.

$$\lambda_i(t) = I\left[\sum_k e^{0.25 z_{ik}} S_k(t) + b(t)\right], \qquad b(t) = 0.4 e^{-3t} + 0.02$$

$$x_i(t) \sim Poisson\left(g_i \lambda_i(t)\right)$$

![Three steps of one sample of the kind counts: separate narrow peaks, expected counts on a decreasing baseline, and measured counts, which fluctuate](images/synthetic_counts.png)

1. **Expected counts**, $\lambda_i(t)$ (panels 1 and 2): the mean that would be obtained by repeating the measurement many times. `intensity` is the
   number of counts at the top of a peak of height 1. It acts like the measurement time.
2. **Gain.** With `scatter` above 0, the expected counts are multiplied by the gain of the sample. There is no offset.
3. **Counting** (panel 3). The noise is not added: the count itself is drawn. A channel with a mean of 100 varies by about $\sqrt{100} = 10$ counts, i.e.
   10 %, and a channel with a mean of 10 000 by about 100, i.e. 1 %.

More counts therefore mean a larger absolute noise and a **smaller relative noise**. This is why `counts` does not accept `noise`: to obtain cleaner
spectra, increase `intensity`. Multiplying it by 100 divides the relative noise by 10.

In the sample S1, the channel at the peak of `shared_1` in source 2 has 923.9 expected and 936 measured counts. The same concentration, -0.590, became
1.727 in one source and 936 in the other.

### Comparison

| | `spectral` | `counts` |
|---|---|---|
| Imitates | visible and near infrared | X-ray fluorescence and gamma rays |
| Default width | 0.05: broad peaks that overlap | 0.01: narrow peaks, almost isolated |
| Baseline | increases from 0.5 to 1.3 | decreases from 0.42 to 0.04, times `intensity` |
| Noise | normal, equal in all channels | Poisson, larger where there are more counts |
| Argument of the noise | `noise` | `intensity` |
| Scattering | gain and offset | gain |

## What each difficulty tests

Each mechanism reproduces a difficulty of real data for which the package has a specific tool:

| Mechanism | Arguments | Tool of the package |
|---|---|---|
| gain and offset | `scatter` | [`SNV` and `MSC`](preprocessing.md) |
| counting noise | `kind="counts"`, `intensity` | [`PoissonScaler`](preprocessing.md) |
| overlap and interferents | `peak_width`, `n_interferents` | the number of latent variables, selected by the [`Tuner`](tuning.md) |
| information divided between sources | `n_shared`, `n_unique` | the three [levels of fusion](fusion.md) |
| useless or repeated source | `role="noise"`, `role="redundant"` | the `ranking` of all combinations, compared with [each source alone](fusion.md) |
| curved relation | `response="nonlinear"` | SVM, random forest and [any other model](models.md) |
| limited reference method | `r2_max` | cross-validation and a test set |

A correction is useful only if its difficulty exists. The table shows the R² of PLS in new samples, with 100 samples for calibration, as the average of
eight datasets:

<!-- table: synthetic_scatter -->

| `scatter` | Only `MeanCenter` | `SNV` | `MSC` |
| --- | --- | --- | --- |
| 0.0 | 0.947 | 0.931 | 0.929 |
| 0.05 | 0.942 | 0.931 | 0.929 |
| 0.25 | 0.878 | 0.930 | 0.927 |

<!-- end of table -->

Without scattering, SNV and MSC are slightly harmful: the mean and the standard deviation of a spectrum also depend on its peaks, so that the correction
removes a part of the information. With strong scattering, they are clearly better, and their result hardly depends on its intensity. **Compare the options
with your own data** instead of adopting a preprocessing by habit.

## Choosing the arguments

| For data with ... | Change |
|---|---|
| sources that complement each other more | increase `n_unique` or decrease `n_shared` |
| a source that repeats another one, or a useless one | `role="redundant"` or `role="noise"` |
| a worse reference method | decrease `r2_max` |
| noisier spectra | increase `noise` (`spectral`) or decrease `intensity` (`counts`) |
| more overlap | increase `peak_width` or `n_interferents` |
| scattering | increase `scatter`: 0.1 is moderate, and 0.25 is strong |
| a curved relation | `response="nonlinear"` |
| another problem of the same type | change `random_state` |

`r2_max` and `noise` are different errors. The first one is in `y` and limits every model. The second one is in `X` and makes it difficult to obtain the
concentrations from the spectra.

![Effect of noise, scatter, peak_width and intensity on eight spectra: each row compares a low and a high value of one argument](images/synthetic_parameters.png)

In each row, only one argument changes, and the positions of the peaks remain the same. Observe the different vertical scales of `intensity`.

### What changes and what remains

With the same seed, each argument affects only a part of the data. The table refers to the first source:

| Argument changed | Concentrations | `y` | Positions of the peaks | `X` |
|---|---|---|---|---|
| `noise` | same | same | same | changes |
| `scatter` | same | same | same | changes |
| `peak_width` | same | same | same | changes |
| `intensity` | same | same | same | changes |
| `n_features` | same | same | same | changes |
| `kinds` | same | same | same | changes |
| `n_interferents` | same | same | changes | changes |
| `r2_max` | same | changes | same | same |
| `response` | same | changes | same | same |
| `n_samples` | same | changes | changes | changes |
| `n_shared` | changes | changes | changes | changes |
| `n_unique` | changes | changes | changes | changes |
| `random_state` | changes | changes | changes | changes |

> **`n_samples` creates another problem.** The first samples keep their concentrations, but the coefficients and the positions of the peaks change. A
> dataset with 200 samples is therefore not an extension of the one with 100. To study the effect of the number of samples, or to obtain a test set,
> generate all samples at once and divide the rows:

```python
data = make_multisource_regression(n_samples=300, sources=2, random_state=0)

X_cal = {name: block.iloc[:200] for name, block in data.X.items()}
X_test = {name: block.iloc[200:] for name, block in data.X.items()}
y_cal, y_test = data.y.iloc[:200], data.y.iloc[200:]
```

### Two extreme problems

```python
easy = make_multisource_regression(
    sources=[SourceSpec("easy", 300, noise=0, n_interferents=0, peak_width=0.02)], r2_max=1.0
)
difficult = make_multisource_regression(
    sources=[SourceSpec("difficult", 200, noise=1.0, n_interferents=10, peak_width=0.1, scatter=0.25)], r2_max=0.7
)
```

A new method should first solve the easy problem. If it fails there, the reason is in the method, not in the data.

## Recipes and reproducibility

A recipe is a small JSON file with all arguments, including the default ones, from which the same data can be generated again. No data need to be stored
or distributed, and a later change of the defaults does not affect it.

```python
from auto_datafusion import list_recipes, load_recipe

data.save_recipe("my_recipe.json")
same = load_recipe("my_recipe.json")
print(list_recipes())
```

| Bundled recipe | Content |
|---|---|
| `reference_linear` | 120 samples; counts (700), spectral (31) and noise (300) |
| `reference_nonlinear` | 200 samples, nonlinear response; spectral (200) and counts (300) |
| `scatter` | 120 samples with strong variations of gain and offset (`scatter=0.25`) |
| `redundant_sources` | 120 samples; the second source repeats the analytes of the first |
| `small_sample` | 30 samples, to study instability |

The random generator is one whose sequence NumPy keeps between versions. Counts are identical in all of them, whereas continuous signals may differ in the
last digit. The global generator of NumPy is not affected.

Each source has its own sequence of random numbers, which depends on its **position in the list**:

- A noise or redundant source added **at the end** modifies neither the other sources nor `y`.
- A complementary source added at the end preserves the other spectra, but changes `y`, because it brings new analytes.
- A source added **at the beginning** moves the others and changes everything.

## Limits

Some combinations are refused with an error that explains the reason, e.g. `noise` in a source of `counts`, `intensity` in a source of the kind `spectral`,
or no complementary source at all. Others are valid, but may be surprising:

- A noise source of the kind `spectral` with `n_interferents=0` and `scatter=0` has no noise. Its pure spectra are all equal, and `noise` is relative to their
  variation. All samples receive the same baseline.
- `noise` depends on the variation of the pure signal. Changing the peaks or the interferents hence also changes the absolute noise.
- If there is only one analyte in total, the nonlinear response is equal to the linear one, because the first function is $z$.

The generator reproduces the *style* of spectra, and no parameter was estimated from measured data. It does **not** simulate:

- correlated concentrations, frequent in real samples, or interactions between analytes;
- analytes with several peaks, peaks with other shapes or peaks that move from one sample to another;
- baselines whose shape varies between samples;
- outliers and missing values.

A method that works with these data still has to be validated with real ones.
