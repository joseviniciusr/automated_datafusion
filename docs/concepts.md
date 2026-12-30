# Concepts

## The three evaluations

| Name | Samples | Predicted by | Meaning |
|---|---|---|---|
| Calibration (`cal`) | calibration | the final model | how well the model fits what it has seen |
| Cross-validation (`cv`) | calibration | models that have not seen the sample | expected performance, used to choose hyperparameters |
| Prediction (`pred`) | test | the final model | external validation |

A calibration error much smaller than the cross-validation error is a sign of overfitting.

## Cross-validation

The calibration samples are shuffled and divided into five groups (folds). Each fold is predicted by a
model fitted to the other four, so that every sample receives exactly one held-out prediction. The seed
(`random_state`) makes the division reproducible.

All candidates of a search use the same folds, which makes them directly comparable.

### RMSECV and MAECV

The errors of all samples are gathered before the mean is taken:

$$RMSECV = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i^{cv})^2} \qquad
MAECV = \frac{1}{n}\sum_{i=1}^{n}|y_i - \hat{y}_i^{cv}|$$

The value that is optimized is exactly the value that is reported. MAECV gives less weight to samples with
very large errors.

### Not nested

The same folds select the hyperparameters and provide the RMSECV of the winner. This value is slightly
optimistic, because the best among many candidates is reported. The unbiased estimate comes from the test
set, which takes no part in any decision.

## Data leakage

Leakage occurs when information from samples that should be unknown reaches the model. The most common form
in chemometrics is to preprocess all samples together and cross-validate afterwards: means, scales and
reference spectra then already contain the held-out samples.

This library avoids it because preprocessing is part of the model:

```text
for each fold:
    learn the preprocessing from the training samples
    fit the model to the preprocessed training samples
    apply the same preprocessing to the held-out samples and predict them

after the choice of the hyperparameters:
    learn the preprocessing and fit the model again, with all calibration samples
```

The held-out samples are thus transformed, but nothing is learned from them. An example with numbers shows
[what is learned in each fold and in the final model](preprocessing.md#in-cross-validation-and-in-the-final-model).

For this reason, **always provide the original data**. Steps applied by you beforehand are harmless only if
they treat each sample independently, as `SNV` and `SavitzkyGolay` do.

### Replicates

Several measurements of the same sample are nearly equal. If they are in different folds, each one is predicted by a
model that has already seen the others. The RMSECV is then much too optimistic. **The library cannot detect this by
itself.**

The table contains the average of six synthetic datasets, with 40 calibration samples and 200 new samples, all of them
measured three times. The errors are divided by the standard deviation of `y`:

<!-- table: replicates -->

| Model | Folds | Latent variables | RMSECV | RMSEP |
| --- | --- | --- | --- | --- |
| PLS | replicates in different folds | 10.0 | 0.193 | 0.596 |
| PLS | replicates together | 4.3 | 0.501 | 0.491 |
| RF | replicates in different folds |  | 0.341 | 0.698 |
| RF | replicates together |  | 0.742 | 0.698 |

<!-- end of table -->

With the replicates in different folds, the RMSECV was about one third of the actual error in PLS and one half in RF. The
PLS models were also worse, because too many latent variables were selected: the more complex a model is, the better it
recognizes a sample that it has already seen. With the replicates together, the RMSECV is close to the actual error.

The simplest solution is to average the replicates before using the library. The other is to keep them together, both in
the division into calibration and test sets and in the folds, which are then defined with `PredefinedSplit`:

```python
import numpy as np
from sklearn.model_selection import PredefinedSplit

from auto_datafusion import Tuner
from sklearn.cross_decomposition import PLSRegression

sample = np.repeat(np.arange(40), 3)      # number of the sample of each row: 0, 0, 0, 1, 1, 1, ...
folds = PredefinedSplit(sample % 5)       # number of the fold of each row, the same for all rows of a sample
tuner = Tuner(PLSRegression(scale=False), cv=folds)
```

`fit_report` and the data fusion classes accept the same object in their argument `cv`. At the mid level, the extractor uses the
folds of the fusion, unless it [declares its own](mid_level_fusion.md#replicates-and-folds). If the fusion received an object such as this one, the
extractor does not accept an integer, which could separate the replicates again.

## Data fusion

Fusion joins several sources that describe the same samples. The [three levels](fusion.md#the-three-levels) differ in what each
source delivers: its variables (low), a few scores (mid) or a prediction of `y` (high).

Fusion creates additional opportunities for leakage, because models and scales are learned before the final model. In this
library, all of them belong to the fused model and are learned again within each fold. The held-out samples only pass through what was
learned from the others: they are scaled (low), [projected on the latent variables](mid_level_fusion.md#what-happens-to-the-samples-left-out)
(mid) or predicted by the model of each source (high).

### Held-out predictions

The predictions of the set `cv` are called *held-out* or *out-of-fold* (OOF): each sample is predicted by a model that has not
seen it. They have two uses:

- **measuring the error** (RMSECV), in all models and levels;
- **training the final model** of high-level fusion, which then learns how much each source deserves to be trusted. This is
  explained [step by step](high_level_fusion.md#held-out-predictions-step-by-step).

## Target

The target `y` is never standardized. Errors, `C` and `epsilon` are therefore expressed in its original unit.

## Reproducibility

With the same data, seed and versions of the libraries, the result is identical, whatever the number of
threads. When no seed is given, each execution draws another one and stores it (`random_state_` in a tuner,
`metadata["random_state"]` in a result), so that any result can be reproduced later.

Repeating an execution without a seed is hence a simple way to see how much the result depends on the division into folds.
The seeds are drawn from the global generator of NumPy: `numpy.random.seed(0)` at the beginning of a program makes all of
its executions reproducible, as in scikit-learn.
