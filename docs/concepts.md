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
```

For this reason, **always provide the original data**. Steps applied by you beforehand are harmless only if
they treat each sample independently, as SNV and Savitzky-Golay filtering do.

## Target

The target `y` is never standardized. Errors, `C` and `epsilon` are therefore expressed in its original unit.

## Reproducibility

With the same data, seed and versions of the libraries, the result is identical, whatever the number of
threads. When no seed is given, one is drawn and stored in `random_state_`.
