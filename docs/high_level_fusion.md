# High-level fusion

One model predicts `y` from each source, and a final model combines these predictions. It is also known as decision-level
fusion or stacking. The general aspects, such as arguments, optimization and results, are described in
[Data fusion](fusion.md).

```text
xrf (100 x 700) --SVM--> 1 prediction of y --+
                                             +--> 100 x 2 --fused_preprocessing--> final model
nir (100 x 300) --PLS--> 1 prediction of y --+
```

**On this page:** [held-out predictions, step by step](#held-out-predictions-step-by-step) ·
[final models](#what-each-final-model-does) · [errors that are too good](#why-an-error-may-be-too-good-to-be-true) ·
[why only this level has `oof`](#why-only-the-high-level-has-this-option) ·
[the three forms of `source_models`](#the-three-forms-of-source_models) ·
[preprocessing of the predictions](#preprocessing-of-the-predictions) · [weights](#weights) ·
[references](#references)

## Held-out predictions, step by step

The final model has to learn **how much to trust each source**. It learns this from the predictions of the calibration
samples, and the question is which predictions to use:

- **already seen:** the model that predicts the sample was trained with it;
- **held out** (*out-of-fold*, `oof=True`, the default): the model that predicts the sample was trained **without** it, as
  happens with any new sample.

The difference is best seen in a small example, chosen for its clarity, with 10 samples and two sources:

- `good` contains information about `y` and is described by a PLS;
- `noise` contains only random values. Its SVM, with a very large `C`, simply **memorizes** the samples.

```python
from auto_datafusion import AutoScaler, HighLevelFusion, Regressor, SourceSpec, Tuner, make_multisource_regression
from sklearn.cross_decomposition import PLSRegression
from sklearn.svm import SVR

data = make_multisource_regression(
    n_samples=210,
    sources=[SourceSpec("good", n_features=20), SourceSpec("noise", n_features=20, role="noise")],
    random_state=2,
)
X_cal = {name: table[:10] for name, table in data.X.items()}       # 10 samples to train
X_test = {name: table[10:] for name, table in data.X.items()}      # 200 new samples
y_cal, y_test = data.y[:10], data.y[10:]

models = {
    "good": PLSRegression(scale=False),
    "noise": Regressor(SVR(C=1000, gamma=0.01, epsilon=0.01), AutoScaler()),
}
tuner = Tuner(space={"SVR": {}})          # the SVM keeps the values above; only the PLS is optimized
settings = {"source_models": models, "tuner": tuner, "random_state": 0, "verbose": 0}

result = HighLevelFusion(oof=True, **settings).run(X_cal, y_cal, X_test, y_test)
seen = HighLevelFusion(oof=False, **settings).run(X_cal, y_cal, X_test, y_test)
```

### Step 1: held-out predictions

The 10 samples are divided into 5 folds. For each source, a model is trained without fold 1 and predicts fold 1. The same is
done for folds 2 to 5. In the end, each sample has **one** prediction per source, made by a model that has not seen it.

### Step 2: table of predictions

The first two columns of predictions are the ones used with `oof=False`. The last two are those of step 1.

<!-- table: oof_table -->

| Sample | y | `good`, seen | `noise`, seen | `good`, held out | `noise`, held out |
| --- | --- | --- | --- | --- | --- |
| 1 | 11.7 | 11.6 | 11.7 | 11.5 | 7.0 |
| 2 | 10.0 | 10.0 | 10.0 | 10.0 | 14.4 |
| 3 | 14.8 | 14.7 | 14.8 | 14.3 | 6.0 |
| 4 | 8.1 | 7.9 | 8.1 | 7.9 | 6.7 |
| 5 | 4.8 | 5.0 | 4.9 | 5.0 | 11.2 |
| 6 | 9.6 | 9.8 | 9.6 | 9.9 | 11.4 |
| 7 | 9.0 | 9.1 | 9.0 | 9.2 | 16.6 |
| 8 | 8.7 | 8.6 | 8.7 | 8.4 | 15.9 |
| 9 | 10.8 | 10.9 | 10.9 | 10.8 | 10.0 |
| 10 | 15.5 | 15.6 | 15.4 | 15.3 | 6.6 |

<!-- end of table -->

Among the predictions already seen, `noise` seems perfect, but only because its model memorized the answers. Among the
held-out predictions, it becomes clear that `noise` knows nothing about `y`, whereas `good` remains close to the actual
values.

### Step 3: a single final model

**One** final model is fitted to the 10 rows of the table. Here it is the default, a linear regression:

$$\hat{y} = a + w_{good} \times \text{prediction of good} + w_{noise} \times \text{prediction of noise}$$

<!-- table: oof_weights -->

|  | Intercept | Weight of `good` | Weight of `noise` | RMSECV, final model only | RMSEP, 200 samples |
| --- | --- | --- | --- | --- | --- |
| `oof=False` | -0.02 | -0.04 | 1.04 | 0.01 | 3.23 |
| `oof=True` | 0.02 | 1.03 | -0.02 | 0.26 | 0.71 |
| `good` alone |  |  |  | 0.24 | 0.68 |

<!-- end of table -->

- With **`oof=False`**, all trust goes to `noise`. The model seems perfect with the calibration samples and fails with new
  ones.
- With **`oof=True`**, all trust goes to `good`, and the error with 200 new samples is several times smaller.

The best that the fusion can do here is to ignore `noise`, which has nothing to add. Its error is thus similar to that of
`good` alone. The weight of `noise` is not exactly zero, because it is estimated from only 10 samples.

### Step 4: complete individual models

The model of each source is trained once more, now with **all** 10 samples. These are the models that are kept, since they
have learned from as much data as possible. The same is done with [every preprocessing step](preprocessing.md#in-cross-validation-and-in-the-final-model).

### Step 5: a new sample

The complete models predict the new sample, and the final model combines the two predictions. This is the calculation for the
first test sample:

<!-- table: oof_new_sample -->

```text
good predicts  7.680
noise predicts 11.735
final model:   0.022 + 1.025 × 7.680 - 0.019 × 11.735 = 7.67
actual value:  7.37
```

<!-- end of table -->

### Is there only one final model?

**Yes.** The models of the folds exist only to generate the columns of step 2 and are then discarded:

| Models | Quantity in the example | Destination |
|---|---|---|
| Of the folds (2 sources × 5 folds) | 10 | discarded |
| Complete individual models | 2 | kept |
| **Final model** | **1** | kept |

The held-out predictions are the same as those used to compute the RMSECV of the individual models (set `cv` of
`result["good"].predictions`). Therefore, `oof=True` requires no additional training.

## What each final model does

The five steps are the same for any final model. Only the way of reading the table of step 2 changes:

| `model` | What it does with the predictions |
|---|---|
| `LinearRegression()`, the default | assigns a weight to each source |
| `PLSRegression(scale=False)` | summarizes the predictions in latent variables; useful when they are very similar to each other |
| `SVR()` | allows a curved combination |
| `RandomForestRegressor()` | creates rules such as "if the prediction of XRF > 20"; does not predict values outside the range of calibration |

If the final model is optimized, its hyperparameters are selected with the same table, using the same folds. A single model is
fitted in the end.

The table has one column per source. With 2 or 3 sources, a final PLS tries at most 2 or 3 latent variables, and all default values
of `max_features` of a final forest are [equivalent](models.md#random-forest). A message states both.

If PLS is used in the sources and as the final model, both share the entry `"PLSRegression"` of `space`. An interval such as `(1, 15)` is then
applied to the sources and reduced to the number of sources in the final model, with a warning. A fixed number has to suit both. The
settings that separate them at the mid level, those of [the extractor](mid_level_fusion.md#the-extractor), do not exist at this level.

[Any other regressor](models.md#other-models) is accepted as the final model and in `source_models`.

## Why an error may be too good to be true

The actual error is that of samples that did not take part in any step, i.e. the **RMSEP** of a test set. The RMSECV should be
close to it. In high-level fusion, a common procedure breaks this rule: cross-validating **only the final model**.

Sample 1 is taken out of the final regression, but the individual models had already been trained with it. Its answer
arrives through the column of predictions already seen, as in an exam taken with the answer key. The correct procedure is to
execute **the whole process** again in each fold, individual models included.

The table compares both procedures with six synthetic datasets, each with three complementary sources, 80 calibration and 200
test samples. The values are divided by the standard deviation of `y`.

<!-- table: oof_error -->

| Source models | `False`: simple RMSECV | `False`: RMSECV | `False`: RMSEP | `True`: RMSECV | `True`: RMSEP |
| --- | --- | --- | --- | --- | --- |
| PLS | 0.460 | 0.578 | 0.603 | 0.599 | 0.586 |
| SVM | 0.202 | 0.785 | 0.743 | 0.770 | 0.743 |
| RF | 0.172 | 0.735 | 0.689 | 0.722 | 0.646 |

<!-- end of table -->

- **Simple RMSECV** (final model only): much smaller than the actual error, above all with SVM and RF, which can memorize the
  samples. **This library never reports it.**
- **RMSECV with `oof=False`:** everything is fitted again in each fold. It is close to the actual error.
- **RMSECV with `oof=True`:** the final model is cross-validated with the held-out predictions. It is also close to the
  actual error.

With `oof=True`, the value of `y` of one sample has a slight influence on the held-out predictions of the others, which are
used to train the final model. This is inherent to the method, and no optimism was observed in the table.

The error with new samples was equal or smaller with `oof=True`, which is the default. The difference depends on how
much the individual models memorize: it is large in the example of 10 samples and small with PLS.

## Why only the high level has this option

Held-out values are useful only if values that come from different folds can be placed **in the same column**:

| Level | Do the columns depend on `y`? | What the columns are | Train the final model with held-out values? |
|---|---|---|---|
| Low | no | measured variables | does not apply: there is no prediction to be held out |
| Mid | **yes** | latent variables, whose axes are different in each fold | no: the second latent variable of one fold is not the second one of another |
| High | **yes** | **predictions of `y` itself**, always in the same unit | **yes**: the predictions of different folds are comparable |

The mid level also needs protection, since its PLS models use `y`. There, the scores are
[learned again within each fold](mid_level_fusion.md#the-scores-are-learned-again-in-each-fold) when the error is measured. At
the high level the risk is greater: a source that memorized the samples seems perfect, and the final model trusts it.

## The three forms of `source_models`

```python
# 1. One model: SVM for all sources, each with its own hyperparameters.
HighLevelFusion(source_models=Regressor(SVR(), AutoScaler()))

# 2. Dictionary: you decide the model of each source. All sources must be present.
HighLevelFusion(source_models={"xrf": Regressor(SVR(), AutoScaler()), "nir": PLSRegression(scale=False)})

# 3. List: every candidate is tried in every source, and the one with the smallest RMSECV is used.
HighLevelFusion(source_models=[PLSRegression(scale=False), Regressor(SVR(), AutoScaler())])
```

A list is always tried in **all** sources. A dictionary with a list inside it is not accepted, so that all sources are treated
by the same rule.

With a list, `result.source_selection` contains the comparison, with figures of merit and hyperparameters of all candidates,
including those that were not selected:

```python
candidates = [PLSRegression(scale=False), Regressor(SVR(C=10), AutoScaler())]
chosen = HighLevelFusion(source_models=candidates, tuner=tuner, random_state=0, verbose=0).run(X_cal, y_cal)
print(chosen.source_selection[["source", "model", "hyperparameters", "RMSE_cv", "selected"]])
```

### A list does not guarantee the best fusion

The next table compares the three forms, using the same synthetic data: 100 calibration and 300 test samples, two
complementary sources and MLR as the final model.

<!-- table: forms -->

| `source_models` | Model of each source | RMSECV | RMSEP |
| --- | --- | --- | --- |
| one model: PLS | PLS and PLS | 1.148 | 1.050 |
| one model: autoscaled SVM | SVM and SVM | 1.154 | 1.092 |
| dictionary: SVM and PLS | SVM and PLS | 1.114 | 1.024 |
| dictionary: PLS and SVM | PLS and SVM | 1.189 | 1.104 |
| list: `[PLS, SVM]` | PLS and SVM | 1.189 | 1.104 |
| best source alone |  | 1.595 | 1.502 |

<!-- end of table -->

All fusions were much better than the best source alone. However, **choosing the best model of each source did not give the
best fusion**. The list evaluates each source in isolation, and a model that is slightly worse on its own may complement the
other source better. If there is time, run the fusion with the different forms and compare the RMSECV of the *fusions*.

### Why the SVM is autoscaled in the examples and the RF is not

It is only an example, not a rule: `Regressor(RandomForestRegressor(), AutoScaler())` is accepted. The SVM compares samples by
adding all channels, so that those with large numbers dominate. The RF examines one channel at a time, and its divisions do not
depend on the unit. See [Effect of scaling](models.md#effect-of-scaling).

## Preprocessing of the predictions

Each source delivers a **single column**, its prediction of `y`. Steps that treat each column by itself, such as the default `AutoScaler()`, do
not depend on [`fused_per_source`](fusion.md#fused_per_source-each-source-or-all-columns-together). Those that need several columns, such as a PCA
or `SNV()`, cannot be executed in one source, and an error is raised before any training. With `False`, they receive the predictions of all
sources:

```python
from auto_datafusion import load_recipe
from sklearn.decomposition import PCA

three = load_recipe("reference_linear")                 # three sources
settings = {"fused_preprocessing": PCA(2), "random_state": 0, "verbose": 0}
try:
    HighLevelFusion(**settings).run(three.X, three.y)
except ValueError as error:
    print(error)                                        # source 'source_1', with 1 of the 2 columns: ...
summarized = HighLevelFusion(fused_per_source=False, **settings).run(three.X, three.y)
print(summarized.ranking[["combination", "RMSE_cv"]])
```

A filter such as `SavitzkyGolay(3, 1)` also needs at least as many sources as the channels of its window: list the
[combinations](fusion.md#combinations-what-to-fuse) of 3 or more sources.

## Weights

With `LinearRegression`, `result.weights` contains the intercept and the weight of each source for every combination:

```python
from sklearn.linear_model import LinearRegression

print(result.weights)

positive = HighLevelFusion(LinearRegression(positive=True), random_state=0, verbose=0).run(X_cal, y_cal)
print(positive.weights)                    # no weight below zero
```

They are in the original unit of `y`, whatever the option of `fused_preprocessing`. With MLR, this option does not change the
predictions, because the coefficients compensate for any change of scale.

Points to bear in mind when interpreting them:

- **They do not add up to 1 and may be negative.** The regression is free and has an intercept, the form recommended by
  [Granger and Ramanathan (1984)](#references).
- **Negative weights can be forbidden** with `HighLevelFusion(LinearRegression(positive=True))`. A source that would receive a
  negative weight usually receives zero, i.e. it does not take part in the prediction. The calibration error cannot be smaller than
  that of the free regression, but the weights are easier to interpret.
- **Similar sources share the weight arbitrarily.** If two sources give nearly the same predictions, one of them may receive a
  large weight and the other a negative one. The predictions remain valid, but the weights lose their meaning.
  `PLSRegression` is an alternative as the final model in this case.
- **With few samples, they are uncertain.** The predictions of a source without information vary little, and even a large
  weight may have a small effect.

## Predictions of the calibration samples

The set `cal` of a fusion contains the output of the complete model, i.e. the same values as `model.predict(X_cal)`. The
individual models have already seen these samples. It serves to detect overfitting, and never to choose a model.

## References

- L. Breiman. Stacked regressions. *Machine Learning* 24 (1996) 49–64.
  [doi:10.1007/BF00117832](https://doi.org/10.1007/BF00117832). Proposes determining the coefficients of a combination of
  regressions from cross-validation data, with the restriction that they are not negative. The first idea is adopted here;
  the restriction is not.
- C. W. J. Granger, R. Ramanathan. Improved methods of combining forecasts. *Journal of Forecasting* 3 (1984) 197–204.
  [doi:10.1002/for.3980030207](https://doi.org/10.1002/for.3980030207). Concludes that a constant term should be added and
  that the weights should not be required to add up to one.
