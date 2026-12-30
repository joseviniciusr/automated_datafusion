# Mid-level fusion

Each source is first summarized by a few scores, and a single model is fitted to the scores of all sources. The scores are latent
variables of PLS, by default, or [principal components](#pls-or-pcr). The general aspects, such as arguments, optimization and results, are
described in [Data fusion](fusion.md).

```text
xrf (100 x 700) --PLS, 5 latent variables--> 5 scores --+
                                                        +--> 100 x 8 --fused_preprocessing--> final model
nir (100 x 300) --PLS, 3 latent variables--> 3 scores --+
```

```python
from auto_datafusion import MidLevelFusion, SourceSpec, make_multisource_regression

data = make_multisource_regression(
    n_samples=130,
    sources=[SourceSpec("xrf", n_features=60, kind="counts"), SourceSpec("nir", n_features=40)],
    random_state=0,
)
X_cal = {name: table[:100] for name, table in data.X.items()}
X_test = {name: table[100:] for name, table in data.X.items()}
y_cal, y_test = data.y[:100], data.y[100:]

settings = {"random_state": 0, "verbose": 0}
result = MidLevelFusion(**settings).run(X_cal, y_cal, X_test, y_test)
print(result.n_scores)                              # number of scores of each source
print(result["xrf", "nir"].model.features)          # xrf:LV1, xrf:LV2, ..., nir:LV1, ...
```

## Step by step

Consider 100 samples, XRF with 700 channels and NIR with 300:

1. **Extractor.** By default, a PLS is fitted to each source. The number of latent variables with the smallest RMSECV is selected for each
   source separately, from 1 to 10, with 5 folds. Suppose 5 for XRF and 3 for NIR.
2. **Scores.** Each PLS converts its source into scores, the coordinates of the samples on the latent variables. XRF becomes
   a matrix of 100 × 5 and NIR one of 100 × 3.
3. **Fused matrix.** The scores are placed side by side: 100 × 8.
4. **Scaling.** `fused_preprocessing`, by default `AutoScaler()`, gives the same variance to all scores.
5. **Final model.** By default, a linear regression with 8 coefficients and an intercept.

The extractor of a source is trained once, and the number of latent variables is not searched again in the combinations. Steps 1 and 2
are described in the next section, and step 5 in [Final model](#final-model).

## The extractor

The extractor is an analysis of its own, whose only purpose is to summarize each source in a few columns that retain what is relevant.
What suits this purpose may differ from what suits the final model, so that the extractor has settings of its own. There are two:

- `PLSExtractor`, the default: the scores are the latent variables (LVs) of a PLS.
- `PCRExtractor`: the scores are the principal components (PCs) of a principal component analysis (PCA).

**One extractor serves all sources, and each source selects its own number of scores.** With `PLSExtractor((1, 15))`, XRF may end up with 5
latent variables and NIR with 3. Only the preprocessing [may differ between the sources](#preprocessing).

### The defaults

**Both extractors have the same defaults, which are those of any other PLS of the package:**

| Setting | Default |
|---|---|
| Numbers of LVs or PCs tried | **1 to 10**, all of them |
| Criterion | **RMSECV**: the number with the smallest value is selected |
| Folds | **5**, the same ones used by the sources and the combinations |
| Scaling of the variables | none; both center them |

`MidLevelFusion()`, `MidLevelFusion(extractor=PLSExtractor())` and `MidLevelFusion(extractor=PLSRegression(scale=False))` are hence the
same analysis.

### PLS or PCR

```python
from auto_datafusion import PCRExtractor

components = MidLevelFusion(extractor=PCRExtractor(), **settings).run(X_cal, y_cal, X_test, y_test)
print(components.n_scores)                                 # number of PCs of each source
print(components.extractors["xrf"].search_history)         # RMSECV of each number, from 1 to 10
```

| | `PLSExtractor` | `PCRExtractor` |
|---|---|---|
| What the scores describe | the variation of the source that is related to `y` | the largest variation of the source, whether or not it is related to `y` |
| How the number is selected | RMSECV of the PLS | RMSECV of a linear regression between the scores and `y` |
| Scores needed | usually fewer | usually more, because some components are not related to `y` |
| Main risk | many LVs adapt to the noise of `y` | a relevant variation that is small may be left out |
| Name in the results | `PLSRegression`, columns `xrf:LV1` | `PCR`, columns `xrf:PC1` |

A PCA does not use `y`, so that it cannot tell by itself how many components matter. `PCRExtractor` therefore uses a **principal component
regression** (PCR). For each source:

1. The PCA of the spectra is computed.
2. A linear regression is fitted between the scores and `y`, with 1 component, with 2, and so on up to 10.
3. The RMSECV of each regression is calculated. In each fold, the PCA and the regression are computed again without the samples left out.
4. The number with the smallest RMSECV is selected.
5. The scores of these components, from the PCA of all calibration samples, are placed in the fused matrix.

**The regression is not part of the fused matrix.** It selects the number of components and provides the error of the source on its own. A
proportion of explained variance, such as 95 %, is not offered as a criterion: it says nothing about `y`, and the number of components that it
gives depends mainly on the noise and on the preprocessing.

Which one is better depends on the data. [A comparison with synthetic data](#which-extractor-and-how-many-scores) shows how to decide.

### How to give settings to the extractor

Everything is optional in `PLSExtractor(n_components, criterion, cv, preprocessing, scale)` and in
`PCRExtractor(n_components, criterion, cv, preprocessing)`. In most cases, only the first argument is necessary, and the others keep the
defaults above. It is written in the same way in both:

| You write | Number of scores of each source |
|---|---|
| `PCRExtractor((1, 15))` | interval: the best number from 1 to 15 |
| `PCRExtractor([2, 4, 6])` | options: the best of these three |
| `PCRExtractor(6)` | always 6, without a search |

```python
from auto_datafusion import PLSExtractor
from sklearn.cross_decomposition import PLSRegression

fusion = MidLevelFusion(
    model=PLSRegression(scale=False),              # final model: 1 to 10 latent variables
    extractor=PLSExtractor((1, 15)),               # each source: 1 to 15 latent variables
    **settings,
)
separate = fusion.run(X_cal, y_cal, X_test, y_test)

print(separate.n_scores)                                       # the number selected for each source
print(separate.extractors["xrf"].search_history)               # 15 numbers, from 1 to 15
print(separate["xrf", "nir"].best_params)                      # latent variables of the final model
```

The ranking states the number of scores of each source in the column `source_models`.

### Where each setting comes from

Each setting is decided **separately**, by the first of these places that states it:

| Setting | 1. Extractor | 2. Fusion | 3. Default |
|---|---|---|---|
| Number of scores | `PLSExtractor((1, 15))` or `PCRExtractor((1, 15))` | entry `"PLSRegression"` or `"PCR"` in the `space` of the tuner | 1 to 10 |
| Criterion | `criterion="maecv"` | `Tuner(criterion=...)` | RMSECV |
| Folds that select the number | `cv=10` | `cv` of `MidLevelFusion` | 5 |
| Scaling by the PLS | `scale=True`, only in `PLSExtractor` | entry `"PLSRegression"` in the `space` of the tuner | `False` |

If only the interval is declared, the criterion and the folds are thus still those of the fusion. The strategy of the tuner, such as
`GeneticSearch()`, does not matter to the extractor: all numbers are always tried.

The next table shows the outcome when **the final model is a PLS**, the case in which the settings are most easily confused:

<!-- cases of the extractor -->

| `extractor` | `tuner` | Extractor | Final model |
|---|---|---|---|
| omitted | omitted | 1 to 10 LVs | 1 to 10 |
| `PLSExtractor((1, 15))` | omitted | 1 to 15 LVs | 1 to 10 |
| `PLSExtractor([2, 4, 6])` | omitted | 2, 4 or 6 LVs | 1 to 10 |
| `PLSExtractor(6)` | omitted | 6 LVs | 1 to 10 |
| omitted | `Tuner(space={"PLSRegression": {"n_components": (1, 3)}})` | 1 to 3 LVs | 1 to 3 |
| `PLSExtractor((1, 15))` | `Tuner(space={"PLSRegression": {"n_components": (1, 3)}})` | 1 to 15 LVs | 1 to 3 |
| `PLSExtractor(6)` | `Tuner(space={"PLSRegression": {"n_components": (1, 3)}})` | 6 LVs | 1 to 3 |
| omitted | `Tuner(space={"PLSRegression": {}})` | 2 LVs, with a warning | number of `model` |
| `PLSExtractor((1, 15))` | `Tuner(space={"PLSRegression": {}})` | 1 to 15 LVs | number of `model` |
| `PLSExtractor(6)` | `Tuner(space={"PLSRegression": {}})` | 6 LVs | number of `model` |
| omitted | `None` | 2 LVs, with a warning | number of `model` |
| `PLSExtractor((1, 15))` | `None` | 1 to 15 LVs | number of `model` |
| `PLSExtractor(6)` | `None` | 6 LVs | number of `model` |
| `PCRExtractor()` | omitted | 1 to 10 PCs | 1 to 10 |
| `PCRExtractor((1, 15))` | omitted | 1 to 15 PCs | 1 to 10 |
| `PCRExtractor(6)` | omitted | 6 PCs | 1 to 10 |
| `PCRExtractor()` | `Tuner(space={"PLSRegression": {"n_components": (1, 3)}})` | 1 to 10 PCs | 1 to 3 |
| `PCRExtractor()` | `Tuner(space={"PCR": {"n_components": (1, 5)}})` | 1 to 5 PCs | 1 to 10 |
| `PCRExtractor((1, 15))` | `None` | 1 to 15 PCs | number of `model` |
| `PCRExtractor()` | `None` | 2 PCs, with a warning | number of `model` |

- "Number of `model`" is what you write in the final model, such as 3 in `MidLevelFusion(model=PLSRegression(3, scale=False))`.
- The final model never tries more latent variables than the scores that it receives. If the interval is larger, it is reduced.
- With `tuner=None`, only what is declared in the extractor is optimized. If nothing is declared either, the extractor uses 2 components, with
  a warning.
- The entry `"PLSRegression"` applies to the extractor **and** to a final PLS. To separate them, declare the numbers in the extractor.

### Criterion and folds of the extractor

Both are RMSECV and the 5 folds of the fusion unless you write something else. To change them for all models, use the fusion:
`MidLevelFusion(cv=10, tuner=Tuner(criterion="maecv"))`. To change them **only for the extractor**, declare them in it:

```python
fusion = MidLevelFusion(extractor=PLSExtractor((1, 15), criterion="maecv", cv=10), **settings)
special = fusion.run(X_cal, y_cal)

print(special.extractors["xrf"].search_history.columns.tolist())      # n_components, maecv, fold_sd
print(special.ranking[["combination", "n_folds", "RMSE_cv"]])         # still 5 folds and RMSECV
```

- They act **only on the choice of the number of scores**. The errors of the ranking always come from the folds of the fusion. Otherwise, the
  models of the ranking would have been evaluated with different samples.
- They need something to choose. With a fixed number, such as `PLSExtractor(6, cv=10)`, they have no effect, and a warning says so.
- They are seldom necessary. In 600 synthetic datasets, selecting the latent variables by MAECV with 10 folds changed the numbers, but the
  error with new samples remained about the same (from -0.4 % to +2.4 % on average, according to the type of data).

### Replicates and folds

If the samples were measured more than once, all measurements of a sample must be [in the same fold](concepts.md#replicates). The
fusion receives the folds, and the extractor follows them without any other instruction:

```python
import numpy as np
from sklearn.model_selection import PredefinedSplit

sample = np.repeat(np.arange(50), 2)                             # 50 samples, each one measured twice
folds = PredefinedSplit(sample % 5)                              # both measurements in the same fold
grouped = MidLevelFusion(extractor=PLSExtractor((1, 15)), cv=folds, **settings)
```

An integer in the extractor, such as `PLSExtractor((1, 15), cv=10)`, is **refused** in this case, because random folds would separate the
measurements of a sample. To use other folds in the extractor, give another splitter that keeps them together.

### The source on its own

The PLS or the PCR that provides the scores also predicts `y` by itself, without fusion. **The source on its own is always this model**, whatever
the settings and whatever the final model. No other model is trained for the comparison.

```text
xrf --> extractor --+--> scores --------------------------+
                    |                                     +--> final model --> result["xrf", "nir"]
                    +--> prediction of y: result["xrf"]   |
                                                          |
nir --> extractor --+--> scores --------------------------+
                    |
                    +--> prediction of y: result["nir"]
```

`improvement_pct` compares each fusion with the best source on its own. It answers one question: **with this extraction, how much is gained by
joining the sources?** The comparison is fair, because both errors come from the same extraction and the same folds.

It does **not** tell which extractor is better, because each extractor has its own reference. The next table contains the average of 20
synthetic datasets with much noise. The errors are divided by the standard deviation of `y`:

<!-- table: extractor_gain -->

| Extractor | Best source: RMSECV | Fusion: RMSECV | `improvement_pct` | Fusion: RMSEP |
| --- | --- | --- | --- | --- |
| `PLSExtractor()`, 1 to 10 | 0.832 | 0.721 | +13.3 % | 0.735 |
| `PLSExtractor(6)` | 1.011 | 0.854 | +15.7 % | 0.834 |
| `PLSExtractor(8)` | 1.093 | 0.905 | +17.4 % | 0.871 |

<!-- end of table -->

With 8 latent variables, the gain is the largest, and the fusion is the worst. The additional latent variables harmed the source on its own even
more than they harmed the fusion. This is not a methodological problem, and the gain is correct in the three rows. It is only the answer to
another question:

| Question | What to compare |
|---|---|
| Is it worth joining the sources, with this extractor? | `improvement_pct` |
| Which extractor, or which number of scores, is better? | the RMSECV of the fusions, `RMSE_cv` in the ranking |
| Is the fusion better than a good individual model? | the RMSECV of the fusion and that of the sources with their best settings, e.g. those of `MidLevelFusion()` |

The third question matters when the number of scores is fixed. In the last row of the table, the fusion (0.905) is better than the sources with 8
latent variables (1.093), but not than the best source of the first row (0.832).

If the extractor has its own `cv`, the number of scores is selected in those folds, and the error of the same model is then measured in the folds
of the fusion. `result.extractors["xrf"]` contains the first evaluation, with the numbers tried, and `result["xrf"]` contains the second one.
Without its own `cv`, both are the same.

### Which extractor and how many scores

Start with the default. The next tables contain the average of 20 synthetic datasets of each type, with three sources, 100 calibration
samples and `LinearRegression()` as the final model. The errors are those of the fusion, divided by the standard deviation of `y`.

Sources with little noise:

<!-- table: extractor_little_noise -->

| Numbers tried | PLS: LVs per source | PLS: RMSECV | PLS: RMSEP | PCR: PCs per source | PCR: RMSECV | PCR: RMSEP |
| --- | --- | --- | --- | --- | --- | --- |
| **1 to 10**, the default | 3.0 | 0.424 | 0.413 | 6.2 | 0.284 | 0.272 |
| 1 to 15 | 3.0 | 0.424 | 0.413 | 7.0 | 0.288 | 0.275 |
| 5 to 15 | 5.2 | 0.320 | 0.327 | 7.3 | 0.266 | 0.254 |
| 3, fixed | 3.0 | 0.439 | 0.413 | 3.0 | 0.679 | 0.649 |
| 6, fixed | 6.0 | 0.328 | 0.320 | 6.0 | 0.260 | 0.249 |
| 10, fixed | 10.0 | 0.441 | 0.364 | 10.0 | 0.275 | 0.260 |

<!-- end of table -->

Sources with much noise:

<!-- table: extractor_much_noise -->

| Numbers tried | PLS: LVs per source | PLS: RMSECV | PLS: RMSEP | PCR: PCs per source | PCR: RMSECV | PCR: RMSEP |
| --- | --- | --- | --- | --- | --- | --- |
| **1 to 10**, the default | 1.4 | 0.721 | 0.735 | 7.0 | 0.672 | 0.666 |
| 1 to 15 | 1.4 | 0.721 | 0.735 | 8.3 | 0.672 | 0.667 |
| 5 to 15 | 5.0 | 0.829 | 0.799 | 9.1 | 0.675 | 0.659 |
| 3, fixed | 3.0 | 0.768 | 0.742 | 3.0 | 0.792 | 0.781 |
| 6, fixed | 6.0 | 0.854 | 0.834 | 6.0 | 0.717 | 0.701 |
| 10, fixed | 10.0 | 0.962 | 0.908 | 10.0 | 0.670 | 0.644 |

<!-- end of table -->

- **PCR needs more scores.** By default, it selected 6 to 7 components per source, against 1 to 3 latent variables of PLS. A limit that is
  sufficient for PLS may hence be too small for PCR: with little noise, 3 fixed components gave the largest error of the table.
- **PCR was better here, but this is not a general rule.** These sources are mixtures of a few components with large variance, some of which
  define `y`, and this structure favors a PCA. If what matters to `y` is a small variation of the spectra, PLS tends to find it earlier.
- **Raising only the upper limit changed little.** An interval such as `(1, 15)` is useful only if the numbers selected with the default are
  close to 10.
- **A fixed number may help.** The search selects the best number for the source on its own, whereas a fusion may use more scores: part of what
  a source knows is only useful together with the others. With little noise, 6 fixed latent variables reduced the RMSEP of PLS from 0.413 to
  0.320. Six is the true number of components of these sources, which is not known in real data.
- **A fixed number may also harm.** With much noise, the same 6 latent variables increased the RMSEP from 0.735 to 0.834. The number is the same
  for all sources, and no search corrects it.
- **The RMSECV of the fusion indicated the best option.** In both tables, the row and extractor with the smallest RMSECV also had the smallest
  RMSEP.

To decide with your own data, compare a few options by the **RMSECV of the fusions**, and never by the error of the test set or by
`improvement_pct`:

```python
options = {
    "PLS, 1 to 10": PLSExtractor(),
    "PLS, 6": PLSExtractor(6),
    "PCR, 1 to 10": PCRExtractor(),
    "PCR, 6": PCRExtractor(6),
}
for label, extractor in options.items():
    tried = MidLevelFusion(extractor=extractor, **settings).run(X_cal, y_cal)
    print(label, tried.n_scores, round(tried.best.metrics.at["cv", "RMSE"], 3))
```

Compare few options: the smallest RMSECV of many attempts is [optimistic](concepts.md#not-nested).

### Common mistakes

| You write | What happens | What to write |
|---|---|---|
| `extractor={"xrf": PLSExtractor((1, 15)), "nir": PLSExtractor(3)}`, or a list | error: a single extractor serves all sources | `PLSExtractor((1, 15))`; each source selects its own number |
| `PCRExtractor(0.95)` | error: a proportion of explained variance is not accepted | `PCRExtractor((1, 10))`, or a fixed number |
| `PLSExtractor(15)` with a source of 12 variables | error: this source accepts at most 12 | a number up to 12, or `PLSExtractor((1, 15))`, which is reduced in that source |
| `extractor=PLSRegression(6, scale=False)` | the 6 is ignored, with a warning, because the tuner optimizes PLS | `PLSExtractor(6)` |
| `extractor=PLSRegression(2, scale=False)` | the 2 is ignored **without a warning**, because it is the default of scikit-learn and cannot be told apart | `PLSExtractor(2)` |
| `extractor=PLSRegression(scale=False)` with `space={"PLSRegression": {"n_components": (1, 15)}}` | the interval applies to the extractor **and** to a final PLS | `PLSExtractor((1, 15))` |
| `extractor=Tuner(...)` | error | `PLSExtractor` or `PCRExtractor` |
| `space={"PCRExtractor": ...}` | error: `space` refers to models | the interval in the extractor itself |
| `model=PLSExtractor()`, `Tuner(PLSExtractor())` | error: it contains settings and is not a model | `PLSRegression(scale=False)` |

## Final model

| `model` | How it uses the scores |
|---|---|
| `LinearRegression()`, the default | one coefficient for each score |
| `PLSRegression(scale=False)` | summarizes scores that carry the same information in different sources |
| `SVR()` | allows curved relations between scores and `y` |
| `RandomForestRegressor()` | creates rules such as "if LV1 of XRF > 2"; does not predict values outside the range of calibration |

`LinearRegression` needs fewer scores than samples. The number of scores is known only after the extractors are optimized. If the
limit is exceeded, a warning is issued, the combination is registered in `result.failures` and the others continue. The same occurs if a final
PLS with a fixed number of latent variables, such as `PLSRegression(5, scale=False)` with `tuner=None`, receives fewer scores than this number.

## The scores are learned again in each fold

PLS uses `y` to find the latent variables. Scores computed once, with all samples, hence already contain information about
the samples that are going to be left out. The cross-validation would then be optimistic.

This library fits the extractor of each source **again within each fold**, only with the training samples of that fold, keeping
the number of scores. The same applies to a PCA, whose components depend on the samples, although not on `y`. After the validation, the final
model uses the extractors fitted to all calibration samples. The next table shows the difference. The target consists of **random numbers**, without any
relation to the data. A correct validation has to find an R2 close to zero or negative. The sources have 300 variables and
80 samples, and the experiment was repeated with eight datasets.

<!-- table: mid_random -->

| The scores are learned | Mean R2 | Smallest | Largest |
| --- | --- | --- | --- |
| once, with all samples (incorrect) | 0.45 | 0.03 | 0.96 |
| again within each fold (this library) | -0.05 | -0.19 | 0.11 |

<!-- end of table -->

### What happens to the samples left out

**They do not take part in the calculation of the latent variables or principal components, but they are projected on them.** Without their
scores, the final model could not predict them. With 100 calibration samples and 5 folds, this is what happens in each fold:

| Step | 80 training samples | 20 held-out samples |
|---|---|---|
| calculate the latent variables or principal components of each source | take part | **do not take part** |
| obtain the scores (`transform`) | yes | **yes, on the latent variables of the 80 samples** |
| calculate the means and deviations of `AutoScaler`, in the matrix of scores | take part | do not take part; those of the 80 samples are applied |
| fit the final model | take part | do not take part |
| receive the prediction used in the RMSECV | no | yes |

The next fold starts from the beginning: other 80 samples, other latent variables and other means.

**Example of a projection.** A source has two channels. In the 80 training samples, their means are 2 and 4, and the weights of LV1 are 0.6 and
0.8. A held-out sample with the values 3 and 6 receives the score (3 − 2) × 0.6 + (6 − 4) × 0.8 = **2.2**. The means and the weights do not
change because of it.

The complete routine may be written with scikit-learn. With the data of the first example of this page, it gives the same RMSECV as the library:

```python
import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

folds = KFold(5, shuffle=True, random_state=0)
fusion = MidLevelFusion(cv=folds, **settings).run(X_cal, y_cal)

y, held_out = y_cal.to_numpy(), np.empty(len(y_cal))
for train, left_out in folds.split(y):
    training_scores, projected_scores = [], []
    for name, n_scores in fusion.n_scores.items():
        table = X_cal[name].to_numpy()
        pls = PLSRegression(n_scores, scale=False).fit(table[train], y[train])   # only the 80 samples
        training_scores.append(pls.transform(table[train]))
        projected_scores.append(pls.transform(table[left_out]))                  # the 20 samples are projected
    scaler = StandardScaler().fit(np.hstack(training_scores))
    final = LinearRegression().fit(scaler.transform(np.hstack(training_scores)), y[train])
    held_out[left_out] = final.predict(scaler.transform(np.hstack(projected_scores)))

print(np.sqrt(np.mean((held_out - y) ** 2)))                      # 0.954
print(fusion["xrf", "nir"].metrics.at["cv", "RMSE"])              # 0.954
```

**After the cross-validation,** the extractors are fitted once more, with all 100 calibration samples, and the final model is fitted to their scores.
The test set and new samples are projected on these latent variables. The preprocessing
[follows the same routine](preprocessing.md#in-cross-validation-and-in-the-final-model).

### Number of scores

The number of latent variables itself was chosen with all calibration samples, and is the same in all folds. As in any cross-validation that is not
nested, the RMSECV of the selected number is slightly optimistic. The unbiased estimate is that of the
[test set](concepts.md#not-nested).

## Why there is no `oof` at this level

The high level offers the option [`oof`](high_level_fusion.md#held-out-predictions-step-by-step), in which the final model
is trained with held-out values. It would not be suitable for scores.

Predictions of different folds measure the same quantity, `y`, and may be placed in the same column. **Scores do not.** Each
fold has its own PLS, with its own axes: the second latent variable of one fold is not the second one of another. A column
with held-out scores would mix different quantities, and the final model would then receive new data on yet another set of
axes.

The table shows the median correlation between the scores of a PLS fitted to all samples and the held-out scores of the same
samples, in eight synthetic datasets:

<!-- table: mid_axes -->

| LV1 | LV2 | LV3 | LV4 | LV5 | LV6 |
| --- | --- | --- | --- | --- | --- |
| 0.99 | 0.81 | 0.55 | 0.33 | 0.35 | 0.14 |

<!-- end of table -->

The first latent variable is almost the same in all folds. From the second onwards, the meaning of the column changes
progressively.

The protection that the mid level needs is another one, described in the previous section: the scores are learned again
within each fold when the error is measured.

## Preprocessing

| Argument | Where it acts |
|---|---|
| `preprocessing` | on each source, before the extractor |
| `preprocessing` of the extractor | on the same source, after the previous one |
| `fused_preprocessing` | on the scores |

The default extractor centers the data by itself, but does not scale them. Unlike what occurs at the low level, a scaling step such as
`PoissonScaler` is preserved, because it acts before the scores are computed. This also applies to `PCRExtractor`, in which the variables with
the largest variance determine the components: use `AutoScaler()` if the variables have different units. With `PLSExtractor(scale=True)`, which
[autoscales the variables](models.md#plsregression-autoscales-the-variables), it would be canceled, with a warning.

```python
from auto_datafusion import AutoScaler, PoissonScaler, SNV

fusion = MidLevelFusion(
    extractor=PCRExtractor(),
    preprocessing={"xrf": PoissonScaler(), "nir": [SNV(), AutoScaler()]},     # different steps in each source
    **settings,
)
print(fusion.run(X_cal, y_cal).n_scores)
```

The steps of the extractor, as in `PLSExtractor(preprocessing=AutoScaler())`, are the same for all sources and are executed after those of
the fusion. What differs between the sources belongs to `preprocessing`.

**Steps of the scores.** The default `AutoScaler()` treats each score by itself. For steps that combine scores,
[`fused_per_source`](fusion.md#fused_per_source-each-source-or-all-columns-together) states whether they are executed in the scores of each source,
which is the default, or in all of them together:

```python
from sklearn.decomposition import PCA

each_source = MidLevelFusion(extractor=PLSExtractor(4), fused_preprocessing=PCA(2), **settings)
all_scores = MidLevelFusion(extractor=PLSExtractor(4), fused_preprocessing=PCA(2), fused_per_source=False, **settings)
print(each_source.run(X_cal, y_cal).best.model.features["column"].tolist())      # xrf:1, xrf:2, nir:1, nir:2
print(all_scores.run(X_cal, y_cal).best.model.features["column"].tolist())       # fused:1, fused:2
```

- `FrobeniusScaler()` gives all sources the same total variance, whatever their numbers of scores. The scores of a source keep their
  proportions, so that the first ones weigh more. This matters for a final PLS or SVM, but not for `LinearRegression`, which compensates for any
  change of scale. It is not better than `AutoScaler()` in general: compare both by the RMSECV.
- A step that needs several columns, such as `PCA(3)` or a filter, fails if a source has fewer scores. The number of scores is known only after
  the extractors are optimized. If it is too small, the combination is registered in `result.failures`. A fixed number, as above, avoids this.

## Interpretation

```python
from auto_datafusion import vip_scores

model = result["xrf", "nir"].model

table = model.features.assign(coefficient=model.estimator_.coef_)
print(table)                                                      # one coefficient per latent variable

loadings = model.source_models_["xrf"].estimator_.x_loadings_     # 60 channels x latent variables
vip = vip_scores(model.source_models_["xrf"])                     # relevant channels of XRF
```

`vip_scores` applies only to PLS. With `PCRExtractor`, the PCA of each source contains the loadings and the variance of each component:

```python
pca = components["xrf"].model.estimator_.pca_

print(pca.explained_variance_ratio_)        # proportion of the variance of XRF in each component
print(pca.components_.shape)                # loadings: components x 60 channels
```

A component with a small proportion of the variance is not necessarily irrelevant: its importance to `y` is given by the coefficients of the
final model.

With `RandomForestRegressor` as the final model, use `model.estimator_.feature_importances_` instead of the coefficients. To
obtain the contribution of each original channel to the final prediction, use [SHAP with `join`](fusion.md#join-and-shap).

## Other extractors

Any regressor with the method `transform` may be given in `extractor`, and is also used for all sources. It follows the tuner, through the entry of
its class in `space`. This example retains curved relations between the variables, with a kernel PCA:

```python
from auto_datafusion import Regressor, Tuner
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.decomposition import KernelPCA
from sklearn.linear_model import LinearRegression


class KernelPCR(RegressorMixin, BaseEstimator):
    """Regression between the scores of a kernel PCA and the target."""

    def __init__(self, n_components=2):
        self.n_components = n_components

    def fit(self, X, y):
        self.pca_ = KernelPCA(self.n_components, kernel="rbf").fit(X)
        self.regression_ = LinearRegression().fit(self.pca_.transform(X), y)
        return self

    def transform(self, X):
        return self.pca_.transform(X)

    def predict(self, X):
        return self.regression_.predict(self.transform(X))


extractor = Regressor(KernelPCR(), AutoScaler())
tuner = Tuner(space={"KernelPCR": {"n_components": [2, 4, 6, 8, 10]}})
print(MidLevelFusion(extractor=extractor, tuner=tuner, **settings).run(X_cal, y_cal).n_scores)
```

The [profile of a model](models.md#profile-of-a-model) makes the entry in `space` unnecessary.
