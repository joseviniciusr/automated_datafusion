# Data fusion

Several techniques often describe the same samples. Data fusion uses them together. The classes described here
evaluate all combinations of sources automatically and always compare them with each source alone.

**On this page:** [the three levels](#the-three-levels) · [a first example](#a-first-example) ·
[what `run` does](#what-run-does) · [arguments](#arguments) · [when nothing is given](#when-nothing-is-given) ·
[optimization](#optimization) · [verifications](#verifications-before-training) · [results](#results) ·
[new data](#new-data) · [interpretation](#interpretation) · [comparing levels](#comparing-levels) ·
[time](#time) · [references](#references)

## The three levels

This repository adopts the following description, whose terminology is reviewed by
[Borràs et al. (2015)](#references):

- **Low level:** the data of all techniques are concatenated and used by a single model.
- **Mid level:** the relevant features of each technique are extracted and used by a single model.
- **High level:** one individual model is built for each technique, and their predictions are the explanatory
  variables of a final model.

Three choices are specific to this library. Low-level fusion is always a concatenation; the outer product, which is
also found in the literature, is not implemented. The features of the mid level are the scores of a PLS model with the
best number of latent variables. At the high level, the default final model is a multiple linear regression (MLR) with
an intercept and unrestricted weights, the method recommended by
[Granger and Ramanathan (1984)](#references) to combine forecasts.

As an example, consider 100 samples measured by XRF, with 700 channels, and by NIR, with 300:

| | Low level | Mid level | High level |
|---|---|---|---|
| Class | `LowLevelFusion` | `MidLevelFusion` | `HighLevelFusion` |
| Each source delivers | its variables: 700 and 300 | its scores, e.g. 5 and 3 | its prediction of `y` |
| Fused matrix | 100 × 1000 | 100 × 8 | 100 × 2 |
| Default final model | PLS | MLR: 8 coefficients and an intercept | MLR: 2 weights and an intercept |
| Optimized before the fusion | nothing; the sources alone are only a reference | the PLS of each source | the model of each source |
| Details | [low level](low_level_fusion.md) | [mid level](mid_level_fusion.md) | [high level](high_level_fusion.md) |

Only the second of the following four parts changes from one level to another:

```text
X (dictionary) -> [1] preprocessing of each source         preprocessing
               -> [2] what each source delivers            low: variables | mid: scores | high: predictions
               -> [3] preprocessing of the fused matrix    fused_preprocessing, fused_per_source
               -> [4] final model                          model
```

### Which level to use

No level is always the best. The recommended procedure is to run the three with the default settings and
[compare them](#comparing-levels).

| Level | Advantage | Limitation |
|---|---|---|
| Low | the model has access to every variable and to relations between techniques | many variables for few samples; sensitive to the [scale of the sources](low_level_fusion.md#scale-of-the-sources) |
| Mid | few columns, without most of the noise | information that is useful only together with another source may be lost in the extraction |
| High | each source may have its own type of model, and the weights are easy to interpret | each source has to predict `y`, at least partially, on its own |

## A first example

The data are given as a **dictionary** with one matrix per source. Its keys are the names of the sources.

```python
from auto_datafusion import LowLevelFusion, SourceSpec, make_multisource_regression

# Synthetic data: the same 130 samples measured by three techniques.
data = make_multisource_regression(
    n_samples=130,
    sources=[
        SourceSpec("xrf", n_features=60, kind="counts"),
        SourceSpec("nir", n_features=40),
        SourceSpec("vis", n_features=20),
    ],
    random_state=0,
)
X_cal = {name: table[:100] for name, table in data.X.items()}     # {"xrf": 100 x 60, "nir": ..., "vis": ...}
X_test = {name: table[100:] for name, table in data.X.items()}
y = data.y.rename("clay")                                         # the name identifies the target in all tables
y_cal, y_test = y[:100], y[100:]

result = LowLevelFusion(random_state=0).run(X_cal, y_cal, X_test, y_test)

print(result)                              # summary and ranking of all models
print(result.best_combination)             # sources of the best fusion
print(result["xrf", "nir"].metrics)        # figures of merit of one fusion
y_new = result.predict(X_test)             # predictions of the best fusion
```

The summary contains one row per model, from the smallest to the largest error of cross-validation (`RMSE_cv`):

<!-- table: summary -->

```text
LowLevelFusion | 3 sources | 100 calibration and 30 test samples | target: clay
  Final model: PLSRegression | fused preprocessing: AutoScaler()
  Cross-validation: 5 folds, seed 0
  Best fusion: xrf+nir+vis | RMSE_cv 0.9941
  55.3 % below the best single source (xrf)

      combination    kind          model  improvement_pct  RMSE_cal  RMSE_cv  R2_cv  RMSE_pred  R2_pred
rank
1     xrf+nir+vis  fusion  PLSRegression             55.3    0.4638   0.9941 0.8778      1.109   0.7506
2         xrf+nir  fusion  PLSRegression            19.42     1.399    1.792 0.6027      1.346    0.633
3         xrf+vis  fusion  PLSRegression            13.43     1.657    1.925 0.5415      1.616   0.4705
4         nir+vis  fusion  PLSRegression            8.038     1.802    2.045 0.4826      1.686   0.4243
5             xrf  source  PLSRegression                0     1.908    2.224 0.3882       1.84   0.3137
6             vis  source  PLSRegression            -9.68     2.306    2.439  0.264      2.295 -0.06719
7             nir  source  PLSRegression           -11.81     2.394    2.487 0.2352      2.108  0.09981
```

<!-- end of table -->

The rows of the kind `source` are the sources on their own. In these data, joining the three sources reduces the error by
more than half in relation to the best of them, and the test set (`RMSE_pred`) confirms the gain. The columns are explained
in [Results](#results).

With your own data, read each technique with pandas and build `{"xrf": X1, "nir": X2}`. Row *i* must be the same sample
in all sources and in `y`. If the tables have an index, it must be the same in all of them.

## What `run` does

1. **Verifies everything.** If there is any mistake, no model is trained.
2. **Reports the work:** number of combinations, of optimizations, the seed and the
   [preprocessing steps](preprocessing.md#messages-about-the-steps), in the order of execution.
3. **Creates the folds once.** Sources and combinations use the same ones, which makes the comparison fair.
4. **Sources:** the model of each source is optimized and trained, only once.
5. **Combinations:** each fusion is assembled and trained, reusing what was obtained in step 4.
6. **Gathers the results** in a [`FusionResult`](#results).

These are the messages of the example above:

<!-- table: messages -->

```text
[LowLevelFusion] 3 sources | 100 calibration and 30 test samples | 5 folds | seed 0
[LowLevelFusion] All checks passed
[LowLevelFusion] 4 combinations | optimizations: 3 (sources) + 4 (combinations) = 7
[LowLevelFusion] Preprocessing, in order of execution
[LowLevelFusion]   1. Each source, before the variables are joined
[LowLevelFusion]      xrf, nir, vis: none
[LowLevelFusion]   2. Fused matrix, or each source on its own, before the final model
[LowLevelFusion]      AutoScaler() [fused_preprocessing] -> PLSRegression
[LowLevelFusion] PLSRegression: optimized: n_components | fixed: scale=False
[LowLevelFusion] Source 1/3 xrf: PLSRegression(n_components=1, scale=False) | RMSECV 2.224 | RMSEP 1.84 | 0.5s
[LowLevelFusion] Source 2/3 nir: PLSRegression(n_components=1, scale=False) | RMSECV 2.487 | RMSEP 2.108 | 0.4s
[LowLevelFusion] Source 3/3 vis: PLSRegression(n_components=2, scale=False) | RMSECV 2.439 | RMSEP 2.295 | 0.3s
[LowLevelFusion] Combination 1/4 xrf+nir: PLSRegression(n_components=2, scale=False) | RMSECV 1.792 | RMSEP 1.346 | 0.6s
[LowLevelFusion] Combination 2/4 xrf+vis: PLSRegression(n_components=1, scale=False) | RMSECV 1.925 | RMSEP 1.616 | 0.5s
[LowLevelFusion] Combination 3/4 nir+vis: PLSRegression(n_components=3, scale=False) | RMSECV 2.045 | RMSEP 1.686 | 0.5s
[LowLevelFusion] Combination 4/4 xrf+nir+vis: PLSRegression(n_components=6, scale=False) | RMSECV 0.9941 | RMSEP 1.109 | 0.6s
[LowLevelFusion] Best fusion: xrf+nir+vis | RMSECV 0.9941 | done in 4.4s
```

<!-- end of table -->

The best fusion is the one with the smallest cross-validation error. **The test set never takes part in any choice.**
Its errors are only reported, so that the performance with new samples can be judged.

## Arguments

### General rule

| You write | Effect |
|---|---|
| nothing | the recommended default is used |
| `None` or `False` | the part is turned off, if it can be |
| `None` in something indispensable, such as `model=None` | error that shows the default |

### Defaults

| Argument | `LowLevelFusion` | `MidLevelFusion` | `HighLevelFusion` | If `None` | If `False` |
|---|---|---|---|---|---|
| `model` | `PLSRegression(scale=False)` | `LinearRegression()` | `LinearRegression()` | error | error |
| `extractor` | | `PLSExtractor()` | | error | error |
| `source_models` | | | `PLSRegression(scale=False)` | error | error |
| `preprocessing` | `None` | `None` | `None` | no steps | no steps |
| `fused_preprocessing` | `AutoScaler()` | `AutoScaler()` | `AutoScaler()` | no steps | no steps |
| `fused_per_source` | `True` | `True` | `True` | error | the steps are applied to all columns together |
| `oof` | | | `True` | error | predictions of samples already seen |
| `tuner` | `Tuner()` | `Tuner()` | `Tuner()` | no optimization | no optimization |
| `combinations` | `'all'` | `'all'` | `'all'` | error | error |
| `cv` | `5` | `5` | `5` | error | error |
| `random_state` | `None` | `None` | `None` | a seed is drawn and recorded | error |
| `n_jobs` | `1` | `1` | `1` | the same as `1` | error |
| `verbose` | `1` | `1` | `1` | error | error |

### `model`: the final model

The model fitted to the fused matrix. `PLSRegression`, `SVR`, `RandomForestRegressor` and `LinearRegression` are the main options, and
[any other regressor](models.md#other-models) is accepted.

- It is always **one** model. To compare two final models, run two fusions.
- Values that are not optimized, such as `RandomForestRegressor(n_estimators=300)`, are respected.
- Values that the tuner optimizes, such as `C`, are ignored, and those that `space` fixes are replaced. A warning states the
  argument, the value and how to keep it. What is optimized is stated in [`space`](#search-space-of-several-models).
- It is given without `Regressor`, e.g. `SVR()`: its preprocessing is `fused_preprocessing`.
- **`PLSRegression()` autoscales the columns**, which is the default of scikit-learn, and hence cancels `FrobeniusScaler()`, for example. Use
  `PLSRegression(scale=False)`, as the default model does ([details](models.md#plsregression-autoscales-the-variables)).
- `LinearRegression` needs fewer columns than samples, which is unusual at the low level.

### `preprocessing`: steps of each source

| Form | Effect |
|---|---|
| omitted | no steps |
| `SNV()` or `[SNV(), MeanCenter()]` | the same steps for all sources, in the order of the list |
| `{"xrf": PoissonScaler(), "nir": [SNV(), MeanCenter()]}` | the steps of each source; a source that is absent has none |

At the mid and high levels, the models of the sources receive **unscaled** data if nothing is given. PLS works in this
way, but SVM usually needs a scaling step (see [how each model reacts to scaling](models.md#effect-of-scaling)).

### `fused_preprocessing`: steps of the fused matrix

| Form | Effect |
|---|---|
| omitted | `AutoScaler()`: each column with mean 0 and standard deviation 1 |
| `FrobeniusScaler()` | each **source** with total variance 1, preserving the differences between its channels |
| `MinMaxScaler()`, any other transformer or a list | the steps are executed in the order of the list |
| `None` or `False` | the matrix is used as it is; nothing is stored or applied to new data |
| a dictionary | error: only `preprocessing` accepts different steps for each source |

The page about the [low level](low_level_fusion.md#scale-of-the-sources) compares these options.

### `fused_per_source`: each source, or all columns together

The list of `fused_preprocessing` is the same for all sources. This argument states where it is executed:

| Value | Effect |
|---|---|
| `True`, the default | **each source** goes through the whole list by itself, and the results are placed side by side |
| `False` | the list is applied to **all columns together**, as if they belonged to a single source |

Suppose that the total variance of XRF is 900 and that of NIR is 100. With `FrobeniusScaler()`, the variances become:

| `fused_per_source` | XRF | NIR | Share of each source |
|---|---|---|---|
| `True` | 900 / 900 = 1 | 100 / 100 = 1 | 50 % and 50 % |
| `False` | 900 / 1000 = 0.9 | 100 / 1000 = 0.1 | 90 % and 10 %, as before |

**When it matters.** Steps that use only the values of each column give the same result in both cases. Nothing changes for those who use the
default `AutoScaler()`.

| Steps | Does the value of `fused_per_source` change the result? |
|---|---|
| `AutoScaler`, `MeanCenter`, `ParetoScaler`, `PoissonScaler`, `MinMaxScaler` | no |
| `FrobeniusScaler` | yes: only `True` balances the sources. With `False`, a warning is issued |
| `SNV`, `MSC` | yes: with `False`, one mean, deviation or regression is calculated for the channels of all sources |
| `SavitzkyGolay` and other filters | yes: with `False`, the last channels of one source are mixed with the first ones of the next |
| PCA, selection of variables | yes: with `True`, the number of columns applies to **each** source. With `False`, all sources compete for them |

**Which one to use.** `True` suits filters, scatter corrections and the balance between the sources. To reduce or select columns, both are
reasonable: `True` ensures that every source is represented, and `False` may be better if one of them is useless
([comparison](low_level_fusion.md#steps-that-combine-columns)). At the high level, each source has a single column, and
[steps that need several columns require `False`](high_level_fusion.md#preprocessing-of-the-predictions).

```python
from auto_datafusion import FrobeniusScaler

settings = {"fused_preprocessing": FrobeniusScaler(), "combinations": [("xrf", "nir", "vis")], "random_state": 0, "verbose": 0}
each_source = LowLevelFusion(**settings).run(X_cal, y_cal)
all_columns = LowLevelFusion(fused_per_source=False, **settings).run(X_cal, y_cal)          # causes a warning
print(all_columns.ranking[["combination", "fused_preprocessing", "fused_per_source", "RMSE_cv"]])
```

- The argument is given **by its name**. `LowLevelFusion(model, None, None, None, "all", 5, 0, 1, 0, False)` is an error, because a `False`
  without a name says nothing to the reader.
- In both cases, everything is learned again within each fold, only from the training samples.
- The [messages](preprocessing.md#messages-about-the-steps) before the training state `(each source separately)` or `(all columns together)` for
  the steps in which it matters. The value is also registered in the ranking and in `metadata`.
- To execute some steps in each source and others in all columns, see
  [Steps that combine columns](low_level_fusion.md#steps-that-combine-columns).

### `extractor`: origin of the scores (mid level)

What summarizes each source in a few columns. It is an analysis of its own, which may have settings different from those of the other
models. `PLSExtractor` and `PCRExtractor` state them, and **what they declare prevails over the `tuner`**. A single extractor serves all sources,
and each source selects its own number of scores.

| You write | Extractor |
|---|---|
| nothing, or `PLSExtractor()` | PLS with 1 to 10 latent variables, selected by RMSECV with 5 folds, unless `tuner` or `cv` of the fusion state otherwise |
| `PLSExtractor((1, 15))` | the same, with 1 to 15 latent variables; the other models are not affected |
| `PLSExtractor(4)` | always 4 latent variables |
| `PCRExtractor()`, `PCRExtractor((1, 15))` or `PCRExtractor(4)` | the same options, with [principal components](mid_level_fusion.md#pls-or-pcr) instead of latent variables |
| `PLSRegression(scale=False)` | the same as `PLSExtractor()`: it follows the `tuner` |
| [another model](mid_level_fusion.md#other-extractors) with the method `transform` | follows the `tuner` |
| a list or a dictionary | error |

The page about the mid level explains [the extractor](mid_level_fusion.md#the-extractor) in detail: what each setting affects, all
combinations of `extractor` and `tuner`, and how to choose between PLS and PCR and the number of scores.

### `source_models`: which model predicts `y` from each source (high level)

| Form | What is trained | What takes part in the fusion |
|---|---|---|
| `SVR()` | one SVM per source, each with its own hyperparameters | the SVMs |
| `{"xrf": PLSRegression(scale=False), "nir": SVR()}` | the model indicated for each source; **all** sources must be present | the models indicated |
| `[PLSRegression(scale=False), SVR(), RandomForestRegressor()]` | the three models in **each** source | in each source, the one with the smallest RMSECV |

These models may have steps of their own, such as `Regressor(SVR(), AutoScaler())`, which are executed after those of the source. In a
list, the SVM can hence be autoscaled without imposing the same on the other candidates. If the same step is written in both places, it is
executed twice, and a [warning](preprocessing.md#warnings) says so. The
[page about the high level](high_level_fusion.md#the-three-forms-of-source_models) compares the three forms.

### `oof`: predictions used to train the final model (high level)

With `True`, the final model learns from predictions of samples that the individual models **have not seen**
(*out-of-fold*). With `False`, it learns from predictions of samples already seen, and may trust the wrong source. The
[complete explanation](high_level_fusion.md#held-out-predictions-step-by-step) includes a numerical example.

### `tuner`: how to optimize

A `Tuner` **without a model**, which serves the whole fusion, except for what the [extractor](#extractor-origin-of-the-scores-mid-level)
of the mid level declares. It is explained [below](#optimization).

### `combinations`: what to fuse

- `"all"`: all combinations of 2 or more sources. There are 4 for 3 sources, 11 for 4 and 26 for 5. A warning is issued
  above 100.
- `[("xrf", "nir"), ("xrf", "nir", "vis")]`: only these. The names are the keys of the dictionary, and their order is
  irrelevant.

Each source is always evaluated on its own as well. Unknown names, repeated combinations, combinations with a single
source and empty lists are errors.

With many sources, the list may be written by `itertools`, of the standard library of Python. For five sources:

| Question | `combinations` | Number |
|---|---|---|
| Which combination is the best? | `"all"` | 26 |
| Which of those that interest me is the best? | `[("nir", "vis"), ("xrf", "nir", "vis")]` | 2 |
| How much does each source add? | all sources, and all except one | 6 |
| Which is the best with at most 3 sources, one of them `xrf`? | a list with a condition | 10 |

```python
import itertools

names = ["xrf", "nir", "vis", "mir", "gamma"]

all_except_one = [tuple(names), *itertools.combinations(names, 4)]
up_to_3_with_xrf = [
    chosen
    for size in (2, 3)
    for chosen in itertools.combinations(names, size)
    if "xrf" in chosen
]
print(len(all_except_one), len(up_to_3_with_xrf))      # 6 10
```

The notebook about the [refinement of a fusion](../examples/03_fusion_refinement.ipynb) uses these lists to choose the sensors.

### `cv`, `random_state`, `n_jobs` and `verbose`

- **`cv`:** number of folds, or a scikit-learn splitter that leaves each sample out exactly once. If the samples were
  measured more than once, read [Replicates](concepts.md#replicates).
- **`random_state`:** seed of the folds, of the searches and of the models that use random numbers. If it is omitted, each
  execution draws another seed and stores it in `result.metadata["random_state"]`, so that the result can be
  [reproduced](concepts.md#reproducibility).
- **`n_jobs`:** number of threads used **within** each optimization; `-1` uses all cores. The result does not change.
- **`verbose`:** `0` is silent, `1` reports the steps and the progress, and `2` also reports each candidate of the searches.

### Arguments of `run`

| Argument | If omitted |
|---|---|
| `X_cal`, `y_cal` | required; `X_cal` is a dictionary with at least 2 sources |
| `X_test` | the set `pred` does not exist |
| `y_test` | the test set is predicted, without figures of merit |
| `ddof` | `1`, as in `fit_report`; it affects only RPD and similar figures |

`run` never changes the data nor the objects that it receives, and the same fusion object may be used again with other
data.

## When nothing is given

`LowLevelFusion().run(X, y)` is the same as:

```python
from auto_datafusion import AutoScaler, Tuner
from sklearn.cross_decomposition import PLSRegression

LowLevelFusion(
    model=PLSRegression(scale=False),
    preprocessing=None,
    fused_preprocessing=AutoScaler(),
    fused_per_source=True,
    tuner=Tuner(),
    combinations="all",
    cv=5,
    random_state=None,
    n_jobs=1,
    verbose=1,
)
```

| Call | What is executed |
|---|---|
| `LowLevelFusion()` | the variables are concatenated and autoscaled; each combination receives a PLS, for which 1 to 10 latent variables are tried |
| `MidLevelFusion()` | one PLS per source, for which 1 to 10 latent variables are tried; the scores are autoscaled and receive an MLR |
| `HighLevelFusion()` | one PLS per source, for which 1 to 10 latent variables are tried; the held-out predictions are autoscaled and receive an MLR |

`Tuner()` stands for a random search, with 60 candidates for SVM and 30 for RF, the RMSECV as criterion and
[default intervals proportional to the data](tuning.md#intervals-proportional-to-the-data). In the three calls above the
random search is not needed, as only PLS and MLR are present. It takes place as soon as SVM or RF is chosen.

## Optimization

Three arguments are easily confused:

| Argument | Question it answers | Accepts |
|---|---|---|
| `source_models` (or `extractor`) | **Which** model describes **each source**? | one model, a dictionary or, for `source_models`, a list |
| `model` | **Which** model **joins** the sources? | one model |
| `tuner` | **How** are their hyperparameters found? | `Tuner(...)` or `None` |

There is only one tuner. **Its settings are shared; the optimizations are not.** A separate copy is used for each model,
so that each model ends up with its own hyperparameters:

| `tuner` | SVM and RF | PLS | MLR |
|---|---|---|---|
| `Tuner()`, the default | random search | exhaustive, 1 to 10 latent variables | nothing |
| `Tuner(search=GeneticSearch())` | genetic algorithm | exhaustive, 1 to 10 latent variables | nothing |
| `Tuner(search=GridSearch())` | [default grid](tuning.md#default-grid) | exhaustive, 1 to 10 latent variables | nothing |
| `None` or `False` | values of the constructor | number of the constructor | values of the constructor |

The options of MLR are optimized only if [`space`](tuning.md#any-other-hyperparameter) contains them. The strategy is then that
of SVM and RF. [Any other model](models.md#other-models) follows the same rule, because the package has no default intervals for it. If neither
`space` nor its constructor contains anything, a warning states that its default values are going to be used.

### Worked cases

The four cases use two sources and a very small genetic search, only to be fast. A `ConvergenceWarning` may appear for some
candidates of the SVM. Its meaning is explained in [Models](models.md#svm).

```python
from auto_datafusion import GeneticSearch, HighLevelFusion, Regressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR

two = {name: X_cal[name] for name in ("xrf", "nir")}
models = {"xrf": Regressor(SVR(), AutoScaler()), "nir": PLSRegression(scale=False)}
genetic = Tuner(search=GeneticSearch(population_size=6, generations=2))
settings = {"random_state": 0, "verbose": 0}
```

**Case A: SVM for XRF, PLS for NIR, RF as the final model, genetic search.**

```python
case_a = HighLevelFusion(RandomForestRegressor(), source_models=models, tuner=genetic, **settings).run(two, y_cal)

print(case_a["xrf"].best_params)           # C, epsilon, gamma and kernel
print(case_a["nir"].best_params)           # n_components
print(case_a["xrf", "nir"].best_params)    # max_features, min_samples_leaf and max_depth
print(case_a.metadata["n_optimizations"])  # {'sources': 2, 'combinations': 1}
```

1. **SVM of XRF:** the genetic algorithm looks for `C`, `epsilon`, `gamma` and `kernel`.
2. **PLS of NIR:** 1 to 10 latent variables are tried. The genetic algorithm does not apply, because all values are tried.
3. **Final RF:** the genetic algorithm looks for its hyperparameters, using the two columns of predictions.

These are three independent optimizations with a single configuration. **Three fitted models remain:** one SVM, one PLS
and one RF. For a new sample, the first two predict `y` and the RF combines their predictions.

**Case B: the same, with MLR as the final model.** Step 3 becomes a single fit, because MLR optimizes nothing by default.
One SVM, one PLS and one MLR remain.

```python
case_b = HighLevelFusion(model=LinearRegression(), source_models=models, tuner=genetic, **settings).run(two, y_cal)

print(case_b.metadata["n_optimizations"])  # {'sources': 2, 'combinations': 0}
print(case_b.weights)                      # intercept and weight of each source
```

The options of MLR are optimized if `space` has an entry for it. Here, the tuner decides whether negative weights are allowed. As
the entry of PLS is absent, its default space is used:

```python
space = {"LinearRegression": {"positive": [True, False]}}
signs = HighLevelFusion(tuner=Tuner(space=space), **settings).run(two, y_cal)

print(signs["xrf", "nir"].best_params)     # {'positive': ...}
print(signs.metadata["n_optimizations"])   # {'sources': 2, 'combinations': 1}
```

[Any other hyperparameter](tuning.md#any-other-hyperparameter) of the models may be written in the same way.

**Case C: a list of candidates.** Both models are optimized in both sources, which gives 4 optimizations. Each source
keeps the candidate with the smallest RMSECV, and only these take part in the fusion.

```python
candidates = [PLSRegression(scale=False), Regressor(SVR(), AutoScaler())]
case_c = HighLevelFusion(source_models=candidates, tuner=genetic, **settings).run(two, y_cal)

print(case_c.source_selection[["source", "model", "RMSE_cv", "selected"]])    # 4 rows, 2 of them selected
```

**Case D: only some models are optimized.** An empty entry in `space` turns the search off for that model, which then uses the
values of its constructor. Here, only the PLS is optimized:

```python
fixed = {"xrf": Regressor(SVR(C=20, epsilon=0.2), AutoScaler()), "nir": PLSRegression(scale=False)}
only_pls = Tuner(space={"SVR": {}, "RandomForestRegressor": {}})
case_d = HighLevelFusion(RandomForestRegressor(), source_models=fixed, tuner=only_pls, **settings).run(two, y_cal)

print(case_d["xrf"].best_params)               # {}: nothing was optimized
print(case_d["xrf"].metadata["parameters"])    # C=20, epsilon=0.2 and all other values
print(case_d["nir"].best_params)               # {'n_components': ...}
```

### How each setting spreads

| Setting of the tuner | Reach |
|---|---|
| `search` | SVM and RF, in the sources and in the combinations, with all its options |
| `criterion` | everything that is chosen by cross-validation: hyperparameters, latent variables, candidate of the list and best combination |
| `space` | **only the model indicated by the name**, wherever it appears |
| `scale_space_to_data` | the default intervals of all models |
| `cv`, `random_state`, `n_jobs`, `verbose` | error: they belong to the fusion class, because they must be the same for all models |

At the mid level, `PLSExtractor` may declare latent variables, criterion and folds of its own. They prevail over the tuner, one by one, and
[apply only to the extractor](mid_level_fusion.md#where-each-setting-comes-from).

The default intervals are computed again in each optimization. `gamma` follows the matrix that reaches the model, while
`C` and `epsilon` follow the standard deviation of `y`.

### Search space of several models

In a fusion, `space` has one entry per model, because `C` has no meaning for PLS:

```python
tuner = Tuner(
    space={
        "SVR": {"C": (0.1, 100, "log"), "epsilon": (0.01, 1, "log")},
        "PLSRegression": {"n_components": (1, 8)},
    }
)
```

[The rule](tuning.md#search-space) is that of an individual model, applied to each class:

| Entry of the model in `space` | What is optimized | Other hyperparameters |
|---|---|---|
| absent | the [default space](tuning.md#default-space) | values of the model |
| `{"C": (0.1, 100, "log")}` | only `C` | values of the model |
| `{"C": 10}` | nothing | `C=10`; the others, values of the model |
| `{}` | nothing | values of the model |

- The notation inside each entry is [the usual one](tuning.md#notation): interval, list of options or fixed value.
- To change one item and keep the others: `{"SVR": {**Regressor(SVR()).default_space(), "kernel": "rbf"}}`.
- An entry applies to that model in all places. If SVM is used in a source and as the final model, both follow it. Values that
  differ from source to source belong to the constructors: with `{}`, `{"xrf": SVR(C=10), "nir": SVR(C=50)}`
  uses 10 and 50. At the mid level, a PLS that extracts the scores is separated from a final PLS with
  [`PLSExtractor`](mid_level_fusion.md#the-extractor). At the high level, there is no equivalent.
- The entry of a model that is not used causes a warning, not an error, so that the same tuner serves the three levels. A name that is
  almost certainly mistyped, such as `"Rigde"` or `"SVM"`, is [an error](tuning.md#one-tuner-for-several-models).
- `Tuner(space={})`, without any entry, is an error, because it does not state what to optimize. Omit `space` to optimize all models,
  use `tuner=None` to optimize none, or give an empty entry to each model that should not be optimized.

Each combination of models, `tuner` and `space`, with its warnings, is listed in
[What happens in each situation](tuning.md#what-happens-in-each-situation).

### Latent variables of PLS

PLS follows the same rule. The only difference is the strategy: whenever PLS is optimized, **all** numbers of latent variables
are tried, whatever the `search` of the tuner, because this is fast and cannot miss the best one.

| `tuner` | Latent variables |
|---|---|
| `Tuner()` | from 1 to 10; a value such as `PLSRegression(4, scale=False)` is ignored, with a warning |
| `Tuner(space={"PLSRegression": {"n_components": (1, 20)}})` | from 1 to 20; a list such as `[2, 4, 6]` is also accepted |
| `Tuner(space={"PLSRegression": {"n_components": 4}})` | 4 in all PLS models, the final one included |
| `Tuner(space={"PLSRegression": {}})` or `None` | the number of each model: 4 with `PLSRegression(4, scale=False)` |

- The extractor of the mid level also follows this table, unless [`PLSExtractor`](mid_level_fusion.md#where-each-setting-comes-from) declares
  its own numbers, e.g. `PLSExtractor((1, 20))` or `PLSExtractor(4)`. The same applies to `PCRExtractor`, whose entry in `space` is `"PCR"`.
- If there are fewer than 10 columns, the default limit decreases by itself, which a message states. A final PLS that joins 2
  predictions tries 1 and 2.
- An interval of your own is reduced in the same way, but with a warning that lists the sources and combinations concerned.
- **A fixed number is never reduced.** If a model receives fewer columns, an error is raised before training. At the mid level, the number of
  scores may be known only after the extractors are trained. If there are too few, the combination is registered in `result.failures`.
- `PLSRegression(scale=False)` without a number and without a search uses 2, the default of the library. A warning states in which argument, for
  example `source_models['xrf']`.
- `GridSearch(one_standard_error=True)` applies to all PLS and PCR models of the fusion ([explanation](tuning.md#one-standard-error-rule)).
- The other parameters of PLS accept a single value, e.g. `{"PLSRegression": {"n_components": (1, 10), "scale": False}}`.

### How many optimizations

Each source is optimized **once** and used in all combinations. For 4 sources, and hence 11 combinations:

| Configuration | Sources | Combinations | Total | What remains |
|---|---|---|---|---|
| Low level with PLS, SVM or RF | 4 | 11 | 15 | 4 individual models, as a reference, and 11 fused models |
| Mid or high level, default (PLS, then MLR) | 4 | 0 | 4 | 4 PLS and 11 MLR |
| Mid level with SVM as the final model | 4 | 11 | 15 | 4 PLS and 11 SVM |
| Mid level with `PLSExtractor((1, 15))` or `PCRExtractor()`, then MLR | 4 | 0 | 4 | 4 PLS or PCR and 11 MLR |
| Mid level with `PLSExtractor(6)` or `PCRExtractor(6)`, then MLR | 0 | 0 | 0 | 4 PLS or PCR without a search and 11 MLR |
| High level, SVM in the sources and at the end | 4 | 11 | 15 | 4 individual SVM and 11 final SVM |
| High level, dictionary, then MLR | 4 | 0 | 4 | the model indicated for each source and 11 MLR |
| High level, list of 3 models, then MLR | 12 | 0 | 12 | the best model of each source and 11 MLR |
| High level, list of 3 models, then SVM | 12 | 11 | 23 | the best model of each source and 11 SVM |

With `tuner=None`, there are no optimizations, except for an interval declared in `PLSExtractor` or `PCRExtractor`. At the mid level, the
number of scores of the extractors is not searched again in the combinations.

An optimization of PLS takes 5 fits, one per fold. The default random search takes 300 for SVM (60 candidates) and 150
for RF (30 candidates).

### Without optimization

| Model | Used with `tuner=None` |
|---|---|
| `PLSRegression(4, scale=False)` | 4 latent variables |
| `PLSRegression(scale=False)` | 2 latent variables, with a warning |
| `SVR()` | `kernel="rbf"`, `C=1`, `epsilon=0.1`, `gamma="scale"`, with a warning about `C` and `epsilon` |
| `SVR(C=10, kernel="linear")` | the values given |
| `RandomForestRegressor()` | 100 trees, all variables in each split, unlimited depth |
| `LinearRegression()` | free coefficients and an intercept |
| list in `source_models` | each candidate with its values; the smallest RMSECV is still selected |
| `PLSExtractor(4)` or `PCRExtractor(4)` in `extractor` | 4 components |
| `PLSExtractor((1, 15))` or `PCRExtractor((1, 15))` in `extractor` | from 1 to 15: what is declared in the extractor does not depend on the tuner |
| `PCRExtractor()` in `extractor` | 2 principal components, with a warning |

**Be careful with SVM.** `C` and `epsilon` are in the unit of `y`, hence the default values suit some units and not
others. This is why a warning is issued if one of them is not given. In the table, only the unit of `y` changes. The values are
the RMSEP divided by the standard deviation of `y`; a value close to 1 is no better than always predicting the mean.

<!-- table: unit -->

| Unit of y | SVM, `tuner=None` | SVM, optimized | RF, `tuner=None` |
| --- | --- | --- | --- |
| multiplied by 0.01 | 1.001 | 0.293 | 0.531 |
| multiplied by 1 | 0.567 | 0.295 | 0.534 |
| multiplied by 100 | 1.024 | 0.295 | 0.534 |

<!-- end of table -->

The minor variations in the last two columns come from rounding and from the tolerance of the algorithm of the SVM. They
have no practical meaning.

The initial messages show the fixed values in use:

```text
[HighLevelFusion] Not optimized (tuner turned off): SVR(kernel=rbf, C=1, epsilon=0.1, gamma=scale)
```

### Where to see each optimization

| Information | Source | Combination |
|---|---|---|
| Selected hyperparameters | `result["xrf"].best_params` | `result["xrf", "nir"].best_params` |
| Candidates that were tried | `result["xrf"].search_history` | `result["xrf", "nir"].search_history` |
| Strategy and reason for stopping | `result["xrf"].metadata` | `result["xrf", "nir"].metadata` |

At the mid level, `result.extractors["xrf"]` has the same attributes and contains the same model. It differs from `result["xrf"]` only if the
extractor has its own `cv`: it then shows the errors in [those folds](mid_level_fusion.md#the-source-on-its-own).

`best_params` contains only what was selected by a search; without optimization, it is empty and `search_history` is `None`. All
values in use, optimized or not, are in `metadata["parameters"]`, and the intervals are in `metadata["space"]`.

## Verifications before training

A fusion may take a long time, so everything that can be verified is verified before the first fit: arguments, data,
test set, preprocessing steps, hyperparameters and intervals. Mistakes that do not depend on each other are reported
together, each with its place, the value received and the correction. This example contains three mistakes:

```python
incomplete = {**X_test, "vis": X_test["vis"].iloc[:, 1:]}               # the first channel of VIS is missing
wrong = HighLevelFusion(
    source_models={"xrf": PLSRegression(scale=False), "nir": PLSRegression(scale=False)},     # none for VIS
    model=PLSRegression(scale=False),
    tuner=Tuner(space={"PLSRegression": {"n_components": (3, 20)}}),     # unsuitable for the final PLS
)
try:
    wrong.run(X_cal, y_cal, incomplete, y_test)
except ValueError as error:
    print(error)
```

<!-- table: mistakes -->

```text
3 problems were found. No model was trained.
  1. X_test['vis']: The feature names should match those that were passed during fit.
     Feature names seen at fit time, yet now missing:
     - vis_01
     The columns must be the same as those of the calibration data, in the same order, e.g. X_new[X_cal.columns].
  2. source_models has no model for the source 'vis'. Add it to the dictionary, or give a single model to be used by
     all sources.
  3. combination xrf+nir: space['PLSRegression']['n_components'] = (3, 20): the model receives 2 columns here and
     accepts at most 2 latent variables. Start the interval at 1, e.g. (1, 20).
```

<!-- end of table -->

The third mistake is a typical one. The interval 3 to 20 suits the spectra, but a final PLS that joins two predictions
has only two columns.

A source whose values are the same in all samples, e.g. because the detector was off or a wrong file was read, is also
refused. Isolated constant channels are accepted.

Some failures can only be known during training. One example is an MLR at the mid level when the selected latent
variables outnumber the samples. The combination is then registered in `result.failures`, with the reason, and the others
continue. A warning states which models are missing, whatever the value of `verbose`, because their absence may change the
conclusions. An error is raised only if all combinations fail.

## Results

`run` returns a `FusionResult`, which contains one [`ModelResult`](results.md) for each source and for each combination:

```text
FusionResult
 |-- metrics, ranking, predictions, best_combination, best, failures, metadata
 |-- source_selection, weights (high level) | n_scores, extractors (mid level)
 |-- result["xrf"]          -> ModelResult of the individual model
 |-- result["xrf", "nir"]   -> ModelResult of the fused model
                                 |-- .model -> FusedModel
```

### `FusionResult`

| Attribute | Content |
|---|---|
| `ranking` | one row per model, from the smallest to the largest RMSECV: [identification, settings](#columns-of-the-ranking) and **all** figures of merit of the three sets (`RMSE_cv`, `R2_pred`, ...) |
| `metrics` | one row per model and set (`cal`, `cv`, `pred`): `target`, `kind`, `level`, `combination`, `model` and all [figures of merit](metrics.md) |
| `predictions` | one row per prediction: the same identification and the [columns of `ModelResult`](results.md#predictions) |
| `best_combination`, `best` | sources of the best fusion and its `ModelResult` |
| `sources`, `fusions` | dictionaries with the `ModelResult` of each source and of each combination |
| `failures` | models that could not be trained: `target`, `level`, `combination`, `model`, `stage`, `error`, `message`; empty if there are none |
| `metadata` | target, level, all arguments, preprocessing, folds, seed, number of optimizations, versions and time |
| `source_selection` | high level: one row per source and candidate, with figures of merit, hyperparameters and `selected` |
| `weights` | high level with MLR: intercept and weight of each source, one row per combination |
| `n_scores` | mid level: number of scores of each source |
| `extractors` | mid level: dictionary with the `ModelResult` of the extractor of each source, with the numbers of scores that were tried |

- **`improvement_pct`** is the percentage by which the RMSECV is smaller than that of the best single source, whose name is in
  `reference_source`. A negative value means that the fusion was not worthwhile. If no fusion is better than the best source, the
  printed summary says so. The reference belongs to the same execution, so that the value tells whether it is worth joining the sources **with
  these settings**. To compare two executions, such as two extractors, use the RMSECV of the fusions
  ([explanation](mid_level_fusion.md#the-source-on-its-own)).
- **The sources on their own**, with which the fusions are compared, are evaluated in the way of each level:

  | Level | Model of `result["xrf"]` |
  |---|---|
  | Low | the same final model and steps as the fusions, `fused_preprocessing` included |
  | Mid | the extractor, that is, the PLS or the PCR that provides the scores, used [as a regression model](mid_level_fusion.md#the-source-on-its-own) |
  | High | the model of `source_models` that takes part in the fusions |

- **`weights`** are in the original unit of `y`, whatever the preprocessing:
  `y = intercept + sum of (weight × prediction of the source)`.
- Attributes that do not apply to the level are `None`.

### Columns of the ranking

Every row can be understood on its own, even after the table is joined to others:

| Column | Content |
|---|---|
| `target` | name of `y`: that of the Series or of the only column of the DataFrame; empty if it has none |
| `kind`, `level` | `source` or `fusion`; `low`, `mid` or `high`, empty for the sources on their own |
| `combination`, `n_sources` | sources used, e.g. `xrf+nir` |
| `model` | class that provides the predictions of the row: the final model of a fusion, or the model of the source |
| `hyperparameters` | values of this model, optimized or not |
| `optimized` | names of those selected by a search |
| `source_models` | mid and high levels: model of each source, with its values |
| `source_preprocessing` | steps of each source in the order of execution, with their arguments |
| `fused_preprocessing` | steps of the fused matrix; empty for the sources |
| `fused_per_source` | whether these steps were executed in each source (`True`) or in all columns together (`False`); empty for the sources |
| `oof` | high level: whether held-out predictions were fused |
| `n_variables`, `n_fused_variables` | variables of the sources, and columns that the final model receives |
| `n_cal`, `n_pred`, `n_folds`, `random_state` | samples of calibration and test, folds and seed |
| `improvement_pct`, `reference_source` | comparison with the best single source |

The target is identified if `y` has a name, e.g. `y_cal = pd.Series(values, name="clay")`. To join the rankings of several
targets and levels and export them, use [`gather_results`](results.md#tables-for-a-paper).

### Methods

| Method | Use |
|---|---|
| `result["xrf"]`, `result["xrf", "nir"]` | one model; the order of the sources is irrelevant |
| `predict(X, combination=None)` | predictions of the best fusion, or of the one indicated |
| `to_dict()` | everything except the models, in basic Python types |
| `save(path)` | file that is opened by `load_result` |

### `FusedModel`

It is the attribute `model` of a combination, and contains everything needed to predict new samples:

| Attribute or method | Content |
|---|---|
| `estimator_` | final scikit-learn object: loadings, coefficients, importances |
| `final_model_` | the same model as a fitted `Regressor`, which `vip_scores` accepts if it is PLS |
| `source_models_["xrf"]` | fitted `Regressor` that provides the scores (mid) or the prediction (high) |
| `source_preprocessing_`, `fused_preprocessing_` | fitted steps; `None` if there are none |
| `features` | origin of each column of the final estimator: `column`, `source`, `variable`. Columns created by a step, such as a PCA, are numbered: `xrf:1`, `xrf:2`, `nir:1`, or `fused:1`, `fused:2` with `fused_per_source=False` |
| `predict(X)`, `evaluate(X, y)` | for new data |
| `join(X)` | dictionary converted into a single table |
| `fused_matrix(X)` | data that reach the final estimator, after all steps |

## New data

```python
model = result["xrf", "nir"].model
print(model.predict(X_test)[:3])
```

All parts are executed in the order of the training with the values learned from calibration. **Nothing is computed again
from the new data**, so that one sample receives the same prediction alone or together with others.

- The sources needed must be present, with the same columns in the same order.
- Known sources that do not take part in the combination, such as `vis` above, are ignored. The complete dictionary can
  thus always be given. Unknown names are errors.

### Saving

```python
from auto_datafusion import load_result

result.save("fusion.joblib")
restored = load_result("fusion.joblib")
restored.predict(X_test, combination=("xrf", "nir"))
```

As explained in [Results](results.md#saving-and-loading), open only files from sources that you trust.

## Interpretation

`estimator_` is the original scikit-learn object. The table `features` states which source and variable each of its columns
comes from:

```python
loadings = model.features.assign(LV1=model.estimator_.x_loadings_[:, 0])
xrf = loadings[loadings["source"] == "xrf"]
print(xrf.head())           # plot xrf["variable"] on the x axis and xrf["LV1"] on the y axis
```

`variable` contains the original name of each column. If it is an energy or a wavelength, convert it with
`xrf["variable"].astype(float)`.

| I want | How to obtain it |
|---|---|
| Loadings against energy, low level | `estimator_.x_loadings_`, with the rows of `features` in which `source` is `xrf` |
| Loadings against energy, mid level | `source_models_["xrf"].estimator_.x_loadings_` |
| VIP of each channel, PLS | low level: `vip_scores(final_model_)`; mid level: `vip_scores(source_models_["xrf"])` |
| Importance of each latent variable, mid level with RF | `estimator_.feature_importances_`, with `features` |
| Weight of each source, high level with MLR | `result.weights` |
| Predicted against measured values | `result["xrf", "nir"].predictions` |
| Contribution of each original variable, any level | SHAP, with `join` |

Loadings, coefficients and importances refer to the **preprocessed** data.

### `join` and SHAP

Libraries that inspect models expect a single table instead of a dictionary. `join` creates it, with the name of the
source in each column, such as `xrf:xrf_01`. `predict` accepts both forms, with the same result:

```python
table = model.join(X_test)
print(table.columns[:2].tolist())
print(abs(model.predict(table) - model.predict(X_test)).max())      # 0.0
```

The package `shap` is not a dependency and has to be installed separately. The first form serves any model. The second is
much faster, for a final RF:

```py
import shap

explainer = shap.Explainer(model.predict, model.join(X_cal).to_numpy())        # original variables
values = explainer(model.join(X_test).to_numpy())

explainer = shap.TreeExplainer(model.estimator_)                               # columns of the final model
values = explainer.shap_values(model.fused_matrix(X_test))
```

## Comparing levels

`compare_levels` joins the rankings of several fusions:

```python
from auto_datafusion import MidLevelFusion, compare_levels

mid = MidLevelFusion(**settings).run(X_cal, y_cal, X_test, y_test)
high = HighLevelFusion(**settings).run(X_cal, y_cal, X_test, y_test)
table = compare_levels(result, mid, high)
print(table[["run", "combination", "model", "RMSE_cv", "RMSE_pred"]].head())
```

The column `run` contains the level of each result. Two fusions of the same level need names, which are given in a dictionary:
`compare_levels({"high, oof": first, "high, no oof": second})`.

| Situation | Answer |
|---|---|
| targets with different names, or different criteria | error: the errors cannot be compared |
| the same target, but different samples | warning |
| `y` without a name and different samples or values | error, which requests the name of the target |
| different folds | warning: part of the difference is due to the folds; use the same `cv` and `random_state` |

The following example has three complementary sources, 100 calibration and 200 test samples, and the default settings:

<!-- table: levels -->

| Rank | Level | Combination | RMSECV | RMSEP |
| --- | --- | --- | --- | --- |
| 1 | low | source_1+source_2+source_3 | 0.634 | 0.679 |
| 2 | mid | source_1+source_2+source_3 | 1.139 | 1.142 |
| 3 | low | source_1+source_2 | 1.557 | 1.622 |
| 4 | high | source_1+source_2+source_3 | 1.592 | 1.476 |
| 5 | low | source_2+source_3 | 1.605 | 1.395 |
| 6 | mid | source_1+source_2 | 1.628 | 1.692 |
| 7 | mid | source_2+source_3 | 1.697 | 1.469 |
| 8 | low | source_1+source_3 | 1.752 | 1.644 |
| 9 | mid | source_1+source_3 | 1.813 | 1.691 |
| 10 | high | source_1+source_2 | 1.831 | 1.754 |
| 11 | high | source_2+source_3 | 1.859 | 1.572 |
| 12 | high | source_1+source_3 | 1.860 | 1.694 |
| 13 | low | source_1 | 2.091 | 2.184 |
| 14 | mid | source_1 | 2.108 | 2.135 |
| 15 | high | source_1 | 2.108 | 2.135 |
| 16 | low | source_2 | 2.172 | 1.951 |
| 17 | mid | source_2 | 2.172 | 1.941 |
| 18 | high | source_2 | 2.172 | 1.941 |
| 19 | mid | source_3 | 2.176 | 1.951 |
| 20 | high | source_3 | 2.176 | 1.951 |
| 21 | low | source_3 | 2.178 | 2.011 |

<!-- end of table -->

All fusions of the three sources were better than any single source. Low-level fusion was the best in these data, in which
the relevant information is linear and spread over the sources. **This order is not a rule:** another dataset may favor
another level.

## Time

Fusion of 4 sources with 200 variables each and 100 samples: 11 combinations, default settings and `n_jobs=1`, in a desktop
computer.

<!-- table: times -->

| Final model | Low | Mid | High |
| --- | --- | --- | --- |
| MLR | not possible | 2 s | 1 s |
| PLS | 10 s | 6 s | 2 s |
| SVM | 86 s | 51 s | 17 s |
| RF | 8 min | 4 min | 3 min |

<!-- end of table -->

Two factors explain the differences: the number of models fitted in each optimization, small for PLS and large for SVM and
RF, and the number of columns, from 200 to 800 at the low level and only a few at the other levels. With RF, most of the
time is spent in creating the trees, even with few columns. To save time:

- list only the `combinations` of interest;
- use `n_jobs=-1`;
- reduce the number of candidates, e.g. `Tuner(search=RandomSearch(20))`;
- use fewer trees during the choice, e.g. `RandomForestRegressor(n_estimators=50)`.

What a source learned in a fold is reused by all combinations and candidates that need it, which does not change the
results.

## References

- E. Borràs, J. Ferré, R. Boqué, M. Mestres, L. Aceña, O. Busto. Data fusion methodologies for food and beverage
  authentication and quality assessment – A review. *Analytica Chimica Acta* 891 (2015) 1–14.
  [doi:10.1016/j.aca.2015.04.042](https://doi.org/10.1016/j.aca.2015.04.042)
- C. W. J. Granger, R. Ramanathan. Improved methods of combining forecasts. *Journal of Forecasting* 3 (1984) 197–204.
  [doi:10.1002/for.3980030207](https://doi.org/10.1002/for.3980030207)
