<p align="center">
  <img src="https://raw.githubusercontent.com/joseviniciusr/automated_datafusion/main/docs/autodatafusion-logo-principal-1200px.png" alt="AutoDataFusion" width="900">
</p>

# Machine learning data fusion made easy

Python library to build, optimize and evaluate machine learning models for spectra and other
multivariate measurements, focusing on automating their **data fusion**.

> **Status: under development.** Version 0.1 covers regression with individual models and with low-, mid- and high-level
> fusion.

## What it offers

- **Data fusion:** all combinations of sources at three levels, compared with each source alone.
- **Models:** any regressor with the conventions of scikit-learn. Partial least squares (PLS), support vector machine (SVM) and
  random forest (RF) have default intervals of optimization and are the most tested ones. Multiple linear regression (MLR)
  combines the sources by default.
- **Preprocessing:** mean centering, autoscaling, Pareto, Poisson, min-max and Frobenius scaling, MSC, SNV and Savitzky-Golay smoothing
  and derivatives, learned from calibration samples only and propagated to new data. In a fusion, each source has its own steps.
- **Hyperparameter optimization:** random, exhaustive and genetic search, all based on the cross-validation error (RMSECV or
  MAECV).
- **Explicit pipelines:** the preprocessing steps are listed in the order of execution before the training, with notes about those
  that have no effect.
- **Standardized results:** calibration, cross-validation and test metrics of every model in a single object.
- **Verification first:** mistakes in arguments and data are reported before any model is trained.
- **Synthetic data:** several sources with known ground truth, to test methods and to learn.

## Levels of data fusion

This repository adopts the following description of the three levels, whose terminology is reviewed by Borràs et al. (2015):

| Level | Description | In this library |
|---|---|---|
| **Low** | the data of all techniques are concatenated and used by a single model | concatenated spectra, then PLS, SVM or RF |
| **Mid** | relevant features of each technique are extracted and used by a single model | scores of a PLS or of a PCA, in the number that gives the smallest cross-validation error, then MLR, PLS, SVM or RF |
| **High** | individual models are built for each technique, and their predictions are the explanatory variables of a fusion model | predictions of PLS, SVM or RF models, then MLR, PLS, SVM or RF |

The MLR on the predictions of the individual models, which is the default of the high level, follows Granger and
Ramanathan (1984): it has an intercept, and the weights do not have to add up to one.

## Installation

Python 3.13 or later is required. The package is not on PyPI yet. From the root of the repository:

```bash
python -m venv .venv
.venv\Scripts\activate              # Linux and macOS: source .venv/bin/activate
pip install -r requirements.txt     # exact versions used during development
pip install --no-deps -e .
```

The package accepts `scikit-learn>=1.9,<1.10` ([why the range is short](https://github.com/joseviniciusr/automated_datafusion/blob/main/docs/models.md#version-of-scikit-learn)).

## Example: data fusion

```python
from auto_datafusion import HighLevelFusion, load_recipe

# Synthetic data: 120 samples measured by three sources. With your own data: {"xrf": X1, "nir": X2}.
data = load_recipe("reference_linear")
X_cal = {name: table[:90] for name, table in data.X.items()}
X_test = {name: table[90:] for name, table in data.X.items()}
y_cal, y_test = data.y[:90], data.y[90:]

result = HighLevelFusion(random_state=42).run(X_cal, y_cal, X_test, y_test)

print(result)                    # ranking of all sources and combinations
print(result.weights)            # weight of each source
result.predict(X_test)           # best combination
```

With the default settings, the number of latent variables of each PLS is selected by cross-validation, the final model learns
from predictions of samples that the individual models have not seen, and the best combination is the one with the smallest
RMSECV. The test set is used only for external validation. `LowLevelFusion` and `MidLevelFusion` are used in the same way.

The models and their optimization can be chosen freely. `Regressor` joins a model to its own preprocessing:

```python
from auto_datafusion import AutoScaler, RandomSearch, Regressor, Tuner
from sklearn.cross_decomposition import PLSRegression
from sklearn.svm import SVR

fusion = HighLevelFusion(
    source_models=[PLSRegression(scale=False), Regressor(SVR(), AutoScaler())],   # the best of each source is used
    tuner=Tuner(
        search=RandomSearch(10),                                                  # how to optimize all models
        space={"SVR": {**Regressor(SVR()).default_space(), "kernel": "rbf"}},     # what to optimize
    ),
    random_state=42,
    verbose=0,
)
print(fusion.run(X_cal, y_cal).best_combination)
```

Every table states the target, the sources, the level and the model of each row. The results of several fusions, targets and
individual models are joined and exported for a paper with `gather_results`:

```python
from auto_datafusion import LowLevelFusion, gather_results

low = LowLevelFusion(random_state=42, verbose=0).run(X_cal, y_cal, X_test, y_test)
tables = gather_results(low, result)
tables.to_csv("results")         # ranking.csv, one row per model, and predictions.csv, one row per sample
```

## Example: individual model

```python
from auto_datafusion import MeanCenter, SNV, fit_report

# The preprocessing steps are executed in the order of the list: first SNV, then MeanCenter.
model = Regressor(PLSRegression(scale=False), [SNV(), MeanCenter()])
tuner = Tuner(model, random_state=42)

report = fit_report(tuner, X_cal["source_2"], y_cal, X_test["source_2"], y_test)
print(report)
```

## Example notebooks

The folder [examples](https://github.com/joseviniciusr/automated_datafusion/blob/main/examples) contains notebooks that can be read on GitHub or executed step by step, in about
one minute each. All of them use synthetic data and explain how these are generated.

| Notebook | Content |
|---|---|
| [Individual models](https://github.com/joseviniciusr/automated_datafusion/blob/main/examples/01_individual_models.ipynb) | models with and without optimization, the search space and the three search strategies |
| [Data fusion](https://github.com/joseviniciusr/automated_datafusion/blob/main/examples/02_data_fusion.ipynb) | low, mid and high level, with and without optimization, for one or several properties |
| [Refining a fusion](https://github.com/joseviniciusr/automated_datafusion/blob/main/examples/03_fusion_refinement.ipynb) | choice of the combinations of sensors, balance of the sources, extractors and a search strategy at each level |
| [Other models](https://github.com/joseviniciusr/automated_datafusion/blob/main/examples/04_other_models.ipynb) | Ridge and a neural network, whose search space is written by the user |

To execute them, install what is needed for notebooks as well:

```bash
pip install -e ".[examples]"
```

## Documentation

| Page | Content |
|---|---|
| [Getting started](https://github.com/joseviniciusr/automated_datafusion/blob/main/docs/getting_started.md) | the complete workflow in a few minutes |
| [Concepts](https://github.com/joseviniciusr/automated_datafusion/blob/main/docs/concepts.md) | sets, cross-validation, data leakage |
| [Data fusion](https://github.com/joseviniciusr/automated_datafusion/blob/main/docs/fusion.md) | levels, all arguments, optimization, results, interpretation |
| [Low](https://github.com/joseviniciusr/automated_datafusion/blob/main/docs/low_level_fusion.md), [mid](https://github.com/joseviniciusr/automated_datafusion/blob/main/docs/mid_level_fusion.md) and [high](https://github.com/joseviniciusr/automated_datafusion/blob/main/docs/high_level_fusion.md) level | how each level works, with numerical examples |
| [All guides](https://github.com/joseviniciusr/automated_datafusion/blob/main/docs/index.md) | preprocessing, models, tuning, results, synthetic data, architecture |
| [Changelog](https://github.com/joseviniciusr/automated_datafusion/blob/main/CHANGELOG.md) | changes of each version |

Every class and function also has detailed documentation, available through `help()`.

## Citation

If you use this package in your research, please cite it:

```bibtex
@misc{ribeiro_autodatafusion,
  author       = {Ribeiro, Jos{\'e} Vin{\'i}cius},
  title        = {{AutoDataFusion}: machine learning data fusion made easy},
  year         = {2027},
  howpublished = {\url{https://github.com/joseviniciusr/automated_datafusion}},
  note         = {Python package, version 0.1.0}
}
```

## License

The package is distributed under the [MIT license](https://github.com/joseviniciusr/automated_datafusion/blob/main/LICENSE).

## References

- E. Borràs, J. Ferré, R. Boqué, M. Mestres, L. Aceña, O. Busto. Data fusion methodologies for food and beverage
  authentication and quality assessment – A review. *Analytica Chimica Acta* 891 (2015) 1–14.
  [doi:10.1016/j.aca.2015.04.042](https://doi.org/10.1016/j.aca.2015.04.042)
- C. W. J. Granger, R. Ramanathan. Improved methods of combining forecasts. *Journal of Forecasting* 3 (1984) 197–204.
  [doi:10.1002/for.3980030207](https://doi.org/10.1002/for.3980030207)
