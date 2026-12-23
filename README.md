# auto-data-fusion

Python library to build, optimize and evaluate machine learning models for spectra and other
multivariate measurements, and to automate their **data fusion**.

> **Status: under development.** Version 0.1 covers individual regression models. The automation of
> low-, mid- and high-level fusion will be built on top of them.

## What it offers

- **Models:** partial least squares (PLS), support vector machine (SVM) and random forest (RF).
- **Preprocessing:** mean centering, autoscaling, Pareto and Poisson scaling, MSC and SNV, learned
  from calibration samples only and propagated to new data.
- **Hyperparameter optimization:** random, exhaustive and genetic search, all based on the
  cross-validation error (RMSECV or MAECV).
- **Standardized results:** calibration, cross-validation and test metrics in a single object.
- **Synthetic data:** several sources with known ground truth, to test methods and to learn.

## Installation

Python 3.13 or later is required. The package is not on PyPI yet. From the root of the repository:

```bash
python -m venv .venv
.venv\Scripts\activate              # Linux and macOS: source .venv/bin/activate
pip install -r requirements.txt     # exact versions used during development
pip install --no-deps -e .
```

## Example

```python
from auto_datafusion import MeanCenter, PLSRegressor, SNV, Tuner, fit_report, load_recipe

# Synthetic data: three sources, 120 samples.
data = load_recipe("reference_linear")
X, y = data.X["source_2"], data.y

# The preprocessing steps are executed in the order of the list: first SNV, then MeanCenter.
model = PLSRegressor(preprocessing=[SNV(), MeanCenter()])
tuner = Tuner(model, random_state=42)

result = fit_report(tuner, X[:90], y[:90], X[90:], y[90:])
print(result)
```

The number of latent variables is chosen by cross-validation of the 90 calibration samples. The
other 30 samples are used only for external validation.

## Documentation

| Page | Content |
|---|---|
| [Getting started](docs/getting_started.md) | the complete workflow in a few minutes |
| [Concepts](docs/concepts.md) | sets, cross-validation, data leakage |
| [All guides](docs/index.md) | preprocessing, models, tuning, results, synthetic data, architecture |
| [Changelog](CHANGELOG.md) | changes of each version |

Every class and function also has detailed documentation, available through `help()`.

## Author

**Author**: Msc. Jose Vinicius Ribeiro

**Applied Nuclear Physics Laboratory**, State University of Londrina, Brazil

**Contact**: ribeirojosevinicius@gmail.com
