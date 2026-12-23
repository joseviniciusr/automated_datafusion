# Changelog

## 0.1.0 (unreleased)

First version of the package. It covers individual regression models.

### Added

- Models `PLSRegressor`, `SVMRegressor` and `RFRegressor`, usable with or without optimization.
- `Tuner`, with the strategies `RandomSearch`, `GridSearch` and `GeneticSearch`.
- Preprocessing classes, `SNV` among them, that learn from calibration and are applied to new data.
- `fit_report`, `ModelResult` and `load_result`.
- Generator of synthetic data from several sources and five ready-made recipes.
- Tests, documentation and a tool that verifies whether the tests detect known defects.
