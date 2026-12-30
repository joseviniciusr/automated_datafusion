# Changelog

## 0.1.0 (unreleased)

First version of the package. It covers regression with individual models and with data fusion.

### Added

- Data fusion at three levels: `LowLevelFusion`, `MidLevelFusion` and `HighLevelFusion`, with `FusionResult`, `FusedModel`
  and `compare_levels`.
- `PLSExtractor` and `PCRExtractor`, the extractors of the mid level: latent variables of PLS or principal components, selected by the
  cross-validation error of a regression. Their numbers of scores, criterion, folds and preprocessing prevail over the tuner of the fusion.
  `result.extractors` describes the models that provide the scores, which also represent the sources on their own.
- `gather_results`, which joins results of several levels, targets and individual models, identifies each row and writes
  `ranking.csv` and `predictions.csv`.
- `Regressor`, which joins any regressor with the conventions of scikit-learn to its preprocessing, with or without optimization and at
  the three levels of fusion. Models without preprocessing are accepted directly, e.g. `Tuner(SVR())`.
- Default search spaces for PLS, SVM and random forest. `Profile` and `PROFILES` allow the same for other models.
- `vip_scores` and `explained_variance`, for PLS.
- List of the preprocessing steps before every training, in the order of execution and with the argument in which each one was written.
  Notes identify steps that have no effect, are undone or are repeated.
- `Tuner`, with the strategies `RandomSearch`, `GridSearch` (default grid for all models) and `GeneticSearch`.
- One rule for what is optimized: the tuner decides whether, and `space` decides what. Values that are not optimized come from
  the model.
- Verification of arguments and data before the first fit.
- Warnings that state which values written by the user were ignored, replaced or reduced, in all models and at the three levels of
  fusion, with the argument concerned and the solution. The page about tuning lists more than 100 cases with their outcome.
- Preprocessing classes, `SNV` among them, that learn from calibration and are applied to new data.
- `SavitzkyGolay`, which smooths spectra or calculates their derivatives. Its arguments are verified, and the errors state the correction.
- `fused_per_source`, in the three levels of fusion: the steps of `fused_preprocessing` are executed in each source (`True`, the default) or in
  all columns together (`False`). The choice is registered in the ranking and in `metadata`, and the messages state it wherever it matters.
- `fit_report`, `ModelResult` and `load_result`, with the target, the source, the folds, the residuals, the search space and all
  hyperparameters of each result.
- Generator of synthetic data from several sources and five ready-made recipes.
- Page that explains the synthetic data step by step, with figures, a worked example and the effect of each argument.
- Four example notebooks: individual models, data fusion, refinement of a fusion and models without a default search space. They show the
  spectra before the models.
- Matplotlib as a dependency.
- MIT license, and instructions to cite the package, in `CITATION.cff` and in the README.
- Tests, documentation and a tool that verifies whether the tests detect known defects.
- `save` and `to_csv` replace an existing file only when the new one is complete. `save` states with a warning that a file was replaced.

### Changed

- `SNV`, `MSC`, filters, PCA, selection of variables and other steps that combine columns, when written in `fused_preprocessing`, are now executed in
  each source. Previously, they received all columns, and only `FrobeniusScaler` was executed in each source. `fused_per_source=False` gives the
  previous result, except in lists that combine `FrobeniusScaler` with such steps. At the high level, in which each source has a single column, the
  steps that need several columns require `fused_per_source=False`. Results with the scaling steps of the package alone, the default included, do
  not change.
- Steps that change the number of columns may be followed by `FrobeniusScaler`, e.g. `[PCA(3), FrobeniusScaler()]`.

### Fixed

- Transformers with an argument called `step`, such as `RFE` of scikit-learn, are described by their own name in the messages and tables.
- Fusions accept long lists whose items have different sizes, such as seven or more pairs and trios of sources in `combinations`, or seven or more
  architectures of a neural network in `space`. Previously, an obscure error interrupted them before the training.
