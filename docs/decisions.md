# Decisions

Each entry states a choice, its reason and, when available, the evidence. Unless stated otherwise,
measurements were made with synthetic data during the development of version 0.1.

## Preprocessing

**Preprocessing is part of the model and is learned again in each fold.** Otherwise, held-out samples influence
means, scales and references.

**The order of the list is respected, and invalid orders are errors.** Correcting the order silently would hide
a mistake. With centering before Poisson scaling, 44.5 % of the values became undefined and others reached
8 × 10⁹. Swapping SNV and mean centering changed counting data by up to 2.77 units.

**Problems of order are detected from the data**, not from the names of the steps, so that external transformers
and data centered by the user are covered.

**The three scaling methods divide first and then subtract the mean of the scaled variable.** A single calculation
serves autoscaling, Pareto and Poisson scaling. Centering first would give the same values, as the mean of `x / d`
is `mean(x) / d`; the difference from the `StandardScaler` of scikit-learn is only rounding.

**The target is not standardized.** Errors and hyperparameters remain in the original unit. The advantage of
standardization for SVM is obtained by adapting the search intervals.

**SNV and MSC were written for this package; Savitzky-Golay and Kennard-Stone were not.** Established
implementations of the latter exist in SciPy and in `kennard-stone`.

## Cross-validation

**Five shuffled folds, not nested.** Nested validation multiplies the time by the number of outer folds. The
external test set provides the unbiased estimate.

**The criterion is computed from all samples together.** The usual average of folds differs from the RMSECV when
folds have different sizes, and selected another candidate in about 4 % of the simulations with 56 samples.

## Search

**Random search by default.** It covers continuous intervals well with few candidates. The genetic algorithm
remains available for a finer search.

**PLS always uses the exhaustive search.** In a test with 1 to 15 latent variables, a random search of 20 candidates
tried only 13 values, and the genetic search evaluated 30 candidates without any gain. The replacement
issues a warning, not an error, so that one strategy can be given to several models.

**From 1 to 10 latent variables by default.** More than 10 were selected in only 2 of 72 synthetic datasets. The interval may be
extended in `space`.

**Every model has a default grid.** An exhaustive search without a default would force the user to know good values
beforehand. For SVM, the grid of 60 candidates gave the same error as the random search (0.869 and 0.868 of the standard
deviation of `y`, 12 datasets). A wider grid with 90 candidates (0.875) and a smaller one with 24 (0.881) were not better.
The values are discussed in [Tuning](tuning.md#default-grid).

**Default intervals of SVM follow the data.** With derivative spectra, whose values are very small, the RMSECV
divided by the standard deviation of `y` was 0.997 with a fixed interval of `gamma`, equivalent to no model, and
0.374 with the proportional interval. The option can be disabled.

**`n_estimators` is not searched by default.** More trees reduce the variance of the forest and never cause
overfitting.

**Random and exhaustive searches use an evaluator of the package.** Candidates come from scikit-learn, and the
results are identical to those of `RandomizedSearchCV` and `GridSearchCV` when the folds have equal sizes. An own evaluator allows progress
messages, one count of failures and the exact criterion.

**Threads instead of processes.** The solvers release the interpreter lock, the data are not copied, and
warnings can be counted.

**The genetic search is open to the library, except for conflicting options.** Options that change the criterion,
the folds or the selection rule would make the reported result inconsistent.

**Everything is verified before the first fit.** With 20 candidates and 5 folds, a mistake in the test set would otherwise
appear only after more than 100 fits. Hyperparameters are verified with the rules of scikit-learn itself, without training.

## Results

**`ddof=1` by default** for standard deviations, because calibration sets are samples of a population.

**Different indexes of `X` and `y` are always an error**, even if they contain the same labels in another order.
Aligning them silently could leave predictions undefined or paired with other samples.

**Tables distinguish `R2` and `r2_pearson`.** They answer different questions, and names that differ only by a
capital letter, such as `R2` and `r2`, are easily confused.

## Data

**Tests and examples use only synthetic data.** Real data belong to their owners and are not distributed. Recipes
allow the synthetic data to be generated again instead of being stored.
