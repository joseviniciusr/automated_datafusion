# Decisions

Each entry states a choice, its reason and, when available, the evidence. Unless stated otherwise,
measurements were made with synthetic data during the development of version 0.1.

## Models

**One class for all models.** The package automates data fusion, and is not a library of models. `Regressor` adds the preprocessing to any
model with the conventions of scikit-learn. Previously, each model needed a class of its own, which repeated the parameters of scikit-learn and
prevented the use of any other model.

**What is specific to a model is a table of data, and not a class.** Default intervals and the few particularities of PLS, SVM, random forest
and linear regression are in [profiles](models.md#profile-of-a-model). All rules are written for any model, and are more precise if there is a
profile.

**The default values are those of the library that provides the model.** `SVR()` thus means the same here and in scikit-learn, and the
documentation of scikit-learn is valid. The consequence is that `PLSRegression()` autoscales the variables. The default models of the
fusions use `scale=False`, because scaling is a decision about preprocessing and should be visible in it. For the same reason, `scale` is not
optimized, and a warning is issued if it cancels a scaling chosen by the user.

**Only a search limits the iterations of the SVM.** scikit-learn sets no limit, and one unfavorable candidate among 60 may occupy the
computer for hours. In a single fit, chosen by the user, there is no reason to change the model. A limit written by the user always
prevails.

**A model without default intervals is not optimized in a fusion, and is an error in a tuner.** Intervals guessed from default values would be
arbitrary. In a fusion, the other models can still be optimized. A tuner with a single model would have nothing to do.

**An unknown name in `space` is an error only if it is almost certainly a mistake.** The same tuner may serve fusions with different models, so
that an entry without use is legitimate and causes a warning. A mistyped name would silently turn off what the user requested. A name is
considered mistyped if it is a common abbreviation, the beginning of the name of a model of the fusion, or at least 80 % similar to it. Among the
2 970 pairs of regressors of scikit-learn, 33 would be refused by mistake, all with almost equal names, such as `Ridge` and `RidgeCV`.

## Preprocessing

**Preprocessing is part of the model and is learned again in each fold.** Otherwise, held-out samples influence
means, scales and references.

**The order of the list is respected, and invalid orders are errors.** Correcting the order silently would hide
a mistake. With centering before Poisson scaling, 44.5 % of the values became undefined and others reached
8 × 10⁹. Swapping SNV and mean centering changed counting data by up to 2.77 units.

**Problems of order are detected from the data**, not from the names of the steps, so that external transformers
and data centered by the user are covered.

**The steps are listed before the training, by moment and with their origin.** In a fusion, they may come from three arguments. The steps of the
fusion and those of a model add up, which is useful (smoothing for all, scaling only for the SVM) and also the origin of steps executed twice
by accident. Nothing is removed automatically: the same step twice may be intentional, and removing it would hide what was requested.

**Notes about the steps are obtained by applying them to the data.** A list of names would not cover external transformers, and the effect of a
step depends on those that follow it. A note never prevents the execution. A warning is reserved for what the user could hardly notice: the
same step written in two arguments, and a scaling canceled by a default step or by the model.

**The three scaling methods divide first and then subtract the mean of the scaled variable.** A single calculation
serves autoscaling, Pareto and Poisson scaling. Centering first would give the same values, as the mean of `x / d`
is `mean(x) / d`; the difference from the `StandardScaler` of scikit-learn is only rounding.

**The target is not standardized.** Errors and hyperparameters remain in the original unit. The advantage of
standardization for SVM is obtained by adapting the search intervals.

**SNV, MSC and Savitzky-Golay were written for this package; Kennard-Stone was not.** An established implementation of the latter exists in
`kennard-stone`. The filter of SciPy needs `FunctionTransformer(savgol_filter, kw_args={...})`, which is long, and accepts arguments with a
misleading result: an even window shifts the spectra by half a channel, and a derivative of a higher order than the polynomial is zero
everywhere. `SavitzkyGolay` explains these mistakes. SciPy is the reference of its tests, together with published tables and exact fractions.

**The window and the order of the filter are mandatory.** The best ones depend on the width of the bands and on the noise. In the data of the
notebook about individual models, a first derivative with 5 channels gave the smallest calibration error and the largest RMSECV.

**The ends of the spectrum come from the polynomial of the end windows.** Zeros or repeated values distort a simple straight line, and removing
channels would separate the names of the columns from the spectrum.

**The filter has no argument for the distance between channels.** It only changes the unit of the derivative. In a low-level fusion without
scaling, it would act as a hidden weight of the source: the RMSECV changed from 1.48 to 2.33 with distances from 0.01 to 10.

**The filter is accepted in any argument.** Smoothing scores or predictions is unusual, but this decision belongs to the user. A filter
is refused only if its arguments are misleading or its window does not fit in the data.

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

**Error, warning or message.** An impossible or ambiguous request is an error, so that nothing is calculated from a guess. A
warning is issued when something written by the user is ignored, replaced or reduced, or when nobody chose a value that matters.
What the package decides by default is a message, which `verbose=0` hides. Warnings are not hidden, because results would otherwise be
attributed to settings that were not used. Each one states the cause and the solution, and is issued once per execution. The rules
follow what is known about each model, not the name of its class, and hence apply to any model.

**A value equal to the default is treated as if it had not been written.** Python does not tell whether an argument was given. The
alternative, a special value for "not given", would hide the actual defaults from the signatures and would not follow the conventions
of scikit-learn. The consequence is that `PLSRegression(2)` without a tuner causes the same warning as `PLSRegression()`, which
states that it may be disregarded.

**From 1 to 10 latent variables by default.** More than 10 were selected in only 2 of 72 synthetic datasets. The interval may be
extended in `space`.

**The main models have a default grid.** An exhaustive search without a default would force the user to know good values
beforehand. For SVM, the grid of 60 candidates gave the same error as the random search (0.869 and 0.868 of the standard
deviation of `y`, 12 datasets). A wider grid with 90 candidates (0.875) and a smaller one with 24 (0.881) were not better.
The values are discussed in [Tuning](tuning.md#default-grid).

**Default intervals of SVM follow the data.** With derivative spectra, whose values are very small, the RMSECV
divided by the standard deviation of `y` was 0.997 with a fixed interval of `gamma`, equivalent to no model, and
0.374 with the proportional interval. The option can be disabled.

**`n_estimators` is not searched by default.** More trees reduce the variance of the forest and never cause
overfitting.

**Every hyperparameter of scikit-learn is accepted, but few are searched by default.** Refusing the others would only restrict
the user. Searching them by default would not help: with the same number of candidates, the spaces were enlarged with five
hyperparameters of the forest and with three of the SVM, plus two kernels. In 15 divisions of synthetic datasets, the RMSEP
divided by the standard deviation of `y` was 0.748 with the larger space and 0.749 with the default one for the forest, and
0.729 and 0.690 for the SVM. No gain was detected.

**The accepted range of versions of scikit-learn is short**, because the default values are its own, and a new version may change them
([Models](models.md#version-of-scikit-learn)).

**PLS is fitted completely for each number of latent variables.** The latent variables are nested, so that one fit would be
enough to obtain the predictions of all the smaller models. This would require a formula of the package instead of the
prediction of scikit-learn, to gain a few seconds in most cases.

**Errors of the libraries are used whenever they are clear and arrive in time.** Names and values of hyperparameters are verified by
scikit-learn, whose message lists what is accepted. The package adds its own error only when the original one would appear after many fits,
as with the options of the genetic algorithm, or when it would not state the cause.

**Technical parameters are accepted and stored, but not shown.** `n_jobs` or `cache_size` do not change the predictions. Showing them
would make equal models look different, and omitting them from the metadata would hide how the result was obtained.

**Random and exhaustive searches use an evaluator of the package.** Candidates come from scikit-learn, and the
results are identical to those of `RandomizedSearchCV` and `GridSearchCV` when the folds have equal sizes. An own evaluator allows progress
messages, one count of failures and the exact criterion.

**Threads instead of processes.** The solvers release the interpreter lock, the data are not copied, and
warnings can be counted.

**The genetic search is open to the library, except for conflicting options.** Options that change the criterion,
the folds or the selection rule would make the reported result inconsistent.

**Everything is verified before the first fit.** With 20 candidates and 5 folds, a mistake in the test set would otherwise
appear only after more than 100 fits. Hyperparameters are verified with the rules of scikit-learn itself, without training.

## Data fusion

**Everything that precedes the final model belongs to it.** The preprocessing of each source, the scores and the scaling of
the fused matrix are steps of the final model. The tuner and the reports, which already learn the preprocessing again in each
fold, protect the fusion from leakage without any special rule. With a random target, scores computed only once gave a mean R2 of
0.45 in cross-validation, against −0.05 when learned within each fold ([details](mid_level_fusion.md)).

**The same folds for all sources and combinations.** Otherwise, part of the difference between two models would be due to the
division of the samples.

**The sources alone are always evaluated.** A fusion is only worthwhile if it is better than the best source. At the low level,
they receive the same scaling as the combinations, so that the comparison is fair.

**The best combination is the one with the smallest cross-validation error.** Choosing by the test error would make it
optimistic, and there would no longer be an independent estimate.

**One tuner for the whole fusion, except for the extractor of the mid level.** The models state what is used, and the tuner states how it is
optimized. Search spaces are separated by model, since a hyperparameter of one model has no meaning for another. This separation is not
sufficient at the mid level, where the extractor and the final model are often both PLS and would share the same entry.

**The extractor has a class for its settings, and they prevail over the tuner.** Extracting information from a source and predicting `y` are
different tasks. An interval that suits the first may not suit the second. `PLSExtractor` and `PCRExtractor` give the extractor its own numbers of
scores, criterion and folds. Each setting is decided separately: extractor, then fusion, then default. The alternatives were:

- A dictionary in `extractor`, such as `{"n_components": (1, 15)}`. Mistyped names would only be found at run time.
- A `Tuner` in `extractor`. It has options that do not apply, such as `search` and `n_jobs`, and there would be two tuners in the same call.
- A single class with an argument for the method. Each method has settings of its own, such as `scale`, which only PLS has. With one class per
  method, future extractors may follow the same pattern without a change in the others.

**The defaults of the extractor are those of any other PLS**: 1 to 10 components, RMSECV and the 5 folds of the fusion. In 600 synthetic
datasets, selecting by MAECV with 10 folds changed the number of latent variables, but not for the better: the average test error varied from
-0.4 % to +2.4 %, according to the type of data.

**One extractor serves all sources.** The scores of the fused matrix then have the same nature, and the comparison between the sources is not
affected by different methods. Each source still selects its own number of scores and may have its own preprocessing.

**The source on its own is the extractor.** At each level, a source is represented by the model that takes part in the analysis: a separate model,
trained only for the comparison, would describe nothing that the fusion uses. The improvement hence states how much is gained by joining the
sources with this extraction. It does not compare extractors, which is done with the RMSECV of the fusions
([measurements](mid_level_fusion.md#the-source-on-its-own)).

**The principal components are selected by the error of a regression, and not by the variance that they explain.** The variance says nothing about
`y`, and a limit depends mainly on the noise. In 60 synthetic sources with 6 components and little noise, a limit of 95 % selected 6. In 60 sources
with 13 components and much noise, it selected 39 on average. With the regression, PLS and PCR follow the same rules, every source has an RMSECV,
and a fixed number is accepted in both.

**The principal components are computed with the complete decomposition.** The default algorithm of scikit-learn is random for more than 500
variables. Components that the data do not have, whose variance is only a rounding error, give scores equal to zero, because an autoscaling would
turn them into columns as large as the others.

**An integer is refused as `cv` of the extractor if the fusion received its own folds.** They usually exist to keep replicates together. In
simulations with replicates, 10 random folds in the extractor increased the average number of latent variables from 2.0 to 5.1, without any
sign of the problem in the results.

**A final model is refused before the training only if no possible number of scores suits it.** The number of scores is known after the
extractors are trained. A final PLS with 3 latent variables is possible with extractors of 1 to 10. If they retain too few, the
combination is registered in `failures`.

**The tuner decides whether, and the space decides what.** Without `space`, all important hyperparameters are optimized. With
`space`, only what is written is optimized or fixed, and everything else keeps the value of the model. The rule has no exceptions,
PLS included, so that what was optimized can be known by reading the code of the analysis. The number of latent variables has no
default value that suits all data, hence a warning is issued when nobody chose it.

**An empty `space` is an error in a fusion.** With one entry per model, `{}` could mean "optimize everything", because no model is
mentioned, or "optimize nothing", as in an individual model. The error shows how to write each intention.

**Values that depend on the unit of `y` cause a warning when they are left at the default of the library**, with or
without a tuner. With only `kernel` and `gamma` in the space of an SVM, the RMSEP was 0.34 of the standard deviation of `y` in the
original unit and about 1.0 after `y` was multiplied by 0.01 or 100, which is no better than predicting the mean.

**`AutoScaler` as the default for the fused matrix, whatever the final model.** Sources rarely have comparable scales. The step is
harmless for forests and does not change the predictions of a linear regression, so that a single rule serves all cases.

**The fusion decides where the steps of `fused_preprocessing` act, not the steps.** Only the fusion knows where each source ends. Previously,
`FrobeniusScaler` was the only step executed in each source, and a filter mixed the last channels of one source with the first ones of the next.
One argument, `fused_per_source`, now serves any step, including those of other libraries.

**`fused_per_source=True` is the default.** It suits the steps for which the choice matters most, i.e. filters, scatter corrections and the
balance between the sources, and does not change the scaling of columns. `False` remains necessary for the steps that need several columns at the
high level, and may be better for the selection of variables.

**The same steps for all sources.** What differs between the sources belongs to `preprocessing`, which accepts a dictionary. A second dictionary
in `fused_preprocessing` would create two places for the same purpose.

**`fused_per_source` is given only by its name.** It is the last argument, after a `*`. If it were placed after `fused_preprocessing`,
`LowLevelFusion(model, None, None, False)`, which turns the tuner off, would keep the tuner on without any error.

**`FrobeniusScaler` gives each source a total variance of 1.** Dividing the whole matrix by a single number, as with `fused_per_source=False`,
only changes its unit, hence the warning. A norm of 1 would leave very small values, with which a linear SVM with default hyperparameters hardly
learns: in one test, its error fell from 0.93 to 0.33 of the standard deviation of `y` when the total variance was 1.

**Scaling undone by the default step causes a warning.** `AutoScaler` cancels, for example, a previous Poisson scaling. The result is
valid, but it is not what the user requested.

**Held-out predictions (`oof=True`) by default, only at the high level.** Predictions of samples already seen make models that
memorize seem perfect. Low-level columns are not predictions, and the axes of the scores of the mid level change from fold to
fold. See the [explanation](high_level_fusion.md#why-only-the-high-level-has-this-option).

**With `oof=False`, the reported RMSECV repeats the whole process.** The validation of the final model alone gave an RMSECV of about one
fourth of the actual error with SVM and RF ([table](high_level_fusion.md#why-an-error-may-be-too-good-to-be-true)).

**A list of candidates is tried in all sources.** A dictionary defines the model of each source, and a list compares models. Mixing
the two would treat the sources by different rules.

**A combination that fails does not interrupt the others.** Its reason is registered. Mistakes that are certain to prevent a
combination are errors before training instead.

**What a source learned in a fold is reused.** In one example, after the optimization of the sources, 18 PLS fits were enough
instead of 198, with identical results. Each entry is identified by the content of the data, so that a training set cannot be
taken for another, and nothing is stored after `run`.

**Tools that inspect models are not dependencies.** `join`, `features` and `fused_matrix` provide what libraries such as SHAP
need.

## Results

**`ddof=1` by default** for standard deviations, because calibration sets are samples of a population.

**Different indexes of `X` and `y` are always an error**, even if they contain the same labels in another order.
Aligning them silently could leave predictions undefined or paired with other samples.

**Every row identifies the model that produced it.** Tables are often joined, filtered and copied to other programs. A row states the
target, the sources, the level, the class that provides the prediction, its hyperparameters and all steps with their arguments,
without depending on the name of the file or on the order of the rows.

**Optimized and fixed values are separated.** `best_params` contains only what a search selected, `metadata["parameters"]` all values, and
`metadata["space"]` the intervals. A value that was chosen by the user is thus never reported as the outcome of an optimization.

**Joining is not comparing.** `gather_results` joins results of any origin, because a paper usually contains several targets, and shows
in `sample_set` which rows have the same samples. `compare_levels` ranks results together, and therefore refuses different targets.

**Only two files are exported.** `ranking.csv` and `predictions.csv` contain what tables and figures need. Everything else remains in the
saved result, from which it can be recovered without loss.

**Tables distinguish `R2` and `r2_pearson`.** They answer different questions, and names that differ only by a
capital letter, such as `R2` and `r2`, are easily confused.

**An existing file is replaced only when the new one is complete.** Writing directly to it erases the previous result at once, and a `lambda` in a
preprocessing step, which cannot be saved, was enough to lose it. The new content is written to a temporary file in the same folder, which
then takes the place of the previous one. The additional time is a few milliseconds.

**`save` replaces a file with a warning, while `to_csv` requires `overwrite=True`.** An error at the end of a long execution would lose a result
that exists only in memory, whereas the tables can be written again from the results.

## Data

**Tests and examples use only synthetic data.** Real data belong to their owners and are not distributed. Recipes
allow the synthetic data to be generated again instead of being stored.

**The figures of the synthetic data show the steps of the generator.** The script that draws them repeats the generation of each source and stops if the
result differs from the data of the package. A figure hence cannot describe an earlier version of the generator without being noticed.

## Dependencies

**Matplotlib is installed with the package.** The notebooks draw the data with it, and functions that draw the results are planned. No module of the
package imports it so far. A function that needs it should import it when it is called, so that `import auto_datafusion` does not become slower.
