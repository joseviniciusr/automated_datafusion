# Testing

```bash
pytest                                  # everything
pytest -m "not slow"                    # without the slowest tests
pytest tests/test_preprocessing.py      # one area
python tools/check_bug_detection.py     # do the tests detect defects?
```

Tests use synthetic data only.

| File | What it guarantees |
|---|---|
| `test_validation.py` | inputs accepted and refused, with useful messages |
| `test_preprocessing.py` | correct expressions, propagation to new data, order of the steps |
| `test_metrics.py` | values computed by hand and by independent libraries |
| `test_models.py` | every parameter of the main models gives the predictions of scikit-learn; interpretation tools, official checks of scikit-learn |
| `test_any_model.py` | all suitable regressors of scikit-learn, and minimal ones, in the individual pipeline and in the fusions; models without a default space, names in `space`, profiles |
| `test_savitzky_golay.py` | the filter against published tables, SciPy, exact fractions and polynomials; its use in models and fusions; arguments refused |
| `test_steps.py` | the list of preprocessing steps equals what is executed; notes and warnings; the list never changes a result |
| `test_spaces.py` | notation, types, numbers and fractions, default intervals, what is optimized and what is fixed |
| `test_search.py` | agreement with scikit-learn, criterion, reproducibility, genetic algorithm |
| `test_tuning.py` | absence of leakage, independence of units, hyperparameters outside the default space, treatment of PLS |
| `test_notices.py` | every value that is not used as written is explained, for all models and levels; the advice given solves the problem |
| `test_situations.py` | the cases of [Tuning](tuning.md#what-happens-in-each-situation) are read from the page, executed and compared with it |
| `test_results.py` | consistency and identification of tables, saving and loading in another process; an interrupted `save` preserves the previous file, and a replaced file causes a warning |
| `test_messages.py` | silence, content of the messages, logging |
| `test_datasets.py` | statistical properties of the synthetic data, independence of the sources, recipes |
| `test_known_bugs.py` | errors that are common in this type of analysis do not occur |
| `test_early_checks.py` | mistakes in individual models are reported before the first fit, with an explanation |
| `test_fusion_exact.py` | the three levels are equal to calculations made directly with scikit-learn |
| `test_fused_per_source.py` | steps in each source and in all columns against calculations made directly with NumPy; messages, warning, errors, tables and files of previous versions |
| `test_fusion_leakage.py` | held-out samples and the test set never influence the models |
| `test_fusion_checks.py` | mistakes in a fusion are reported together, before the first fit; valid settings are accepted |
| `test_fusion_tuner.py` | reach of each setting, number of optimizations, treatment of PLS, defaults |
| `test_extractor.py` | each setting of `PLSExtractor` and `PCRExtractor` against calculations with scikit-learn and NumPy and against the hierarchy extractor, tuner, default; the source on its own is the extractor; replicates; mistakes before the first fit; the table of cases of [Mid-level fusion](mid_level_fusion.md#where-each-setting-comes-from) |
| `test_fusion_results.py` | tables, identification of the model of each row, new data, saving, interpretation, failures, comparison of levels |
| `test_export.py` | identification of every joined row, comparable samples, files read back without differences; both files are replaced only when they are complete |
| `test_workflow.py` | complete workflows and recorded results |
| `test_documentation.py` | complete docstrings; every example is executed, and the notebooks have no warnings; tables of defaults, of parameters, of versions and of the effects on the synthetic data are equal to the code; the citations and the changelog have the current version; links lead to existing files and sections, and those of the README are absolute, as PyPI requires |

## Principles

- The expected value comes from an independent source: calculation by hand, another library or a mathematical
  property. It never comes from the function being tested.
- Statistical behavior is verified with several seeds.
- Error messages are part of the behavior. They state the place of the mistake and the correction, and do not contain names
  that are unknown to the user, which is verified by the fixture `readable`.
- Tests that take more than a few seconds have the marker `slow`.

## Recorded results

`tests/golden/` contains the results of complete cases: four individual models in `reference_metrics.json` and seven
fusions in `reference_fusions.json`. If they change without a reason, a defect was introduced. After a **deliberate**
change, record them again and review the differences:

```bash
pytest tests/test_workflow.py --update-golden
git diff tests/golden
```

## Tables of the documentation

The numerical tables of the pages about fusion, cross-validation and synthetic data are generated:

```bash
python tools/build_fusion_tables.py            # show the tables
python tools/build_fusion_tables.py --write    # update the pages
```

Run the tool again after a change that affects numerical results, and review the text around the tables.

The cases of [What happens in each situation](tuning.md#what-happens-in-each-situation) are not generated, but verified: the code of each
row is executed. To add a case, write a row in the page; the test needs no change. The same applies to the table of cases of the extractor in
[Mid-level fusion](mid_level_fusion.md#where-each-setting-comes-from).

## Figures of the documentation

The figures of the page about synthetic data are in `docs/images/` and are drawn by a script:

```bash
python tools/build_synthetic_figures.py            # draw all figures
python tools/build_synthetic_figures.py counts     # draw one of them
```

The tests verify that the steps drawn lead to the data of the package and that every figure is used, but not the content of the images, which varies with
the version of Matplotlib. Execute the script after a change in the generator, and look at the figures.

## Notebooks

The tests execute the code of the notebooks in `examples/` and verify that the stored results come from one complete execution. They do
**not** compare the stored numbers with the new ones, because the elapsed times and the last digits vary. After a change that affects numerical
results or messages, execute the notebooks again from beginning to end, save them and review the text around the results.

## Do the tests detect defects?

`tools/check_bug_detection.py` copies the package to a temporary folder, introduces one defect at a time and
verifies that the tests fail. A defect that survives reveals a gap in the tests. When a new defect is
corrected, add it to the list of the tool. Each entry states the tests that must detect it, either a whole file
(`"fusion_leakage"`) or a single test (`"fusion_exact::test_mid_level"`), which is faster.
