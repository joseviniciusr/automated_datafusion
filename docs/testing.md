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
| `test_models.py` | agreement with scikit-learn, interpretation tools, official checks of scikit-learn |
| `test_spaces.py` | notation, types, default intervals |
| `test_search.py` | agreement with scikit-learn, criterion, reproducibility, genetic algorithm |
| `test_tuning.py` | absence of leakage, independence of units, treatment of PLS |
| `test_results.py` | consistency of tables, saving and loading in another process |
| `test_messages.py` | silence, content of the messages, logging |
| `test_datasets.py` | statistical properties of the synthetic data, recipes |
| `test_known_bugs.py` | errors that are common in this type of analysis do not occur |
| `test_workflow.py` | complete workflows and recorded results |
| `test_documentation.py` | complete docstrings; every example is executed |

## Principles

- The expected value comes from an independent source: calculation by hand, another library or a mathematical
  property. It never comes from the function being tested.
- Statistical behavior is verified with several seeds.
- Tests that take more than a few seconds have the marker `slow`.

## Recorded results

`tests/golden/reference_metrics.json` contains the results of four complete cases. If they change without a
reason, a defect was introduced. After a **deliberate** change, record them again and review the differences:

```bash
pytest tests/test_workflow.py --update-golden
git diff tests/golden
```

## Do the tests detect defects?

`tools/check_bug_detection.py` copies the package to a temporary folder, introduces one defect at a time and
verifies that the tests fail. A defect that survives reveals a gap in the tests. When a new defect is
corrected, add it to the list of the tool.
