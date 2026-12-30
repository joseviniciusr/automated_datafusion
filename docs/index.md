# Documentation

## For users

| Page | Question it answers |
|---|---|
| [Getting started](getting_started.md) | How do I go from data to a validated model? |
| [Concepts](concepts.md) | What do calibration, cross-validation, RMSECV and leakage mean here? |
| [Preprocessing](preprocessing.md) | Which steps are available, in which **order** should they be, and what do the messages about them mean? |
| [Models](models.md) | What do PLS, SVM, RF and MLR offer, and how do I use any other model? |
| [Tuning](tuning.md) | How are hyperparameters chosen, how do I define what is optimized, and what does each warning mean? |
| [Genetic search](genetic_search.md) | How do I control the genetic algorithm? |
| [Metrics](metrics.md) | How is each figure of merit computed? |
| [Results](results.md) | How do I read results, join them in tables for a paper, save and load them? |
| [Data fusion](fusion.md) | How do I combine several sources, and what does each argument do? |
| [Low-level fusion](low_level_fusion.md) | How are the variables of the sources joined, and how should they be scaled? |
| [Mid-level fusion](mid_level_fusion.md) | How are the scores of the sources obtained and validated, should they come from PLS or PCR, and how many should there be? |
| [High-level fusion](high_level_fusion.md) | How are the predictions of the sources combined, and what is `oof`? |
| [Synthetic data](synthetic_data.md) | How are the artificial spectra and their target generated, and what does each argument test? |

## Example notebooks

They can be read on GitHub or executed after `pip install -e ".[examples]"`, from the root of the repository.

| Notebook | Question it answers |
|---|---|
| [Individual models](../examples/01_individual_models.ipynb) | How do I optimize a model, define its search space and choose the search strategy? |
| [Data fusion](../examples/02_data_fusion.ipynb) | How do I execute the three levels, with and without optimization, and read their results? |
| [Refining a fusion](../examples/03_fusion_refinement.ipynb) | Which sensors are worthwhile, and which settings improve their fusion? |
| [Other models](../examples/04_other_models.ipynb) | How do I use a model without a default search space, such as Ridge or a neural network? |

## For developers

| Page | Question it answers |
|---|---|
| [Architecture](architecture.md) | How is the code organized, and how do I extend it? |
| [Testing](testing.md) | How do I run the tests, and what do they guarantee? |
| [Decisions](decisions.md) | Why was each choice made, and on which evidence? |

All examples in these pages and in the notebooks are executed by the tests, so they correspond to the current version.
