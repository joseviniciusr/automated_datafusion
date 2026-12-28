# Genetic search

`GeneticSearch` uses the library [sklearn-genetic-opt](https://sklearn-genetic-opt.readthedocs.io/). A
population of candidates evolves: the best are selected, combined (crossover) and occasionally changed at
random (mutation).

It requires many more fits than the random search. It is useful when the random search has already shown
promising results and a finer adjustment is worth the time.

## Basic use

```python
from auto_datafusion import AutoScaler, GeneticSearch, Regressor, Tuner, load_recipe
from sklearn.svm import SVR

data = load_recipe("small_sample")
X, y = data.X["source_1"], data.y

tuner = Tuner(
    Regressor(SVR(), AutoScaler()),
    search=GeneticSearch(population_size=10, generations=5),
    space={**Regressor(SVR()).default_space(), "kernel": "rbf"},      # C, epsilon and gamma are optimized
    random_state=0,
    verbose=0,
).fit(X, y)
print(tuner.best_params_, tuner.stop_reason_)
```

| Argument | Default | Effect |
|---|---|---|
| `population_size` | 30 | more candidates per generation |
| `generations` | 20 | maximum number of generations |
| `crossover_probability` | 0.8 | combination of good candidates |
| `mutation_probability` | 0.1 | exploration of new regions |
| `tournament_size` | 3 | larger values favor the current best |
| `elitism` | True | the best candidates are preserved |

About `population_size × (1 + 2 × generations)` candidates are proposed if the search is not interrupted.

## Stopping on a plateau

By default, the search ends when `patience` consecutive generations (5) bring no improvement larger than
`min_delta` (0.01) times the standard deviation of the calibration target. Successive small gains accumulate.
Use `early_stopping=False` to execute all generations.

`tuner.stop_reason_` is `"completed"`, `"plateau"`, `"space_exhausted"` (no new candidates exist) or
`"callback"`.

## Other features of the library

Callbacks and any option that does not conflict with the tuner may be used:

```python
from sklearn_genetic.callbacks import ConsecutiveStopping
from sklearn_genetic.schedules import ExponentialAdapter

search = GeneticSearch(
    population_size=8,
    generations=4,
    callbacks=[ConsecutiveStopping(generations=3, metric="fitness_max")],
    ga_options={
        "algorithm": "eaSimple",
        "mutation_probability": ExponentialAdapter(0.8, 0.2, 0.1),
        "warm_start_configs": [{"C": 10.0, "epsilon": 0.1, "gamma": 0.01}],
    },
)
advanced = Tuner(
    Regressor(SVR(), AutoScaler()),
    search=search,
    space={**Regressor(SVR()).default_space(), "kernel": "rbf"},
    random_state=0,
    verbose=0,
).fit(X, y)
```

Some options are refused in `ga_options`, with an explanation:

| Options | Where to define them |
|---|---|
| `estimator`, `param_grid`, `cv`, `random_state`, `n_jobs`, `verbose` | `Tuner` |
| `population_size`, `generations`, probabilities (except schedules), `tournament_size`, `elitism` | `GeneticSearch` |
| `scoring`, `criteria`, `refit`, `objective_metric`, `final_selection*` | the rule is given by `criterion` |
| `error_score`, `return_train_score`, `optimizer_backend`, `*_config` | controlled by the package |

## Original object

`tuner.optimizer_` is the `GASearchCV` object, which can be used with the plots of the library. Its scores are
**negative mean losses** (for RMSECV, minus the mean squared error). It is not refitted: use the tuner to
predict.

```python
print(len(advanced.optimizer_.history["gen"]))
```

## In a data fusion

`HighLevelFusion(tuner=Tuner(search=GeneticSearch()))` optimizes every SVM and RF of the fusion with the same options. Each
model has its own independent search, which starts from the beginning, with its own copy of the callbacks. PLS is
optimized by trying all numbers of latent variables, and MLR is optimized only if `space` has an entry for it.

The time multiplies: with 4 sources and SVM as the final model, a fusion executes 11 to 15 genetic searches, depending on
the level. All candidates are stored in `search_history` of each model, whereas the `GASearchCV` objects are not kept. See
[Optimization](fusion.md#optimization).

## Precautions taken by the package

The library reseeds the global random generators and catches Ctrl+C. The tuner restores the former and
propagates the latter.
