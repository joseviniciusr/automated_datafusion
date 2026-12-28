"""Search strategies: candidates, criterion, reproducibility and the genetic algorithm."""

import random
import signal

import numpy as np
import pytest
from scipy.stats import loguniform
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV
from sklearn.svm import SVR
from sklearn_genetic import GASearchCV
from sklearn_genetic.callbacks import ConsecutiveStopping
from sklearn_genetic.callbacks.base import BaseCallback
from sklearn_genetic.schedules import ExponentialAdapter

from auto_datafusion import (
    GeneticSearch,
    GridSearch,
    PLSRegressor,
    RandomSearch,
    RFRegressor,
    SVMRegressor,
    Tuner,
)

SPACE = {"C": (0.1, 1000, "log"), "epsilon": (0.01, 1, "log"), "gamma": "scale", "kernel": "rbf"}


def tune(data, search, model=None, space=SPACE, **options):
    """Run a silent tuner with a fixed seed."""
    settings = {"random_state": 0, "verbose": 0, **options}
    return Tuner(model or SVMRegressor(), search=search, space=space, **settings).fit(*data)


def small_genetic(**options):
    """Genetic search that takes a fraction of a second."""
    return GeneticSearch(**{"population_size": 8, "generations": 4, **options})


# ----------------------------------------------------------------------- random and grid
def test_random_search_equals_scikit_learn(small):
    X, y = small
    # 40 samples in 5 folds: equal sizes, for which both averages coincide.
    reference = RandomizedSearchCV(
        SVR(),
        {"C": loguniform(0.1, 1000), "epsilon": loguniform(0.01, 1)},
        n_iter=25,
        cv=KFold(5, shuffle=True, random_state=0),
        scoring="neg_mean_squared_error",
        random_state=0,
    ).fit(X, y)
    tuner = tune(small, RandomSearch(25))
    assert {k: tuner.best_params_[k] for k in ("C", "epsilon")} == reference.best_params_
    np.testing.assert_allclose(
        tuner.search_history_["rmsecv"], np.sqrt(-reference.cv_results_["mean_test_score"])
    )


def test_grid_search_equals_scikit_learn(small):
    X, y = small
    values = {"C": [1, 10, 100], "epsilon": [0.01, 0.1, 0.5]}
    folds = KFold(5, shuffle=True, random_state=0)
    reference = GridSearchCV(SVR(), values, cv=folds, scoring="neg_mean_squared_error").fit(X, y)
    tuner = tune(small, GridSearch(), space={**SPACE, **values})
    assert len(tuner.search_history_) == 9
    assert {k: tuner.best_params_[k] for k in values} == reference.best_params_


def test_grid_search_evaluates_repeated_options_once(small):
    space = {**SPACE, "C": [1, 10, 1], "epsilon": 0.1}
    assert tune(small, GridSearch(), space=space).search_history_["C"].tolist() == [1, 10]


@pytest.mark.parametrize("search", [GridSearch(), RandomSearch(5), small_genetic()], ids=repr)
def test_the_number_and_the_fraction_are_different_options(search, small):
    """In a forest, 1 means one variable and 1.0 means all of them."""
    space = {"max_features": [1, 1.0, 1]}
    history = tune(small, search, RFRegressor(n_estimators=5), space).search_history_
    errors = {}
    for value, error in zip(history["max_features"], history["rmsecv"], strict=True):
        errors.setdefault(type(value), set()).add(error)
    assert set(errors) == {int, float}
    assert len(errors[int] | errors[float]) == 2
    if isinstance(search, GridSearch):
        assert list(map(type, history["max_features"])) == [int, float]


@pytest.mark.parametrize("scale", [False, True])
def test_pls_equals_scikit_learn(scale, small, fits):
    X, y = small
    folds = KFold(5, shuffle=True, random_state=0)
    reference = GridSearchCV(
        PLSRegression(scale=scale), {"n_components": range(1, 7)}, cv=folds, scoring="neg_mean_squared_error"
    ).fit(X, y)
    fits.clear()
    tuner = tune(small, None, PLSRegressor(scale=scale), space=None)
    # One fit for each number and fold, the held-out predictions of the winner and the final model.
    assert fits == ["PLSRegression"] * (6 * 5 + 5 + 1)
    np.testing.assert_allclose(
        tuner.search_history_["rmsecv"], np.sqrt(-reference.cv_results_["mean_test_score"])
    )
    assert tuner.best_params_ == reference.best_params_
    np.testing.assert_allclose(tuner.predict(X), reference.predict(X))
    in_space = tune(small, None, PLSRegressor(), space={"n_components": (1, 6), "scale": scale})
    np.testing.assert_array_equal(in_space.predict(X), tuner.predict(X))


def test_pls_grid_equals_separate_fits(small):
    X, y = small
    tuner = tune(small, GridSearch(), PLSRegressor(), space=None, cv=7)
    for n_components, score in tuner.search_history_[["n_components", "rmsecv"]].to_numpy():
        predictions = np.empty_like(y)
        for train, test in tuner.folds_:
            model = PLSRegressor(int(n_components)).fit(X[train], y[train])
            predictions[test] = model.predict(X[test])
        assert score == pytest.approx(np.sqrt(np.mean((y - predictions) ** 2)))


def test_pls_values_may_be_an_arbitrary_list(small):
    tuner = tune(small, None, PLSRegressor(), space={"n_components": [5, 1, 3]})
    full = tune(small, None, PLSRegressor(), space=None).search_history_
    selected = tuner.search_history_
    assert selected["n_components"].tolist() == [1, 3, 5]
    np.testing.assert_allclose(selected["rmsecv"], full["rmsecv"].iloc[[0, 2, 4]])


def test_one_standard_error_prefers_fewer_components(small):
    best = tune(small, GridSearch(), PLSRegressor(), space=None)
    simple = tune(small, GridSearch(one_standard_error=True), PLSRegressor(), space=None)
    table = best.search_history_
    minimum = table.loc[table["rmsecv"].idxmin()]
    limit = minimum["rmsecv"] + minimum["fold_sd"] / np.sqrt(5)
    expected = table.loc[table["rmsecv"] <= limit, "n_components"].min()
    assert simple.best_params_["n_components"] == expected < best.best_params_["n_components"]
    with pytest.raises(ValueError, match="a model that searches a single integer"):
        tune(small, GridSearch(True), space={**SPACE, "C": [1], "epsilon": [0.1, 1]})


def test_one_standard_error_step_by_step(linear):
    """The numbers of the example in ``docs/tuning.md``, obtained from scikit-learn."""
    X, y = linear.X["source_2"].to_numpy()[:80], linear.y.to_numpy()[:80]
    folds = list(KFold(5, shuffle=True, random_state=1).split(X))
    squares = np.array([
        [np.mean((y[test] - PLSRegression(a, scale=False).fit(X[train], y[train]).predict(X[test])) ** 2)
         for train, test in folds]
        for a in range(1, 7)
    ])  # fmt: skip
    rmsecv, deviation = np.sqrt(squares.mean(axis=1)), np.sqrt(squares).std(axis=1, ddof=1)
    limit = rmsecv.min() + deviation[rmsecv.argmin()] / np.sqrt(5)
    space, options = {"n_components": (1, 6)}, {"random_state": 1}
    standard = tune((X, y), GridSearch(), PLSRegressor(), space, **options)
    simple = tune((X, y), GridSearch(one_standard_error=True), PLSRegressor(), space, **options)
    np.testing.assert_allclose(simple.search_history_["rmsecv"], rmsecv)
    np.testing.assert_allclose(simple.search_history_["fold_sd"], deviation)
    assert standard.best_params_["n_components"] == rmsecv.argmin() + 1 == 2
    assert simple.best_params_["n_components"] == np.flatnonzero(rmsecv <= limit)[0] + 1 == 1
    shuffled = {"n_components": [5, 1, 6, 2, 4, 3]}
    again = tune((X, y), GridSearch(one_standard_error=True), PLSRegressor(), shuffled, **options)
    assert again.best_params_ == simple.best_params_


@pytest.mark.filterwarnings("ignore:Solver terminated early")
def test_default_grid_of_the_svm_equals_scikit_learn(small):
    """The complete grid of 96 combinations has the same winner as the 60 distinct candidates."""
    X, y = small
    scale, inverse = y.std(ddof=1), 1 / (6 * X.var())
    values = {
        "kernel": ["rbf", "linear"],
        "C": scale * np.array([0.1, 1, 10, 100]),
        "epsilon": scale * np.array([0.01, np.sqrt(0.01 * 0.5), 0.5]),
        "gamma": inverse * np.array([0.01, 0.1, 1, 10]),
    }
    folds = KFold(5, shuffle=True, random_state=0)
    reference = GridSearchCV(
        SVR(max_iter=100_000), values, cv=folds, scoring="neg_mean_squared_error"
    ).fit(X, y)
    tuner = tune(small, GridSearch(), space=None)
    history = tuner.search_history_
    assert len(reference.cv_results_["params"]) == 96
    assert history["kernel"].value_counts().to_dict() == {"rbf": 48, "linear": 12}
    assert tuner.best_score_ == pytest.approx(np.sqrt(-reference.best_score_))
    for name in ("C", "epsilon"):
        assert tuner.best_params_[name] == pytest.approx(reference.best_params_[name])
    # No distinct model was lost: every score of the complete grid is present.
    complete = np.sqrt(-reference.cv_results_["mean_test_score"])
    distance = np.abs(complete[:, None] - history["rmsecv"].to_numpy()).min(axis=1)
    assert (distance < 2e-4 * complete).all()  # The solver has a tolerance of 1e-3.


def test_default_grid_of_the_forest(small):
    tuner = tune(small, GridSearch(), RFRegressor(n_estimators=3), space=None)
    history = tuner.search_history_
    assert len(history) == 16 == len(history.drop_duplicates(["max_features", "min_samples_leaf"]))
    assert tuner.best_score_ == pytest.approx(history["rmsecv"].min())


def test_repeated_models_depend_on_the_kernel(small):
    space = {"C": 1, "epsilon": 0.1, "gamma": [0.01, 0.1], "degree": [2, 3], "kernel": None}
    expected = {"linear": 1, "rbf": 2, "sigmoid": 2, "poly": 4}
    for kernel, count in expected.items():
        # Two values of C, because without them there is nothing to be searched in the linear kernel.
        values = {**space, "kernel": kernel, "C": [1, 2]}
        assert len(tune(small, GridSearch(), space=values).search_history_) == 2 * count, kernel


@pytest.mark.filterwarnings("ignore:Solver terminated early")
def test_default_grid_does_not_depend_on_the_unit_of_the_target(small):
    X, y = small
    space = {**SVMRegressor.default_space(), "kernel": "rbf"}
    one, other = (
        tune((X, unit * y), GridSearch(), SVMRegressor(tol=1e-6 * unit), space)
        for unit in (1, 1000)
    )
    assert other.best_score_ == pytest.approx(1000 * one.best_score_, rel=1e-4)
    np.testing.assert_allclose(other.predict(X), 1000 * one.predict(X), rtol=1e-4)


# ------------------------------------------------------------------------------- criterion
@pytest.mark.parametrize("criterion", ["rmsecv", "maecv"])
@pytest.mark.parametrize("search", [RandomSearch(8), small_genetic(generations=2)])
def test_criterion_equals_the_reported_value(search, criterion, small):
    X, y = small[0][:37], small[1][:37]  # Folds of different sizes: 8, 8, 7, 7, 7.
    tuner = tune((X, y), search, criterion=criterion)
    errors = y - tuner.cv_predictions_
    reported = np.sqrt(np.mean(errors**2)) if criterion == "rmsecv" else np.mean(np.abs(errors))
    assert tuner.best_score_ == pytest.approx(reported, rel=1e-12)
    assert tuner.search_history_[criterion].min() == pytest.approx(reported, rel=1e-9)


def test_folds_of_different_sizes_are_weighted(small):
    """The average of the folds, without weights, would give another value."""
    X, y = small[0][:11].copy(), small[1][:11].copy()
    y[0] += 40
    tuner = tune((X, y), RandomSearch(5), cv=3)
    errors = y - tuner.cv_predictions_
    unweighted = np.sqrt(np.mean([np.mean(errors[test] ** 2) for _, test in tuner.folds_]))
    assert tuner.best_score_ == pytest.approx(np.sqrt(np.mean(errors**2)))
    assert abs(tuner.best_score_ - unweighted) > 1e-3


# ------------------------------------------------------------------------- reproducibility
@pytest.mark.parametrize(
    ("search", "model", "space"),
    [
        (RandomSearch(8), SVMRegressor(), SPACE),
        (small_genetic(), SVMRegressor(), SPACE),
        (RandomSearch(3), RFRegressor(n_estimators=5), {"max_depth": [2, 4]}),
        (None, PLSRegressor(), None),
    ],
    ids=["random", "genetic", "forest", "pls"],
)
def test_same_seed_gives_the_same_result_with_any_number_of_threads(search, model, space, small):
    one, two = (tune(small, search, model, space, n_jobs=n) for n in (1, 3))
    assert one.best_params_ == two.best_params_
    np.testing.assert_array_equal(one.cv_predictions_, two.cv_predictions_)
    np.testing.assert_array_equal(one.predict(small[0]), two.predict(small[0]))
    np.testing.assert_allclose(one.search_history_["rmsecv"], two.search_history_["rmsecv"])


def test_seeds_change_the_candidates(small):
    first, second = (tune(small, RandomSearch(5), random_state=s) for s in (0, 1))
    assert set(first.search_history_["C"]).isdisjoint(second.search_history_["C"])


# -------------------------------------------------------------------------- failing candidates
@pytest.mark.parametrize("search", [RandomSearch(12), small_genetic()], ids=["random", "genetic"])
def test_failing_candidates_are_discarded(search, small, monkeypatch):
    original = SVMRegressor._make_estimator

    def fragile(self):
        if self.C < 10:
            raise ValueError("deliberate failure")
        return original(self)

    monkeypatch.setattr(SVMRegressor, "_make_estimator", fragile)
    with pytest.warns(UserWarning, match="candidates failed.*deliberate failure"):
        tuner = tune(small, search)
    history = tuner.search_history_
    assert tuner.best_params_["C"] >= 10
    assert history.loc[history["C"] < 10, "rmsecv"].isna().all()
    assert history.loc[history["C"] >= 10, "rmsecv"].notna().all()


@pytest.mark.parametrize(
    ("search", "model"),
    [(RandomSearch(12), SVMRegressor()), (small_genetic(), SVMRegressor()), (None, PLSRegressor())],
    ids=["random", "genetic", "grid"],
)
def test_error_when_all_candidates_fail_shows_the_cause(search, model, small, monkeypatch):
    def broken(self):
        raise RuntimeError("deliberate failure")

    monkeypatch.setattr(type(model), "_make_estimator", broken)
    with pytest.raises(ValueError, match="candidates failed.*RuntimeError: deliberate failure"):
        tune(small, search, model, SPACE if isinstance(model, SVMRegressor) else None)


# ------------------------------------------------------------------------ genetic algorithm
def generations(tuner):
    """Number of generations after the initial population."""
    return len(tuner.optimizer_.history["gen"]) - 1


def test_genetic_search_finds_a_good_region(small):
    tuner = tune(small, GeneticSearch(population_size=12, generations=8))
    random_best = tune(small, RandomSearch(60)).best_score_
    assert tuner.best_score_ < 1.1 * random_best
    assert isinstance(tuner.optimizer_, GASearchCV)


def test_plateau_can_be_enabled_and_disabled(small):
    options = {"generations": 9, "patience": 2, "min_delta": 0.5}
    stopped = tune(small, small_genetic(**options))
    complete = tune(small, small_genetic(early_stopping=False, **options))
    assert stopped.stop_reason_ == "plateau"
    # The first generation is always an improvement; the next two are not.
    assert generations(stopped) == 2
    assert complete.stop_reason_ == "completed"
    assert generations(complete) == 9


@pytest.mark.filterwarnings("ignore:Solver terminated early")
def test_plateau_threshold_follows_the_unit_of_the_target(small):
    X, y = small
    search = small_genetic(generations=10, patience=2, min_delta=0.02)
    one = tune((X, y), search, space=None)
    thousand = tune((X, 1000 * y), search, space=None)
    assert generations(one) == generations(thousand)


@pytest.mark.parametrize("criterion", ["rmsecv", "maecv"])
def test_small_improvements_accumulate(criterion, small):
    """The reference moves only when the total gain becomes relevant."""
    from auto_datafusion._logging import Reporter
    from auto_datafusion.search import SearchProblem, _GenerationMonitor
    from auto_datafusion.tasks import REGRESSION

    y = np.array([0.0, 1.0] * 20)
    problem = SearchProblem(
        None, small[0], y, [], REGRESSION.get_criterion(criterion), None, 0, 1, Reporter(0, "t")
    )
    monitor = _GenerationMonitor(problem, GeneticSearch(patience=3, min_delta=0.1))
    step = 0.3 * monitor.tolerance  # Four steps exceed the tolerance, one does not.
    values = 5 - step * np.arange(12)
    losses = values**2 if criterion == "rmsecv" else values
    assert not any(monitor.on_step({"fitness_best": -loss}) for loss in losses[:3])
    monitor = _GenerationMonitor(problem, GeneticSearch(patience=4, min_delta=0.1))
    assert not any(monitor.on_step({"fitness_best": -loss}) for loss in losses)
    monitor = _GenerationMonitor(problem, GeneticSearch(patience=4, min_delta=0.1))
    assert [monitor.on_step({"fitness_best": -losses[0]}) for _ in range(5)] == [False] * 4 + [True]


def test_native_callbacks_are_executed(small):
    callback = ConsecutiveStopping(generations=1, metric="fitness_max")
    search = small_genetic(generations=15, early_stopping=False, callbacks=callback)
    tuner = tune(small, search)
    assert tuner.stop_reason_ == "callback"
    assert generations(tuner) < 15


def test_library_options_are_forwarded(small):
    warm = {"C": 123.0, "epsilon": 0.05}
    options = {
        "algorithm": "eaSimple",
        "warm_start_configs": [warm],
        "mutation_probability": ExponentialAdapter(0.8, 0.2, 0.1),
    }
    tuner = tune(small, small_genetic(ga_options=options))
    assert tuner.optimizer_.algorithm == "eaSimple"
    assert tuner.optimizer_.mutation_probability is options["mutation_probability"]
    assert 123.0 in tuner.search_history_["C"].tolist()


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("scoring", "criterion"),
        ("refit", "criterion"),
        ("final_selection", "criterion"),
        ("final_selection_cv", "criterion"),
        ("cv", "Tuner"),
        ("param_grid", "'space' in the Tuner"),
        ("n_jobs", "Tuner"),
        ("population_size", "directly in GeneticSearch"),
        ("mutation_probability", "directly in GeneticSearch"),
        ("error_score", "controlled by the package"),
        ("evolution_config", "controlled by the package"),
        ("local_serch", "Did you mean 'local_search'"),
    ],
)
def test_reserved_and_unknown_options_are_explained(name, message, small):
    with pytest.raises(ValueError, match=message):
        tune(small, small_genetic(ga_options={name: 0.5}))


def test_every_option_of_the_library_is_either_accepted_or_reserved():
    """A new version of the library must not introduce unnoticed conflicts."""
    import inspect

    from auto_datafusion import search

    reserved = {
        *search._SET_IN_TUNER,
        *search._SET_IN_STRATEGY,
        *search._SELECTION_RULE,
        *search._NOT_SUPPORTED,
    }
    available = set(inspect.signature(GASearchCV.__init__).parameters) - {"self"}
    assert reserved <= available


@pytest.mark.parametrize("search", [RandomSearch(2), small_genetic(generations=1)])
def test_global_random_generators_are_preserved(search, small):
    random.seed(1), np.random.seed(1)
    expected = random.random(), np.random.random()
    random.seed(1), np.random.seed(1)
    tune(small, search)
    assert (random.random(), np.random.random()) == expected


@pytest.mark.parametrize("n_jobs", [1, 3])
@pytest.mark.parametrize("generation", [0, 1, 2])
def test_ctrl_c_interrupts_the_genetic_search(generation, n_jobs, small):
    """From generation 1 on, the library catches the interruption and must not hide it."""

    class Interrupt(BaseCallback):
        def on_step(self, record=None, logbook=None, estimator=None):
            if len(logbook) == generation + 1:
                signal.raise_signal(signal.SIGINT)

    handler = signal.getsignal(signal.SIGINT)
    tuner = Tuner(
        SVMRegressor(), small_genetic(callbacks=[Interrupt()]), SPACE, verbose=0, n_jobs=n_jobs
    )
    with pytest.raises(KeyboardInterrupt):
        tuner.fit(*small)
    assert not hasattr(tuner, "best_model_")
    assert signal.getsignal(signal.SIGINT) is handler


def test_ctrl_c_interrupts_the_random_search(small, monkeypatch):
    def interrupted(self):
        raise KeyboardInterrupt

    monkeypatch.setattr(SVMRegressor, "_make_estimator", interrupted)
    with pytest.raises(KeyboardInterrupt):
        tune(small, RandomSearch(5))


@pytest.mark.parametrize(
    "search",
    [
        RandomSearch(0),
        RandomSearch(2.5),
        GeneticSearch(population_size=1),
        GeneticSearch(generations=0),
        GeneticSearch(patience=0),
        GeneticSearch(min_delta=-1),
    ],
)
def test_invalid_settings_of_the_strategies(search, small):
    with pytest.raises(ValueError, match="must be"):
        tune(small, search)
