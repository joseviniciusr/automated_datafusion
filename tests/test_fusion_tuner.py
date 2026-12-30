"""Fusion: one tuner for all models, exhaustive PLS and the three forms of ``source_models``."""

import inspect
from collections import Counter

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline

from auto_datafusion import (
    AutoScaler, GeneticSearch, GridSearch, HighLevelFusion, LowLevelFusion, MidLevelFusion, RandomSearch,
    Tuner, fit_report,
)
from auto_datafusion.models.base import name_of
from auto_datafusion.models.profiles import PROFILES, Profile
from auto_datafusion.spaces import Integer
from factories import mlr_model, pls_model, rf_model, svr_model

pytestmark = pytest.mark.filterwarnings("ignore:Solver terminated early")

LEVELS = [LowLevelFusion, MidLevelFusion, HighLevelFusion]
QUIET = {"random_state": 0, "verbose": 0}
PAIR = ("a", "b")
FEW = Tuner(search=RandomSearch(3))
SMALL_GA = GeneticSearch(population_size=4, generations=2)


@pytest.fixture(scope="module")
def four():
    """Four small sources, for the number of optimizations stated in the documentation."""
    rng = np.random.RandomState(0)
    X = {name: rng.normal(size=(40, 4)) for name in "abcd"}
    return X, sum(table[:, 0] for table in X.values()) + 0.1 * rng.normal(size=40)


# ----------------------------------------------------------------------------------- defaults
def same(one, other):
    """Require identical figures of merit and predictions."""
    pd.testing.assert_frame_equal(one.ranking, other.ranking)
    pd.testing.assert_frame_equal(one.predictions, other.predictions)


@pytest.mark.parametrize("fusion", LEVELS)
def test_omitted_arguments_equal_the_documented_defaults(sources, fusion):
    X, y, *_ = sources
    written = {
        "model": pls_model() if fusion is LowLevelFusion else mlr_model(),
        "preprocessing": None,
        "fused_preprocessing": AutoScaler(),
        "fused_per_source": True,
        "tuner": Tuner(search=None, space=None, criterion="rmsecv", scale_space_to_data=True),
        "combinations": "all",
        "cv": 5,
        "n_jobs": 1,
    }
    if fusion is MidLevelFusion:
        written["extractor"] = pls_model()
    if fusion is HighLevelFusion:
        written |= {"source_models": pls_model(), "oof": True}
    signature = set(inspect.signature(fusion).parameters)
    assert signature == set(written) | {"random_state", "verbose"}
    same(fusion(**QUIET).run(X, y), fusion(**written, **QUIET).run(X, y))


@pytest.mark.parametrize("name", ["preprocessing", "fused_preprocessing", "tuner"])
def test_none_and_false_are_equivalent(sources, name):
    X, y, *_ = sources
    models = {"model": svr_model(C=5), "source_models": pls_model(3)}
    results = [
        HighLevelFusion(**models, **{"tuner": None, name: value}, **QUIET).run(X, y)
        for value in (None, False)
    ]
    same(*results)


@pytest.mark.parametrize("fusion", LEVELS)
def test_default_objects_are_not_shared(fusion):
    one, other = fusion(), fusion()
    for name in ("tuner", "fused_preprocessing", "model"):
        assert getattr(one, name) is not getattr(other, name)
    one.tuner.criterion = "maecv"
    one.fused_preprocessing.ddof = 0
    assert other.tuner.criterion == "rmsecv" and other.fused_preprocessing.ddof == 1
    assert fusion().tuner.criterion == "rmsecv"
    given = Tuner()
    assert fusion(tuner=given).tuner is given


def test_objects_and_data_of_the_user_are_not_modified(sources):
    X, y, new, y_new = sources
    objects = {
        "model": rf_model(n_estimators=5),
        "source_models": [pls_model(), svr_model(preprocessing=AutoScaler())],
        "preprocessing": {"a": AutoScaler()},
        "fused_preprocessing": [AutoScaler()],
        "tuner": Tuner(search=RandomSearch(2), space={"SVR": {"C": (1, 9), "epsilon": 1}}),
    }
    before = {name: repr(value) for name, value in objects.items()}
    copies = [{name: table.copy() for name, table in part.items()} for part in (X, new)]
    HighLevelFusion(**objects, **QUIET).run(X, y, new, y_new)
    assert {name: repr(value) for name, value in objects.items()} == before
    assert not hasattr(objects["model"], "estimator_")
    assert not hasattr(objects["preprocessing"]["a"], "scale_")
    for part, copy in zip((X, new), copies):
        for name in part:
            pd.testing.assert_frame_equal(part[name], copy[name])


# ----------------------------------------------------------------------- number of optimizations
SVM, RF, PLS, MLR = (
    svr_model(),
    rf_model(n_estimators=3),
    pls_model(),
    mlr_model(),
)


def only(**space):
    """Tuner of few candidates in which the space of some models is given."""
    return Tuner(search=RandomSearch(3), space=space)


EACH = {"a": SVM, "b": PLS, "c": PLS, "d": MLR}
COUNTS = {
    "low-pls": (LowLevelFusion(tuner=FEW), 4, 11),
    "low-svm": (LowLevelFusion(SVM, tuner=FEW), 4, 11),
    "low-mlr": (LowLevelFusion(MLR, tuner=FEW), 0, 0),
    "mid": (MidLevelFusion(tuner=FEW), 4, 0),
    "mid-svm": (MidLevelFusion(SVM, tuner=FEW), 4, 11),
    "high": (HighLevelFusion(tuner=FEW), 4, 0),
    "high-svm": (HighLevelFusion(SVM, SVM, tuner=FEW), 4, 11),
    "high-dictionary": (HighLevelFusion(MLR, EACH, tuner=FEW), 3, 0),
    "high-list": (HighLevelFusion(MLR, [PLS, SVM, RF], tuner=FEW), 12, 0),
    "high-list-svm": (HighLevelFusion(SVM, [PLS, SVM, RF], tuner=FEW), 12, 11),
    "low-svm-off": (LowLevelFusion(SVM, tuner=None), 0, 0),
    "low-pls-off": (LowLevelFusion(PLS, tuner=None), 0, 0),
    "mid-svm-off": (MidLevelFusion(SVM, tuner=None), 0, 0),
    "high-list-off": (HighLevelFusion(SVM, [PLS, SVM, RF], tuner=None), 0, 0),
    "low-pls-fixed": (LowLevelFusion(PLS, tuner=only(PLSRegression={"n_components": 3})), 0, 0),
    "mid-svm-empty": (MidLevelFusion(SVM, tuner=only(SVR={})), 4, 0),
    "mid-pls-empty": (MidLevelFusion(SVM, tuner=only(PLSRegression={})), 0, 11),
    "high-svm-fixed": (HighLevelFusion(SVM, [PLS, SVM, RF], tuner=only(SVR={"C": 3})), 8, 0),
    "high-mlr-fixed": (HighLevelFusion(tuner=only(LinearRegression={"positive": True})), 4, 0),
    "high-mlr-empty": (HighLevelFusion(tuner=only(LinearRegression={})), 4, 0),
    "high-mlr": (HighLevelFusion(tuner=only(LinearRegression={"positive": [True, False]})), 4, 11),
    "low-mlr-space": (LowLevelFusion(MLR, tuner=only(LinearRegression={"tol": (1e-6, 0.1)})), 4, 11),
    "low-pls-scale": (LowLevelFusion(tuner=only(PLSRegression={"scale": True, "n_components": [1, 2]})), 4, 11),
    "mid-pls-scale": (MidLevelFusion(tuner=only(PLSRegression={"scale": True})), 0, 0),
}


@pytest.mark.filterwarnings("ignore:RandomSearch has no effect")
@pytest.mark.filterwarnings("ignore:.*Regressor .*is going to use", "ignore:.*will not be optimized")
@pytest.mark.parametrize("case", COUNTS)
def test_number_of_optimizations(four, searches, case):
    fusion, in_sources, in_combinations = COUNTS[case]
    result = fusion.set_params(**QUIET).run(*four)
    assert len(searches) == in_sources + in_combinations
    assert result.metadata["n_optimizations"] == {
        "sources": in_sources,
        "combinations": in_combinations,
    }
    assert len(result.fusions) == 11 and result.failures.empty


# ------------------------------------------------------------------------ settings of the tuner
def test_strategy_reaches_all_models_with_all_its_options(sources, searches):
    X, y, *_ = sources
    search = GeneticSearch(population_size=4, generations=2, tournament_size=2)
    fusion = HighLevelFusion(SVM, {"a": SVM, "b": PLS, "c": RF}, tuner=Tuner(search=search), **QUIET)
    result = fusion.run(X, y)
    used = Counter((name_of(each.model), repr(each.search)) for each in searches)
    assert used == {
        ("SVR", repr(search)): 1 + 4,
        ("RandomForestRegressor", repr(search)): 1,
        ("PLSRegression", "GridSearch()"): 1,
    }
    assert result.sources["a"].metadata["search"] == repr(search)
    assert result.best.metadata["search"] == repr(search)
    # Each optimization is independent and keeps its own outcome.
    chosen = {str(result[names].best_params) for names in result.fusions}
    assert len(chosen) > 1
    assert result.sources["a"].search_history is not result.best.search_history


def test_space_applies_only_to_the_model_it_names(sources):
    X, y, *_ = sources
    svm = {"kernel": "linear", "C": (1, 2), "epsilon": 0.3}
    space = {"SVR": svm, "PLSRegression": {"n_components": (2, 4)}}
    tuner = Tuner(search=RandomSearch(3), space=space)
    result = HighLevelFusion(SVM, {"a": SVM, "b": PLS, "c": RF}, tuner=tuner, **QUIET).run(X, y)
    for fitted in (result.sources["a"], result.best):
        assert list(fitted.best_params) == ["C"] and 1 <= fitted.best_params["C"] <= 2
        parameters = fitted.metadata["parameters"]
        assert (parameters["kernel"], parameters["epsilon"]) == ("linear", 0.3)
        assert fitted.search_history["C"].between(1, 2).all()
    assert result.sources["b"].search_history["n_components"].tolist() == [2, 3, 4]
    assert "max_features" in result.sources["c"].best_params


# Hyperparameters that the default spaces do not contain, in the sources and in the final model.
OTHERS = {
    "RandomForestRegressor": ({"max_samples": (0.5, 0.9), "criterion": "absolute_error"}, {"max_samples"}),
    "PLSRegression": ({"n_components": (1, 2), "scale": True}, {"n_components"}),
    "SVR": ({"kernel": "poly", "degree": [1, 2], "C": 9, "epsilon": 0.2}, {"degree"}),
    "LinearRegression": ({"fit_intercept": [True, False], "tol": 1e-8}, {"fit_intercept"}),
}


@pytest.mark.parametrize("name", OTHERS)
@pytest.mark.parametrize("fusion", LEVELS)
def test_any_hyperparameter_is_optimized_in_every_level(sources, fusion, name):
    X, y, *_ = sources
    entry, searched = OTHERS[name]
    model = {"RandomForestRegressor": RF, "PLSRegression": PLS, "SVR": SVM, "LinearRegression": MLR}[name]
    arguments = {"source_models": model} if fusion is HighLevelFusion else {}
    tuner = Tuner(search=RandomSearch(2), space={name: entry})
    result = fusion(model, **arguments, tuner=tuner, **QUIET).run(X, y)
    fitted = [result.best] + ([] if fusion is MidLevelFusion and model is not PLS else [result["a"]])
    for each in fitted:
        assert set(each.search_history) - {"candidate", "rmsecv", "fold_sd"} == searched
        assert set(each.best_params) == searched
        parameters = each.model.estimator_.get_params()
        for parameter in entry.keys() - searched:
            assert parameters[parameter] == entry[parameter]


# Entry of the SVM in the space; what is searched; values of C of the two sources; epsilon.
RULE = {
    "tuner-off": (None, None, [10, 50], 0.4),
    "absent": (None, ["kernel", "C", "epsilon", "gamma"], None, None),
    "empty": ({"SVR": {}}, None, [10, 50], 0.4),
    "fixed": ({"SVR": {"C": 7}}, None, [7, 7], 0.4),
    "interval": ({"SVR": {"gamma": (0.01, 1, "log")}}, ["gamma"], [10, 50], 0.4),
    "both": ({"SVR": {"gamma": (0.01, 1, "log"), "epsilon": 0.2}}, ["gamma"], [10, 50], 0.2),
}


@pytest.mark.filterwarnings("ignore:.*will be ignored", "ignore:.*will not be optimized")
@pytest.mark.parametrize("case", RULE)
def test_what_is_optimized_in_a_fusion(sources, case):
    """The tuner states whether a model is optimized, and the space states what is optimized."""
    X, y, *_ = sources
    space, searched, values_of_c, epsilon = RULE[case]
    tuner = None if case == "tuner-off" else Tuner(search=RandomSearch(3), space=space)
    models = {"a": svr_model(C=10, epsilon=0.4), "b": svr_model(C=50, epsilon=0.4)}
    final = svr_model(C=20, epsilon=0.4)
    fusion = HighLevelFusion(final, models, tuner=tuner, **QUIET)
    result = fusion.run({name: X[name] for name in models}, y)
    fitted = [result["a"], result["b"], result.best]
    for each in fitted:
        if searched is None:
            assert each.search_history is None and each.best_params == {}
            continue
        varied = each.search_history.drop(columns=["candidate", "rmsecv", "fold_sd"])
        assert list(varied) == searched
        assert set(each.best_params) <= set(searched)
    estimators = [each.model.estimator_ for each in fitted]
    if values_of_c is not None:
        expected = [*values_of_c, 7 if case == "fixed" else 20]
        assert [estimator.C for estimator in estimators] == expected
        assert {estimator.epsilon for estimator in estimators} == {epsilon}


@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
def test_space_with_many_options_of_different_sizes(four):
    """Networks with one and with two hidden layers in the same list, which NumPy cannot join."""
    X, y = four
    layers = [(2,), (3,), (4,), (2, 2), (3, 2), (3, 3), (4, 2)]
    tuner = Tuner(search=GridSearch(), space={"MLPRegressor": {"hidden_layer_sizes": layers}})
    network = MLPRegressor(solver="lbfgs", alpha=10, max_iter=50)
    result = LowLevelFusion(network, tuner=tuner, combinations=[PAIR], **QUIET).run(X, y)
    assert result[PAIR].search_history["hidden_layer_sizes"].tolist() == layers
    assert str(layers) in result.metadata["arguments"]["tuner"]


def test_fixing_one_model_does_not_affect_the_others(sources):
    X, y, *_ = sources
    settings = {"source_models": [PLS, RF], **QUIET}
    result = HighLevelFusion(tuner=only(RandomForestRegressor={}), **settings).run(X, y)
    table = result.source_selection.set_index(["model", "source"])
    direct = HighLevelFusion(tuner=None, **{**settings, "source_models": RF}).run(X, y)
    searched = HighLevelFusion(**{**settings, "source_models": PLS}).run(X, y)
    for name in X:
        for owner, reference in (("RandomForestRegressor", direct), ("PLSRegression", searched)):
            expected = reference[name].metrics.at["cv", "RMSE"]
            assert table.loc[(owner, name), "RMSE_cv"] == pytest.approx(expected)


def test_candidates_with_different_fixed_numbers_are_different(sources):
    X, y, *_ = sources
    models = [pls_model(3), pls_model(4)]
    result = HighLevelFusion(source_models=models, tuner=only(PLSRegression={}), **QUIET).run(X, y)
    assert len(result.source_selection) == 6


ADVICE = {
    "svm-default": (
        {"model": svr_model(), "tuner": only(SVR={"gamma": (0.1, 1)})},
        r"SVR \(model\) is going to use C=1, epsilon=0.1, the default.*unit of y",
    ),
    "svm-fixed": (
        {"model": svr_model(epsilon=1), "tuner": Tuner(space={"SVR": {"C": 9}})},
        r"SVR will not be optimized.*\{\*\*Regressor\(SVR\(\)\).default_space\(\), 'C': 9\}",
    ),
    "pls-off": (
        {"tuner": None},
        r"PLSRegression \(model\) is going to use n_components=2.*tuner is turned off.*PLSRegression\(4, scale=False\)",
    ),
    "pls-empty": ({"tuner": Tuner(space={"PLSRegression": {}})}, "n_components=2.*its space is empty"),
    "pls-ignored": (
        {"model": pls_model(4)},
        r"n_components=4 set in PLSRegression \(model\) will be ignored.*space=\{'PLSRegression': \{\}\}",
    ),
    "svm-ignored": (
        {"model": svr_model(C=5), "tuner": FEW},
        r"C=5 set in SVR \(model\) will be ignored.*\{\*\*Regressor\(SVR\(\)\).default_space\(\), 'C': 5\}",
    ),
}


@pytest.mark.parametrize("case", ADVICE)
def test_silent_decisions_generate_one_warning(sources, readable, case):
    """One warning per fusion, although three sources and four combinations are trained."""
    X, y, *_ = sources
    arguments, expected = ADVICE[case]
    with pytest.warns(UserWarning, match=expected) as recorded:
        LowLevelFusion(**arguments, **QUIET).run(X, y)
    (warning,) = [item for item in recorded if item.category is UserWarning]
    assert warning.filename == __file__
    readable(warning.message)


@pytest.mark.filterwarnings("error")
def test_explicit_decisions_do_not_generate_warnings(sources):
    X, y, *_ = sources
    pair = [PAIR]
    for arguments in (
        {},
        {"model": SVM, "tuner": FEW},
        {"model": SVM, "tuner": only(SVR=svr_model.default_space())},
        {"model": svr_model(C=5, epsilon=1), "tuner": only(SVR={"gamma": (0.1, 1)})},
        {"model": svr_model(C=5, epsilon=1), "tuner": Tuner(space={"SVR": {}})},
        {"model": pls_model(3), "tuner": None},
        {"fusion": MidLevelFusion, "extractor": pls_model(4), "tuner": None},
        {"model": pls_model(3), "tuner": Tuner(space={"PLSRegression": {}})},
        {"tuner": Tuner(space={"PLSRegression": {"n_components": 2}})},
    ):
        fusion = arguments.pop("fusion", LowLevelFusion)
        fusion(combinations=pair, **arguments, **QUIET).run({name: X[name] for name in PAIR}, y)


def test_messages_state_what_is_optimized(sources, caplog):
    X, y, *_ = sources
    tuner = Tuner(search=RandomSearch(2), space={"SVR": {"C": (1, 9), "epsilon": 1}, "RandomForestRegressor": {}})
    models = {"a": SVM, "b": PLS, "c": RF}
    HighLevelFusion(SVM, models, tuner=tuner, random_state=0).run(X, y)
    assert "SVR: optimized: C | fixed: kernel=rbf, epsilon=1, gamma=scale" in caplog.text
    assert "PLSRegression: optimized: n_components" in caplog.text
    assert "Not optimized: RandomForestRegressor(n_estimators=3, max_depth=None" in caplog.text
    assert caplog.text.count("optimized: C |") == 1


def test_model_fixed_entirely_by_the_space(sources, searches):
    X, y, *_ = sources
    values = {"C": 3.0, "epsilon": 0.2, "gamma": 0.1, "kernel": "rbf"}
    tuner = Tuner(search=RandomSearch(2), space={"SVR": values})
    result = HighLevelFusion(SVM, RF, tuner=tuner, **QUIET).run(X, y)
    fixed = HighLevelFusion(svr_model(**values), RF, tuner=None, **QUIET)
    assert {name_of(each.model) for each in searches} == {"RandomForestRegressor"}
    assert result.best.metadata["parameters"].items() >= values.items()
    assert fixed.run(X, y).best.metadata["parameters"]["C"] == 3.0


@pytest.mark.filterwarnings("ignore:.*will be ignored")
def test_criterion_governs_every_choice(sources, searches):
    """The data were chosen so that the two criteria disagree at least once."""
    X, y, *_ = sources
    y = y.copy()
    y.iloc[[3, 17]] += [25, -30]  # Large errors weigh less in the mean absolute error.
    models = [PLS, svr_model(C=10, preprocessing=AutoScaler())]
    results = {}
    for criterion, figure in (("rmsecv", "RMSE_cv"), ("maecv", "MAE_cv")):
        searches.clear()
        tuner = Tuner(search=RandomSearch(4), criterion=criterion)
        result = HighLevelFusion(SVM, models, tuner=tuner, **QUIET).run(X, y)
        assert {each.criterion for each in searches} == {criterion}
        table = result.ranking
        assert table[figure].is_monotonic_increasing
        fused = table[table["kind"] == "fusion"]
        assert "+".join(result.best_combination) == fused.loc[fused[figure].idxmin(), "combination"]
        for _, group in result.source_selection.groupby("source"):
            assert group.loc[group["selected"], figure].item() == group[figure].min()
        best_source = table.loc[table["kind"] == "source", figure].min()
        np.testing.assert_allclose(table["improvement_pct"], 100 * (1 - table[figure] / best_source))
        results[criterion] = table["combination"].tolist()
    assert results["rmsecv"] != results["maecv"]


@pytest.mark.parametrize("fusion", LEVELS)
def test_each_execution_without_a_seed_draws_another_one(sources, fusion):
    X, y, *_ = sources
    single = fusion(combinations=[PAIR], verbose=0)

    def executions():
        np.random.seed(4)
        return [single.run(X, y) for _ in range(3)]

    results = executions()
    assert len({result.metadata["random_state"] for result in results}) == 3
    assert len({result.best.metrics.at["cv", "RMSE"] for result in results}) == 3
    for one, other in zip(results, executions(), strict=True):
        same(one, other)


# ---------------------------------------------------------------------------------------- PLS
@pytest.mark.filterwarnings("ignore:.*Search has no effect")
@pytest.mark.parametrize("fusion", LEVELS)
@pytest.mark.parametrize("tuner", [Tuner(), FEW, Tuner(search=SMALL_GA), Tuner(search=GridSearch())])
def test_pls_is_searched_exhaustively_by_every_strategy(linear, fusion, tuner):
    """The outcome is that of the individual exhaustive search, whatever the strategy."""
    X = {name: linear.X[name] for name in ("source_1", "source_2")}
    result = fusion(tuner=tuner, **QUIET).run(X, linear.y)
    steps = AutoScaler() if fusion is LowLevelFusion else None
    for name, table in X.items():
        direct = fit_report(Tuner(pls_model(preprocessing=steps), **QUIET), table, linear.y)
        assert result[name].best_params == direct.best_params
        assert result[name].search_history["n_components"].tolist() == list(range(1, 11))
        assert result[name].metrics.at["cv", "RMSE"] == pytest.approx(direct.metrics.at["cv", "RMSE"])


def test_final_pls_is_limited_by_the_number_of_columns(sources):
    X, y, *_ = sources
    result = HighLevelFusion(PLS, **QUIET).run(X, y)
    for names, fused in result.fusions.items():
        assert fused.search_history["n_components"].tolist() == list(range(1, len(names) + 1))


def test_number_of_latent_variables_of_the_constructor_is_ignored_with_a_warning(sources):
    X, y, *_ = sources
    with pytest.warns(UserWarning, match=r"n_components=4 set in PLSRegression \(extractor\).*PLSExtractor\(4\)"):
        given = MidLevelFusion(extractor=pls_model(4), **QUIET).run(X, y)
    same(given, MidLevelFusion(**QUIET).run(X, y))


def test_other_values_of_the_constructor(sources):
    """They are ignored only when the tuner searches them, and the warning teaches the solution."""
    X, y, *_ = sources
    model = rf_model(n_estimators=7, min_samples_leaf=3)
    with pytest.warns(UserWarning, match=r"min_samples_leaf=3 set in RandomForestRegressor \(model\).*space="):
        tuned = LowLevelFusion(model, tuner=FEW, **QUIET).run(X, y)
    assert tuned.best.metadata["parameters"]["n_estimators"] == 7
    fixed = LowLevelFusion(model, tuner=None, **QUIET).run(X, y)
    parameters = fixed.best.metadata["parameters"]
    assert (parameters["n_estimators"], parameters["min_samples_leaf"]) == (7, 3)
    assert fixed.best.best_params == {} and fixed.best.search_history is None


def test_search_without_effect_is_reported(sources, caplog):
    X, y, *_ = sources
    with pytest.warns(UserWarning, match="GeneticSearch has no effect in this fusion"):
        MidLevelFusion(tuner=Tuner(search=SMALL_GA), **QUIET).run(X, y)
    MidLevelFusion(SVM, tuner=FEW, random_state=0).run(X, y)
    assert "RandomSearch applies to SVR" in caplog.text


def test_one_standard_error_applies_to_pls(linear):
    X = {name: linear.X[name] for name in ("source_1", "source_2")}
    search = GridSearch(one_standard_error=True)
    result = MidLevelFusion(tuner=Tuner(search=search), **QUIET).run(X, linear.y)
    for name, table in X.items():
        direct = fit_report(Tuner(PLS, search=search, **QUIET), table, linear.y)
        assert result.n_scores[name] == direct.best_params["n_components"]


# ------------------------------------------------------------------------ forms of source_models
def test_dictionary_with_equal_models_equals_a_single_model(sources):
    X, y, *_ = sources
    model = svr_model(C=10, preprocessing=AutoScaler())
    one = HighLevelFusion(source_models=model, tuner=None, **QUIET).run(X, y)
    same(one, HighLevelFusion(source_models=dict.fromkeys(X, model), tuner=None, **QUIET).run(X, y))
    same(one, HighLevelFusion(source_models=[model], tuner=None, **QUIET).run(X, y))


def test_dictionary_assigns_each_model_to_its_source(sources):
    X, y, *_ = sources
    models = {"c": RF, "a": svr_model(C=10, preprocessing=AutoScaler()), "b": pls_model(3)}
    result = HighLevelFusion(source_models=models, tuner=None, **QUIET).run(X, y)
    for name, model in models.items():
        assert isinstance(result[name].model, type(model))
        assert isinstance(result["a", "b", "c"].model.source_models_[name], type(model))
    direct = fit_report(models["a"], X["a"], y, random_state=0)
    assert result["a"].metrics.at["cv", "RMSE"] == pytest.approx(direct.metrics.at["cv", "RMSE"])


def test_list_selects_the_best_candidate_of_each_source(sources):
    X, y, *_ = sources
    candidates = [pls_model(3), svr_model(C=0.01), rf_model(n_estimators=20)]
    result = HighLevelFusion(source_models=candidates, tuner=None, **QUIET).run(X, y)
    table = result.source_selection
    assert table.groupby("source")["model"].apply(list).tolist() == [
        ["PLSRegression", "SVR", "RandomForestRegressor"]
    ] * 3
    for name, group in table.groupby("source"):
        winner = group.loc[group["RMSE_cv"].idxmin()]
        assert group["selected"].sum() == 1 and winner["selected"]
        assert name_of(result[name].model) == winner["model"]
        for combination, fused in result.fusions.items():
            if name in combination:
                assert name_of(fused.model.source_models_[name]) == winner["model"]
    assert table["selected"].sum() == 3


def test_list_prefers_the_suitable_model():
    """A linear model cannot describe a sum of squares, and is the best one for a plain sum."""
    models = [pls_model(4), svr_model(preprocessing=AutoScaler(), C=30, epsilon=0.05)]
    for expected, response in (
        ("PLSRegression", lambda z: z.sum(axis=1)),
        ("SVR", lambda z: (z**2).sum(axis=1)),
    ):
        for seed in range(4):
            rng = np.random.RandomState(seed)
            latent = rng.normal(size=(120, 2))
            X = {
                name: latent @ rng.normal(size=(2, 6)) + 0.1 * rng.normal(size=(120, 6))
                for name in ("a", "b")
            }
            y = response(latent) + 0.1 * rng.normal(size=120)
            result = HighLevelFusion(source_models=models, tuner=None, **QUIET).run(X, y)
            chosen = result.source_selection.query("selected")["model"]
            assert chosen.tolist() == [expected, expected]


class PCRRegressor(RegressorMixin, BaseEstimator):
    """Principal component regression, as an example of a model written by the user."""

    def __init__(self, n_components=2):
        self.n_components = n_components

    def fit(self, X, y):
        self.pca_ = PCA(self.n_components, svd_solver="full").fit(X)
        self.line_ = LinearRegression().fit(self.pca_.transform(X), y)
        return self

    def transform(self, X):
        return self.pca_.transform(X)

    def predict(self, X):
        return self.line_.predict(self.transform(X))


PROFILES[PCRRegressor] = Profile(
    {"n_components": Integer(1, 4)}, main=("n_components",), exhaustive=True,
    limits=lambda n, p: {"n_components": min(n, p)},
)


def test_another_extractor_requires_no_change_in_the_package(sources):
    X, y, new, _ = sources
    tuner = Tuner(space={"PCRRegressor": {"n_components": (1, 3)}})
    result = MidLevelFusion(extractor=PCRRegressor(), tuner=tuner, **QUIET).run(X, y, new)
    assert set(result.sources["a"].search_history["n_components"]) == {1, 2, 3}
    counts = result.n_scores
    scores = {n: PCA(counts[n], svd_solver="full").fit(X[n].to_numpy()) for n in PAIR}
    fused, other = (
        np.hstack([scores[n].transform(part[n].to_numpy()) for n in PAIR]) for part in (X, new)
    )
    expected = LinearRegression().fit(fused, y).predict(other)
    np.testing.assert_allclose(result[PAIR].model.predict(new), expected)


def test_number_of_threads_does_not_change_the_result(sources):
    X, y, *_ = sources
    results = [
        MidLevelFusion(SVM, tuner=FEW, n_jobs=n_jobs, **QUIET).run(X, y) for n_jobs in (1, 3)
    ]
    same(*results)
