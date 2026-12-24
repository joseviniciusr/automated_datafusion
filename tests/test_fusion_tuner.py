"""Fusion: one tuner for all models, exhaustive PLS and the three forms of ``source_models``."""

import inspect
from collections import Counter

import numpy as np
import pandas as pd
import pytest
from sklearn.base import RegressorMixin
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline

from auto_datafusion import (
    AutoScaler,
    GeneticSearch,
    GridSearch,
    HighLevelFusion,
    LowLevelFusion,
    MidLevelFusion,
    MLRRegressor,
    PLSRegressor,
    RandomSearch,
    RFRegressor,
    SVMRegressor,
    Tuner,
    fit_report,
)
from auto_datafusion.models import BaseModel
from auto_datafusion.spaces import Integer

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
        "model": PLSRegressor() if fusion is LowLevelFusion else MLRRegressor(),
        "preprocessing": None,
        "fused_preprocessing": AutoScaler(),
        "tuner": Tuner(search=None, space=None, criterion="rmsecv", scale_space_to_data=True),
        "combinations": "all",
        "cv": 5,
        "n_jobs": 1,
    }
    if fusion is MidLevelFusion:
        written["extractor"] = PLSRegressor()
    if fusion is HighLevelFusion:
        written |= {"source_models": PLSRegressor(), "oof": True}
    signature = set(inspect.signature(fusion).parameters)
    assert signature == set(written) | {"random_state", "verbose"}
    same(fusion(**QUIET).run(X, y), fusion(**written, **QUIET).run(X, y))


@pytest.mark.parametrize("name", ["preprocessing", "fused_preprocessing", "tuner"])
def test_none_and_false_are_equivalent(sources, name):
    X, y, *_ = sources
    results = [
        HighLevelFusion(model=SVMRegressor(C=5), **{"tuner": None, name: value}, **QUIET).run(X, y)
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
        "model": RFRegressor(n_estimators=5),
        "source_models": [PLSRegressor(), SVMRegressor(preprocessing=AutoScaler())],
        "preprocessing": {"a": AutoScaler()},
        "fused_preprocessing": [AutoScaler()],
        "tuner": Tuner(search=RandomSearch(2), space={"SVMRegressor": {"kernel": "rbf"}}),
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
    SVMRegressor(),
    RFRegressor(n_estimators=3),
    PLSRegressor(),
    MLRRegressor(),
)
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
    "mid-svm-off": (MidLevelFusion(SVM, tuner=None), 4, 0),
    "high-list-off": (HighLevelFusion(SVM, [PLS, SVM, RF], tuner=None), 4, 0),
    "high-pls-off": (HighLevelFusion(PLS, SVM, tuner=None), 0, 11),
}


@pytest.mark.filterwarnings("ignore:RandomSearch has no effect")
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
    used = Counter((type(each.model).__name__, repr(each.search)) for each in searches)
    assert used == {
        ("SVMRegressor", repr(search)): 1 + 4,
        ("RFRegressor", repr(search)): 1,
        ("PLSRegressor", "GridSearch()"): 1,
    }
    assert result.sources["a"].metadata["search"] == repr(search)
    assert result.best.metadata["search"] == repr(search)
    # Each optimization is independent and keeps its own outcome.
    chosen = {str(result[names].best_params) for names in result.fusions}
    assert len(chosen) > 1
    assert result.sources["a"].search_history is not result.best.search_history


def test_space_applies_only_to_the_model_it_names(sources):
    X, y, *_ = sources
    space = {"SVMRegressor": {"kernel": "linear", "C": (1, 2)}, "PLSRegressor": {"n_components": (2, 4)}}
    tuner = Tuner(search=RandomSearch(3), space=space)
    result = HighLevelFusion(SVM, {"a": SVM, "b": PLS, "c": RF}, tuner=tuner, **QUIET).run(X, y)
    for fitted in (result.sources["a"], result.best):
        assert fitted.best_params["kernel"] == "linear" and 1 <= fitted.best_params["C"] <= 2
        assert fitted.search_history["C"].between(1, 2).all()
    assert result.sources["b"].search_history["n_components"].tolist() == [2, 3, 4]
    assert "max_features" in result.sources["c"].best_params


def test_model_fixed_entirely_by_the_space(sources, searches):
    X, y, *_ = sources
    values = {"C": 3.0, "epsilon": 0.2, "gamma": 0.1, "kernel": "rbf"}
    tuner = Tuner(search=RandomSearch(2), space={"SVMRegressor": values})
    result = HighLevelFusion(SVM, RF, tuner=tuner, **QUIET).run(X, y)
    fixed = HighLevelFusion(SVMRegressor(**values), RF, tuner=None, **QUIET)
    assert {type(each.model).__name__ for each in searches} == {"RFRegressor"}
    assert result.best.model.final_model_.get_params(deep=False) | values == (
        result.best.model.final_model_.get_params(deep=False)
    )
    assert fixed.run(X, y).best.metadata["parameters"]["C"] == 3.0


@pytest.mark.filterwarnings("ignore:The values .* are ignored")
def test_criterion_governs_every_choice(sources, searches):
    """The data were chosen so that the two criteria disagree at least once."""
    X, y, *_ = sources
    y = y.copy()
    y.iloc[[3, 17]] += [25, -30]  # Large errors weigh less in the mean absolute error.
    models = [PLS, SVMRegressor(C=10, preprocessing=AutoScaler())]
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
        np.testing.assert_allclose(table["improvement"], 100 * (1 - table[figure] / best_source))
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
@pytest.mark.parametrize("tuner", [None, Tuner(), FEW, Tuner(search=SMALL_GA), Tuner(search=GridSearch())])
def test_pls_is_always_searched_exhaustively(linear, fusion, tuner):
    """The outcome is that of the individual exhaustive search, whatever the tuner."""
    X = {name: linear.X[name] for name in ("source_1", "source_2")}
    result = fusion(tuner=tuner, **QUIET).run(X, linear.y)
    steps = AutoScaler() if fusion is LowLevelFusion else None
    for name, table in X.items():
        direct = fit_report(Tuner(PLSRegressor(preprocessing=steps), **QUIET), table, linear.y)
        assert result[name].best_params == direct.best_params
        assert result[name].search_history["n_components"].tolist() == list(range(1, 11))
        assert result[name].metrics.at["cv", "RMSE"] == pytest.approx(direct.metrics.at["cv", "RMSE"])


def test_final_pls_is_limited_by_the_number_of_columns(sources):
    X, y, *_ = sources
    result = HighLevelFusion(PLS, tuner=None, **QUIET).run(X, y)
    for names, fused in result.fusions.items():
        assert fused.search_history["n_components"].tolist() == list(range(1, len(names) + 1))


def test_number_of_latent_variables_of_the_constructor_is_ignored_with_a_warning(sources):
    X, y, *_ = sources
    with pytest.warns(UserWarning, match=r"n_components=4 set in PLSRegressor \(extractor\).*space="):
        given = MidLevelFusion(extractor=PLSRegressor(4), **QUIET).run(X, y)
    same(given, MidLevelFusion(**QUIET).run(X, y))


def test_other_values_of_the_constructor(sources):
    """They are ignored only when the tuner searches them, and the warning teaches the solution."""
    X, y, *_ = sources
    model = RFRegressor(n_estimators=7, min_samples_leaf=3)
    with pytest.warns(UserWarning, match=r"'min_samples_leaf': 3.*RFRegressor \(model\).*space="):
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
    assert "RandomSearch applies to SVMRegressor" in caplog.text


def test_one_standard_error_applies_to_pls(linear):
    X = {name: linear.X[name] for name in ("source_1", "source_2")}
    search = GridSearch(one_standard_error=True)
    result = MidLevelFusion(tuner=Tuner(search=search), **QUIET).run(X, linear.y)
    for name, table in X.items():
        direct = fit_report(Tuner(PLS, search=search, **QUIET), table, linear.y)
        assert result.n_components[name] == direct.best_params["n_components"]


# ------------------------------------------------------------------------ forms of source_models
def test_dictionary_with_equal_models_equals_a_single_model(sources):
    X, y, *_ = sources
    model = SVMRegressor(C=10, preprocessing=AutoScaler())
    one = HighLevelFusion(source_models=model, tuner=None, **QUIET).run(X, y)
    same(one, HighLevelFusion(source_models=dict.fromkeys(X, model), tuner=None, **QUIET).run(X, y))
    same(one, HighLevelFusion(source_models=[model], tuner=None, **QUIET).run(X, y))


def test_dictionary_assigns_each_model_to_its_source(sources):
    X, y, *_ = sources
    models = {"c": RF, "a": SVMRegressor(C=10, preprocessing=AutoScaler()), "b": PLS}
    result = HighLevelFusion(source_models=models, tuner=None, **QUIET).run(X, y)
    for name, model in models.items():
        assert isinstance(result[name].model, type(model))
        assert isinstance(result["a", "b", "c"].model.source_models_[name], type(model))
    direct = fit_report(models["a"], X["a"], y, random_state=0)
    assert result["a"].metrics.at["cv", "RMSE"] == pytest.approx(direct.metrics.at["cv", "RMSE"])


def test_list_selects_the_best_candidate_of_each_source(sources):
    X, y, *_ = sources
    candidates = [PLS, SVMRegressor(C=0.01), RFRegressor(n_estimators=20)]
    result = HighLevelFusion(source_models=candidates, tuner=None, **QUIET).run(X, y)
    table = result.source_selection
    assert table.groupby("source")["model"].apply(list).tolist() == [
        ["PLSRegressor", "SVMRegressor", "RFRegressor"]
    ] * 3
    for name, group in table.groupby("source"):
        winner = group.loc[group["RMSE_cv"].idxmin()]
        assert group["selected"].sum() == 1 and winner["selected"]
        assert type(result[name].model).__name__ == winner["model"]
        for combination, fused in result.fusions.items():
            if name in combination:
                assert type(fused.model.source_models_[name]).__name__ == winner["model"]
    assert table["selected"].sum() == 3


def test_list_prefers_the_suitable_model():
    """A linear model cannot describe a sum of squares, and is the best one for a plain sum."""
    models = [PLS, SVMRegressor(preprocessing=AutoScaler(), C=30, epsilon=0.05)]
    for expected, response in (
        ("PLSRegressor", lambda z: z.sum(axis=1)),
        ("SVMRegressor", lambda z: (z**2).sum(axis=1)),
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


class PCRRegressor(RegressorMixin, BaseModel):
    """Principal component regression, as an example of a model added by the user."""

    parameter_kinds = {"n_components": "integer"}
    exhaustive_search_only = True

    def __init__(self, n_components=2, preprocessing=None):
        self.n_components = n_components
        self.preprocessing = preprocessing

    @classmethod
    def default_space(cls):
        return {"n_components": Integer(1, 4)}

    def transform(self, X):
        return self.estimator_[0].transform(self._process(X))

    def _make_estimator(self):
        return make_pipeline(PCA(self.n_components, svd_solver="full"), LinearRegression())

    def _space_limits(self, n_samples, n_features):
        return {"n_components": min(n_samples, n_features)}


def test_another_extractor_requires_no_change_in_the_package(sources):
    X, y, new, _ = sources
    tuner = Tuner(space={"PCRRegressor": {"n_components": (1, 3)}})
    result = MidLevelFusion(extractor=PCRRegressor(), tuner=tuner, **QUIET).run(X, y, new)
    assert set(result.sources["a"].search_history["n_components"]) == {1, 2, 3}
    counts = result.n_components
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
