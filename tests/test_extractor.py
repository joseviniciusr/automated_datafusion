"""Extractor of the mid level: ``PLSExtractor`` and ``PCRExtractor``, which follow the same rules.

The expected values come from calculations written directly with scikit-learn (PLS) and with NumPy (principal
components), and from the hierarchy stated in the documentation, written again here in a few lines. In the data of
this file, the criterion, the folds and the interval change the number of scores, so that a setting that is ignored
cannot go unnoticed.
"""

import itertools
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, PredefinedSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from auto_datafusion import (
    SNV, AutoScaler, GridSearch, HighLevelFusion, LowLevelFusion, MeanCenter, MidLevelFusion, PCRExtractor,
    PLSExtractor, RandomSearch, Regressor, Tuner, fit_report, load_result,
)
from auto_datafusion.models.pcr import PCR

QUIET = {"random_state": 0, "verbose": 0}
PAIR = ("a", "b")
PLS = "PLSRegression"
MEASURES = {"rmsecv": lambda e: np.sqrt(np.mean(e**2)), "maecv": lambda e: np.mean(np.abs(e))}
EXPLAINED = pytest.mark.filterwarnings(
    "ignore:.*is going to use n_components=2", "ignore:.*no effect, because its number of",
    "ignore:The space of the tuner gives n_components",
)  # fmt: skip


def pls(k, scale=False):
    """PLS of scikit-learn."""
    return PLSRegression(k, scale=scale)


class SvdRegression:
    """Principal component regression written with NumPy, from the definition of each step."""

    def __init__(self, k, scale=False):
        self.k = k

    def fit(self, X, y):
        self.mean, self.center = X.mean(axis=0), y.mean()
        left, values, right = np.linalg.svd(X - self.mean, full_matrices=False)
        self.axes = right[: self.k].T
        self.slopes = left[:, : self.k].T @ (y - self.center) / values[: self.k]
        return self

    def transform(self, X):
        return (X - self.mean) @ self.axes

    def predict(self, X):
        return self.center + self.transform(X) @ self.slopes


def create(seed):
    """Two sources with noise of heavy tails: 45 calibration and 15 test samples."""
    rng, n = np.random.RandomState(seed), 60
    latent = rng.normal(size=(n, 6))
    X = {
        "a": latent @ rng.normal(size=(6, 24)) + 0.5 * rng.normal(size=(n, 24)),
        "b": 100 + 10 * (latent[:, 2:] @ rng.normal(size=(4, 16)) + 0.8 * rng.normal(size=(n, 16))),
    }
    y = 30 + latent @ np.array([3, 2, 2, 1, 1, 0.5]) + 1.5 * rng.standard_t(3, size=n)
    return {name: table[:45] for name, table in X.items()}, y[:45], {k: v[45:] for k, v in X.items()}, y[45:]


FOLDS = {
    None: KFold(5, shuffle=True, random_state=0),  # Those that the package creates for the seed 0.
    10: KFold(10, shuffle=True, random_state=0),
    "blocks": KFold(4),
}
FOLDS = {key: list(splitter.split(np.zeros(45))) for key, splitter in FOLDS.items()}
CV = {None: None, 10: 10, "blocks": KFold(4)}  # The same folds, as the user writes them.


class Method:
    """One extractor: its class, its name in the space of the tuner, its data and the calculations by hand."""

    def __init__(self, settings, entry, seed, by_hand):
        self.settings, self.entry, self.by_hand = settings, entry, by_hand
        self.X, self.Y, self.NEW, self.Y_NEW = create(seed)
        self.memory = {}

    def held_out(self, name, k, folds, scale=False):
        """Held-out predictions of a source, one independent fit at a time."""
        key = (name, k, folds, scale)
        if key not in self.memory:
            self.memory[key] = np.empty(45)
            for train, test in FOLDS[folds]:
                model = self.by_hand(k, scale).fit(self.X[name][train], self.Y[train])
                self.memory[key][test] = model.predict(self.X[name][test]).ravel()
        return self.memory[key]

    def select(self, name, numbers, criterion="rmsecv", folds=None, scale=False):
        """Number of scores with the smallest error."""
        errors = {k: MEASURES[criterion](self.Y - self.held_out(name, k, folds, scale)) for k in numbers}
        return min(errors, key=errors.get)

    def rmse(self, name, k, scale=False, criterion="rmsecv"):
        """RMSECV, or another criterion, in the folds of the fusion."""
        return MEASURES[criterion](self.Y - self.held_out(name, k, None, scale))

    def fuse(self, numbers, scale=False):
        """Held-out and test predictions of a linear regression fitted to the autoscaled scores."""

        def predict(train_X, train_y, other_X):
            models = {name: self.by_hand(numbers[name], scale).fit(train_X[name], train_y) for name in PAIR}
            scores, other = (
                np.hstack([models[name].transform(part[name]) for name in PAIR]) for part in (train_X, other_X)
            )
            scaler = StandardScaler().fit(scores)
            return LinearRegression().fit(scaler.transform(scores), train_y).predict(scaler.transform(other))

        predictions = np.empty(45)
        for train, test in FOLDS[None]:
            parts = ({name: self.X[name][rows] for name in PAIR} for rows in (train, test))
            predictions[test] = predict(next(parts), self.Y[train], next(parts))
        return predictions, predict(self.X, self.Y, self.NEW)

    def run(self, extractor, **options):
        """Execute a fusion of the two sources."""
        fusion = MidLevelFusion(extractor=extractor, **{**QUIET, **options})
        return fusion.run(self.X, self.Y, self.NEW, self.Y_NEW)


METHODS = {"pls": Method(PLSExtractor, PLS, 9, pls), "pcr": Method(PCRExtractor, "PCR", 49, SvdRegression)}
X, Y, NEW, Y_NEW = (getattr(METHODS["pls"], name) for name in ("X", "Y", "NEW", "Y_NEW"))
run, select, fuse, rmse = (getattr(METHODS["pls"], name) for name in ("run", "select", "fuse", "rmse"))


@pytest.fixture(params=METHODS)
def method(request):
    """Each of the two extractors."""
    return METHODS[request.param]


def predicted(result, combination=PAIR):
    """Held-out and test predictions of the package."""
    table = result[combination].predictions
    return [table.loc[table["set"] == name, "y_pred"].to_numpy() for name in ("cv", "pred")]


def same(one, other):
    """Require identical results."""
    pd.testing.assert_frame_equal(one.ranking, other.ranking)
    pd.testing.assert_frame_equal(one.predictions, other.predictions)
    assert one.n_scores == other.n_scores


def test_data_distinguish_the_settings(method):
    """Without this, the tests below could pass even if a setting were ignored."""
    standard = [method.select(name, range(1, 11)) for name in PAIR]
    for change in ({"criterion": "maecv"}, {"folds": 10}, {"folds": "blocks"}, {"numbers": range(1, 13)}):
        assert [method.select(name, **{"numbers": range(1, 11), **change}) for name in PAIR] != standard, change
    assert standard[0] != standard[1]  # Each source selects its own number.
    if method.settings is PLSExtractor:
        assert select("a", range(1, 11), scale=True) != select("a", range(1, 11))


# ------------------------------------------------------------------------------------ hierarchy
DECLARED = {None: None, "interval": (1, 12), "options": [2, 6], "fixed": 3}
NUMBERS = {"interval": range(1, 13), "options": [2, 6], "fixed": [3]}
# What the tuner states about the model: numbers of scores, which are 2 if nobody states them, and criterion.
TUNERS = {
    "default": (lambda entry: Tuner(), range(1, 11), "rmsecv"),
    "criterion": (lambda entry: Tuner(criterion="maecv"), range(1, 11), "maecv"),
    "interval": (lambda entry: Tuner(space={entry: {"n_components": (1, 4)}}), range(1, 5), "rmsecv"),
    "fixed": (lambda entry: Tuner(space={entry: {"n_components": 4}}), [4], "rmsecv"),
    "empty": (lambda entry: Tuner(space={entry: {}}), [2], "rmsecv"),
    "off": (lambda entry: None, [2], "rmsecv"),
}


CASES = [
    *itertools.product([None, "interval", "fixed"], [None, "maecv"], [None, 10]),
    ("options", None, None), ("options", "maecv", "blocks"), ("interval", None, "blocks"), (None, "maecv", "blocks"),
]  # fmt: skip


@EXPLAINED
@pytest.mark.parametrize("tuner", TUNERS)
@pytest.mark.parametrize(("number", "criterion", "cv"), CASES)
def test_each_setting_follows_the_hierarchy(number, criterion, cv, tuner, method):
    """Extractor first, then the fusion, then the default values, separately for each setting."""
    create_tuner, numbers_of_tuner, criterion_of_tuner = TUNERS[tuner]
    extractor = method.settings(DECLARED[number], criterion, clone(CV[cv], safe=False))
    result = method.run(extractor, tuner=create_tuner(method.entry))

    numbers = NUMBERS.get(number, numbers_of_tuner)
    searched = len(numbers) > 1
    chosen = {name: method.select(name, numbers, criterion or criterion_of_tuner, cv) for name in PAIR}
    assert result.n_scores == chosen
    assert result.metadata["n_optimizations"] == {"sources": 2 * searched, "combinations": 0}
    for name in PAIR:
        extractor, source = result.extractors[name], result[name]
        assert extractor.model.n_components == source.model.n_components == chosen[name]
        # Whatever the folds in which the number was selected, the error comes from those of the fusion.
        assert source.metrics.at["cv", "RMSE"] == pytest.approx(method.rmse(name, chosen[name]))
        assert (extractor.search_history is not None) == searched
        if searched:
            assert sorted(extractor.search_history["n_components"]) == list(numbers)
            assert extractor.metadata["criterion"] == (criterion or criterion_of_tuner)
            assert extractor.metadata["n_folds"] == len(FOLDS[cv])
    expected = method.fuse(chosen)
    for found, by_hand in zip(predicted(result), expected, strict=True):
        np.testing.assert_allclose(found, by_hand)
    # The gain is measured with the criterion of the fusion, even if the extractor has another one.
    best = min(method.rmse(name, chosen[name], criterion=criterion_of_tuner) for name in PAIR)
    gain = 100 * (1 - MEASURES[criterion_of_tuner](method.Y - expected[0]) / best)
    assert result.ranking.query("kind == 'fusion'")["improvement_pct"].item() == pytest.approx(gain)


@pytest.mark.parametrize("tuner", [None, "empty", "true", "false", "interval"])
@pytest.mark.parametrize("declared", [None, True, False])
@EXPLAINED
@pytest.mark.filterwarnings("ignore:The space of the tuner gives scale", "ignore:PLSRegression will not be")
def test_scaling_follows_the_hierarchy(declared, tuner):
    """Only the PLS has this setting."""
    space = {
        None: None, "empty": {}, "true": {"scale": True}, "false": {"scale": False},
        "interval": {"scale": True, "n_components": (1, 10)},
    }[tuner]  # fmt: skip
    result = run(PLSExtractor((1, 6), scale=declared), tuner=Tuner(space=None if space is None else {PLS: space}))
    scale = (space or {}).get("scale", False) if declared is None else declared
    chosen = {name: select(name, range(1, 7), scale=scale) for name in PAIR}
    assert result.n_scores == chosen
    for name in PAIR:
        assert result.extractors[name].model.scale is result[name].model.scale is scale
        assert result[name].metrics.at["cv", "RMSE"] == pytest.approx(rmse(name, chosen[name], scale))
    np.testing.assert_allclose(predicted(result)[1], fuse(chosen, scale)[1])


# --------------------------------------------------------------------------------- equivalences
@pytest.mark.parametrize("options", [{}, {"cv": 10}, {"tuner": Tuner(criterion="maecv")}, {"model": pls(2)}])
def test_nothing_declared_equals_the_previous_default(options):
    """``PLSRegression(scale=False)`` was the default value of the argument."""
    omitted = MidLevelFusion(**QUIET, **options).run(X, Y, NEW, Y_NEW)
    for extractor in (PLSExtractor(), pls(2), Regressor(pls(2))):
        result = run(extractor, **options)
        same(result, omitted)
        assert all(result.extractors[name] is result.sources[name] for name in PAIR)


def test_default_values_written_by_the_user_change_nothing(method):
    """1 to 10 components, RMSECV and 5 folds are the default values of both extractors."""
    omitted = method.run(method.settings())
    for name in PAIR:  # Two intervals may select the same number, so that the tried ones are verified.
        assert sorted(omitted.extractors[name].search_history["n_components"]) == list(range(1, 11))
    scaling = [{"scale": False}] if method.settings is PLSExtractor else []
    for declared in (
        {"n_components": (1, 10)}, {"n_components": range(1, 11)}, {"criterion": "rmsecv"}, {"cv": 5}, *scaling,
        {"n_components": (1, 10), "criterion": "rmsecv", "cv": 5},
    ):  # fmt: skip
        same(method.run(method.settings(**declared)), omitted)


def test_criterion_and_folds_of_the_fusion_reach_the_extractor(method):
    """Declaring them for the extractor and for the fusion selects the same numbers."""
    everywhere = method.run(method.settings(), cv=10, tuner=Tuner(criterion="maecv"))
    only_there = method.run(method.settings(cv=10, criterion="maecv"))
    assert everywhere.n_scores == only_there.n_scores != method.run(method.settings()).n_scores
    assert everywhere["a"].metadata["n_folds"] == 10 and only_there["a"].metadata["n_folds"] == 5
    assert only_there.extractors["a"].metadata["n_folds"] == 10


@pytest.mark.parametrize("number", [2, 3, 7])
def test_fixed_number_is_a_list_with_one_option(number, method):
    """It is not searched, and the source still has an error with which the fusion is compared."""
    result = method.run(method.settings(number))
    same(result, method.run(method.settings([number])))
    assert result.n_scores == dict.fromkeys(PAIR, number)
    assert result.metadata["n_optimizations"]["sources"] == 0
    assert result["a"].metrics.at["cv", "RMSE"] == pytest.approx(method.rmse("a", number))
    assert result.ranking["improvement_pct"].notna().all()


class Scores(PLSRegression):
    """PLS with a class of its own, which may have an entry of its own in the space of the tuner."""


@pytest.mark.parametrize("model", [LinearRegression(), pls(2)], ids=["mlr", "pls"])
@pytest.mark.parametrize(("number", "entry"), [((1, 12), {"n_components": (1, 12)}), (5, {})], ids=["search", "fixed"])
def test_result_equals_that_of_a_separate_class(number, entry, model):
    """Without ``PLSExtractor``, separate intervals are possible only with a subclass of PLS."""
    space = {PLS: {"n_components": (1, 2)}} if isinstance(model, PLSRegression) else {}
    result = run(PLSExtractor(number), model=model, tuner=Tuner(space=space or None))
    other = run(Scores(5, scale=False), model=model, tuner=Tuner(space=space | {"Scores": entry}))
    assert result.n_scores == other.n_scores
    assert result[PAIR].best_params == other[PAIR].best_params
    pd.testing.assert_frame_equal(result[PAIR].predictions, other[PAIR].predictions)


# --------------------------------------------------------------------------------- independence
def test_extractor_does_not_change_the_interval_of_the_final_model(method):
    options = {"model": pls(2), "tuner": Tuner(space={PLS: {"n_components": (1, 3)}})}
    for declared in ((), ((1, 12),), (8,), ((4, 9), "maecv", 10)):
        if declared == () and method.settings is PLSExtractor:
            continue  # Without settings of its own, it shares the entry with the final model.
        result = method.run(method.settings(*declared), **options)
        assert sorted(result[PAIR].search_history["n_components"]) == [1, 2, 3]
        assert max(result.n_scores.values()) > 3


def test_tuner_does_not_change_what_is_declared(method):
    scaling = {"scale": True} if method.settings is PLSExtractor else {}
    declared = method.settings((1, 12), "maecv", 10, **scaling)
    reference = method.run(declared)
    for tuner in (
        None, Tuner(criterion="rmsecv", space={method.entry: {"n_components": (1, 2), **dict.fromkeys(scaling, False)}}),
        Tuner(search=RandomSearch(3), space={"SVR": {"C": (1, 5)}}),
    ):  # fmt: skip
        with pytest.warns(UserWarning) if tuner else pytest.MonkeyPatch.context():
            result = method.run(declared, tuner=tuner)
        assert result.n_scores == reference.n_scores
        np.testing.assert_array_equal(predicted(result)[1], predicted(reference)[1])


def test_other_hyperparameters_of_the_tuner_are_preserved():
    """The entry of PLS in the space still applies to what the extractor does not declare."""
    result = run(PLSExtractor((1, 4)), tuner=Tuner(space={PLS: {"max_iter": 900}}))
    assert result.extractors["a"].model.max_iter == result["a"].model.max_iter == 900
    assert len(result.extractors["a"].search_history) == len(result["a"].search_history) == 4


# ---------------------------------------------------------------------------------------- page
def _cases_of_the_page():
    """Rows of the table that states the outcome of each combination of ``extractor`` and ``tuner``."""
    page = (Path(__file__).parents[1] / "docs" / "mid_level_fusion.md").read_text(encoding="utf-8")
    table = page.split("<!-- cases of the extractor -->")[1].strip().split("\n\n")[0]
    return [[cell.strip() for cell in line.strip("|").split(" | ")] for line in table.splitlines()[2:]]


def _tried(model):
    """Numbers of components that were tried or, without a search, the one in use."""
    if model.search_history is None:
        return [model.metadata["parameters"]["n_components"]]
    return sorted(model.search_history["n_components"])


@pytest.mark.parametrize("row", _cases_of_the_page(), ids=lambda row: " + ".join(row[:2]))
def test_table_of_the_page(row, recwarn):
    names = {"PLSExtractor": PLSExtractor, "PCRExtractor": PCRExtractor, "Tuner": Tuner}
    code = [None if cell == "omitted" else eval(cell.strip("`"), names) for cell in row[:2]]
    arguments = {} if row[0] == "omitted" else {"extractor": code[0]}
    arguments |= {} if row[1] == "omitted" else {"tuner": code[1]}
    fixed = row[3] == "number of `model`"
    result = MidLevelFusion(pls(3) if fixed else pls(2), **arguments, **QUIET).run(X, Y)

    def numbers(cell):
        if limits := re.match(r"(\d+) to (\d+)", cell):
            return list(range(int(limits[1]), int(limits[2]) + 1))
        return [int(number) for number in re.findall(r"\d+", cell)]

    n_scores = sum(result.n_scores.values())
    assert _tried(result[PAIR]) == ([3] if fixed else [k for k in numbers(row[3]) if k <= n_scores])
    for name in PAIR:
        assert _tried(result.extractors[name]) == numbers(row[2])
        assert result.extractors[name] is result[name]
        assert result[name].metadata["model"] == ("PCR" if "PCR" in row[0] else PLS)
        assert ("PCs" in row[2]) == ("PCR" in row[0])
    warned = [str(item.message) for item in recwarn if "going to use n_components=2" in str(item.message)]
    assert len(warned) == ("with a warning" in row[2])


def test_table_of_the_page_is_complete():
    rows = _cases_of_the_page()
    assert len(rows) == len({tuple(row[:2]) for row in rows}) == 20
    assert sum("PCRExtractor" in row[0] for row in rows) == 7


# ---------------------------------------------------------------------------- source on its own
FINAL = {"mlr": (LinearRegression(), Tuner()), "pls": (pls(2), Tuner()), "svm": (SVR(), Tuner(search=RandomSearch(3)))}


@EXPLAINED
@pytest.mark.parametrize("final", FINAL)
@pytest.mark.parametrize("declared", [(), ((1, 12),), (8,), ((4, 9), "maecv", 10)], ids=repr)
def test_source_on_its_own_is_always_the_extractor(declared, final, method):
    """Whatever is declared and whatever the final model, no other model is trained for the comparison."""
    model, tuner = FINAL[final]
    result = method.run(method.settings(*declared), model=model, tuner=tuner)
    assert result.metadata["n_optimizations"]["sources"] == (0 if declared == (8,) else 2)
    errors = {}
    for name in PAIR:
        extractor, source = result.extractors[name].model, result[name]
        assert source.metadata["parameters"] == result.extractors[name].metadata["parameters"]
        for call in ("predict", "transform"):
            one, two = (getattr(each, call)(method.NEW[name]) for each in (extractor, source.model))
            np.testing.assert_array_equal(one, two)
        np.testing.assert_array_equal(result.predict(method.NEW, name), extractor.predict(method.NEW[name]))
        # The same model, evaluated outside the fusion in the same folds.
        report = fit_report(extractor, method.X[name], method.Y, method.NEW[name], method.Y_NEW, random_state=0)
        pd.testing.assert_frame_equal(source.metrics, report.metrics)
        errors[name] = report.metrics.at["cv", "RMSE"]
        scores = result[PAIR].model.source_models_[name].transform(method.NEW[name])
        np.testing.assert_array_equal(scores, extractor.transform(method.NEW[name]))
    row = result.ranking.query("kind == 'fusion'").iloc[0]
    fused = result[PAIR].metrics.at["cv", "RMSE"]
    assert row["reference_source"] == min(errors, key=errors.get)
    assert row["improvement_pct"] == pytest.approx(100 * (1 - fused / min(errors.values())))


def test_results_describe_the_extractor(method):
    """The scores of the fused matrix are those of ``result.extractors``, for new data as well."""
    declared = method.settings((2, 6), preprocessing=MeanCenter())
    result = method.run(declared, preprocessing=AutoScaler())
    for name in PAIR:
        model, table = result.extractors[name].model, method.X[name]
        cal, new = ((each - table.mean(axis=0)) / table.std(axis=0, ddof=1) for each in (table, method.NEW[name]))
        expected = method.by_hand(result.n_scores[name]).fit(cal, method.Y).transform(new)
        found = model.transform(method.NEW[name])
        # The sign of a principal component is arbitrary.
        signs = np.sign(np.sum(found * expected, axis=0)) if method.entry == "PCR" else 1
        np.testing.assert_allclose(found * signs, expected, atol=1e-10)
        assert result.metadata["source_preprocessing"][name] == ["AutoScaler()", "MeanCenter()"]
        assert result[name].metadata["preprocessing"] == ["AutoScaler()", "MeanCenter()"]
        scaling = ", scale=False" if method.entry == PLS else ""
        assert result.metadata["source_models"][name] == f"{method.entry}(n_components={result.n_scores[name]}{scaling})"
    stored = result.to_dict()["extractors"]["a"]
    assert stored["best_params"] == {"n_components": result.n_scores["a"]} and len(stored["search_history"]) == 5
    assert f"{method.settings.__name__}(n_components=(2, 6)" in result.metadata["arguments"]["extractor"]


@pytest.mark.parametrize(("extractor", "name"), [(PLSExtractor(2), "LV"), (PCRExtractor(2), "PC"), (pls(2), "LV")])
def test_columns_of_the_fused_matrix_are_named_after_the_extractor(extractor, name):
    features = run(extractor, tuner=None).best.model.features
    assert features["column"].tolist() == [f"{source}:{name}{number}" for source in PAIR for number in (1, 2)]


def test_other_levels_have_no_extractors():
    for fusion in (LowLevelFusion, HighLevelFusion):
        assert fusion(tuner=Tuner(space={PLS: {"n_components": 2}}), **QUIET).run(X, Y).extractors is None


def test_failure_of_the_second_evaluation_does_not_prevent_the_fusions(monkeypatch):
    """It is registered, and the other source remains as the reference."""
    from auto_datafusion.fusion.base import BaseFusion

    original = BaseFusion._train_source

    def failing(self, name, model, run, chosen=None):
        if name == "a" and chosen is not None:
            raise ValueError("simulated failure")
        return original(self, name, model, run, chosen)

    expected = run(PLSExtractor(cv=10))
    monkeypatch.setattr(BaseFusion, "_train_source", failing)
    with pytest.warns(UserWarning, match="1 model could not be trained"):
        result = run(PLSExtractor(cv=10))
    (failure,) = result.failures.to_dict("records")
    assert failure["combination"] == "a" and failure["message"] == "in the folds of the fusion: simulated failure"
    assert list(result.sources) == ["b"] and list(result.extractors) == ["a", "b"]
    pd.testing.assert_frame_equal(result[PAIR].predictions, expected[PAIR].predictions)
    assert result.ranking["reference_source"].dropna().unique().tolist() == ["b"]


# ------------------------------------------------------------------- principal component regression
@pytest.mark.parametrize("shape", [(45, 24), (30, 600), (30, 4)], ids=repr)
def test_pcr_equals_the_two_steps_done_separately(shape):
    """PCA and linear regression of scikit-learn, and the same calculation written with NumPy."""
    rng = np.random.RandomState(3)
    data, target, new = rng.normal(size=shape), rng.normal(size=shape[0]), rng.normal(size=(7, shape[1]))
    for k in (1, 3, 4):
        model = PCR(k).fit(data, target)
        steps = make_pipeline(PCA(k, svd_solver="full"), LinearRegression()).fit(data, target)
        by_hand = SvdRegression(k).fit(data, target)
        np.testing.assert_allclose(model.predict(new), steps.predict(new))
        np.testing.assert_allclose(model.predict(new), by_hand.predict(new))
        np.testing.assert_allclose(model.transform(new), steps[:1].transform(new))
        np.testing.assert_allclose(np.abs(model.transform(new)), np.abs(by_hand.transform(new)))


def test_pcr_of_many_variables_does_not_depend_on_a_seed():
    """The default algorithm of scikit-learn is random for more than 500 variables."""
    rng = np.random.RandomState(0)
    data, target = rng.normal(size=(40, 700)), rng.normal(size=40)
    found = []
    for seed in range(3):
        np.random.seed(seed)
        found.append(PCR(5).fit(data, target).transform(data))
    np.testing.assert_array_equal(found[0], found[1])
    np.testing.assert_array_equal(found[0], found[2])


def test_principal_components_do_not_depend_on_the_target():
    """The target only selects how many of them are used, unlike in PLS."""
    shuffled = np.random.RandomState(0).permutation(Y)
    for extractor, equal in ((PCRExtractor(3), True), (PLSExtractor(3), False)):
        fusion = MidLevelFusion(extractor=extractor, **QUIET)
        one, two = (fusion.run(X, y).extractors["a"].model.transform(NEW["a"]) for y in (Y, shuffled))
        assert np.allclose(one, two) == equal


def test_components_that_the_data_do_not_have_add_nothing():
    """Mixtures of 3 components without noise: the other ones contain only rounding errors."""
    rng = np.random.RandomState(1)
    latent = rng.normal(size=(60, 3))
    sources = {name: 5 + latent @ rng.normal(size=(3, width)) for name, width in (("a", 30), ("b", 20))}
    target = latent @ [1.0, 2.0, 1.0] + 0.1 * rng.normal(size=60)
    cal, new = ({name: table[rows] for name, table in sources.items()} for rows in (slice(45), slice(45, None)))
    searched = MidLevelFusion(extractor=PCRExtractor(), **QUIET).run(cal, target[:45], new, target[45:])
    assert max(searched.n_scores.values()) <= 3
    three, eight = (
        MidLevelFusion(extractor=PCRExtractor(k), **QUIET).run(cal, target[:45], new, target[45:]) for k in (3, 8)
    )
    scores = eight.extractors["a"].model.transform(new["a"])
    assert scores.shape == (15, 8) and np.abs(scores[:, :3]).min(axis=0).max() > 0 and not scores[:, 3:].any()
    for found, expected in zip(predicted(eight), predicted(three), strict=True):
        np.testing.assert_allclose(found, expected)


# -------------------------------------------------------------------------------------- leakage
@pytest.mark.parametrize("declared", [(4,), ((1, 6), "maecv", 10)], ids=["fixed", "searched"])
def test_held_out_samples_do_not_influence_their_predictions(declared, method):
    """The scores are learned again in each fold of the fusion, whatever the folds of the extractor."""
    position, changed = 7, {name: table.copy() for name, table in method.X.items()}
    (mates,) = [set(test) - {position} for _, test in FOLDS[None] if position in test]
    for table in changed.values():
        table[position] += 0.05 * table.std(axis=0)
    fusion = MidLevelFusion(extractor=method.settings(*declared), **QUIET)
    before, after = (fusion.run(data, method.Y, method.NEW, method.Y_NEW) for data in (method.X, changed))
    assert before.n_scores == after.n_scores  # Otherwise the comparison would be meaningless.
    difference = np.abs(predicted(before)[0] - predicted(after)[0])
    assert difference[position] > 1e-3
    assert difference[list(mates)].max() < 1e-9
    assert np.delete(difference, [position, *mates]).min() > 0


def test_test_set_does_not_influence_the_extractor(method):
    fusion = MidLevelFusion(extractor=method.settings((1, 12), "maecv", 10), **QUIET)
    new, y_new = method.NEW, method.Y_NEW
    other = {name: table * 3 + 1 for name, table in new.items()}
    before, *others = (fusion.run(method.X, method.Y, *each) for each in ((new, y_new), (other, y_new[::-1]), ()))
    for after in others:
        assert after.n_scores == before.n_scores
        one, two = (result.extractors["a"].model.transform(new["a"]) for result in (before, after))
        np.testing.assert_array_equal(one, two)


def test_random_target_cannot_be_predicted(method):
    """The choice of the numbers uses the target. The error of the ranking must not reveal it."""
    scores = []
    for seed in range(8):
        target = np.random.RandomState(seed).normal(size=45)
        fusion = MidLevelFusion(extractor=method.settings((1, 6), cv=10), random_state=seed, verbose=0)
        scores.append(fusion.run(method.X, target).best.metrics.at["cv", "R2"])
    assert np.mean(scores) < 0


# ----------------------------------------------------------------------------------- replicates
REPLICATES = PredefinedSplit(np.repeat(np.arange(15), 3) % 5)  # 15 samples measured three times.


def test_integer_in_the_extractor_could_separate_replicates(fits, method):
    for own in (10, 5, np.int64(4)):
        with pytest.raises(ValueError, match=r"(?s)extractor: cv=.*replicates.*Omit cv.*PredefinedSplit\(numbers\)"):
            method.run(method.settings(cv=own), cv=REPLICATES)
    assert not fits


@pytest.mark.parametrize("own", [None, PredefinedSplit(np.repeat(np.arange(15), 3) % 3)], ids=["fusion", "splitter"])
def test_solutions_for_replicates_keep_them_together(own, searches, method):
    """Both alternatives stated by the error are executed."""
    method.run(method.settings((1, 6), cv=own), cv=REPLICATES)
    assert len(searches) == 2
    for tuner in searches:
        for _, test in tuner.folds_:
            assert (np.unique(np.asarray(test) // 3, return_counts=True)[1] == 3).all()


def test_sources_share_the_folds_of_the_extractor(searches):
    """A splitter that shuffles without a seed creates other folds each time that it is called."""
    run(PLSExtractor((1, 3), cv=KFold(6, shuffle=True)), tuner=None)
    first, second = (np.concatenate([test for _, test in tuner.folds_]) for tuner in searches)
    np.testing.assert_array_equal(first, second)


# --------------------------------------------------------------------------------------- limits
def test_limits_consider_both_folds(method):
    """With 2 folds in the fusion, 10 folds in the extractor accept more components than it does."""
    few, target = {name: table[:12] for name, table in method.X.items()}, method.Y[:12]
    options = {**QUIET, "cv": 2, "model": pls(2)}
    for number in (None, (1, 11), [2, 4, 9]):
        with pytest.warns(UserWarning, match="is limited") if number else pytest.MonkeyPatch.context():
            result = MidLevelFusion(extractor=method.settings(number, cv=10), **options).run(few, target)
        assert result.extractors["a"].search_history["n_components"].max() <= 6 and result.failures.empty


def test_interval_is_reduced_with_a_warning_and_fixed_numbers_are_refused(sources, fits, readable, method):
    data, y, *_ = sources  # With 8, 6 and 5 variables.
    name, counted = method.settings.__name__, method.settings()._model().__class__.__name__
    counted = {"PCR": "principal components", PLS: "latent variables"}[counted]
    for extractor, pattern in (
        (method.settings((7, 12)), rf"sources? 'b'.*{name}: n_components=\(7, 12\).*at most 6 {counted}.*\(1, 12\)"),
        (method.settings(7), rf"source 'b', {name}: n_components=7 is too large.*6 columns and accepts at most 6 {counted}"
         rf".*same for all sources: use a number up to 6, or an interval, e.g. {name}\(\(1, 7\)\)"),
    ):  # fmt: skip
        with pytest.raises(ValueError, match=f"(?s){pattern}") as caught:
            MidLevelFusion(extractor=extractor, **QUIET).run(data, y)
        readable(caught.value)
        assert "space[" not in str(caught.value) and "{'xrf'" not in str(caught.value)
    assert not fits
    # The two alternatives of the error, and an interval that is reduced in each source.
    assert MidLevelFusion(extractor=method.settings(5), **QUIET).run(data, y).n_scores == {"a": 5, "b": 5, "c": 5}
    with pytest.warns(UserWarning, match=f"{name}: n_components is limited .* to 6 for b; 5 for c"):
        result = MidLevelFusion(extractor=method.settings((1, 7)), **QUIET).run(data, y)
    with pytest.warns(UserWarning, match=f"{name}: n_components is limited .* to 8 for a; 6 for b; 5 for c"):
        result = MidLevelFusion(extractor=method.settings((1, 12)), **QUIET).run(data, y)
    assert [len(result.extractors[name].search_history) for name in "abc"] == [8, 6, 5]


def test_number_fixed_in_the_space_also_applies_to_all_sources(sources, fits, readable, method):
    data, y, *_ = sources
    space = {method.entry: {"n_components": 7}}
    with pytest.raises(ValueError, match=r"source 'b'.*n_components=7 is too large.*interval, e.g. \(1, 7\)") as caught:
        MidLevelFusion(extractor=method.settings(), tuner=Tuner(space=space), **QUIET).run(data, y)
    readable(caught.value)
    assert not fits
    with pytest.warns(UserWarning, match=f"{method.entry}: n_components is limited .* to 6 for b; 5 for c"):
        tuner = Tuner(space={method.entry: {"n_components": (1, 7)}})
        MidLevelFusion(extractor=method.settings(), tuner=tuner, **QUIET).run(data, y)


FINAL_IN_SPACE = Tuner(space={PLS: {"n_components": (3, 4)}})


@pytest.mark.parametrize("tuner", [None, Tuner(space={PLS: {}}), FINAL_IN_SPACE], ids=["none", "empty", "interval"])
@EXPLAINED
def test_final_model_may_need_more_scores_than_the_smallest_interval_gives(tuner):
    """With 1 to 8 latent variables per source, there may be 2 to 16 scores: 3 in the final PLS is possible."""
    model = pls(2) if tuner is FINAL_IN_SPACE else pls(3)
    result = MidLevelFusion(model, PLSExtractor((1, 8)), tuner=tuner, **QUIET).run(X, Y)
    assert result.failures.empty
    assert result.n_scores == {name: select(name, range(1, 9)) for name in PAIR}
    assert sum(result.n_scores.values()) > 2
    used = result[PAIR].metadata["parameters"]["n_components"]
    assert used == 3 if model.n_components == 3 else used in (3, 4)


def test_too_few_scores_for_the_final_model_are_reported_in_the_failures():
    """Two sources without any relation to ``y`` retain one latent variable each; the third combination is trained."""
    rng = np.random.RandomState(1)
    sources = {**X, "noise": rng.normal(size=(45, 12)), "other": rng.normal(size=(45, 12))}
    pairs = [("noise", "other"), ("a", "noise")]
    fusion = MidLevelFusion(pls(3), PLSExtractor((1, 8)), tuner=None, combinations=pairs, **QUIET)
    with pytest.warns(UserWarning, match="noise\\+other"):
        result = fusion.run(sources, Y)
    assert result.n_scores["noise"] == result.n_scores["other"] == 1
    (failure,) = result.failures.to_dict("records")
    assert failure["combination"] == "noise+other"
    assert "n_components=3, but its maximum is 2" in failure["message"]
    assert result.best_combination == ("a", "noise")


@pytest.mark.parametrize("extractor", [PLSExtractor(1), PLSExtractor((1, 2)), PCRExtractor((1, 2))], ids=repr)
def test_final_model_that_no_number_of_scores_suits_is_refused(extractor, fits, readable):
    with pytest.raises(ValueError, match=r"a\+b: PLSRegression received n_components=5, but its maximum") as caught:
        MidLevelFusion(pls(5), extractor, tuner=None, **QUIET).run(X, Y)
    readable(str(caught.value))
    assert not fits


def test_too_many_scores_for_a_linear_regression_are_refused(fits, method):
    """Even the smallest number, 15 in each source, exceeds what 30 training samples allow."""
    with pytest.raises(ValueError, match=r"a\+b: LinearRegression .* n_samples = 30 and n_features = 30"):
        MidLevelFusion(extractor=method.settings((15, 16)), cv=3, **QUIET).run(X, Y)
    assert not fits


# --------------------------------------------------------------------------------------- errors
def _wrong(E):
    """Mistakes in the settings of an extractor, which are the same for both classes."""
    name = E.__name__
    return {
        "interval-reversed": (E((9, 2)), "extractor: Invalid space for 'n_components'"),
        "interval-log": (E((1, 9, "log")), "extractor: .*do not support 'log'"),
        "interval-decimal": (E((1, 2.5)), "extractor: .*requires integer limits"),
        "zero": (E(0), "extractor: The 'n_components' parameter"),
        "zero-interval": (E((0, 5)), "extractor: The 'n_components' parameter"),
        "decimal": (E(2.5), "extractor: The 'n_components' parameter"),
        "one-decimal": (E(1.0), "extractor: The 'n_components' parameter"),
        "variance": (E(0.95), rf"got 0.95. A proportion of explained variance is not accepted.*{name}\(\(1, 10\)\)"),
        "text": (E("5"), "extractor: The 'n_components' parameter"),
        "boolean": (E(True), "extractor: n_components must be an interval, a list or a number"),
        "empty-list": (E([]), "extractor: "),
        "number-by-source": (E({"a": (1, 5)}), rf"applies to all sources. Each source.*{name}\(\(1, 15\)\)"),
        "criterion": (E(criterion="rmse"), "extractor: Unknown criterion 'rmse'.*rmsecv, maecv"),
        "folds-one": (E(cv=1), "extractor: cv must be between 2 and"),
        "folds-many": (E(cv=99), "extractor: cv must be between 2 and"),
        "folds-text": (E(cv="10"), "extractor: cv must be an integer or a scikit-learn splitter"),
        "folds-class": (E(cv=KFold), "extractor: cv received the class KFold"),
        "folds-size": (E(cv=PredefinedSplit([0, 1, 0])), "extractor: "),
        "steps": (E(preprocessing="snv"), "extractor: "),
        "steps-class": (E(preprocessing=SNV), "extractor: .*SNV"),
        "by-source": ({"a": E(), "b": E(3)}, r"accepts a single extractor, used for all sources, got dict\."),
        "one-source": ({"a": E()}, r"accepts a single extractor.*got dict.*preprocessing=\{'xrf': \.\.\."),
        "other-source": ({"c": E(1.5)}, "accepts a single extractor.*got dict"),
        "list": ([E(2), E(3)], "accepts a single extractor, used for all sources, got list"),
        "class": (E, rf"received the class {name}.*{name}\(\)"),
        "within-tuner": (Tuner(E()), "extractor received a Tuner"),
        "within-regressor": (Regressor(E(), SNV()), rf"already accepts steps.*{name}\(preprocessing="),
    }


WRONG = {(E.__name__, case): value for E in (PLSExtractor, PCRExtractor) for case, value in _wrong(E).items()} | {
    ("PLSExtractor", "scale"): (PLSExtractor(scale="yes"), "extractor: scale must be True, False or None"),
    ("other", "empty-dictionary"): ({}, "accepts a single extractor.*got dict"),
    ("other", "models-by-source"): ({"a": pls(2), "b": SVR()}, "accepts a single extractor.*got dict"),
    ("other", "none"): (None, r"extractor is indispensable.*default, PLSExtractor\(\)"),
    ("other", "tuner"): (Tuner(pls(2)), r"extractor received a Tuner.*PLSExtractor\(\(1, 15\), cv=10\)"),
    ("other", "without-scores"): (SVR(), r"not provide scores. Use PLSExtractor\(\) or PCRExtractor\(\), or HighLevelF"),
    ("other", "pca"): (PCA(3), "PCA cannot be used as a model, because it has no predict"),
}


@pytest.mark.parametrize("case", WRONG, ids="-".join)
def test_mistakes_are_explained_before_the_first_fit(case, fits, readable):
    extractor, pattern = WRONG[case]
    with pytest.raises((ValueError, TypeError), match=f"(?s){pattern}") as caught:
        run(extractor)
    assert not fits
    assert "problems were found" not in str(caught.value)  # Each mistake is reported once.
    readable(caught.value)


def test_scaling_is_not_a_setting_of_the_principal_components():
    with pytest.raises(TypeError, match="scale"):
        PCRExtractor(scale=True)


def test_what_replaces_one_extractor_per_source():
    """The steps may differ between the sources, as the error states, and each one selects its own number."""
    result = run(PLSExtractor(), preprocessing={"b": AutoScaler()})
    assert result.n_scores == {"a": select("a", range(1, 11)), "b": select("b", range(1, 11), scale=True)}


def test_several_mistakes_are_listed_together(fits, method):
    with pytest.raises(ValueError, match="problems were found") as caught:
        MidLevelFusion(SVR, method.settings(criterion="mae"), n_jobs=0, **QUIET).run(X, Y)
    for text in ("extractor: Unknown criterion", "model received the class SVR", "n_jobs must be"):
        assert str(caught.value).count(text) == 1
    assert not fits


@pytest.mark.parametrize("place", ["tuner", "report", "low", "mid", "high", "high-list", "regressor"])
def test_extractor_in_place_of_a_model_is_refused(place, fits, readable, method):
    """The text states where it is used and what to use instead."""
    E = method.settings
    call = {
        "tuner": lambda: Tuner(E(), **QUIET).fit(X["a"], Y),
        "report": lambda: fit_report(E(), X["a"], Y),
        "low": lambda: LowLevelFusion(E(), **QUIET).run(X, Y),
        "mid": lambda: MidLevelFusion(E(), **QUIET).run(X, Y),
        "high": lambda: HighLevelFusion(source_models=E(), **QUIET).run(X, Y),
        "high-list": lambda: HighLevelFusion(source_models=[pls(2), E(3)], **QUIET).run(X, Y),
        "regressor": lambda: Regressor(E()).fit(X["a"], Y),
    }[place]
    pattern = rf"(?s){E.__name__}.* not a model.*argument 'extractor' of MidLevelFusion.*{E.__name__}\("
    with pytest.raises(TypeError, match=pattern) as caught:
        call()
    assert not fits
    readable(caught.value)


@pytest.mark.parametrize("name", ["PLSExtractor", "PCRExtractor", "extractor", "Extractor"])
@pytest.mark.parametrize("fusion", [LowLevelFusion, MidLevelFusion, HighLevelFusion])
def test_space_of_the_tuner_has_no_entry_for_the_extractor(name, fusion, fits):
    advised = "PCRExtractor" if name == "PCRExtractor" else "PLSExtractor"
    with pytest.raises(ValueError, match=rf"mentions '{name}'.*MidLevelFusion\(extractor={advised}\(\(1, 15\)\)"):
        fusion(tuner=Tuner(space={name: {"n_components": (1, 5)}}), **QUIET).run(X, Y)
    assert not fits


@pytest.mark.parametrize("name", ["fit", "transform", "predict", "fit_transform"])
def test_methods_of_a_model_lead_to_the_results(name, method):
    with pytest.raises(AttributeError, match=f"{method.settings.__name__}.*only contains the settings.*result.extractors"):
        getattr(method.settings(), name)
    with pytest.raises(AttributeError, match="has no attribute 'other'$"):
        method.settings().other


# ------------------------------------------------------------------------------------- warnings
def warned(call):
    """Texts of the warnings of the package."""
    with pytest.warns(UserWarning) as caught:
        call()
    return [str(item.message) for item in caught]


def _advice(E, entry, counted):
    """What causes each warning, its text and the correction that it recommends, written literally."""
    name = E.__name__
    return {
        "nobody": ({"tuner": None}, f"e.g. {name}(4), or an interval", {"extractor": E(4), "tuner": None}),
        "nobody-interval": (
            {"tuner": None}, f"an interval, e.g. {name}((1, 10)), or let", {"extractor": E((1, 10)), "tuner": None},
        ),
        "nobody-empty": (
            {"tuner": Tuner(space={entry: {}})}, "because its space is empty. Give the number suitable for the data, "
            f"e.g. {name}(4)", {"extractor": E(4), "tuner": Tuner(space={entry: {}})},
        ),
        "criterion-fixed": (
            {"extractor": E(3, "maecv")}, f"criterion declared in {name} (extractor) has no effect, because its number "
            f"of {counted} is not searched", {"extractor": E((1, 10), "maecv")},
        ),
        "both-fixed": (
            {"extractor": E(3, "maecv", 10)}, "or remove criterion and cv.", {"extractor": E(3)},
        ),
        "folds-off": (
            {"extractor": E(cv=10), "tuner": None}, f"cv declared in {name} (extractor) has no effect",
            {"extractor": E((1, 10), cv=10), "tuner": None},
        ),
        "unused": (
            {"extractor": E((1, 4)), "tuner": Tuner(space={entry: {"n_components": 4}})},
            f"Remove n_components from the entry '{entry}' of space",
            {"extractor": E((1, 4)), "tuner": Tuner(space={entry: {}})},
        ),
    }  # fmt: skip


E = PLSExtractor
ADVICE = {
    **{("pls", case): value for case, value in _advice(E, PLS, "latent variables").items()},
    **{("pcr", case): value for case, value in _advice(PCRExtractor, "PCR", "principal components").items()},
    ("pls", "number"): ({"extractor": pls(6)}, "use PLSExtractor(6) instead of PLSRegression", {"extractor": E(6)}),
    ("pls", "number-scaled"): (
        {"extractor": PLSRegression(6)}, "use PLSExtractor(6, scale=True) instead of", {"extractor": E(6, scale=True)},
    ),
    ("pls", "number-space"): (
        {"extractor": pls(6), "tuner": Tuner(space={PLS: {"n_components": (1, 3)}})},
        "To keep the value, use PLSExtractor(6) instead of PLSRegression", {"extractor": E(6)},
    ),
    ("pls", "number-and-scale"): (
        {"extractor": pls(6), "tuner": Tuner(space={PLS: {"n_components": 3, "scale": True}})},
        "To keep the values, use PLSExtractor(6, scale=False) instead of",
        {"extractor": E(6, scale=False), "tuner": Tuner()},
    ),
}  # fmt: skip


@pytest.mark.parametrize("case", ADVICE, ids="-".join)
@pytest.mark.parametrize("verbose", [0, 1])
def test_advice_solves_the_problem(case, verbose, readable, recwarn):
    """Each situation causes a warning that states the correction, which causes none."""
    options, text, corrected = ADVICE[case]
    standard = {"extractor": METHODS[case[0]].settings(), "verbose": verbose}
    found = warned(lambda: run(**{**standard, **options}))
    assert sum(text in message for message in found) == 1
    # Folds without effect are declared, but nobody chose the number.
    assert len(found) == len(set(found)) == (2 if case[1] == "folds-off" else 1)
    readable(" ".join(found))
    recwarn.clear()
    run(**{**standard, **corrected})
    assert [str(item.message) for item in recwarn] == []


def test_number_that_the_extractor_cannot_represent_keeps_the_general_advice():
    (text,) = warned(lambda: run(PLSRegression(6, scale=False, max_iter=900)))
    assert "tuner=Tuner(space={'PLSRegression': {}})" in text and "PLSExtractor" not in text


@pytest.mark.filterwarnings("error")
def test_ordinary_uses_cause_no_warnings(method):
    E = method.settings
    for extractor in (E(), E((1, 12)), E(3), E(2), E([2, 4]), E(criterion="maecv"), E(cv=10)):
        method.run(extractor)
        method.run(extractor, model=pls(2), tuner=Tuner(space={PLS: {"n_components": (1, 3)}}))
    method.run(E((1, 4)), tuner=None)
    method.run(E((1, 4)), tuner=Tuner(space={method.entry: {}}))


def test_messages_state_where_each_setting_comes_from(caplog, method):
    result = method.run(method.settings((1, 12), "maecv", 10), verbose=1)
    messages = [record.getMessage() for record in caplog.records]
    scaling = " | fixed: scale=False" if method.settings is PLSExtractor else ""
    for text in (
        f"{method.settings.__name__} (extractor): optimized: n_components{scaling} | declared in the extractor, which "
        "prevails over the tuner: n_components=(1, 12), criterion='maecv', 10 folds",
        "1 combination | optimizations: 2 (sources) + 0 (combinations) = 2",
    ):
        assert sum(message.endswith(text) for message in messages) == 1, text
    assert not any("separate model" in message for message in messages)
    for position, name in enumerate(PAIR, start=1):
        error = MEASURES["maecv"](method.Y - method.held_out(name, result.n_scores[name], 10))
        shown = f"{method.entry}(n_components={result.n_scores[name]}{', scale=False' * bool(scaling)})"
        (line,) = [message for message in messages if f"Extractor {position}/2 {name}: " in message]
        assert f"{shown} | MAECV {error:.4g} in 10 folds" in line
        (line,) = [message for message in messages if f"Source {position}/2 {name}: " in message]
        assert f"{shown} | RMSECV {method.rmse(name, result.n_scores[name]):.4g}" in line


def test_messages_of_a_single_evaluation_mention_the_source_only(caplog, method):
    """Without folds of its own, the error of the extractor is that of the source."""
    method.run(method.settings((1, 12)), verbose=1)
    messages = [record.getMessage() for record in caplog.records]
    assert sum(" Source 1/2 a: " in message for message in messages) == 1
    assert not any(" Extractor 1/2 a: " in message for message in messages)


def test_messages_name_what_each_model_counts(caplog):
    """A search strategy does not apply to the models whose numbers are all tried."""
    tuner = Tuner(search=RandomSearch(3))
    run(PCRExtractor(), model=SVR(), tuner=tuner, verbose=1)
    texts = [record.getMessage() for record in caplog.records]
    assert sum("PCR: all numbers of principal components are tried; RandomSearch applies" in text for text in texts) == 1
    (text,) = warned(lambda: run(PCRExtractor(), model=pls(2), tuner=tuner))
    assert "always try all numbers of latent variables or principal components and no other model" in text


def test_one_standard_error_applies_to_the_extractor(method):
    """It cannot be declared there, and comes from the tuner whenever the numbers are searched."""
    tuner = Tuner(search=GridSearch(one_standard_error=True))
    simple, best = method.run(method.settings((1, 12)), tuner=tuner), method.run(method.settings((1, 12)))
    assert all(simple.n_scores[name] <= best.n_scores[name] for name in PAIR)
    assert simple.n_scores != best.n_scores


# --------------------------------------------------------------------------------------- object
def test_object_follows_the_conventions_of_scikit_learn(method):
    splitter, name = KFold(4), method.settings.__name__
    extractor = method.settings((1, 15), cv=splitter, preprocessing=[SNV(), MeanCenter()])
    given = {"n_components": (1, 15), "cv": splitter, "preprocessing": extractor.preprocessing, "criterion": None}
    given |= {"scale": None} if method.settings is PLSExtractor else {}
    assert extractor.get_params(deep=False) == given
    copy = clone(extractor).set_params(n_components=3, cv=None)
    assert repr(copy) == f"{name}(n_components=3, preprocessing=[SNV(), MeanCenter()])"
    assert extractor.n_components == (1, 15) and extractor.cv is splitter
    assert repr(method.settings()) == f"{name}()"
    with pytest.raises(ValueError, match="Invalid parameter 'lvs'"):
        extractor.set_params(lvs=3)


def test_objects_of_the_user_are_not_modified(method):
    """The same extractor may be used in several fusions."""
    extractor = method.settings((1, 6), cv=KFold(4), preprocessing=[AutoScaler()])
    fusion = MidLevelFusion(extractor=extractor, **QUIET)
    before = repr(fusion)
    first, second = fusion.run(X, Y, NEW, Y_NEW), fusion.run(X, Y, NEW, Y_NEW)
    same(first, second)
    assert repr(fusion) == before and isinstance(extractor.cv, KFold) and fusion.extractor is extractor
    assert vars(extractor.preprocessing[0]) == vars(AutoScaler())
    assert MidLevelFusion().extractor is not MidLevelFusion().extractor
    assert fusion.set_params(extractor=method.settings(2)).run(X, Y).n_scores == {"a": 2, "b": 2}


def test_number_of_threads_does_not_change_the_result(method):
    declared = method.settings((1, 12), "maecv", 10)
    same(method.run(declared), method.run(declared, n_jobs=2))


def test_saved_result_is_used_in_another_process(tmp_path, method):
    """The stored models are ordinary ones, without the declarations of the extractor."""
    result = method.run(method.settings((1, 12), cv=10))
    for entry in [*result.extractors.values(), *result.sources.values()]:
        assert type(entry.model) is Regressor
    assert all(type(model) is Regressor for model in result[PAIR].model.source_models_.values())
    result.save(tmp_path / "result.joblib")
    np.savez(tmp_path / "new.npz", **method.NEW)
    code = (
        "import sys, numpy as np; from auto_datafusion import load_result; r = load_result(sys.argv[1]); "
        "X = dict(np.load(sys.argv[2])); np.save(sys.argv[3], np.concatenate([r.predict(X), r.predict(X, 'a'), "
        "r.extractors['a'].model.transform(X['a']).ravel()]))"
    )
    files = [str(tmp_path / name) for name in ("result.joblib", "new.npz", "out.npy")]
    subprocess.run([sys.executable, "-c", code, *files], check=True)
    scores = result.extractors["a"].model.transform(method.NEW["a"])
    expected = [result.predict(method.NEW), result.predict(method.NEW, "a"), scores.ravel()]
    np.testing.assert_array_equal(np.load(files[-1]), np.concatenate(expected))
    assert load_result(files[0]).extractors["b"].model.n_components == result.n_scores["b"]
