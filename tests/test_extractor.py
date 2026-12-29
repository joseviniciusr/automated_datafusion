"""Extractor of the mid level with settings of its own, which prevail over the tuner.

The expected values come from calculations written directly with scikit-learn and from the hierarchy stated in
the documentation, written again here in a few lines. In the data of this file, the criterion, the folds and
the interval change the number of latent variables, so that a setting that is ignored cannot go unnoticed.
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
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, PredefinedSplit
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from auto_datafusion import (
    SNV, AutoScaler, GridSearch, HighLevelFusion, LowLevelFusion, MeanCenter, MidLevelFusion, PLSExtractor,
    RandomSearch, Regressor, Tuner, fit_report, load_result,
)

QUIET = {"random_state": 0, "verbose": 0}
PAIR = ("a", "b")
PLS = "PLSRegression"
MEASURES = {"rmsecv": lambda e: np.sqrt(np.mean(e**2)), "maecv": lambda e: np.mean(np.abs(e))}
EXPLAINED = pytest.mark.filterwarnings(
    "ignore:.*is going to use n_components=2", "ignore:.*no effect, because its number of latent",
    "ignore:The space of the tuner gives n_components",
)  # fmt: skip


def pls(k, scale=False):
    """PLS of scikit-learn."""
    return PLSRegression(k, scale=scale)


def create(seed=9):
    """Two sources with noise of heavy tails: 45 calibration and 15 test samples."""
    rng, n = np.random.RandomState(seed), 60
    latent = rng.normal(size=(n, 6))
    X = {
        "a": latent @ rng.normal(size=(6, 24)) + 0.5 * rng.normal(size=(n, 24)),
        "b": 100 + 10 * (latent[:, 2:] @ rng.normal(size=(4, 16)) + 0.8 * rng.normal(size=(n, 16))),
    }
    y = 30 + latent @ np.array([3, 2, 2, 1, 1, 0.5]) + 1.5 * rng.standard_t(3, size=n)
    return {name: table[:45] for name, table in X.items()}, y[:45], {k: v[45:] for k, v in X.items()}, y[45:]


X, Y, NEW, Y_NEW = create()
FOLDS = {
    None: KFold(5, shuffle=True, random_state=0),  # Those that the package creates for the seed 0.
    10: KFold(10, shuffle=True, random_state=0),
    "blocks": KFold(4),
}
FOLDS = {key: list(splitter.split(Y)) for key, splitter in FOLDS.items()}
CV = {None: None, 10: 10, "blocks": KFold(4)}  # The same folds, as the user writes them.


def held_out(name, k, folds, scale=False, memory={}):
    """Held-out predictions of a source, one independent fit at a time."""
    key = (name, k, folds, scale)
    if key not in memory:
        memory[key] = np.empty(len(Y))
        for train, test in FOLDS[folds]:
            model = pls(k, scale).fit(X[name][train], Y[train])
            memory[key][test] = model.predict(X[name][test]).ravel()
    return memory[key]


def select(name, numbers, criterion="rmsecv", folds=None, scale=False):
    """Number of latent variables with the smallest error."""
    errors = {k: MEASURES[criterion](Y - held_out(name, k, folds, scale)) for k in numbers}
    return min(errors, key=errors.get)


def rmse(name, k, scale=False):
    """RMSECV in the folds of the fusion."""
    return MEASURES["rmsecv"](Y - held_out(name, k, None, scale))


def fuse(numbers, scale=False):
    """Held-out and test predictions of a linear regression fitted to the autoscaled scores."""

    def predict(train_X, train_y, other_X):
        models = {name: pls(numbers[name], scale).fit(train_X[name], train_y) for name in PAIR}
        scores, other = (
            np.hstack([models[name].transform(part[name]) for name in PAIR]) for part in (train_X, other_X)
        )
        scaler = StandardScaler().fit(scores)
        return LinearRegression().fit(scaler.transform(scores), train_y).predict(scaler.transform(other))

    predictions = np.empty(len(Y))
    for train, test in FOLDS[None]:
        parts = ({name: X[name][rows] for name in PAIR} for rows in (train, test))
        predictions[test] = predict(next(parts), Y[train], next(parts))
    return predictions, predict(X, Y, NEW)


def predicted(result, combination=PAIR):
    """Held-out and test predictions of the package."""
    table = result[combination].predictions
    return [table.loc[table["set"] == name, "y_pred"].to_numpy() for name in ("cv", "pred")]


def run(extractor, **options):
    """Execute a fusion of the two sources."""
    return MidLevelFusion(extractor=extractor, **{**QUIET, **options}).run(X, Y, NEW, Y_NEW)


def same(one, other):
    """Require identical results."""
    pd.testing.assert_frame_equal(one.ranking, other.ranking)
    pd.testing.assert_frame_equal(one.predictions, other.predictions)
    assert one.n_scores == other.n_scores


def test_data_distinguish_the_settings():
    """Without this, the tests below could pass even if a setting were ignored."""
    standard = [select(name, range(1, 11)) for name in PAIR]
    for change in ({"criterion": "maecv"}, {"folds": 10}, {"folds": "blocks"}, {"numbers": range(1, 13)}):
        assert [select(name, **{"numbers": range(1, 11), **change}) for name in PAIR] != standard, change
    assert select("a", range(1, 11), scale=True) != select("a", range(1, 11))


# ------------------------------------------------------------------------------------ hierarchy
DECLARED = {None: None, "interval": (1, 12), "options": [2, 6], "fixed": 3}
NUMBERS = {"interval": range(1, 13), "options": [2, 6], "fixed": [3]}
# What the tuner states about PLS: numbers of latent variables, which are 2 if nobody states them, and criterion.
TUNERS = {
    "default": (Tuner(), range(1, 11), "rmsecv"),
    "criterion": (Tuner(criterion="maecv"), range(1, 11), "maecv"),
    "interval": (Tuner(space={PLS: {"n_components": (1, 4)}}), range(1, 5), "rmsecv"),
    "fixed": (Tuner(space={PLS: {"n_components": 4}}), [4], "rmsecv"),
    "empty": (Tuner(space={PLS: {}}), [2], "rmsecv"),
    "off": (None, [2], "rmsecv"),
}


CASES = [
    *itertools.product([None, "interval", "fixed"], [None, "maecv"], [None, 10]),
    ("options", None, None), ("options", "maecv", "blocks"), ("interval", None, "blocks"), (None, "maecv", "blocks"),
]  # fmt: skip


@EXPLAINED
@pytest.mark.parametrize("tuner", TUNERS)
@pytest.mark.parametrize(("number", "criterion", "cv"), CASES)
def test_each_setting_follows_the_hierarchy(number, criterion, cv, tuner):
    """Extractor first, then the fusion, then the default values, separately for each setting."""
    given, numbers_of_tuner, criterion_of_tuner = TUNERS[tuner]
    result = run(PLSExtractor(DECLARED[number], criterion, clone(CV[cv], safe=False)), tuner=given)

    numbers = NUMBERS.get(number, numbers_of_tuner)
    searched, optimized = len(numbers) > 1, len(numbers_of_tuner) > 1
    chosen = {name: select(name, numbers, criterion or criterion_of_tuner, cv) for name in PAIR}
    # The source on its own is another PLS only if the extractor has settings and the tuner optimizes PLS.
    separate = optimized and (number, criterion, cv) != (None, None, None)
    best = {name: select(name, numbers_of_tuner, criterion_of_tuner) for name in PAIR}
    alone = best if separate else chosen

    assert result.n_scores == chosen
    assert result.metadata["n_optimizations"] == {"sources": 2 * searched + 2 * separate, "combinations": 0}
    for name in PAIR:
        extractor, source = result.extractors[name], result[name]
        assert extractor.model.n_components == chosen[name]
        assert source.model.n_components == alone[name]
        assert source.metrics.at["cv", "RMSE"] == pytest.approx(rmse(name, alone[name]))
        assert (extractor.search_history is not None) == searched
        if searched:
            assert sorted(extractor.search_history["n_components"]) == list(numbers)
            assert extractor.metadata["criterion"] == (criterion or criterion_of_tuner)
            assert extractor.metadata["n_folds"] == len(FOLDS[cv])
    for found, expected in zip(predicted(result), fuse(chosen), strict=True):
        np.testing.assert_allclose(found, expected)


@pytest.mark.parametrize("tuner", [None, "empty", "true", "false", "interval"])
@pytest.mark.parametrize("declared", [None, True, False])
@EXPLAINED
@pytest.mark.filterwarnings("ignore:The space of the tuner gives scale", "ignore:PLSRegression will not be")
def test_scaling_follows_the_hierarchy(declared, tuner):
    """The scaling belongs to both the extractor and the source on its own."""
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
        alone = select(name, range(1, 11), scale=scale) if tuner in (None, "interval") else chosen[name]
        assert result[name].metrics.at["cv", "RMSE"] == pytest.approx(rmse(name, alone, scale))
    np.testing.assert_allclose(predicted(result)[1], fuse(chosen, scale)[1])


# --------------------------------------------------------------------------------- equivalences
@pytest.mark.parametrize("options", [{}, {"cv": 10}, {"tuner": Tuner(criterion="maecv")}, {"model": pls(2)}])
def test_nothing_declared_equals_the_previous_default(options):
    """``PLSRegression(scale=False)`` was the default value of the argument."""
    omitted = MidLevelFusion(**QUIET, **options).run(X, Y, NEW, Y_NEW)
    for extractor in (PLSExtractor(), pls(2), Regressor(pls(2)), dict.fromkeys(PAIR, PLSExtractor())):
        result = run(extractor, **options)
        same(result, omitted)
        assert all(result.extractors[name] is result.sources[name] for name in PAIR)


def test_default_values_written_by_the_user_change_nothing():
    """1 to 10 latent variables, RMSECV and 5 folds are the default values of every PLS."""
    omitted = MidLevelFusion(**QUIET).run(X, Y, NEW, Y_NEW)
    for declared in (
        {"n_components": (1, 10)}, {"n_components": range(1, 11)}, {"criterion": "rmsecv"}, {"cv": 5}, {"scale": False},
        {"n_components": (1, 10), "criterion": "rmsecv", "cv": 5, "scale": False},
    ):  # fmt: skip
        same(run(PLSExtractor(**declared)), omitted)


def test_criterion_and_folds_of_the_fusion_reach_the_extractor():
    """Declaring them for the extractor and for the fusion selects the same numbers."""
    everywhere = run(PLSExtractor(), cv=10, tuner=Tuner(criterion="maecv"))
    only_there = run(PLSExtractor(cv=10, criterion="maecv"))
    assert everywhere.n_scores == only_there.n_scores != run(PLSExtractor()).n_scores
    assert everywhere["a"].metadata["n_folds"] == 10 and only_there["a"].metadata["n_folds"] == 5


class ScoresA(PLSRegression):
    """PLS with a class of its own, which may have an entry of its own in the space of the tuner."""


class ScoresB(PLSRegression):
    """The same for the other source."""


@pytest.mark.parametrize("model", [LinearRegression(), pls(2)], ids=["mlr", "pls"])
def test_result_equals_that_of_separate_classes(model):
    """Before this class, separate intervals were possible only with subclasses of PLS."""
    space = {PLS: {"n_components": (1, 2)}}
    result = run({"a": PLSExtractor((1, 12)), "b": PLSExtractor(5)}, model=model, tuner=Tuner(space=space))
    space |= {"ScoresA": {"n_components": (1, 12)}, "ScoresB": {}}
    if not isinstance(model, PLSRegression):
        del space[PLS]
    other = run({"a": ScoresA(scale=False), "b": ScoresB(5, scale=False)}, model=model, tuner=Tuner(space=space))
    assert result.n_scores == other.n_scores
    assert result[PAIR].best_params == other[PAIR].best_params
    pd.testing.assert_frame_equal(result[PAIR].predictions, other[PAIR].predictions)


# --------------------------------------------------------------------------------- independence
def test_extractor_does_not_change_the_other_models():
    """Neither the source on its own nor the interval of the final PLS depends on it."""
    options = {"model": pls(2), "tuner": Tuner(space={PLS: {"n_components": (1, 3)}})}
    reference = run(PLSExtractor(), **options)
    for extractor in (PLSExtractor((1, 12)), PLSExtractor(8), PLSExtractor((4, 9), "maecv", 10)):
        result = run(extractor, **options)
        for name in PAIR:
            pd.testing.assert_frame_equal(result[name].predictions, reference[name].predictions)
            assert result[name].best_params == reference[name].best_params
        assert sorted(result[PAIR].search_history["n_components"]) == [1, 2, 3]


def test_tuner_does_not_change_what_is_declared():
    declared = PLSExtractor((1, 12), "maecv", 10, scale=True)
    reference = run(declared)
    for tuner in (
        None, Tuner(criterion="rmsecv", space={PLS: {"n_components": (1, 2), "scale": False}}),
        Tuner(search=RandomSearch(3), space={"SVR": {"C": (1, 5)}}),
    ):  # fmt: skip
        with pytest.warns(UserWarning) if tuner else pytest.MonkeyPatch.context():
            result = run(declared, tuner=tuner)
        assert result.n_scores == reference.n_scores
        np.testing.assert_array_equal(predicted(result)[1], predicted(reference)[1])


def test_each_source_has_its_own_extractor():
    result = run({"a": PLSExtractor((3, 5), cv=10), "b": PLSExtractor(criterion="maecv")})
    assert result.n_scores == {"a": select("a", range(3, 6), folds=10), "b": select("b", range(1, 11), "maecv")}


def test_other_hyperparameters_of_the_tuner_are_preserved():
    """The entry of PLS in the space still applies to what the extractor does not declare."""
    result = run(PLSExtractor((1, 4)), tuner=Tuner(space={PLS: {"max_iter": 900, "n_components": (1, 3)}}))
    assert result.extractors["a"].model.max_iter == result["a"].model.max_iter == 900
    assert len(result.extractors["a"].search_history) == 4 and len(result["a"].search_history) == 3


# ---------------------------------------------------------------------------------------- page
def _cases_of_the_page():
    """Rows of the table that states the outcome of each combination of ``extractor`` and ``tuner``."""
    page = (Path(__file__).parents[1] / "docs" / "mid_level_fusion.md").read_text(encoding="utf-8")
    table = page.split("<!-- cases of the extractor -->")[1].strip().split("\n\n")[0]
    return [[cell.strip() for cell in line.strip("|").split(" | ")] for line in table.splitlines()[2:]]


def _tried(model):
    """Numbers of latent variables that were tried or, without a search, the one in use."""
    if model.search_history is None:
        return [model.metadata["parameters"]["n_components"]]
    return sorted(model.search_history["n_components"])


@pytest.mark.parametrize("row", _cases_of_the_page(), ids=lambda row: " + ".join(row[:2]))
def test_table_of_the_page(row, recwarn):
    names = {"PLSExtractor": PLSExtractor, "Tuner": Tuner}
    code = [None if cell == "omitted" else eval(cell.strip("`"), names) for cell in row[:2]]
    arguments = {} if row[0] == "omitted" else {"extractor": code[0]}
    arguments |= {} if row[1] == "omitted" else {"tuner": code[1]}
    fixed = row[4] == "number of `model`"
    result = MidLevelFusion(pls(3) if fixed else pls(2), **arguments, **QUIET).run(X, Y)

    def numbers(cell):
        if limits := re.fullmatch(r"(\d+) to (\d+)", cell):
            return list(range(int(limits[1]), int(limits[2]) + 1))
        return [int(number) for number in re.findall(r"\d+", cell)]

    n_scores = sum(result.n_scores.values())
    assert _tried(result[PAIR]) == ([3] if fixed else [k for k in numbers(row[4]) if k <= n_scores])
    for name in PAIR:
        assert _tried(result.extractors[name]) == numbers(row[2])
        assert _tried(result[name]) == numbers(row[2] if row[3] == "same" else row[3])
        assert (result.extractors[name] is result[name]) == (row[3] == "same")
    warned = [str(item.message) for item in recwarn if "going to use n_components=2" in str(item.message)]
    assert len(warned) == ("with a warning" in row[2])


def test_table_of_the_page_is_complete():
    rows = _cases_of_the_page()
    assert len(rows) == len({tuple(row[:2]) for row in rows}) == 13


# ------------------------------------------------------------------------------------ reference
def test_source_on_its_own_is_the_best_pls_of_the_tuner():
    """It equals an individual model, so that the fusion is never compared with a restricted extractor."""
    result = run(PLSExtractor(9))
    errors = {}
    for name in PAIR:
        tuner = Tuner(pls(2), random_state=0, verbose=0)
        report = fit_report(tuner, X[name], Y, NEW[name], Y_NEW)
        pd.testing.assert_frame_equal(result[name].metrics, report.metrics)
        np.testing.assert_array_equal(result.predict(NEW, name), report.model.predict(NEW[name]))
        errors[name] = report.metrics.at["cv", "RMSE"]
        assert rmse(name, 9) > errors[name]  # The extractor would have been an easier comparison.
    fused = result[PAIR].metrics.at["cv", "RMSE"]
    row = result.ranking.query("kind == 'fusion'").iloc[0]
    assert row["reference_source"] == min(errors, key=errors.get)
    assert row["improvement_pct"] == pytest.approx(100 * (1 - fused / min(errors.values())))
    assert row["source_models"].count("n_components=9") == 2


def test_results_describe_the_extractor():
    """The scores of the fused matrix are those of ``result.extractors``, for new data as well."""
    result = run(PLSExtractor((2, 6), preprocessing=MeanCenter()), preprocessing=AutoScaler())
    for name in PAIR:
        model = result.extractors[name].model
        cal, new = ((table[name] - X[name].mean(axis=0)) / X[name].std(axis=0, ddof=1) for table in (X, NEW))
        expected = pls(result.n_scores[name]).fit(cal, Y).transform(new)
        np.testing.assert_allclose(model.transform(NEW[name]), expected)
        assert result.metadata["source_preprocessing"][name] == ["AutoScaler()", "MeanCenter()"]
        assert result[name].metadata["preprocessing"] == ["AutoScaler()", "MeanCenter()"]
        text = f"PLSRegression(n_components={result.n_scores[name]}, scale=False)"
        assert result.metadata["source_models"][name] == text
    stored = result.to_dict()["extractors"]["a"]
    assert stored["best_params"] == {"n_components": result.n_scores["a"]} and len(stored["search_history"]) == 5
    assert "PLSExtractor(n_components=(2, 6)" in result.metadata["arguments"]["extractor"]


def test_other_levels_have_no_extractors():
    for fusion in (LowLevelFusion, HighLevelFusion):
        assert fusion(tuner=Tuner(space={PLS: {"n_components": 2}}), **QUIET).run(X, Y).extractors is None


def test_failure_of_the_source_on_its_own_does_not_prevent_the_fusions(monkeypatch):
    """It is registered, and the other source remains as the reference."""
    from auto_datafusion.fusion.base import BaseFusion

    original = BaseFusion._train_source

    def failing(self, name, model, run, chosen=None):
        if model is run.references.get("a"):
            raise ValueError("simulated failure")
        return original(self, name, model, run, chosen)

    expected = run(PLSExtractor(3))
    monkeypatch.setattr(BaseFusion, "_train_source", failing)
    with pytest.warns(UserWarning, match="1 model could not be trained"):
        result = run(PLSExtractor(3))
    (failure,) = result.failures.to_dict("records")
    assert failure["combination"] == "a" and failure["message"] == "sources on their own: simulated failure"
    assert list(result.sources) == ["b"] and list(result.extractors) == ["a", "b"]
    pd.testing.assert_frame_equal(result[PAIR].predictions, expected[PAIR].predictions)
    assert result.ranking["reference_source"].dropna().unique().tolist() == ["b"]


# -------------------------------------------------------------------------------------- leakage
@pytest.mark.parametrize("extractor", [PLSExtractor(4), PLSExtractor((1, 6), "maecv", 10)], ids=["fixed", "searched"])
def test_held_out_samples_do_not_influence_their_predictions(extractor):
    """The scores are learned again in each fold of the fusion, whatever the folds of the extractor."""
    position, changed = 7, {name: table.copy() for name, table in X.items()}
    (mates,) = [set(test) - {position} for _, test in FOLDS[None] if position in test]
    for table in changed.values():
        table[position] += 0.05 * table.std(axis=0)
    options = {**QUIET, "extractor": extractor}
    before, after = (MidLevelFusion(**options).run(data, Y, NEW, Y_NEW) for data in (X, changed))
    assert before.n_scores == after.n_scores  # Otherwise the comparison would be meaningless.
    difference = np.abs(predicted(before)[0] - predicted(after)[0])
    assert difference[position] > 1e-3
    assert difference[list(mates)].max() < 1e-9
    assert np.delete(difference, [position, *mates]).min() > 0


def test_test_set_does_not_influence_the_extractor():
    fusion = MidLevelFusion(extractor=PLSExtractor((1, 12), "maecv", 10), **QUIET)
    other = {name: table * 3 + 1 for name, table in NEW.items()}
    before, *others = (fusion.run(X, Y, *new) for new in ((NEW, Y_NEW), (other, Y_NEW[::-1]), ()))
    for after in others:
        assert after.n_scores == before.n_scores
        one, two = (result.extractors["a"].model.transform(NEW["a"]) for result in (before, after))
        np.testing.assert_array_equal(one, two)


def test_random_target_cannot_be_predicted():
    """The choice of the numbers uses the target. The error of the ranking must not reveal it."""
    scores = []
    for seed in range(8):
        target = np.random.RandomState(seed).normal(size=len(Y))
        fusion = MidLevelFusion(extractor=PLSExtractor((1, 6), cv=10), random_state=seed, verbose=0)
        scores.append(fusion.run(X, target).best.metrics.at["cv", "R2"])
    assert np.mean(scores) < 0


# ----------------------------------------------------------------------------------- replicates
REPLICATES = PredefinedSplit(np.repeat(np.arange(15), 3) % 5)  # 15 samples measured three times.


def test_integer_in_the_extractor_could_separate_replicates(fits):
    for own in (10, 5, np.int64(4)):
        with pytest.raises(ValueError, match=r"(?s)extractor: cv=.*replicates.*Omit cv.*PredefinedSplit\(numbers\)"):
            run(PLSExtractor(cv=own), cv=REPLICATES)
    with pytest.raises(ValueError, match=r"^extractor\['b'\]: cv=10"):
        run({"a": PLSExtractor(), "b": PLSExtractor(cv=10)}, cv=REPLICATES)
    assert not fits


@pytest.mark.parametrize("own", [None, PredefinedSplit(np.repeat(np.arange(15), 3) % 3)], ids=["fusion", "splitter"])
def test_solutions_for_replicates_keep_them_together(own, searches):
    """Both alternatives stated by the error are executed."""
    run(PLSExtractor((1, 6), cv=own), cv=REPLICATES)
    assert len(searches) == 4
    for tuner in searches:
        for _, test in tuner.folds_:
            assert (np.unique(np.asarray(test) // 3, return_counts=True)[1] == 3).all()


def test_sources_share_the_folds_of_one_extractor(searches):
    """A splitter that shuffles without a seed creates other folds each time that it is called."""
    run(PLSExtractor((1, 3), cv=KFold(6, shuffle=True)), tuner=None)
    first, second = (np.concatenate([test for _, test in tuner.folds_]) for tuner in searches)
    np.testing.assert_array_equal(first, second)


# --------------------------------------------------------------------------------------- limits
def test_limits_consider_both_folds():
    """With 2 folds in the fusion, 10 folds in the extractor accept more latent variables than it does."""
    few, target = {name: table[:12] for name, table in X.items()}, Y[:12]
    options = {**QUIET, "cv": 2, "model": pls(2)}
    for number in (None, (1, 11), [2, 4, 9]):
        with pytest.warns(UserWarning, match="is limited") if number else pytest.MonkeyPatch.context():
            result = MidLevelFusion(extractor=PLSExtractor(number, cv=10), **options).run(few, target)
        assert result.extractors["a"].search_history["n_components"].max() <= 6 and result.failures.empty


def test_interval_is_reduced_with_a_warning_and_fixed_numbers_are_refused(sources, fits, readable):
    data, y, *_ = sources  # With 8, 6 and 5 variables.
    for extractor, pattern in (
        (PLSExtractor((7, 12)), r"sources? 'b'.*PLSExtractor: n_components=\(7, 12\).*at most 6.*\(1, 12\)"),
        (PLSExtractor(7), r"source 'b', PLSExtractor: n_components=7 is too large.*6 columns.*PLSExtractor\(6\)"),
    ):
        with pytest.raises(ValueError, match=f"(?s){pattern}") as caught:
            MidLevelFusion(extractor=extractor, **QUIET).run(data, y)
        readable(caught.value)
        assert "space[" not in str(caught.value)
    assert not fits
    with pytest.warns(UserWarning, match="PLSExtractor: n_components is limited .* to 8 for a; 6 for b; 5 for c"):
        result = MidLevelFusion(extractor=PLSExtractor((1, 12)), **QUIET).run(data, y)
    assert [len(result.extractors[name].search_history) for name in "abc"] == [8, 6, 5]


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


@pytest.mark.parametrize("extractor", [PLSExtractor(1), PLSExtractor((1, 2))], ids=repr)
def test_final_model_that_no_number_of_scores_suits_is_refused(extractor, fits, readable):
    with pytest.raises(ValueError, match=r"a\+b: PLSRegression received n_components=5, but its maximum") as caught:
        MidLevelFusion(pls(5), extractor, tuner=None, **QUIET).run(X, Y)
    readable(str(caught.value))
    assert not fits


def test_too_many_scores_for_a_linear_regression_are_refused(fits):
    """Even the smallest numbers, 22 and 15, exceed what 36 training samples allow."""
    extractor = {"a": PLSExtractor((22, 24)), "b": PLSExtractor((15, 16))}
    with pytest.raises(ValueError, match=r"a\+b: LinearRegression .* n_samples = 36 and n_features = 37"):
        MidLevelFusion(extractor=extractor, **QUIET).run(X, Y)
    assert not fits


# --------------------------------------------------------------------------------------- errors
E = PLSExtractor
WRONG = {
    "interval-reversed": (E((9, 2)), "extractor: Invalid space for 'n_components'"),
    "interval-log": (E((1, 9, "log")), "extractor: .*do not support 'log'"),
    "interval-decimal": (E((1, 2.5)), "extractor: .*requires integer limits"),
    "zero": (E(0), "extractor: The 'n_components' parameter"),
    "zero-interval": (E((0, 5)), "extractor: The 'n_components' parameter"),
    "decimal": (E(2.5), "extractor: The 'n_components' parameter"),
    "text": (E("5"), "extractor: The 'n_components' parameter"),
    "boolean": (E(True), "extractor: n_components must be an interval, a list or a number"),
    "empty-list": (E([]), "extractor: "),
    "by-source": (E({"a": (1, 5)}), r"one extractor per source.*\{'xrf': PLSExtractor\(\(1, 15\)\)"),
    "criterion": (E(criterion="rmse"), "extractor: Unknown criterion 'rmse'.*rmsecv, maecv"),
    "folds-one": (E(cv=1), "extractor: cv must be between 2 and"),
    "folds-many": (E(cv=99), "extractor: cv must be between 2 and"),
    "folds-text": (E(cv="10"), "extractor: cv must be an integer or a scikit-learn splitter"),
    "folds-class": (E(cv=KFold), "extractor: cv received the class KFold"),
    "folds-size": (E(cv=PredefinedSplit([0, 1, 0])), "extractor: "),
    "scale": (E(scale="yes"), "extractor: scale must be True, False or None"),
    "steps": (E(preprocessing="snv"), "extractor: "),
    "steps-class": (E(preprocessing=SNV), "extractor: .*SNV"),
    "one-source": ({"a": E(), "b": E(criterion="mae")}, r"extractor\['b'\]: Unknown criterion"),
    "missing": ({"a": E()}, "extractor has no model for the source 'b'"),
    "class": (PLSExtractor, r"received the class PLSExtractor.*PLSExtractor\(\)"),
    "list": ([E(2), E(3)], "extractor accepts one model for all sources, or a dictionary"),
    "none": (None, r"extractor is indispensable.*default, PLSExtractor\(\)"),
    "tuner": (Tuner(pls(2)), r"extractor received a Tuner.*PLSExtractor\(\(1, 15\), cv=10\)"),
    "within-tuner": (Tuner(E()), "extractor received a Tuner"),
    "within-regressor": (Regressor(E(), SNV()), r"already accepts steps.*PLSExtractor\(preprocessing="),
    "without-scores": (SVR(), r"does not provide scores. Use PLSExtractor\(\), or HighLevelFusion"),
}


@pytest.mark.parametrize("case", WRONG)
def test_mistakes_are_explained_before_the_first_fit(case, fits, readable):
    extractor, pattern = WRONG[case]
    with pytest.raises((ValueError, TypeError), match=f"(?s){pattern}") as caught:
        run(extractor)
    assert not fits
    assert "problems were found" not in str(caught.value)  # Each mistake is reported once.
    readable(caught.value)


def test_several_mistakes_are_listed_together(fits):
    extractors = {"a": E(criterion="mae"), "b": E(cv=1)}
    with pytest.raises(ValueError, match="problems were found") as caught:
        MidLevelFusion(extractor=extractors, n_jobs=0, **QUIET).run(X, Y)
    for text in ("extractor['a']: Unknown criterion", "extractor['b']: cv must be", "n_jobs must be"):
        assert str(caught.value).count(text) == 1
    assert not fits


@pytest.mark.parametrize("place", ["tuner", "report", "low", "mid", "high", "high-list", "regressor"])
def test_extractor_in_place_of_a_model_is_refused(place, fits, readable):
    """The text states where it is used and what to use instead."""
    call = {
        "tuner": lambda: Tuner(E(), **QUIET).fit(X["a"], Y),
        "report": lambda: fit_report(E(), X["a"], Y),
        "low": lambda: LowLevelFusion(E(), **QUIET).run(X, Y),
        "mid": lambda: MidLevelFusion(E(), **QUIET).run(X, Y),
        "high": lambda: HighLevelFusion(source_models=E(), **QUIET).run(X, Y),
        "high-list": lambda: HighLevelFusion(source_models=[pls(2), E(3)], **QUIET).run(X, Y),
        "regressor": lambda: Regressor(E()).fit(X["a"], Y),
    }[place]
    pattern = r"(?s)PLSExtractor.*not a model.*argument 'extractor' of MidLevelFusion"
    with pytest.raises(TypeError, match=pattern) as caught:
        call()
    assert not fits
    readable(caught.value)


@pytest.mark.parametrize("name", ["PLSExtractor", "extractor", "Extractor"])
@pytest.mark.parametrize("fusion", [LowLevelFusion, MidLevelFusion, HighLevelFusion])
def test_space_of_the_tuner_has_no_entry_for_the_extractor(name, fusion, fits):
    with pytest.raises(ValueError, match=rf"mentions '{name}'.*MidLevelFusion\(extractor=PLSExtractor\(\(1, 15\)\)"):
        fusion(tuner=Tuner(space={name: {"n_components": (1, 5)}}), **QUIET).run(X, Y)
    assert not fits


@pytest.mark.parametrize("name", ["fit", "transform", "predict", "fit_transform"])
def test_methods_of_a_model_lead_to_the_results(name):
    with pytest.raises(AttributeError, match="only contains the settings.*result.extractors"):
        getattr(PLSExtractor(), name)
    with pytest.raises(AttributeError, match="has no attribute 'other'$"):
        PLSExtractor().other


# ------------------------------------------------------------------------------------- warnings
def warned(call):
    """Texts of the warnings of the package."""
    with pytest.warns(UserWarning) as caught:
        call()
    return [str(item.message) for item in caught]


ADVICE = {
    # What causes the warning, its text and the correction that it recommends, written literally.
    "number": ({"extractor": pls(6)}, "use PLSExtractor(6) instead of PLSRegression", {"extractor": E(6)}),
    "number-scaled": (
        {"extractor": PLSRegression(6)}, "use PLSExtractor(6, scale=True) instead of", {"extractor": E(6, scale=True)},
    ),
    "number-space": (
        {"extractor": pls(6), "tuner": Tuner(space={PLS: {"n_components": (1, 3)}})},
        "To keep the value, use PLSExtractor(6) instead of PLSRegression", {"extractor": E(6)},
    ),
    "number-and-scale": (
        {"extractor": pls(6), "tuner": Tuner(space={PLS: {"n_components": 3, "scale": True}})},
        "To keep the values, use PLSExtractor(6, scale=False) instead of",
        {"extractor": E(6, scale=False), "tuner": Tuner()},
    ),
    "nobody": ({"tuner": None}, "e.g. PLSExtractor(4), or an interval", {"extractor": E(4), "tuner": None}),
    "nobody-interval": (
        {"tuner": None}, "an interval, e.g. PLSExtractor((1, 10)), or let", {"extractor": E((1, 10)), "tuner": None},
    ),
    "nobody-empty": (
        {"tuner": Tuner(space={PLS: {}})}, "because its space is empty. Give the number suitable for the data, "
        "e.g. PLSExtractor(4)", {"extractor": E(4), "tuner": Tuner(space={PLS: {}})},
    ),
    "criterion-fixed": (
        {"extractor": E(3, "maecv")}, "criterion declared in PLSExtractor (extractor) has no effect",
        {"extractor": E((1, 10), "maecv")},
    ),
    "both-fixed": (
        {"extractor": E(3, "maecv", 10)}, "or remove criterion and cv.", {"extractor": E(3)},
    ),
    "folds-off": (
        {"extractor": {"a": E(cv=10), "b": E(3)}, "tuner": None},
        "cv declared in PLSExtractor (extractor['a']) has no effect",
        {"extractor": {"a": E((1, 10), cv=10), "b": E(3)}, "tuner": None},
    ),
    "unused": (
        {"extractor": E((1, 4)), "tuner": Tuner(space={PLS: {"n_components": 4}})},
        "Remove n_components from the entry 'PLSRegression' of space",
        {"extractor": E((1, 4)), "tuner": Tuner(space={PLS: {}})},
    ),
}  # fmt: skip


@pytest.mark.parametrize("case", ADVICE)
@pytest.mark.parametrize("verbose", [0, 1])
def test_advice_solves_the_problem(case, verbose, readable, recwarn):
    """Each situation causes a warning that states the correction, which causes none."""
    options, text, corrected = ADVICE[case]
    found = warned(lambda: run(**{"extractor": PLSExtractor(), **options, "verbose": verbose}))
    assert sum(text in message for message in found) == 1
    assert len(found) == len(set(found))
    readable(" ".join(found))
    recwarn.clear()
    run(**{"extractor": PLSExtractor(), "verbose": verbose, **corrected})
    assert [str(item.message) for item in recwarn] == []


def test_number_that_the_extractor_cannot_represent_keeps_the_general_advice():
    (text,) = warned(lambda: run(PLSRegression(6, scale=False, max_iter=900)))
    assert "tuner=Tuner(space={'PLSRegression': {}})" in text and "PLSExtractor" not in text


@pytest.mark.filterwarnings("error")
def test_ordinary_uses_cause_no_warnings():
    several = {"a": E((1, 4)), "b": E()}
    for extractor in (E(), E((1, 12)), E(3), E(2), E([2, 4]), E(criterion="maecv"), E(cv=10), several):
        run(extractor)
        run(extractor, model=pls(2), tuner=Tuner(space={PLS: {"n_components": (1, 3)}}))
    run(E((1, 4)), tuner=None)
    run(E((1, 4)), tuner=Tuner(space={PLS: {}}))


def test_messages_state_where_each_model_comes_from(caplog):
    declared = {"a": PLSExtractor((1, 12), "maecv", 10), "b": PLSExtractor()}
    result = run(declared, verbose=1)
    messages = [record.getMessage() for record in caplog.records]
    for text in (
        "PLSExtractor (extractor['a']): optimized: n_components | fixed: scale=False | declared in the extractor, "
        "which prevails over the tuner: n_components=(1, 12), criterion='maecv', 10 folds",
        "PLSRegression: optimized: n_components | fixed: scale=False",
        "Sources evaluated on their own with a separate model, optimized by the tuner, because their extractors have "
        "settings of their own: a",
        "1 combination | optimizations: 3 (sources) + 0 (combinations) = 3",
    ):
        assert sum(message.endswith(text) for message in messages) == 1, text
    error = MEASURES["maecv"](Y - held_out("a", result.n_scores["a"], 10))
    (line,) = [message for message in messages if "Extractor 1/2 a: " in message]
    assert f"n_components={result.n_scores['a']}, scale=False) | MAECV {error:.4g} in 10 folds" in line
    assert sum("Source 1/2 a: " in message for message in messages) == 1
    assert not any("Extractor 2/2 b" in message for message in messages)


def test_one_standard_error_applies_to_the_extractor():
    """It cannot be declared there, and comes from the tuner whenever the numbers are searched."""
    tuner = Tuner(search=GridSearch(one_standard_error=True))
    simple, best = run(E((1, 12)), tuner=tuner), run(E((1, 12)))
    assert all(simple.n_scores[name] <= best.n_scores[name] for name in PAIR)
    assert simple.n_scores != best.n_scores


# --------------------------------------------------------------------------------------- object
def test_object_follows_the_conventions_of_scikit_learn():
    splitter = KFold(4)
    extractor = PLSExtractor((1, 15), cv=splitter, preprocessing=[SNV(), MeanCenter()])
    given = {"n_components": (1, 15), "cv": splitter, "preprocessing": extractor.preprocessing}
    assert extractor.get_params(deep=False) == {**given, "criterion": None, "scale": None}
    copy = clone(extractor).set_params(n_components=3, cv=None)
    assert repr(copy) == "PLSExtractor(n_components=3, preprocessing=[SNV(), MeanCenter()])"
    assert extractor.n_components == (1, 15) and extractor.cv is splitter
    assert repr(PLSExtractor()) == "PLSExtractor()"
    with pytest.raises(ValueError, match="Invalid parameter 'lvs'"):
        extractor.set_params(lvs=3)


def test_objects_of_the_user_are_not_modified():
    """The same extractor may be used in several fusions."""
    extractor = PLSExtractor((1, 6), cv=KFold(4), preprocessing=[AutoScaler()])
    fusion = MidLevelFusion(extractor={"a": extractor, "b": extractor}, **QUIET)
    before = repr(fusion)
    first, second = fusion.run(X, Y, NEW, Y_NEW), fusion.run(X, Y, NEW, Y_NEW)
    same(first, second)
    assert repr(fusion) == before and isinstance(extractor.cv, KFold)
    assert vars(extractor.preprocessing[0]) == vars(AutoScaler())
    assert MidLevelFusion().extractor is not MidLevelFusion().extractor
    assert fusion.set_params(extractor=PLSExtractor(2)).run(X, Y).n_scores == {"a": 2, "b": 2}


def test_number_of_threads_does_not_change_the_result():
    declared = PLSExtractor((1, 12), "maecv", 10)
    same(run(declared), run(declared, n_jobs=2))


def test_saved_result_is_used_in_another_process(tmp_path):
    """The stored models belong to scikit-learn and to the public classes of the package."""
    result = run({"a": PLSExtractor((1, 12), cv=10), "b": PLSExtractor(3)})
    for entry in [*result.extractors.values(), *result.sources.values()]:
        assert type(entry.model) is Regressor
    assert all(type(model) is Regressor for model in result[PAIR].model.source_models_.values())
    result.save(tmp_path / "result.joblib")
    np.savez(tmp_path / "new.npz", **NEW)
    code = (
        "import sys, numpy as np; from auto_datafusion import load_result; r = load_result(sys.argv[1]); "
        "X = dict(np.load(sys.argv[2])); np.save(sys.argv[3], np.concatenate([r.predict(X), r.predict(X, 'a'), "
        "r.extractors['a'].model.transform(X['a']).ravel()]))"
    )
    files = [str(tmp_path / name) for name in ("result.joblib", "new.npz", "out.npy")]
    subprocess.run([sys.executable, "-c", code, *files], check=True)
    scores = result.extractors["a"].model.transform(NEW["a"])
    expected = [result.predict(NEW), result.predict(NEW, "a"), scores.ravel()]
    np.testing.assert_array_equal(np.load(files[-1]), np.concatenate(expected))
    assert load_result(files[0]).extractors["b"].model.n_components == 3
