"""Fusion: every mistake is reported before the first fit, with the argument and the correction."""

import re
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.svm import SVR

from auto_datafusion import (
    SNV, AutoScaler, GeneticSearch, GridSearch, HighLevelFusion, LowLevelFusion, MeanCenter, MidLevelFusion,
    PoissonScaler, RandomSearch, Tuner,
)
from factories import mlr_model, pls_model, rf_model, svr_model

LOW, MID, HIGH = LowLevelFusion, MidLevelFusion, HighLevelFusion
LEVELS = [LOW, MID, HIGH]
TINY = {"random_state": 0, "verbose": 0}
PAIRS_AND_TRIO = [("a", "b"), ("a", "c"), ("b", "c"), ("a", "b", "c")]


def space(**content):
    """Tuner with a search space."""
    return Tuner(space=content)


# --------------------------------------------------------------------------------- arguments
COMMON = {
    "model-none": ({"model": None}, "model is indispensable.*Omit it to use the default"),
    "model-false": ({"model": False}, "model is indispensable"),
    "model-list": ({"model": [pls_model(), svr_model()]}, "accepts a single model.*got list"),
    "model-dict": ({"model": {"a": pls_model()}}, "accepts a single model.*got dict"),
    "model-tuner": ({"model": Tuner(svr_model())}, "model received a Tuner.*model=SVR()"),
    "model-class": ({"model": SVR}, r"received the class SVR.*SVR\(\)"),
    "model-text": ({"model": "pls"}, "model must be a model, such as .*'pls'"),
    "model-steps": (
        {"model": pls_model(preprocessing=AutoScaler())},
        "cannot have preprocessing steps.*fused_preprocessing",
    ),
    "steps-class": ({"preprocessing": SNV}, r"preprocessing.*class SNV.*SNV\(\)"),
    "steps-source": ({"preprocessing": {"A": SNV()}}, "source 'A'.*Did you mean 'a'.*a, b, c"),
    "steps-value": ({"preprocessing": {"b": "snv"}}, r"preprocessing\['b'\].*'snv'"),
    "steps-data": ({"preprocessing": {"b": [MeanCenter(), PoissonScaler()]}}, "source 'b'.*PoissonScaler .step 2"),
    "fused-dict": ({"fused_preprocessing": {"a": AutoScaler()}}, "fused_preprocessing.*dictionary"),
    "fused-class": ({"fused_preprocessing": AutoScaler}, "fused_preprocessing.*class AutoScaler"),
    "tuner-model": ({"tuner": Tuner(svr_model())}, "tuner contains a model.*without a model"),
    "tuner-class": ({"tuner": Tuner}, r"class Tuner.*Tuner\(\)"),
    "tuner-search": ({"tuner": RandomSearch(5)}, "tuner must be a Tuner without a model"),
    "tuner-true": ({"tuner": True}, "tuner must be a Tuner.*got True"),
    "tuner-cv": ({"tuner": Tuner(cv=10)}, r"cv=10 was set in the tuner.*Fusion\(cv=10"),
    "tuner-seed": ({"tuner": Tuner(random_state=1)}, "random_state=1 was set in the tuner"),
    "tuner-jobs": ({"tuner": Tuner(n_jobs=2)}, "n_jobs=2 was set in the tuner"),
    "tuner-verbose": ({"tuner": Tuner(verbose=0)}, "verbose=0 was set in the tuner"),
    "tuner-criterion": ({"tuner": Tuner(criterion="r2")}, "Unknown criterion 'r2'.*rmsecv, maecv"),
    "tuner-strategy": ({"tuner": Tuner(search="random")}, "search of the tuner.*'random'"),
    "space-flat": (
        {"tuner": space(C=[1, 10])},
        r"separated by model.*space=\{'\w+': \{'C': \[1, 10\]\}\}",
    ),
    "space-empty": (
        {"tuner": Tuner(space={})},
        r"is empty.*tuner=Tuner\(\)\..*tuner=None\..*tuner=Tuner\(space=\{'\w+': \{\}\}\)\.",
    ),
    "space-name": ({"tuner": space(SVM={"C": 1})}, "mentions 'SVM', which is not a model of this fusion.*Did you mean 'SVR'"),
    "space-value": ({"tuner": space(SVR=[1])}, r"space\['SVR'\] must be a dict"),
    "space-list": ({"tuner": Tuner(space=[1])}, "one entry per model"),
    "space-mlr": (
        {"model": mlr_model(), "tuner": space(LinearRegression={"C": 1})},
        "Invalid parameter 'C' for estimator LinearRegression",
    ),
    "combinations-none": ({"combinations": None}, r"must be 'all' or a list.*\('a', 'b'\)"),
    "combinations-empty": ({"combinations": []}, "must be 'all' or a list"),
    "combinations-text": ({"combinations": "each"}, "must be 'all' or a list.*'each'"),
    "combinations-flat": ({"combinations": ("a", "b")}, r"must be a tuple of sources, got 'a'.*\[\("),
    "combinations-name": ({"combinations": [("a", "B")]}, "source 'B'.*Did you mean 'b'"),
    "combinations-one": ({"combinations": [("a",)]}, "at least 2 different sources"),
    "combinations-same": ({"combinations": [("a", "a")]}, "at least 2 different sources"),
    "combinations-twice": ({"combinations": [("a", "b"), ("b", "a")]}, "is repeated"),
    "combinations-long-name": (
        {"combinations": [*PAIRS_AND_TRIO, ("a", "B"), ("b", "B"), ("c", "B")]},
        "source 'B'.*Did you mean 'b'",
    ),
    "combinations-long-twice": (
        {"combinations": [*PAIRS_AND_TRIO, ("b", "a"), ("c", "a"), ("c", "b")]},
        r"\('a', 'b'\) is repeated",
    ),
    "cv-none": ({"cv": None}, "cv must be an integer"),
    "cv-many": ({"cv": 51}, "between 2 and the number of samples"),
    "seed-false": ({"random_state": False}, "random_state must be an integer or None"),
    "jobs-zero": ({"n_jobs": 0}, "n_jobs must be an integer"),
    "jobs-text": ({"n_jobs": "all"}, "n_jobs must be an integer"),
    "verbose-none": ({"verbose": None}, "verbose must be 0"),
    "verbose-true": ({"verbose": True}, "verbose must be 0"),
}


@pytest.mark.parametrize("fusion", LEVELS)
@pytest.mark.parametrize("case", COMMON)
def test_wrong_arguments(sources, fits, readable, fusion, case):
    X, y, *_ = sources
    arguments, expected = COMMON[case]
    with pytest.raises((ValueError, TypeError), match=f"(?s){expected}") as caught:
        fusion(**{**TINY, **arguments}).run(X, y)
    assert not fits
    readable(caught.value)


SPECIFIC = {
    "mid-none": (MID, {"extractor": None}, "extractor is indispensable"),
    "mid-list": (MID, {"extractor": [pls_model()]}, "a single extractor, used for all sources, got list"),
    "mid-scores": (MID, {"extractor": svr_model()}, "does not provide scores.*HighLevelFusion"),
    "mid-by-source": (
        MID,
        {"extractor": dict.fromkeys("abc", pls_model())},
        "a single extractor, used for all sources, got dict",
    ),
    "mid-poisson": (MID, {"fused_preprocessing": PoissonScaler()}, "PoissonScaler received data"),
    "high-none": (HIGH, {"source_models": None}, "source_models is indispensable"),
    "high-empty": (HIGH, {"source_models": []}, "empty list"),
    "high-missing": (HIGH, {"source_models": {"a": pls_model(), "b": mlr_model()}}, "source 'c'"),
    "high-inner-list": (
        HIGH,
        {"source_models": {"a": [pls_model()], "b": pls_model(), "c": pls_model()}},
        r"source_models\['a'\] is a list.*list instead of the dictionary",
    ),
    "high-inner-none": (
        HIGH,
        {"source_models": {"a": pls_model(), "b": None, "c": pls_model()}},
        r"source_models\['b'\] is indispensable",
    ),
    "high-inner-tuner": (
        HIGH,
        {"source_models": [pls_model(), Tuner(svr_model())]},
        r"source_models\[1\] received a Tuner",
    ),
    "high-same": (HIGH, {"source_models": [svr_model(), svr_model()]}, "Candidates 1 and 2"),
    "high-same-tuned": (
        HIGH,
        {"source_models": [svr_model(C=1), svr_model(C=5)]},
        "Candidates 1 and 2.*once the hyperparameters optimized",
    ),
    "high-oof-none": (HIGH, {"oof": None}, "oof must be True"),
    "high-oof-number": (HIGH, {"oof": 1}, "oof must be True"),
    "high-pls": (
        HIGH,
        {"model": pls_model(), "tuner": space(PLSRegression={"n_components": (3, 20)})},
        r"a\+b.*\(3, 20\).*receives 2 columns.*at most 2.*e\.g\. \(1, 20\)",
    ),
    "high-kernel": (
        HIGH,
        {"source_models": svr_model(), "tuner": space(SVR={"kernel": ["rbf", "lin"]})},
        "sources 'a', 'b', 'c', SVR.*'lin'",
    ),
    "high-parameter": (
        HIGH,
        {"model": svr_model(), "tuner": space(SVR={"c": [1, 2]})},
        "Invalid parameter 'c' for estimator SVR.*'C'",
    ),
    "high-final-value": (HIGH, {"model": svr_model(C=-1), "tuner": None}, "'C' parameter.*-1"),
    "high-forest": (HIGH, {"source_models": rf_model(n_estimators=0)}, "n_estimators.*0"),
    "high-genetic": (
        HIGH,
        {
            "model": svr_model(),
            "tuner": Tuner(search=GeneticSearch(crossover_probability=0.9, mutation_probability=0.9)),
        },
        "probabilit",
    ),
    "low-grid": (
        LOW,
        {"model": svr_model(), "tuner": Tuner(GridSearch(one_standard_error=True))},
        "tuner contains a model",
    ),
    "low-standard-error": (
        LOW,
        {"model": svr_model(), "tuner": Tuner(search=GridSearch(one_standard_error=True))},
        "applies only to the number of latent variables of PLSRegression",
    ),
    "low-standard-error-fixed": (
        LOW,
        {
            "tuner": Tuner(
                search=GridSearch(one_standard_error=True), space={"PLSRegression": {"n_components": 3}}
            )
        },
        "applies only to the number of latent variables of PLSRegression.*not optimized in this fusion",
    ),
    "high-fixed-for-all": (
        HIGH,
        {"model": pls_model(), "tuner": space(PLSRegression={"n_components": 4})},
        r"combination a\+b.*= 4 is used by every PLSRegression.*receives 2 columns and accepts at "
        r"most 2.*PLSRegression\(2\).*space=\{'PLSRegression': \{\}\}",
    ),
    "high-final-number": (
        HIGH,
        {"model": pls_model(4), "tuner": None},
        r"combination a\+b.*n_components=4, but its maximum is 2",
    ),
    "high-same-fixed": (
        HIGH,
        {
            "source_models": [svr_model(C=1), svr_model(C=5)],
            "tuner": space(SVR={"C": 10}),
        },
        "Candidates 1 and 2",
    ),
    "mid-number": (MID, {"extractor": pls_model(7), "tuner": None}, "source.* 'b'.*maximum is 6"),
    "mid-type": (MID, {"extractor": pls_model("3"), "tuner": None}, "Got '3'"),
    "low-space-value": (
        LOW,
        {"model": svr_model(), "tuner": space(SVR={"kernel": "rfb"})},
        "SVR: .*Got 'rfb'",
    ),
    "low-space-name": (
        LOW,
        {"model": svr_model(), "tuner": space(SVR={"c": 1})},
        "SVR: Invalid parameter 'c'.*'C'",
    ),
}


@pytest.mark.parametrize("case", SPECIFIC)
def test_wrong_arguments_of_one_level(sources, fits, readable, case):
    X, y, *_ = sources
    fusion, arguments, expected = SPECIFIC[case]
    with pytest.raises((ValueError, TypeError), match=f"(?s){expected}") as caught:
        fusion(**{**TINY, **arguments}).run(X, y)
    assert not fits
    readable(caught.value)


@pytest.mark.parametrize("value", [4, [4], (4, 4), [4, 4]])
@pytest.mark.parametrize("fusion", LEVELS)
def test_single_number_of_latent_variables_is_accepted(sources, fusion, value):
    X, y, *_ = sources
    result = fusion(tuner=space(PLSRegression={"n_components": value}), **TINY).run(X, y)
    for individual in result.sources.values():
        assert individual.model.estimator_.n_components == 4


# -------------------------------------------------------------------------------------- data
def edited(part, name, table):
    """Copy of the sources with one of them replaced."""
    return {**part, name: table}


DATA = {
    "matrix": (lambda X, y, N, z: (X["a"], y, N, z), "X_cal must be a dictionary.*DataFrame"),
    "one": (lambda X, y, N, z: ({"a": X["a"]}, y), "at least 2 sources, got 1"),
    "plus": (lambda X, y, N, z: ({"a+b": X["a"], "c": X["c"]}, y), r"without '\+' or ':'.*'a\+b'"),
    "number": (lambda X, y, N, z: ({1: X["a"], 2: X["c"]}, y), "must be texts.*got 1"),
    "missing": (
        lambda X, y, N, z: (edited(X, "b", X["b"].mask(X["b"] > X["b"].max().max() * 0.999)), y),
        r"X_cal\['b'\]: X contains \d missing values? \(NaN\).*in sample 's\d+', variable 1\.",
    ),
    "text": (
        lambda X, y, N, z: (edited(X, "b", X["b"].astype(object).replace(X["b"].iloc[0, 0], "x")), y),
        r"X_cal\['b'\]: X has a column that is not numeric: 1\.0 \(e\.g\. 'x'\)",
    ),
    "constant": (
        lambda X, y, N, z: (edited(X, "b", X["b"] * 0 + 3), y),
        r"X_cal\['b'\]: X is constant.*remove it",
    ),
    "repeated": (
        lambda X, y, N, z: (edited(X, "b", X["b"].set_axis([1, 2, 3, 4, 2, 6], axis=1)), y),
        r"X_cal\['b'\]: X has repeated.*'2'",
    ),
    "comma": (
        lambda X, y, N, z: (edited(X, "b", X["b"].map(lambda v: f"{v:.3f}".replace(".", ","))), y),
        r"6 columns that are not numeric.*decimal=','",
    ),
    "vector": (lambda X, y, N, z: (edited(X, "b", X["b"].iloc[:, 0]), y), r"X_cal\['b'\].*2-dimensional"),
    "rows": (
        lambda X, y, N, z: (edited(X, "b", X["b"][:-1]), y),
        "different numbers of samples: a has 50, b has 49",
    ),
    "order": (
        lambda X, y, N, z: (edited(X, "b", X["b"][::-1]), y),
        r"X_cal\['a'\] and X_cal\['b'\].*different order",
    ),
    "target-order": (lambda X, y, N, z: (X, y[::-1]), "y_cal have the same index labels in a different order"),
    "target-rows": (lambda X, y, N, z: (X, y[:-1]), "y_cal.*inconsistent numbers of samples"),
    "target-constant": (lambda X, y, N, z: (X, 0 * y), "y_cal: y is constant"),
    "target-missing": (
        lambda X, y, N, z: (X, y.mask(y == y.max())),
        r"y_cal: y contains 1 missing value \(NaN\), in sample 's\d+'\. Remove",
    ),
    "target-none": (lambda X, y, N, z: (X, None), "y_cal"),
    "test-matrix": (lambda X, y, N, z: (X, y, N["a"], z), "X_test must be a dictionary"),
    "test-missing": (lambda X, y, N, z: (X, y, {"a": N["a"]}, z), "same sources.*missing: b, c"),
    "test-unknown": (lambda X, y, N, z: (X, y, {**N, "d": N["a"]}, z), "unknown: d"),
    "test-columns": (
        lambda X, y, N, z: (X, y, edited(N, "b", N["b"].iloc[:, 1:]), z),
        r"X_test\['b'\].*now missing:\n- 1\.0\n.*same order",
    ),
    "test-numbers": (
        lambda X, y, N, z: (X, y, {k: t.to_numpy()[:, 1:] for k, t in N.items()}, z),
        r"X_test\['a'\]: X has 7 features, but the fusion is expecting 8",
    ),
    "test-exchanged": (
        lambda X, y, N, z: (X, y, edited(N, "b", N["b"].iloc[:, ::-1]), z),
        r"X_test\['b'\].*feature names.*order.*X_new\[X_cal\.columns\]",
    ),
    "test-nan": (
        lambda X, y, N, z: (X, y, edited(N, "b", N["b"].mask(N["b"] > N["b"].max().max() * 0.999)), z),
        r"X_test\['b'\]: X contains \d missing values? \(NaN\)",
    ),
    "test-rows": (lambda X, y, N, z: (X, y, edited(N, "b", N["b"][:-1]), z), "sources of X_test have different"),
    "test-order": (lambda X, y, N, z: (X, y, N, z[::-1]), "y_test have the same index labels"),
    "test-target": (lambda X, y, N, z: (X, y, N, z[:-1]), "y_test"),
    "test-alone": (lambda X, y, N, z: (X, y, None, z), "y_test was given without X_test"),
    "ddof": (lambda X, y, N, z: (X, y, N, z, 2), "ddof must be 1"),
}


@pytest.mark.parametrize("fusion", LEVELS)
@pytest.mark.parametrize("case", DATA)
def test_wrong_data(sources, fits, readable, fusion, case):
    change, expected = DATA[case]
    with pytest.raises((ValueError, TypeError), match=f"(?s){expected}") as caught:
        fusion(**TINY).run(*change(*sources))
    assert not fits
    readable(caught.value)


def test_linear_regression_with_too_many_variables(sources, fits):
    X, y, *_ = sources
    with pytest.raises(ValueError, match=r"a\+b\+c.*n_samples = 16 and n_features = 19.*PLSReg"):
        LowLevelFusion(mlr_model(), **TINY).run({k: t[:20] for k, t in X.items()}, y[:20])
    assert not fits


def test_preprocessing_incompatible_with_the_test_set(sources, fits):
    X, y, new, y_new = sources
    new = edited(new, "b", new["b"] * 0 + 1)
    with pytest.raises(ValueError, match="(?s)source 'b'.*X_test.*SNV"):
        MidLevelFusion(preprocessing={"b": SNV()}, **TINY).run(X, y, new, y_new)
    assert not fits


# ----------------------------------------------------------------------------- several mistakes
def test_independent_mistakes_are_listed_together(sources, fits):
    X, y, *_ = sources
    fusion = HighLevelFusion(
        source_models={"a": svr_model()}, tuner=Tuner(cv=3), oof=None, combinations=[("a", "z")]
    )
    with pytest.raises(ValueError) as caught:
        fusion.run(edited(X, "c", X["c"][:-1]), y)
    lines = str(caught.value).splitlines()
    assert lines[0] == "5 problems were found. No model was trained."
    assert [line[:5] for line in lines[1:]] == [f"  {k}. " for k in range(1, 6)]
    for fragment in ("cv=3", "oof", "c has 49", "'z'", "'b', 'c'"):
        assert fragment in str(caught.value)
    assert not fits


MISSING = {"a": pls_model(), "b": pls_model()}  # Without the source "c".
SEPARATE = {
    "missing-model-and-interval": (
        {
            "source_models": MISSING,
            "model": pls_model(),
            "tuner": space(PLSRegression={"n_components": (3, 20)}),
        },
        lambda X, y: (X, y),
        ("no model for the source 'c'", r"combination a\+b: .*\(3, 20\).*2 columns.*at most 2"),
    ),
    "values-of-two-models": (
        {"source_models": svr_model(C=-1), "model": rf_model(n_estimators=0), "tuner": None},
        lambda X, y: (X, y),
        (r"sources 'a', 'b', 'c', SVR: .*C.*-1", r"combination a\+b \(and 3 more\): .*n_estimators.*0"),
    ),
    "test-set-and-values": (
        {"source_models": svr_model(epsilon=-1), "tuner": None},
        lambda X, y: (X, y, edited(X, "b", X["b"].iloc[:, 1:]), y),
        (r"X_test\['b'\]", r"SVR: .*epsilon"),
    ),
    "combinations-and-values": (
        {"source_models": svr_model(epsilon=-1), "tuner": None, "combinations": [("a", "z")]},
        lambda X, y: (X, y),
        ("'z'", r"SVR: .*epsilon"),
    ),
    "steps-of-a-source-model-and-oof": (
        {"source_models": svr_model(preprocessing="autoscale"), "oof": 1},
        lambda X, y: (X, y),
        ("oof", "source_models: .*autoscale"),
    ),
    "one-invalid-candidate": (
        {"source_models": [pls_model(), svr_model(preprocessing=3), svr_model(C=-1)], "tuner": None},
        lambda X, y: (X, y),
        (r"source_models\[1\]: .*3", r"sources 'a', 'b', 'c', SVR: .*C.*-1"),
    ),
}


@pytest.mark.parametrize("case", SEPARATE)
def test_mistake_in_one_part_does_not_hide_the_others(sources, fits, readable, case):
    """The verifications of a part continue even if another part has already been refused."""
    X, y, *_ = sources
    arguments, data, expected = SEPARATE[case]
    with pytest.raises(ValueError) as caught:
        HighLevelFusion(random_state=0, verbose=0, **arguments).run(*data(X, y))
    first, *listed = re.split(r"\n  \d\. ", str(caught.value))
    assert first == f"{len(expected)} problems were found. No model was trained."
    assert len(listed) == len(expected)
    for pattern in expected:
        assert sum(bool(re.search(pattern, message)) for message in listed) == 1, pattern
    assert not fits
    readable(caught.value)


@pytest.mark.parametrize("fusion", [MidLevelFusion, HighLevelFusion])
def test_same_mistake_in_all_sources_is_reported_once(sources, fits, fusion):
    X, y, *_ = sources
    tuner = space(PLSRegression={"n_components": (60, 70)})
    with pytest.raises(ValueError, match=r"'n_components'\] = \(60, 70\).*at most") as caught:
        fusion(tuner=tuner, random_state=0, verbose=0).run({name: X["b"] for name in "abc"}, y)
    assert str(caught.value).startswith("sources 'a', 'b', 'c', PLSRegression: ")
    assert "problems were found" not in str(caught.value)
    assert not fits


def test_same_mistake_in_all_combinations_is_reported_once(sources):
    X, y, *_ = sources
    with pytest.raises(ValueError, match=r"combination a\+b \(and 3 more\).*epsilon") as caught:
        HighLevelFusion(svr_model(epsilon=-1), tuner=None, **TINY).run(X, y)
    assert "problems were found" not in str(caught.value)


# ---------------------------------------------------------------------------- no false alarms
VALID = {
    "one-column": (HIGH, {}, lambda X: edited(X, "c", X["c"].iloc[:, [0]])),
    "dead-channel": (MID, {}, lambda X: edited(X, "b", X["b"] * [0, 1, 1, 1, 1, 1])),
    "wide-interval": (
        HIGH,
        {"model": pls_model(), "tuner": space(PLSRegression={"n_components": (1, 20)})},
        None,
    ),
    "second-interval": (
        MID,
        {"model": pls_model(), "tuner": space(PLSRegression={"n_components": (2, 5)})},
        None,
    ),
    "off": (
        MID,
        {
            "extractor": pls_model(3),
            "preprocessing": False,
            "fused_preprocessing": False,
            "tuner": False,
        },
        None,
    ),
    "nested-off": (LOW, {"preprocessing": {"a": None, "b": False}}, None),
    "tuples": (LOW, {"preprocessing": (SNV(), MeanCenter()), "combinations": (["b", "a"],)}, None),
    "jobs-none": (LOW, {"n_jobs": None}, None),
    "poisson-on-predictions": (HIGH, {"fused_preprocessing": PoissonScaler()}, None),
    "fixed-svm": (
        HIGH,
        {
            "model": svr_model(),
            "tuner": space(SVR={"C": 10, "epsilon": (0.1, 1), "kernel": "linear"}),
        },
        None,
    ),
    "fixed-pls": (LOW, {"tuner": space(PLSRegression={"n_components": 4})}, None),
    "own-values": (
        HIGH,
        {
            "model": pls_model(1),
            "source_models": {"a": pls_model(4), "b": pls_model(2), "c": rf_model(3)},
            "tuner": space(PLSRegression={}, RandomForestRegressor={}),
        },
        None,
    ),
}


# Those that cannot be used exactly as they were written. The others do not cause any warning.
EXPLAINED = {
    "wide-interval": r"limited by the size of the data to 8 for a; .*; 2 for a\+b, a\+c, b\+c; 3 for a\+b\+c",
    "second-interval": r"limited by the size of the data to \d for a\+b",
    "own-values": r"PLSRegression \(source_models\['b'\]\) is going to use n_components=2",
}


@pytest.mark.parametrize("case", VALID)
def test_unusual_but_valid_settings_are_accepted(sources, case):
    X, y, *_ = sources
    fusion, arguments, change = VALID[case]
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        result = fusion(**{**TINY, **arguments}).run(change(X) if change else X, y.to_numpy())
    assert result.failures.empty and len(result.fusions) == (1 if case == "tuples" else 4)
    assert len(recorded) == (case in EXPLAINED)
    assert all(re.search(EXPLAINED[case], str(item.message)) for item in recorded)


@pytest.mark.filterwarnings("ignore:RandomSearch has no effect")
def test_one_tuner_serves_all_levels(sources):
    """Models absent from a level cause a warning, not an error."""
    X, y, *_ = sources
    tuner = Tuner(
        search=RandomSearch(2),
        space={"SVR": svr_model.default_space(), "PLSRegression": {"n_components": (1, 4)}},
    )
    before = repr(tuner)
    with pytest.warns(UserWarning, match="mentions SVR, which is not used"):
        LowLevelFusion(tuner=tuner, **TINY).run(X, y)
    HighLevelFusion(model=svr_model(), tuner=tuner, **TINY).run(X, y)
    assert repr(tuner) == before


@pytest.mark.parametrize("fusion", LEVELS)
def test_methods_of_a_model_lead_to_run(fusion):
    for name in ("fit", "predict", "score"):
        with pytest.raises(AttributeError, match=rf"'{fusion.__name__}'.*'{name}'\. .*run\(X_cal, y_cal\)"):
            getattr(fusion(), name)
    with pytest.raises(AttributeError, match="has no attribute 'other'$"):
        fusion().other
    assert not hasattr(fusion(), "fit")


def test_labels_are_taken_from_any_table(sources):
    X, y, *_ = sources
    mixed = {"a": X["a"].to_numpy(), "b": X["b"], "c": X["c"].to_numpy().tolist()}
    result = LowLevelFusion(**TINY).run(mixed, y.to_numpy())
    assert result.predictions["sample"][:50].tolist() == list(y.index)
    assert pd.Series(result["a", "c"].model.features["variable"]).tolist()[:2] == [0, 1]
    assert np.isfinite(result.ranking["RMSE_cv"]).all()
