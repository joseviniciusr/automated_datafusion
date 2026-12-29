"""Every value that is not used as the user wrote it is explained, for all models and all levels.

A warning states what changed, why and how to avoid it. The advice is executed here literally, until no
warning remains. Messages describe the decisions of the package and are shown only with ``verbose``.
"""

import re
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.decomposition import PCA
from sklearn.linear_model import Lasso, LinearRegression
from sklearn.pipeline import make_pipeline

import auto_datafusion
from auto_datafusion import (
    GeneticSearch, GridSearch, HighLevelFusion, LowLevelFusion, MidLevelFusion, RandomSearch, Regressor,
    Tuner, fit_report,
)
from auto_datafusion.models.base import describe_model, name_of
from auto_datafusion.models.profiles import PROFILES, Profile
from auto_datafusion.spaces import Choice, Integer, Real
from factories import mlr_model, pls_model, rf_model, svr_model

P, S, M = pls_model, svr_model, mlr_model
LOW, MID, HIGH = LowLevelFusion, MidLevelFusion, HighLevelFusion
FEW = RandomSearch(2)
OFF = "off"  # The model is used without a tuner.


def forest(**values):
    """Small random forest."""
    return rf_model(n_estimators=4, **values)


class LassoRegressor(RegressorMixin, BaseEstimator):
    """Model unknown to the package, with values that depend on the unit of y or have no effect."""

    def __init__(self, penalty="l1", alpha=1.0, max_iter=1000):
        self.penalty, self.alpha, self.max_iter = penalty, alpha, max_iter

    def fit(self, X, y):
        free = self.penalty == "none"
        line = LinearRegression() if free else Lasso(alpha=self.alpha, max_iter=self.max_iter)
        self.line_ = line.fit(X, y)
        return self

    def predict(self, X):
        return self.line_.predict(X)


PROFILES[LassoRegressor] = Profile(
    {"penalty": Choice(("l1", "none")), "alpha": Real(0.01, 1, log=True, scale="y_std", points=3)},
    main=("penalty", "alpha"),
    inactive=lambda params: ("alpha", "max_iter") if params["penalty"] == "none" else (),
)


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
    {"n_components": Integer(1, 10)}, main=("n_components",), exhaustive=True,
    limits=lambda n, p: {"n_components": min(n, p)},
)

NAMES = {**vars(auto_datafusion), **{kind.__name__: kind for kind in PROFILES}}


@pytest.fixture
def observe(caplog, readable):
    """Function that executes an action and returns its warnings, its messages and its result."""

    def execute(action):
        caplog.clear()
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always")
            result = action()
        ours = [item for item in recorded if item.category is UserWarning]
        texts = [str(item.message) for item in ours]
        for item in ours:
            assert item.filename == __file__, f"points to {item.filename}: {item.message}"
            assert "<where>" not in str(item.message)
            readable(item.message)
        assert len(set(texts)) == len(texts)
        messages = [record.getMessage() for record in caplog.records]
        return SimpleNamespace(warnings=texts, messages=messages, result=result)

    return execute


def train(model, space=None, search=FEW, X=None, y=None, **options):
    """Train a single model, with a tuner unless ``space`` is ``OFF``."""
    if space == OFF:
        return fit_report(model, X, y, cv=3, random_state=0)
    options = {"cv": 3, "random_state": 0, **options}
    return Tuner(model, search=search, space=space, **options).fit(X, y)


def matches(found, expected):
    """Verify that each warning corresponds to one of the expected ones."""
    assert len(found) == len(expected), found
    for pattern in expected:
        assert sum(re.search(pattern, text) is not None for text in found) == 1, (pattern, found)


# ------------------------------------------------------------------------------- individual models
UNIT = "depend on the unit of y, so the errors may be much larger than necessary"
KEEP_ONE = r"To avoid ambiguity, write the value in only one place\.$"
DIRECT = r"To keep the value, use {} directly, without a tuner\.$"
WHOLE = (
    r"{0} will be ignored, because the tuner optimizes all hyperparameters of the default space when "
    r"space is not given\. .* use space=\{{\*\*Regressor\({1}\(\)\)\.default_space\(\), {2}\}}\.$"
)
PAIR = {"C": (1, 9), "epsilon": 0.2}

# Model, space, strategy, number of columns and the warnings expected, all of them.
INDIVIDUAL = {
    # A fixed value of the space replaces the one of the constructor.
    "svm-replaced": (
        S(epsilon=0.3), {"C": (1, 9), "epsilon": 0.5}, FEW, 6,
        [rf"^epsilon=0.3 set in SVR will be replaced by epsilon=0.5, fixed in space\. {KEEP_ONE}"],
    ),
    "rf-replaced": (
        forest(min_samples_leaf=3), {"max_depth": (2, 4), "min_samples_leaf": 5}, FEW, 6,
        [rf"^min_samples_leaf=3 set in RandomForestRegressor will be replaced by min_samples_leaf=5.* {KEEP_ONE}"],
    ),
    "new-replaced": (
        LassoRegressor(max_iter=500), {"alpha": (0.1, 1), "max_iter": 900}, FEW, 6,
        [rf"^max_iter=500 set in LassoRegressor will be replaced by max_iter=900.* {KEEP_ONE}"],
    ),
    # An interval or a list of the space replaces it.
    "pls-interval": (
        P(4), {"n_components": (1, 3)}, None, 6,
        [r"^n_components=4 set in PLSRegression will be ignored, because space optimizes n_components\. "
         + DIRECT.format("PLSRegression")],
    ),
    "svm-interval": (
        S(C=5, epsilon=0.2), {"C": (1, 9)}, FEW, 6,
        [r"^C=5 set in SVR will be ignored, because space optimizes C\. "
         + DIRECT.format("SVR")],
    ),
    "svm-one-of-two": (
        S(C=5, epsilon=0.2), {"C": (1, 9), "gamma": (0.1, 1)}, FEW, 6,
        [r"^C=5 set in SVR will be ignored.* To keep the value, remove C from space\.$"],
    ),
    "rf-list": (
        forest(max_depth=3), {"max_depth": [2, 4], "min_samples_leaf": (1, 4)}, FEW, 6,
        [r"^max_depth=3 set in RandomForestRegressor will be ignored.* remove max_depth from space\.$"],
    ),
    "new-interval": (
        LassoRegressor(alpha=0.5), {"alpha": (0.1, 1)}, FEW, 6,
        [r"^alpha=0.5 set in LassoRegressor will be ignored.*" + DIRECT.format("LassoRegressor")],
    ),
    # Without a space, the default one replaces it.
    "pls-default-space": (
        P(4), None, None, 6,
        [r"^n_components=4 set in PLSRegression will be ignored, because the tuner optimizes this "
         r"hyperparameter\. " + DIRECT.format("PLSRegression")],
    ),
    "svm-default-space": (
        S(C=5, kernel="linear"), None, FEW, 6,
        [WHOLE.format("^kernel=linear, C=5 set in SVR", "SVR", "'kernel': 'linear', 'C': 5")],
    ),
    "rf-default-space": (
        forest(max_features=1), None, FEW, 6,
        [WHOLE.format("^max_features=1 set in RandomForestRegressor", "RandomForestRegressor", "'max_features': 1")],
    ),
    "new-default-space": (
        LassoRegressor(alpha=0.5), None, FEW, 6,
        [WHOLE.format("^alpha=0.5 set in LassoRegressor", "LassoRegressor", "'alpha': 0.5")],
    ),
    # Nobody chose an important value.
    "pls-off": (
        P(), OFF, None, 6,
        [r"^PLSRegression is going to use n_components=2, the default of the library, because there is no "
         r"tuner\. .*PLSRegression\(4, scale=False\), or let Tuner\(PLSRegression\(scale=False\)\) choose it\. "
         r"If this choice is"],
    ),
    "svm-off": (
        S(), OFF, None, 6,
        [rf"^SVR is going to use C=1, epsilon=0.1, the default.* C and epsilon {UNIT}\. Give C and "
         r"epsilon in the constructor, or optimize them with Tuner\(SVR\(\)\)\. If this choice is"],
    ),
    "svm-off-epsilon": (
        S(C=10), OFF, None, 6,
        [rf"^SVR is going to use epsilon=0.1, the.* of epsilon {UNIT}\. .* optimize it with"],
    ),
    "svm-off-c": (S(epsilon=0.3), OFF, None, 6, [r"^SVR is going to use C=1, the default"]),
    "new-off": (LassoRegressor(), OFF, None, 6, [rf"^LassoRegressor is going to use alpha=1, .* {UNIT}"]),
    "new-pcr-off": (PCRRegressor(), OFF, None, 6, [r"^PCRRegressor is going to use n_components=2, the"]),
    "svm-not-in-space": (
        S(C=2), {"gamma": (0.1, 1)}, FEW, 6,
        [rf"^SVR is going to use epsilon=0.1, .* space does not mention epsilon\. .*{UNIT}"],
    ),
    "new-not-in-space": (
        LassoRegressor(), {"max_iter": (500, 900)}, FEW, 6, [r"^LassoRegressor is going to use alpha=1"],
    ),
    # The data are too small for the interval written.
    "pls-reduced": (P(), {"n_components": (1, 30)}, None, 6, [r"^n_components was limited to 6, the maximum"]),
    "pls-reduced-list": (P(), {"n_components": [2, 4, 9]}, None, 6, [r"^n_components was limited to 6"]),
    "new-reduced": (PCRRegressor(), {"n_components": (1, 30)}, None, 6, [r"^n_components was limited to 6"]),
    # Values of the constructor without effect.
    "svm-off-gamma": (
        S("linear", C=2, epsilon=0.2, gamma=0.5), OFF, None, 6,
        [r"^gamma=0.5 set in SVR has no effect with kernel=linear\. Remove gamma, or choose "
         r"another value of kernel\.$"],
    ),
    "svm-off-degree": (
        S(C=2, epsilon=0.2, degree=5, coef0=1), OFF, None, 6,
        [r"^degree=5, coef0=1 set in SVR have no effect with kernel=rbf\. Remove degree and coef0"],
    ),
    "svm-degree": (
        S("sigmoid", degree=5), PAIR, FEW, 6,
        [r"^degree=5 set in SVR has no effect with kernel=sigmoid\. Remove degree"],
    ),
    "svm-two-kernels": (
        S(degree=5), {**PAIR, "kernel": ["rbf", "linear"]}, FEW, 6,
        [r"^degree=5 set in SVR has no effect with kernel=rbf or linear\. Remove degree"],
    ),
    "new-off-useless": (
        LassoRegressor("none", alpha=0.3), OFF, None, 6,
        [r"^alpha=0.3 set in LassoRegressor has no effect with penalty=none\. Remove alpha"],
    ),
    # Items of the space without effect.
    "svm-useless-item": (
        S("linear"), {**PAIR, "gamma": (0.1, 1)}, FEW, 6,
        [r"^The space of the tuner contains gamma, which has no effect on SVR with kernel=linear\. "
         r"Remove gamma from space, or choose another value of kernel\.$"],
    ),
    "svm-useless-items": (
        S(), {**PAIR, "degree": [2, 3], "coef0": 0.5}, FEW, 6,
        [r"^The space of the tuner contains degree and coef0, which have no effect .* with kernel=rbf\."],
    ),
    "new-useless-item": (
        LassoRegressor(), {"penalty": "none", "alpha": 0.4, "max_iter": (500, 900)}, FEW, 6, None,
    ),
    # Fewer combinations than the number of candidates written.
    "svm-few": (
        S(epsilon=0.2), {"C": [1, 2, 3]}, RandomSearch(20), 6,
        [r"^RandomSearch\(n_iter=20\) is going to evaluate only 3 candidates of SVR, .*longer lists"],
    ),
    "rf-few": (
        forest(), {"max_depth": [2, 3], "min_samples_leaf": [1, 2]}, RandomSearch(5), 6,
        [r"^RandomSearch\(n_iter=5\) is going to evaluate only 4 candidates of RandomForestRegressor"],
    ),
    # All values are equivalent when there are few columns.
    "rf-equivalent": (
        forest(), {"max_features": (0.1, 0.4), "max_depth": (2, 4)}, FEW, 3,
        [r"^RandomForestRegressor: with 3 columns, all values of max_features in the space are equivalent to "
         r"max_features=1, so optimizing it has no effect\. .* integers, e\.g\. 'max_features': \[1, 3\]\.$"],
    ),
    "rf-equivalent-list": (
        forest(), {"max_features": ["sqrt", 0.3], "max_depth": (2, 4)}, FEW, 3,
        [r"^RandomForestRegressor: with 3 columns, all values of max_features"],
    ),
    # Values that do not change the predictions, only if they are compared.
    "rf-technical": (
        forest(), {"n_jobs": [1, 2], "max_depth": [2, 3]}, FEW, 6,
        [r"^The space of the tuner optimizes n_jobs, which does not change the predictions of RandomForestRegressor, so "
         r"all its options are equivalent\. Remove n_jobs from space, or give it a single value\.$"],
    ),
    "svm-technical": (
        S(epsilon=0.2), {"C": (1, 9), "verbose": [False, True], "cache_size": (100, 200)}, FEW, 6,
        [r"optimizes cache_size and verbose, which do not change the predictions of SVR, "
         r"so all their options are equivalent\. Remove cache_size and verbose from space, or give each of them"],
    ),
    "mlr-technical": (
        M(), {"positive": [True, False], "copy_X": [True, False]}, GridSearch(), 6,
        [r"optimizes copy_X, which does not change the predictions of LinearRegression"],
    ),
    "mlr-useless": (
        M(tol=0.1), {"positive": [True], "fit_intercept": [True, False]}, GridSearch(), 6,
        [r"^tol=0.1 set in LinearRegression has no effect with the other hyperparameters\. Remove tol\.$"],
    ),
    "pls-other-values": (
        P(4, scale=True), None, None, 6, [r"^n_components=4 set in PLSRegression will be ignored"],
    ),
    "pls-scale-replaced": (
        P(scale=False), {"n_components": (1, 3), "scale": True}, None, 6,
        [rf"^scale=False set in PLSRegression will be replaced by scale=True, fixed in space\. {KEEP_ONE}"],
    ),
    "pls-scale-off": (
        P(scale=True), OFF, None, 6, [r"^PLSRegression is going to use n_components=2, the default of the"],
    ),
    "rf-one-column": (
        forest(), {"max_features": [0.5, 1.0], "max_depth": (2, 4)}, FEW, 1,
        [r"^RandomForestRegressor: with 1 column, .* no effect\. Remove max_features from space\.$"],
    ),
}
IMPOSSIBLE = INDIVIDUAL.pop("new-useless-item")  # Nothing remains to be searched: it is an error.


@pytest.mark.parametrize("case", INDIVIDUAL)
def test_individual_models(small, observe, case):
    model, space, search, columns, expected = INDIVIDUAL[case]
    X, y = small
    matches(observe(lambda: train(model, space, search, X[:, :columns], y)).warnings, expected)


def test_space_without_any_effect_is_an_error(small, readable):
    model, space, search, *_ = IMPOSSIBLE
    with pytest.raises(ValueError, match="no effect") as caught:
        train(model, space, search, *small)
    readable(caught.value)


def test_several_warnings_of_the_same_model(small, observe):
    """Each value is explained separately, with its own cause and solution."""
    model = S(C=5, epsilon=0.3, degree=4)
    found = observe(lambda: train(model, {"C": (1, 9), "epsilon": 0.5}, FEW, *small)).warnings
    expected = ["^C=5 .* ignored", "^epsilon=0.3 .* replaced by epsilon=0.5", "^degree=4 .* no effect"]
    matches(found, expected)


SILENT = {
    "pls-off": (P(4), OFF, None, 6),
    "svm-off": (S(C=2, epsilon=0.2), OFF, None, 6),
    "svm-off-linear": (S("linear", C=2, epsilon=0.2), OFF, None, 6),
    "rf-off": (forest(), OFF, None, 6),
    "mlr-off": (M(), OFF, None, 6),
    "pls": (P(), None, None, 6),
    "svm": (S(), None, FEW, 6),
    "rf": (forest(), None, FEW, 6),
    "rf-few-columns": (forest(), None, FEW, 2),
    "pls-list": (P(), {"n_components": [1, 3]}, None, 6),
    "svm-some": (S(epsilon=0.2), {"C": (1, 9)}, FEW, 6),
    "svm-same-value": (S(epsilon=0.2), PAIR, FEW, 6),
    "svm-default-copied": (S(), S.default_space(), FEW, 6),
    "svm-default-completed": (S(), {**S.default_space(), "kernel": "linear"}, FEW, 6),
    "svm-poly": (S("poly", degree=2), {"C": (0.1, 1), "epsilon": 1.0}, FEW, 6),
    "pls-default-copied": (P(), P.default_space(), None, 6),
    "rf-default-copied": (forest(), forest().default_space(), FEW, 2),
    "rf-integers": (forest(), {"max_features": [1, 2]}, FEW, 2),
    "rf-many-columns": (forest(), {"max_features": (0.1, 0.9)}, FEW, 6),
    "rf-exact": (forest(), {"max_depth": [2, 3]}, FEW, 6),
    "pls-other-parameters": (P(scale=True, copy=False), {"n_components": (1, 3), "tol": 1e-4}, None, 6),
    "pls-off-scale": (P(3, scale=True, max_iter=100), OFF, None, 6),
    "mlr": (M(fit_intercept=False), {"positive": [True, False]}, GridSearch(), 6),
    "rf-other-parameters": (
        forest(n_jobs=2), {"max_samples": (0.5, 0.9), "ccp_alpha": (0, 1), "verbose": 0, "criterion": "poisson"},
        FEW, 6,
    ),
    "svm-technical-fixed": (S(epsilon=0.2, cache_size=100), {"C": (1, 9), "verbose": [False]}, FEW, 6),
    "svm-default-number": (S(epsilon=0.2), {"C": [1, 2]}, RandomSearch(), 6),
    "svm-grid": (S(epsilon=0.2), {"C": [1, 2]}, GridSearch(), 6),
}


@pytest.mark.parametrize("case", SILENT)
def test_clear_requests_do_not_generate_warnings(small, observe, case):
    model, space, search, columns = SILENT[case]
    X, y = small
    assert observe(lambda: train(model, space, search, X[:, :columns], y)).warnings == []


def test_reductions_of_the_default_space_are_messages(small, observe):
    X, y = small
    for space in (None, P.default_space()):
        assert any("n_components was limited to 6" in m for m in observe(
            lambda space=space: train(P(), space, None, X, y)).messages)
    for space in (None, rf_model.default_space()):
        found = observe(lambda space=space: train(forest(), space, FEW, X[:, :3], y)).messages
        assert sum("with 3 columns, all values of max_features" in text for text in found) == 1


# ------------------------------------------------------------------------------------- data fusion
# How a model enters each argument of a fusion, and the name of the place in the warnings.
PLACES = {
    "low": (LOW, lambda model: {"model": model}, "model"),
    "mid": (MID, lambda model: {"model": model}, "model"),
    "mid-extractor": (MID, lambda model: {"extractor": model}, "extractor"),
    "mid-source": (MID, lambda model: {"extractor": {"a": P(), "b": model}}, r"extractor\['b'\]"),
    "high": (HIGH, lambda model: {"model": model}, "model"),
    "high-sources": (HIGH, lambda model: {"source_models": model}, "source_models"),
    "high-source": (HIGH, lambda model: {"source_models": {"a": M(), "b": model}}, r"source_models\['b'\]"),
    "high-candidate": (HIGH, lambda model: {"source_models": [M(), model]}, r"source_models\[1\]"),
}
def fresh(model):
    """Return a model of the same class with the default values of its library."""
    return Regressor(type(getattr(model, "model", model))())


EXTRACTORS = ("PLSRegression", "PCRRegressor")

# Model, hyperparameter with a value of the constructor, and the fixed value and interval of the space.
MODELS = {
    "pls": (P(3), "n_components", 3, 1, (1, 2)),
    "svm": (S(C=5, epsilon=0.2), "C", 5, 7, (1, 9)),
    "rf": (forest(min_samples_leaf=3), "min_samples_leaf", 3, 5, (1, 4)),
    "new": (LassoRegressor(alpha=0.5), "alpha", 0.5, 0.3, (0.1, 1)),
    "new-pcr": (PCRRegressor(3), "n_components", 3, 1, (1, 2)),
}
WHERE = [
    (model, place)
    for model in MODELS
    for place in PLACES
    if "extractor" not in PLACES[place][2] or name_of(MODELS[model][0]) in EXTRACTORS
]


def fuse(sources, fusion=LOW, tuner=Tuner(), names=("a", "b"), **arguments):
    """Execute a fusion of the first sources."""
    X, y, *_ = sources
    options = {"cv": 3, "random_state": 0, **arguments}
    return fusion(tuner=tuner, **options).run({name: X[name] for name in names}, y)


@pytest.mark.parametrize(("name", "place"), WHERE)
def test_fusion_explains_the_values_replaced(sources, observe, name, place):
    """The values of all models are explained, with the argument that contains each one."""
    model, parameter, value, fixed, interval = MODELS[name]
    fusion, arguments, where = PLACES[place]
    owner = name_of(model)
    given = rf"^{parameter}={value} set in {owner} \({where}\) will be"
    every = given.replace(" set in", ", epsilon=0.2 set in") if name == "svm" else given
    general = rf"use the values of the constructors, use tuner=Tuner\(space=\{{'{owner}': \{{\}}\}}\)\.$"
    nothing = rf"in this model, use tuner=Tuner\(space=\{{'{owner}'"
    if name == "pls" and "extractor" in where:  # The extractor has a class for its own settings.
        general = nothing = rf"keep the value, use PLSExtractor\({value}\) instead of PLSRegression\.$"
    situations = {
        "replaced": (
            {owner: {parameter: fixed}},
            rf"{given} replaced by {parameter}={fixed}, fixed in space for every {owner} of the fusion\. To {general}",
        ),
        "ignored": (
            {owner: {parameter: interval}},
            rf"{given} ignored, because space optimizes {parameter}\. To {general}",
        ),
        "default": (
            None,
            rf"{every} ignored, because the tuner optimizes all hyperparameters of the default space when "
            rf"space has no entry for {owner}\. .* {nothing}",
        ),
    }
    for situation, (space, expected) in situations.items():
        exhaustive = name_of(model) in EXTRACTORS or situation == "replaced"
        tuner = Tuner(search=None if exhaustive else FEW, space=space)
        found = observe(lambda tuner=tuner: fuse(sources, fusion, tuner, **arguments(model)))
        only = [text for text in found.warnings if "will not be optimized" not in text]
        matches(only, [expected])


# Values of the library that should be chosen by the user. The random forest has none.
IMPORTANT = {
    "pls": "n_components=2",
    "svm": "C=1, epsilon=0.1",
    "new": "alpha=1",
    "new-pcr": "n_components=2",
}


@pytest.mark.parametrize(("name", "place"), WHERE)
def test_fusion_explains_the_values_nobody_chose(sources, observe, name, place):
    fusion, arguments, where = PLACES[place]
    model = forest() if name == "rf" else fresh(MODELS[name][0])
    owner = name_of(model)
    for tuner, reason in (
        (None, "the tuner is turned off"),
        (Tuner(space={owner: {}}), "(its space is empty|space does not mention)"),
    ):
        # The other models receive a number, so that only the one examined is left to the library.
        others = {"extractor": P(3)} if place == "mid" else {"source_models": P(3)} if place == "high" else {}
        given = {**others, **arguments(model)}
        if place == "mid-source":
            given["extractor"]["a"] = P(3)
        found = observe(lambda tuner=tuner, given=given: fuse(sources, fusion, tuner, **given))
        about = [text for text in found.warnings if text.startswith(owner)]
        start = rf"^{owner} \({where}\) is going to use"
        expected = [rf"{start} {IMPORTANT[name]}, the default .* because {reason}"] if name in IMPORTANT else []
        matches(about, expected)


def test_one_warning_lists_all_places(sources, observe):
    """Identical explanations are joined, and different ones are not."""
    models = {"a": P(), "b": P(3), "c": P()}
    found = observe(lambda: fuse(sources, MID, None, "abc", extractor=models)).warnings
    matches(found, [r"^PLSRegression \(extractor\['a'\], extractor\['c'\]\) is going to use n_components=2"])
    models = {"a": S(C=10, epsilon=0.2), "b": S(C=50, epsilon=0.2), "c": S(C=10, epsilon=0.2)}
    tuner = Tuner(space={"SVR": {"C": 50, "gamma": (0.1, 1)}}, search=FEW)
    found = observe(lambda: fuse(sources, HIGH, tuner, "abc", source_models=models)).warnings
    matches(found, [
        r"^C=10 set in SVR \(source_models\['a'\], source_models\['c'\]\) will be replaced by C=50, "
        r"fixed in space for every SVR of the fusion\. .* remove C from the entry 'SVR'"
    ])


FUSIONS = {
    # The data are too small for the interval written: sources and final model.
    "low-reduced": (
        LOW, {}, Tuner(space={"PLSRegression": {"n_components": (1, 9)}}),
        [r"^PLSRegression: n_components is limited by the size of the data to 8 for a; 6 for b$"],
    ),
    "mid-reduced": (
        MID, {}, Tuner(space={"PLSRegression": {"n_components": (1, 7)}}), [r"limited .* to 6 for b$"],
    ),
    "mid-final-reduced": (
        MID, {"model": PCRRegressor(), "extractor": P(3)},
        Tuner(space={"PLSRegression": {}, "PCRRegressor": {"n_components": (1, 7)}}),
        [r"^PCRRegressor: n_components is limited by the size of the data to 6 for a\+b$"],
    ),
    "high-final-reduced": (
        HIGH, {"model": P(), "source_models": M()}, Tuner(space={"PLSRegression": {"n_components": (1, 4)}}),
        [r"^PLSRegression: n_components is limited by the size of the data to 2 for a\+b$"],
    ),
    # Nothing is optimized, although a strategy was given.
    "mlr-search": (LOW, {"model": M()}, Tuner(search=FEW), [r"^RandomSearch has no effect .* no model is"]),
    "svm-search": (
        LOW, {"model": S(C=2, epsilon=0.2)}, Tuner(search=GridSearch(), space={"SVR": {}}),
        [r"^GridSearch has no effect in this fusion, since no model is optimized\.$"],
    ),
    "pls-search": (
        LOW, {"model": P(3)}, Tuner(search=GeneticSearch(), space={"PLSRegression": {}}),
        [r"^GeneticSearch has no effect in this fusion, since no model is optimized\.$"],
    ),
    "pls-strategy": (
        LOW, {}, Tuner(search=RandomSearch(9), space={"PLSRegression": {"n_components": [1, 2]}}),
        [r"^RandomSearch has no effect in this fusion, since PLSRegression always tries all numbers of latent"],
    ),
    # Values without effect.
    "useless-value": (
        LOW, {"model": S("linear", C=2, epsilon=0.2, gamma=0.5)}, None,
        [r"^gamma=0.5 set in SVR \(model\) has no effect with kernel=linear\. Remove gamma"],
    ),
    "useless-item": (
        HIGH, {"source_models": {"a": S("linear", C=2, epsilon=0.2), "b": P(3)}},
        Tuner(space={"SVR": {"gamma": (0.1, 1)}, "PLSRegression": {}}),
        [r"^The space of the tuner contains gamma, which has no effect on SVR "
         r"\(source_models\['a'\]\) with kernel=linear, so nothing will be optimized in this model\. Remove"],
    ),
    # Only fixed values.
    "rf-only-fixed": (
        LOW, {"model": forest()}, Tuner(space={"RandomForestRegressor": {"max_depth": 3}}),
        [r"^RandomForestRegressor will not be optimized, because its space contains only fixed values\. .*_depth': 3"],
    ),
    "pls-only-scale": (
        MID, {"extractor": P(3)}, Tuner(space={"PLSRegression": {"scale": True}}),
        [r"^scale=False set in PLSRegression \(extractor\) will be replaced by scale=True, fixed in space for every",
         r"^PLSRegression will not be optimized, .*"
         r"\{\*\*Regressor\(PLSRegression\(\)\)\.default_space\(\), 'scale': True\}\}\.$"],
    ),
    # Values that do not change the predictions: one warning with all the places.
    "technical": (
        HIGH, {"model": forest(), "source_models": {"a": forest(), "b": P(3)}},
        Tuner(
            search=FEW,
            space={"PLSRegression": {}, "RandomForestRegressor": {"n_jobs": [1, 2], "max_depth": [2, 3]}},
        ),
        [r"^The space of the tuner optimizes n_jobs, which does not change the predictions of RandomForestRegressor "
         r"\((model, source_models\['a'\]|source_models\['a'\], model)\), so all its options are equivalent"],
    ),
    # Linear regression follows the same rules when the space or the constructor mentions it.
    "mlr-replaced": (
        HIGH, {"model": M(positive=True)}, Tuner(space={"LinearRegression": {"positive": [True, False]}}),
        [r"^positive=True set in LinearRegression \(model\) will be ignored, because space optimizes positive"],
    ),
    # Fewer combinations than the number of candidates written.
    "few": (
        LOW, {"model": S(epsilon=0.2)}, Tuner(search=RandomSearch(7), space={"SVR": {"C": [1, 2]}}),
        [r"^RandomSearch\(n_iter=7\) is going to evaluate only 2 candidates of SVR"],
    ),
    # All values are equivalent: the final model of the high level has one column per source.
    "rf-final": (
        HIGH, {"model": forest(), "source_models": M()},
        Tuner(search=FEW, space={"RandomForestRegressor": {"max_features": (0.1, 0.4), "max_depth": (2, 3)}}),
        [r"^RandomForestRegressor: with 2 columns \(a\+b\), all values of max_features .* 'max_features': \[1, 2\]\.$"],
    ),
}


@pytest.mark.parametrize("case", FUSIONS)
def test_fusion_explains_each_situation(sources, observe, case):
    fusion, arguments, tuner, expected = FUSIONS[case]
    matches(observe(lambda: fuse(sources, fusion, tuner, **arguments)).warnings, expected)


def test_messages_of_a_fusion(sources, observe):
    """The decisions of the package are described without a warning."""
    space = {"SVR": {"C": [1, 2], "epsilon": 1}}
    tuner = Tuner(search=GridSearch(one_standard_error=True), space=space)
    found = observe(lambda: fuse(sources, HIGH, tuner, "abc", model=S()))
    assert found.warnings == []
    for text in (
        "PLSRegression: optimized: n_components | fixed: scale=False | default space, because the space of the "
        "tuner has no entry for PLSRegression",
        "one_standard_error applies to PLSRegression; SVR: the candidate with the smallest error is "
        "selected",
        "PLSRegression: n_components is limited by the size of the data to 8 for a; 6 for b; 5 for c",
    ):
        assert found.messages.count(f"[HighLevelFusion] {text}") == 1, text
    found = observe(lambda: fuse(sources, HIGH, Tuner(search=FEW), "abc", model=forest()))
    assert found.warnings == []
    (text,) = [text for text in found.messages if "max_features" in text and "equivalent" in text]
    assert "with 2 columns (a+b, a+c, b+c) or 3 columns (a+b+c)" in text
    assert "Remove" not in text and "To compare" not in text


def test_linear_regression_is_mentioned_only_if_the_user_configures_it(sources, observe):
    """It has no default space, so that a message about it would only be noise."""
    for arguments, space, expected in (
        ({}, None, None),
        ({}, {"LinearRegression": {}}, None),
        ({"model": M(positive=True)}, None, "Not optimized: LinearRegression(positive=True)"),
        ({}, {"LinearRegression": {"positive": True}}, "Not optimized: LinearRegression(positive=True)"),
        ({}, {"LinearRegression": {"positive": [True, False]}}, "LinearRegression: optimized: positive"),
    ):
        found = observe(lambda a=arguments, s=space: fuse(sources, HIGH, Tuner(space=s), **a))
        listed = ("Combination", "-> LinearRegression")  # The results and the list of the steps.
        mentions = [
            text for text in found.messages
            if "LinearRegression" in text and not any(part in text for part in listed)
        ]
        assert found.warnings == []
        assert mentions == ([] if expected is None else [f"[HighLevelFusion] {expected}"])


def test_technical_parameters_are_stored_but_not_shown(small, observe):
    """Two results that differ only in them come from the same model."""
    X, y = small
    for model, name, value in (
        (forest(random_state=0), "n_jobs", 2), (S(C=2, epsilon=0.2), "cache_size", 100),
        (P(3), "tol", 1e-3), (M(), "copy_X", False),
    ):  # fmt: skip
        standard = observe(lambda model=model: train(model, OFF, X=X, y=y)).result
        changed = clone(model).set_params(**{name: value})
        other = observe(lambda changed=changed: train(changed, OFF, X=X, y=y)).result
        assert repr(other) == repr(standard) and name not in repr(other)
        assert other.metadata["parameters"] == {**standard.metadata["parameters"], name: value}


def test_default_entries_are_described_only_beside_others(sources, observe):
    for tuner in (Tuner(), Tuner(space={"PLSRegression": {"n_components": (1, 3)}})):
        assert not any("default space" in text for text in observe(
            lambda tuner=tuner: fuse(sources, LOW, tuner)).messages)


def test_empty_space_of_a_fusion_is_an_error(sources, observe, readable):
    """The three alternatives of the text are executed."""
    X, y, *_ = sources
    for model in (S(), P(), forest()):
        with pytest.raises(ValueError, match="does not state what to optimize in a data fusion") as caught:
            LowLevelFusion(model, tuner=Tuner(space={})).run(X, y)
        text = str(caught.value)
        readable(text)
        owner = name_of(model)
        for advice in ("tuner=Tuner()", "tuner=None", f"tuner=Tuner(space={{'{owner}': {{}}}})"):
            assert f"{advice}." in text
            tuner = eval(advice.removeprefix("tuner="), dict(NAMES))
            if tuner and tuner.space is None and owner != "PLSRegression":
                tuner.set_params(search=FEW)
            result = observe(lambda model=model, tuner=tuner: fuse(sources, LOW, tuner, model=model)).result
            assert (result.metadata["n_optimizations"]["sources"] > 0) == (advice == "tuner=Tuner()")


# ----------------------------------------------------------------------------- the advice is correct
def follow(text, model, space, search):
    """Do exactly what a warning recommends, as a user would."""
    standard = fresh(model).hyperparameters()
    if found := re.search(r"use (?:tuner=Tuner\()?space=(\{.*?\})\)?\.", text):
        advised = eval(found[1], dict(NAMES))
        return model, advised.get(name_of(model), advised), search
    if re.search(r"use \w+ directly, without a tuner", text):
        return model, OFF, None
    if found := re.search(r"[Rr]emove (.+?) from (?:space|the entry)", text):
        names = re.split(", | and ", found[1])
        return model, {name: value for name, value in space.items() if name not in names}, search
    if "write the value in only one place" in text:
        names = re.findall(r"(\w+)=", text.split(" set in ")[0])
    elif found := re.search(r"Remove (.+?)(?:, or|\.)", text):
        names = re.split(", | and ", found[1])
    elif "constructor, or optimize" in text:
        values = {name: 0.7 for name in re.findall(r"(\w+)=", text.split("the default")[0])}
        return model.set_params(**values), space, search
    elif found := re.search(r"or start from the default intervals: \{(.*), \.\.\.\}", text):
        return model, {**eval(f"{{{found[1]}}}", dict(NAMES)), **space}, search
    elif found := re.search(r"e\.g\. (\w+\(\d[^)]*\)), or", text):
        return eval(found[1], dict(NAMES)), space, search
    elif found := re.search(r"write integers, e\.g\. (.*)\.$", text):
        return model, {**space, **eval(f"{{{found[1]}}}", dict(NAMES))}, search
    elif "give intervals or longer lists" in text:
        lists = {name: (min(value), max(value)) for name, value in space.items()}
        return model, lists, search
    elif found := re.search(r"n_components .*limited to (\d+)", text):
        return model, {"n_components": (1, int(found[1]))}, search
    else:
        raise AssertionError(f"The warning does not state what to do: {text}")
    return model.set_params(**{name: standard[name] for name in names}), space, search


@pytest.mark.parametrize("case", INDIVIDUAL)
def test_advice_for_an_individual_model_solves_the_problem(small, observe, case):
    model, space, search, columns, _ = INDIVIDUAL[case]
    X, y = small[0][:, :columns], small[1]
    model = clone(model)
    for _ in range(4):
        found = observe(lambda: train(model, space, search, X, y)).warnings
        if not found:
            return
        before = (repr(model), repr(space))
        model, space, search = follow(found[0], model, space, search)
        assert before != (repr(model), repr(space)), found[0]
    raise AssertionError(f"Following the advice does not end the warnings: {found}")


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("kind", ["replaced", "ignored", "default", "keep", "off", "empty", "one-of-two"])
def test_advice_for_a_fusion_solves_the_problem(sources, observe, name, kind):
    model, parameter, _, fixed, interval = MODELS[name]
    owner, other = name_of(model), {"svm": {"gamma": (0.1, 1)}, "rf": {"max_depth": (2, 3)}}.get(name, {})
    entry = {
        "replaced": {parameter: fixed},
        "ignored": {parameter: interval},
        "one-of-two": {parameter: interval, **other},
    }.get(kind)
    if kind == "empty":
        entry = {}
    if kind in ("off", "empty"):
        model = forest() if name == "rf" else fresh(model)
    model = clone(model)
    for _ in range(4):
        search = None if name_of(model) in EXTRACTORS or not entry and entry is not None else FEW
        tuner = None if kind == "off" else Tuner(search=search, space=None if entry is None else {owner: entry})
        found = observe(lambda tuner=tuner: fuse(sources, LOW, tuner, model=model, combinations=[("a", "b")]))
        texts = [text for text in found.warnings if "no effect in this fusion" not in text]
        if not texts:
            return
        second = kind == "keep" and "To keep only" in texts[0]
        if second or "will not be optimized" in texts[0]:
            advised = re.search(r"(?:others|given), use (\{.*\})\.$", texts[0])[1]
            entry = eval(advised, dict(NAMES))[owner]
        else:
            model, entry, _ = follow(texts[0], model, entry, None)
    raise AssertionError(f"Following the advice does not end the warnings: {texts}")


# --------------------------------------------------------------------------------- general behaviour
def test_warnings_do_not_depend_on_verbose(small, sources, observe):
    """Warnings are always shown; messages, only if they are requested."""
    X, y = small
    loud = observe(lambda: train(S(C=5), None, FEW, X, y))
    quiet = observe(lambda: train(S(C=5), None, FEW, X, y, verbose=0))
    assert quiet.warnings == loud.warnings and len(loud.warnings) == 1
    assert quiet.messages == [] and loud.messages
    tuner = Tuner(space={"PLSRegression": {"n_components": (1, 9)}})
    loud = observe(lambda: fuse(sources, HIGH, tuner, "abc", model=S(C=5, epsilon=1)))
    quiet = observe(lambda: fuse(sources, HIGH, tuner, "abc", model=S(C=5, epsilon=1), verbose=0))
    assert quiet.warnings == loud.warnings and len(loud.warnings) == 2
    assert quiet.messages == [] and loud.messages


LEVEL_ARGUMENT = {MID: "extractor", HIGH: "source_models"}


@pytest.mark.parametrize("fusion", [LOW, MID, HIGH])
def test_one_warning_per_execution(sources, observe, fusion):
    """Three sources and four combinations do not multiply the warnings."""
    models = {"model": S(C=5)} if fusion is LOW else {"model": S(C=5), LEVEL_ARGUMENT[fusion]: P(4)}
    found = observe(lambda: fuse(sources, fusion, Tuner(search=FEW), "abc", **models)).warnings
    assert len(found) == len(models)
    assert sum("C=5 set in SVR (model) will be ignored" in text for text in found) == 1

    # The tuner of each source and combination would give these explanations by itself.
    space = {"SVR": {"C": [1, 2]}, "PLSRegression": {"n_components": (1, 7)}}
    tuner = Tuner(search=RandomSearch(7), space=space)
    found = observe(lambda: fuse(sources, fusion, tuner, "abc", model=S())).warnings
    limits = "mentions PLSRegression, which is not used" if fusion is LOW else "limited .* to 6 for b; 5 for c"
    matches(found, ["^SVR .* epsilon=0.1", r"^RandomSearch\(n_iter=7\) .* only 2", limits])


# Configuration with a warning, and the same request written without ambiguity.
EQUIVALENT = {
    "replaced": ((S(epsilon=0.3), {"C": (1, 9), "epsilon": 0.5}), (S(epsilon=0.5), {"C": (1, 9)})),
    "ignored": ((forest(max_depth=3), {"max_depth": [2, 4]}), (forest(), {"max_depth": [2, 4]})),
    "default-space": ((S(C=5), None), (S(), S.default_space())),
    "pls": ((P(4), {"n_components": (1, 30)}), (P(), {"n_components": (1, 6)})),
    "useless-item": ((S("linear"), {**PAIR, "gamma": (0.1, 1)}), (S("linear"), PAIR)),
    "useless-value": ((S(degree=5), PAIR), (S(), PAIR)),
    "off": ((S("linear", gamma=0.5), OFF), (S("linear", C=1, epsilon=0.1), OFF)),
    "few": (
        (S(epsilon=0.2), {"C": [1, 2, 3]}, RandomSearch(9)),
        (S(epsilon=0.2), {"C": [1, 2, 3]}, RandomSearch(3)),
    ),
}


@pytest.mark.parametrize("case", EQUIVALENT)
def test_explanations_do_not_change_the_numbers(small, observe, case):
    X, y = small
    outcomes = []
    for model, space, *search in EQUIVALENT[case]:
        search = search[0] if search else (None if name_of(model) == "PLSRegression" else FEW)
        outcomes.append(observe(lambda m=model, s=space, q=search: train(m, s, q, X, y)))
    one, other = outcomes
    assert len(one.warnings) > len(other.warnings)
    results = [getattr(each.result, "best_model_", each.result.model) for each in outcomes]
    np.testing.assert_array_equal(results[0].predict(X), results[1].predict(X))
    if case != "off":
        pd.testing.assert_frame_equal(one.result.search_history_, other.result.search_history_)
        assert one.result.best_params_ == other.result.best_params_


def test_explanations_do_not_change_a_fusion(sources, observe):
    extractor = {"a": P(4), "b": P(4)}
    given = observe(lambda: fuse(sources, MID, Tuner(), extractor=extractor))
    clean = observe(lambda: fuse(sources, MID, Tuner(), extractor=P()))
    assert len(given.warnings) == 1 and clean.warnings == []
    pd.testing.assert_frame_equal(given.result.ranking, clean.result.ranking)
    pd.testing.assert_frame_equal(given.result.best.predictions, clean.result.best.predictions)


# ------------------------------------------------------------------------ number of variables per split
VALUES = [0.05, 0.3, 0.5, 0.7, 0.99, 1.0, 1, 2, "sqrt", "log2", None]


@pytest.mark.parametrize("columns", [2, 3, 4, 20])
def test_equivalent_values_agree_with_scikit_learn(columns, observe):
    """The number of variables stated in the warning is the one that the trees use."""
    rng = np.random.RandomState(0)
    X = rng.normal(size=(30, columns))
    y = X[:, 0] + rng.normal(size=30)
    used = {}
    for value in VALUES:
        fitted = forest(max_features=value, random_state=0).fit(X, y)
        used[value, type(value)] = fitted.estimator_.estimators_[0].max_features_
        assert Regressor._effective_value("max_features", value, columns) == used[value, type(value)]
    for options in ([0.05, 0.3, 0.5], ["sqrt", "log2"], [0.7, 1.0], [1, 0.05], [1, 2], [None, 1.0]):
        equivalent = len({used[value, type(value)] for value in options}) == 1
        space = {"max_features": options, "max_depth": [2, 3]}
        found = observe(lambda space=space: train(forest(), space, RandomSearch(3), X, y)).warnings
        assert len(found) == equivalent, (options, found)
        if equivalent:
            number = used[options[0], type(options[0])]
            assert f"equivalent to max_features={number}," in found[0]
            predictions = [
                forest(max_features=value, random_state=0).fit(X, y).predict(X) for value in [*options, number]
            ]
            assert all(np.array_equal(predictions[0], each) for each in predictions)


def test_one_variable_and_all_variables_are_written_differently(small, observe):
    """``1`` is one variable per split, whereas ``1.0`` is all of them."""
    assert "max_features=1.0" in describe_model(forest(max_features=1.0))
    assert describe_model(forest(max_features=1)).endswith("max_features=1)")
    assert rf_model(max_features=1)._changed_parameters() == {"max_features": 1}
    assert rf_model(max_features=1.0)._changed_parameters() == {}
    X, y = small
    errors = []
    for value in (1, 1.0):
        space = {"max_features": value, "max_depth": [2, 3]}
        found = observe(lambda space=space: train(forest(), space, GridSearch(), X, y))
        assert any(f"max_features={value}" in text for text in found.messages)
        direct = train(forest(max_features=value, **found.result.best_params_), OFF, None, X, y)
        errors.append(direct.metrics.at["cv", "RMSE"])
        assert found.result.best_score_ == pytest.approx(errors[-1])
    assert errors[0] != errors[1]


def test_reference_estimators_ignore_what_the_warnings_say(small):
    """scikit-learn confirms that ``gamma``, ``degree`` and ``coef0`` have no effect as stated."""
    X, y = small
    values = {"gamma": 0.03, "degree": 5, "coef0": 2.0}
    for kernel in ("linear", "rbf", "poly", "sigmoid"):
        useless = S()._inactive_parameters({"kernel": kernel})
        base = S(kernel, C=0.5, epsilon=0.2, gamma=0.01).fit(X, y).predict(X)
        for name, value in values.items():
            other = S(**{"kernel": kernel, "C": 0.5, "epsilon": 0.2, "gamma": 0.01, name: value})
            assert np.array_equal(base, other.fit(X, y).predict(X)) == (name in useless), (kernel, name)
