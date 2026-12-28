"""Mistakes are reported before any model is fitted, with an explanation."""

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.stats import uniform
from sklearn.linear_model import LogisticRegression
from sklearn_genetic import space as genetic
from sklearn_genetic.schedules import ExponentialAdapter

from auto_datafusion import (
    SNV,
    AutoScaler,
    GeneticSearch,
    GridSearch,
    HighLevelFusion,
    MeanCenter,
    MLRRegressor,
    PLSRegressor,
    PoissonScaler,
    RandomSearch,
    RFRegressor,
    SVMRegressor,
    Tuner,
    fit_report,
)
from auto_datafusion.preprocessing import _XTransformer

RANDOM = RandomSearch(4)


@pytest.fixture(scope="module")
def frames():
    """Calibration and test sets as pandas objects."""
    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.normal(size=(40, 5)) + 9, columns=[1.0, 1.5, 2.0, 2.5, 3.0])
    y = pd.Series(X[1.0] - X[2.0] + rng.normal(size=40) / 9)
    return X[:30], y[:30], X[30:], y[30:]


def svm(**options):
    """Silent tuner of an SVM."""
    return Tuner(SVMRegressor(), **{"search": RANDOM, "verbose": 0, **options})


# ---------------------------------------------------------------------------------- tuner
@pytest.mark.parametrize(
    ("tuner", "message"),
    [
        (svm(space={"kernel": "rfb"}), "'kernel'.*Got 'rfb'"),
        (svm(space={"kernel": ["rbf", "lin"]}), "SVMRegressor.*'kernel'.*Got 'lin'"),
        (svm(space={"C": -1}), "'C'.*Got -1"),
        (svm(space={"C": (-5, -1)}), "'C'.*Got -"),
        (svm(space={"C": (-1, 5)}), "'C'.*Got -"),
        (svm(space={"C": [1, 0]}), "'C'.*Got 0"),
        (svm(space={"C": uniform(-9, 1)}), "'C'.*Got -"),
        (svm(space={"C": (0, 3)}, search=GridSearch()), "'C'.*Got 0"),
        (svm(space={"C": genetic.Continuous(-3, -1)}, search=GeneticSearch()), "'C'.*Got -"),
        (svm(space={"tol": (1, 2)}, search=GridSearch()), "'tol'.*list of values"),
        (svm(search=GridSearch(one_standard_error=True)), "one_standard_error"),
        (svm(search=RandomSearch(0)), "n_iter"),
        (svm(search=GeneticSearch(crossover_probability=0.9, mutation_probability=0.2)), "sum of"),
        (svm(search=GeneticSearch(crossover_probability=3)), "crossover_probability.*from 0 to 1"),
        (svm(search=GeneticSearch(mutation_probability=True)), "mutation_probability"),
        (svm(search=GeneticSearch(tournament_size=0)), "tournament_size"),
        (svm(search=GeneticSearch(callbacks="abc")), "callbacks.*'abc'"),
        (svm(search=GeneticSearch(callbacks=[print])), "callbacks"),
        (svm(search=GeneticSearch(ga_options={"xyz": 1})), "xyz"),
        (svm(criterion="rmse"), "Valid criteria"),
        (svm(cv=100), "cv must"),
        (svm(space={"c": 1}), "Invalid parameter 'c' for estimator SVMRegressor.*Valid parameters are.*'C'"),
        (svm(space={"preprocessing__ddof": [0, 1]}), "'preprocessing__ddof' cannot be part of space"),
        (Tuner(RFRegressor(), space={"criterion": ["poisson", "x"]}, verbose=0), "'criterion'.*Got 'x'"),
        (Tuner(RFRegressor(), space={"ccp_alpha": (-1, 1)}, verbose=0), "'ccp_alpha'.*Got -"),
        (Tuner(RFRegressor(), space={"max_samples": [0.5, 0]}, verbose=0), "'max_samples'.*Got 0"),
        (Tuner(RFRegressor(), space={"max_leaf_nodes": [1, 5]}, verbose=0), "'max_leaf_nodes'.*Got 1"),
        (Tuner(PLSRegressor(), space={"n_components": (1, 3), "scale": "yes"}, verbose=0), "'scale'.*'yes'"),
        (Tuner(PLSRegressor(), space={"n_components": (1, 3), "scale": [True, False]}, verbose=0),
         "optimizes only n_components.*AutoScaler"),
        (Tuner(MLRRegressor(), space={"positive": ["no", True]}, verbose=0), "'positive'.*Got 'no'"),
        (Tuner(MLRRegressor(), verbose=0), "MLRRegressor optimizes no hyperparameter by default"),
        (Tuner(RFRegressor(n_estimators=0), RANDOM, verbose=0), "'n_estimators'.*Got 0"),
        (Tuner(RFRegressor(), RANDOM, {"min_samples_split": (1, 4)}, verbose=0), "Got 1"),
        (Tuner(PLSRegressor(), space={"n_components": (0, 3)}, verbose=0), "Got 0"),
        (Tuner(PLSRegressor(), space={"n_components": (6, 9)}, verbose=0), "maximum is 5"),
        (Tuner(SVMRegressor(preprocessing=[MeanCenter(), PoissonScaler()]), verbose=0), "step 2"),
        (Tuner(verbose=0), "no model.*'tuner'"),
    ],
    ids=lambda value: value if isinstance(value, str) else "",
)
def test_tuner_verifies_the_settings_first(tuner, message, frames, fits, readable):
    with pytest.raises((ValueError, TypeError), match=message) as caught:
        tuner.fit(*frames[:2])
    assert fits == []
    readable(caught.value)


@pytest.mark.parametrize(
    ("model", "message"),
    [
        (SVMRegressor, r"got the class SVMRegressor\. Create an instance: SVMRegressor\(\)"),
        ("svm", r"Expected a model, such as SVMRegressor\(\), got 'svm'"),
        (np.zeros((30, 4)), r"got an object of the type ndarray\.$"),
        (HighLevelFusion(), r"got an object of the type HighLevelFusion\.$"),
        (LogisticRegression(), "LogisticRegression is a classifier. Only regression"),
        (AutoScaler(), "AutoScaler is neither a regressor"),
    ],
)
def test_objects_that_are_not_regression_models(model, message, frames, fits):
    X, y = frames[:2]
    for call in (lambda: fit_report(model, X, y), lambda: Tuner(model, verbose=0).fit(X, y)):
        with pytest.raises((TypeError, NotImplementedError), match=message):
            call()
    assert fits == []


@pytest.mark.parametrize("column", [0, 1])
def test_tuner_verifies_the_data_first(column, frames, fits):
    data = [frames[0].copy(), frames[1].copy()]
    data[column].iloc[3] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        svm().fit(*data)
    assert fits == []


@pytest.mark.filterwarnings("ignore:Solver terminated early")
@pytest.mark.parametrize(
    "tuner",
    [
        svm(space={"C": (0, 100), "epsilon": 1}),  # The value 0 is invalid but is never drawn.
        svm(space={"C": (1, 5), "epsilon": (0, 1)}, search=GridSearch()),
        svm(space={"max_iter": [-1, 5000], "C": 5, "epsilon": 1}),
        svm(search=GeneticSearch(4, 1, crossover_probability=1, mutation_probability=0)),
        svm(search=GeneticSearch(4, 1, mutation_probability=ExponentialAdapter(0.9, 0.1, 0.1))),
        Tuner(RFRegressor(n_estimators=2), RANDOM, {"max_features": (0, 1)}, verbose=0),
        Tuner(RFRegressor(n_estimators=2), RANDOM, {"max_depth": (1, 3)}, verbose=0),
    ],
)
def test_valid_settings_are_not_refused(tuner, frames):
    assert np.isfinite(tuner.fit(*frames[:2]).best_score_)


# ----------------------------------------------------------------------------- fit_report
class RefusesNegative(_XTransformer):
    """Preprocessing step that is not suitable for negative values."""

    def _learn(self, X):
        pass

    def _apply(self, X):
        if (X < 0).any():
            raise ValueError("negative value")
        return X


def _changed(X_test, y_test, change):
    """Return a test set with one mistake."""
    X_test, y_test = X_test.copy(), y_test.copy()
    if change == "missing column":
        X_test = X_test.iloc[:, 1:]
    elif change == "exchanged columns":
        X_test = X_test.iloc[:, ::-1]
    elif change == "undefined value":
        X_test.iloc[0, 0] = np.nan
    elif change == "undefined target":
        y_test.iloc[0] = np.nan
    elif change == "fewer targets":
        y_test = y_test[:-1]
    elif change == "other order":
        y_test = y_test[::-1]
    elif change == "unsuitable for the preprocessing":
        X_test.iloc[0, 0] = -1
    return X_test, y_test


@pytest.mark.parametrize("tuned", [True, False])
@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("missing column", "^X_test: "),
        ("exchanged columns", "(?s)^X_test: .*order"),
        ("undefined value", r"^X_test: X contains 1 missing value \(NaN\), in sample 30, variable 1\.0\."),
        ("undefined target", r"^y_test: y contains 1 missing value \(NaN\), in sample 30\."),
        ("fewer targets", "^y_test: .*10 .* 9"),
        ("other order", "X_test and y_test.*order"),
        ("unsuitable for the preprocessing", "^X_test: .*RefusesNegative.*negative value"),
    ],
)
def test_test_set_is_verified_first(tuned, change, message, frames, fits, readable):
    model = SVMRegressor(preprocessing=RefusesNegative())
    model = Tuner(model, RANDOM, verbose=0) if tuned else model
    with pytest.raises(ValueError, match=message) as caught:
        fit_report(model, *frames[:2], *_changed(*frames[2:], change))
    assert fits == []
    readable(caught.value)


@pytest.mark.parametrize(
    ("model", "options", "message"),
    [
        (SVMRegressor(kernel="rfb"), {}, "Got 'rfb'"),
        (RFRegressor(n_estimators=0), {}, "Got 0"),
        (PLSRegressor(), {"ddof": 3}, "ddof"),
        (PLSRegressor(6), {}, "n_components=6, but its maximum is 5"),
        (PLSRegressor(), {"cv": 100}, "cv must"),
        (PLSRegressor(), {"random_state": "a"}, "random_state"),
        (Tuner(PLSRegressor()), {"cv": 4}, "Set them in the Tuner"),
        (Tuner(), {}, "no model"),
        (svm(space={"kernel": "rfb"}), {}, "Got 'rfb'"),
    ],
)
def test_report_verifies_the_settings_first(model, options, message, frames, fits, readable):
    with pytest.raises(ValueError, match=message) as caught:
        fit_report(model, *frames, **options)
    assert fits == []
    readable(caught.value)


@pytest.mark.filterwarnings("ignore:Solver terminated early")
def test_verification_does_not_change_the_result_nor_repeat_warnings(frames):
    model = Tuner(SVMRegressor(C=5, preprocessing=[SNV(), AutoScaler()]), RANDOM, random_state=0, verbose=0)
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        complete = fit_report(model, *frames)
    ignored = [item for item in recorded if "will be ignored" in str(item.message)]
    assert len(ignored) == 1 and ignored[0].filename == __file__
    with pytest.warns(UserWarning, match="will be ignored"):
        without_test = fit_report(model, *frames[:2])
    pd.testing.assert_frame_equal(complete.metrics.loc[["cal", "cv"]], without_test.metrics)
