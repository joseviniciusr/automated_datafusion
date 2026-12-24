"""Mistakes are reported before any model is fitted, with an explanation."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import uniform
from sklearn.linear_model import LogisticRegression
from sklearn_genetic import space as genetic
from sklearn_genetic.schedules import ExponentialAdapter

from auto_datafusion import (
    AutoScaler,
    GeneticSearch,
    GridSearch,
    MeanCenter,
    PLSRegressor,
    PoissonScaler,
    RandomSearch,
    RFRegressor,
    SVMRegressor,
    Tuner,
    fit_report,
)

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
        (svm(space={"c": 1}), "Did you mean 'C'"),
        (Tuner(RFRegressor(n_estimators=0), RANDOM, verbose=0), "'n_estimators'.*Got 0"),
        (Tuner(RFRegressor(), RANDOM, {"min_samples_split": (1, 4)}, verbose=0), "Got 1"),
        (Tuner(PLSRegressor(), space={"n_components": (0, 3)}, verbose=0), "Got 0"),
        (Tuner(PLSRegressor(), space={"n_components": (6, 9)}, verbose=0), "maximum is 5"),
        (Tuner(SVMRegressor(preprocessing=[MeanCenter(), PoissonScaler()]), verbose=0), "step 2"),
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
        svm(space={"C": (0, 100)}),  # The value 0 is invalid but is never drawn.
        svm(space={"C": (1, 5), "epsilon": (0, 1)}, search=GridSearch()),
        svm(space={"max_iter": [-1, 5000]}),
        svm(search=GeneticSearch(4, 1, crossover_probability=1, mutation_probability=0)),
        svm(search=GeneticSearch(4, 1, mutation_probability=ExponentialAdapter(0.9, 0.1, 0.1))),
        Tuner(RFRegressor(n_estimators=2), RANDOM, {"max_features": (0, 1)}, verbose=0),
        Tuner(RFRegressor(n_estimators=2), RANDOM, {"max_depth": (1, 3)}, verbose=0),
    ],
)
def test_valid_settings_are_not_refused(tuner, frames):
    assert np.isfinite(tuner.fit(*frames[:2]).best_score_)
