"""Messages: silence when requested, content of each level and integration with logging."""

import contextlib
import logging
import subprocess
import sys
import textwrap
import warnings

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning
from sklearn_genetic.callbacks.base import BaseCallback

from auto_datafusion import (
    SNV,
    AutoScaler,
    GeneticSearch,
    GridSearch,
    PLSRegressor,
    RandomSearch,
    SVMRegressor,
    Tuner,
)

SPACE = {"C": (0.1, 10, "log"), "epsilon": 0.1, "gamma": "scale", "kernel": "rbf"}
GENETIC = GeneticSearch(population_size=6, generations=3, patience=1, min_delta=10)


def tune(data, search, verbose):
    """Fit an SVM with a fixed seed."""
    model = SVMRegressor(preprocessing=[SNV(), AutoScaler()])
    return Tuner(model, search, SPACE, random_state=0, verbose=verbose).fit(*data)


@contextlib.contextmanager
def bare_logging():
    """Remove the handlers installed by pytest, as in the scripts of the user."""
    root = logging.getLogger()
    handlers, root.handlers = root.handlers, []
    try:
        yield
    finally:
        root.handlers = handlers


@pytest.mark.parametrize("search", [RandomSearch(12), GENETIC], ids=["random", "genetic"])
def test_verbose_zero_is_silent(search, small, capfd, caplog):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        tune(small, search, 0)  # The handlers of pytest would record any message.
        with bare_logging():
            tune(small, search, 0)
    captured = capfd.readouterr()
    assert (captured.out, captured.err, caplog.records) == ("", "", [])


def test_content_of_level_one(small, capfd):
    with bare_logging():
        tuner = tune(small, RandomSearch(12), 1)
    lines = capfd.readouterr().out.splitlines()
    assert all(line.startswith("[Tuner] ") for line in lines)
    assert lines[0] == "[Tuner] SVMRegressor | regression | 40 samples x 6 features"
    assert lines[1] == "[Tuner] Preprocessing: SNV -> AutoScaler"
    assert lines[2] == "[Tuner] Optimized: C | fixed: kernel=rbf, epsilon=0.1, gamma=scale"
    assert "12 candidates x 5 folds = 60 fits | criterion: rmsecv" in lines[3]
    assert "10/12" in lines[4] and "12/12" in lines[5]
    assert f"RMSECV {tuner.best_score_:.4g}" in lines[5]
    assert lines[6].startswith("[Tuner] Best: C=")
    assert "Refitted on all calibration samples" in lines[7]
    assert len(lines) == 8


@pytest.mark.parametrize("search", [RandomSearch(12), GENETIC], ids=["random", "genetic"])
def test_level_two_adds_each_candidate(search, small, capfd):
    with bare_logging():
        tuner = tune(small, search, 2)
    lines = [line for line in capfd.readouterr().out.splitlines() if " -> RMSECV" in line]
    assert len(lines) == len(tuner.search_history_.drop_duplicates("C"))


def test_genetic_messages_exclude_the_text_of_the_library(small, capfd):
    class Talkative(BaseCallback):
        def on_step(self, record=None, logbook=None, estimator=None):
            print("message of the user")

    search = GeneticSearch(6, 3, patience=1, min_delta=10, callbacks=[Talkative()])
    with bare_logging():
        tuner = tune(small, search, 1)
    text = capfd.readouterr().out
    assert tuner.stop_reason_ == "plateau"
    assert "INFO:" not in text
    assert "generation 1/3" in text and "Search ended early: plateau" in text
    assert text.count("message of the user") == 2


def test_message_of_the_grid_lists_the_values(small, capfd):
    space = {"C": [1, 10], "epsilon": 0.1, "gamma": 0.01, "kernel": ["rbf", "linear"]}
    with bare_logging():
        Tuner(SVMRegressor(), GridSearch(), space, random_state=0).fit(*small)
    text = capfd.readouterr().out
    assert "4 candidates x 5 folds = 20 fits" in text
    assert "kernel: rbf, linear; C: 1, 10" in text


@pytest.mark.parametrize("search", [RandomSearch(4), GENETIC], ids=["random", "genetic"])
def test_verbosity_does_not_change_the_result(search, small):
    results = [tune(small, search, level) for level in (0, 1, 2)]
    for other in results[1:]:
        assert other.best_params_ == results[0].best_params_
        np.testing.assert_array_equal(other.cv_predictions_, results[0].cv_predictions_)


def test_messages_follow_the_logging_configuration_of_the_user(small, caplog, capfd):
    with caplog.at_level(logging.INFO, logger="auto_datafusion"):
        tune(small, RandomSearch(2), 1)
    assert any("Preprocessing: SNV" in record.getMessage() for record in caplog.records)
    # Handlers of the application are installed, so nothing is written twice.
    assert capfd.readouterr().out == ""


def test_logger_can_be_silenced(small, capfd):
    logger = logging.getLogger("auto_datafusion")
    level = logger.level
    logger.setLevel(logging.WARNING)
    try:
        with bare_logging():
            tune(small, RandomSearch(2), 1)
    finally:
        logger.setLevel(level)
    assert capfd.readouterr().out == ""


def test_script_without_configuration_shows_messages(tmp_path):
    code = """
        import numpy as np
        from auto_datafusion import PLSRegressor, Tuner
        X = np.random.RandomState(0).normal(size=(30, 4))
        Tuner(PLSRegressor()).fit(X, X[:, 0])
    """
    done = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)], capture_output=True, text=True, cwd=tmp_path
    )
    assert done.returncode == 0, done.stderr
    assert "[Tuner] GridSearch: 4 candidates, obtained from 5 fits" in done.stdout


# -------------------------------------------------------------------------------- warnings
@pytest.mark.parametrize(
    "search", [RandomSearch(4), GeneticSearch(4, 1)], ids=["random", "genetic"]
)
def test_repeated_warnings_become_one_with_the_count(search, small):
    model = SVMRegressor(kernel="linear", max_iter=5)
    space = {**SPACE, "kernel": "linear"}
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        Tuner(model, search, space, random_state=0, verbose=0, n_jobs=2).fit(*small)
    assert [item.category for item in recorded] == [ConvergenceWarning]
    assert "times during the search" in str(recorded[0].message)
    assert recorded[0].filename == __file__


def test_warnings_of_the_package_ignore_the_verbosity(small):
    with pytest.warns(UserWarning, match="replaced by an exhaustive GridSearch"):
        Tuner(PLSRegressor(), search=RandomSearch(), verbose=0).fit(*small)


@pytest.mark.parametrize("verbose", [3, -1, True, "high"])
def test_invalid_verbosity(verbose, small):
    with pytest.raises(ValueError, match="verbose must be 0"):
        Tuner(PLSRegressor(), verbose=verbose).fit(*small)
