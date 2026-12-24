"""Data shared by the tests. Everything is synthetic."""

import importlib
import inspect
import pkgutil
import re

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR

import auto_datafusion
from auto_datafusion import load_recipe


def pytest_addoption(parser):
    """Allow the reference results to be recorded again after a deliberate change."""
    parser.addoption("--update-golden", action="store_true", help="rewrite the reference results")


@pytest.fixture(scope="session")
def linear():
    """Reference dataset with a linear response."""
    return load_recipe("reference_linear")


@pytest.fixture(scope="session")
def small():
    """Small problem, 40 samples by 6 features, that is fast to fit."""
    rng = np.random.RandomState(3)
    X = rng.normal(size=(40, 6)) + 5
    y = 3 * X[:, 0] - 2 * X[:, 1] + X[:, 2] + 0.3 * rng.normal(size=40) + 20
    return X, y


@pytest.fixture(scope="session")
def readable():
    """Function that refuses messages with names unknown to the user of the package.

    These are the classes and functions that are not public. Names that are also ordinary words, such
    as ``Run``, are not examined.
    """
    names = set()
    for module in pkgutil.walk_packages(auto_datafusion.__path__, "auto_datafusion."):
        for name, value in vars(importlib.import_module(module.name)).items():
            own = getattr(value, "__module__", None) or ""
            if own.startswith("auto_datafusion") and (inspect.isclass(value) or inspect.isfunction(value)):
                names.add(name)
    unknown = {n for n in names - set(auto_datafusion.__all__) if re.search("_|[a-z][A-Z]", n)}
    pattern = re.compile(rf"(?<!\w)({'|'.join(sorted(unknown))})(?!\w)")

    def verify(message):
        assert not pattern.findall(str(message)), message
        assert "HistGradientBoosting" not in str(message), message  # Advice of scikit-learn.

    assert {"_Record", "SourceStage", "check_X"} <= unknown
    return verify


@pytest.fixture
def fits(monkeypatch):
    """List that receives the name of every scikit-learn estimator fitted during the test."""
    names = []

    def counted(original):
        def fit(self, *args, **options):
            names.append(type(self).__name__)
            return original(self, *args, **options)

        return fit

    for estimator in (PLSRegression, SVR, RandomForestRegressor, LinearRegression):
        monkeypatch.setattr(estimator, "fit", counted(estimator.fit))
    return names
