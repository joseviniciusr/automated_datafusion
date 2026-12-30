"""Data shared by the tests. Everything is synthetic."""

import builtins
import importlib
import inspect
import io
import pkgutil
import re

import numpy as np
import pandas as pd
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR

import auto_datafusion
from auto_datafusion import Tuner, load_recipe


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
def sources():
    """Three small sources, 50 calibration and 20 test samples, with numeric channels and labels.

    Sources ``a`` and ``b`` hold different parts of the information and very different units; ``c``
    is noise.
    """
    rng = np.random.RandomState(7)
    latent = rng.normal(size=(70, 3))
    blocks = {
        "a": 1000 + 300 * (latent[:, [0]] @ rng.normal(size=(1, 8)) + 0.4 * rng.normal(size=(70, 8))),
        "b": 2 + 0.01 * (latent[:, 1:] @ rng.normal(size=(2, 6)) + 0.4 * rng.normal(size=(70, 6))),
        "c": 5 + rng.normal(size=(70, 5)),
    }
    index = [f"s{k:02d}" for k in rng.permutation(70)]
    X = {
        name: pd.DataFrame(values, index=index, columns=np.round(1 + 0.02 * np.arange(values.shape[1]), 2))
        for name, values in blocks.items()
    }
    y = pd.Series(50 + 4 * latent[:, 0] + 3 * latent[:, 1] + rng.normal(size=70), index=index)
    cal, new = slice(None, 50), slice(50, None)
    return (
        {name: table[cal] for name, table in X.items()},
        y[cal],
        {name: table[new] for name, table in X.items()},
        y[new],
    )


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
def failing_writes(monkeypatch):
    """Function that makes the writing of any binary file fail after 1000 bytes, with a given error.

    The part already written remains in the file, as in a full disk or an interrupted kernel.
    """
    original = io.open

    def prepare(error):
        class Failing(io.FileIO):
            written = 0

            def write(self, content):
                part = bytes(content)[: 1000 - self.written]
                self.written += super().write(part)
                if self.written >= 1000:
                    raise error
                return len(part)

        def opened(file, mode="r", *args, **options):
            if set(mode) == {"w", "b"}:
                return Failing(file, "w")
            return original(file, mode, *args, **options)

        monkeypatch.setattr(io, "open", opened)
        monkeypatch.setattr(builtins, "open", opened)

    return prepare


@pytest.fixture
def searches(monkeypatch):
    """List that receives the tuner of every optimization executed during the test."""
    executed = []
    original = Tuner._execute

    def recorded(self, preparation, X, y):
        executed.append(self)
        return original(self, preparation, X, y)

    monkeypatch.setattr(Tuner, "_execute", recorded)
    return executed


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
