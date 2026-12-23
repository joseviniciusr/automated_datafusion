"""Data shared by the tests. Everything is synthetic."""

import numpy as np
import pytest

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
