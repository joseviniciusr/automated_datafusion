"""Input formats: what is accepted, what is refused and with which explanation.

These tests exercise the internal validation layer directly. The behaviour of complete
models with each format is verified in ``test_models.py``.
"""

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sklearn.base import BaseEstimator

from auto_datafusion._validation import (
    check_ddof,
    check_same_index,
    check_X,
    check_X_y,
    check_y,
)


class Holder(BaseEstimator):
    """Minimal estimator in which the validation functions store the learned layout."""


X = np.arange(12.0).reshape(4, 3)
Y = np.array([1.0, 2.0, 3.0, 5.0])


@pytest.mark.parametrize("data", [X, X.tolist(), pd.DataFrame(X), X.astype(int)])
def test_accepted_features_become_float_arrays(data):
    result = check_X(Holder(), data, reset=True)
    assert isinstance(result, np.ndarray) and result.dtype == np.float64
    np.testing.assert_array_equal(result, X)


@pytest.mark.parametrize("data", [Y, Y.tolist(), pd.Series(Y), Y[:, None], pd.DataFrame({"a": Y})])
def test_accepted_targets_become_vectors(data):
    np.testing.assert_array_equal(check_y(data), Y)


@pytest.mark.parametrize(
    ("data", "error", "message"),
    [
        (np.where(X == 4, np.nan, X), ValueError, "NaN"),
        (np.where(X == 4, np.inf, X), ValueError, "infinity"),
        (X[:, 0], ValueError, "1D array"),
        (X[None], ValueError, "dim 3"),
        (sparse.csr_matrix(X), TypeError, "toarray"),
        (np.full((4, 3), "a"), ValueError, "could not convert"),
        (X * 1j, ValueError, "Complex"),
    ],
)
def test_refused_features(data, error, message):
    with pytest.raises(error, match=message):
        check_X(Holder(), data, reset=True)


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (None, "y is None"),
        (np.c_[Y, Y], "one target at a time"),
        ([1, np.nan, 3, 4], "NaN"),
        ([1, np.inf, 3, 4], "infinity"),
        (list("abcd"), "could not convert"),
        (Y[:-1], "inconsistent numbers of samples"),
        (np.ones(4), "constant"),
    ],
)
def test_refused_targets(data, message):
    with pytest.raises(ValueError, match=message):
        check_y(data, n_samples=4, allow_constant=False)


def test_constant_target_is_accepted_for_evaluation_only():
    holder = Holder()
    check_X(holder, X, reset=True)
    check_X_y(holder, X, np.ones(4), reset=False)
    with pytest.raises(ValueError, match="constant"):
        check_X_y(holder, X, np.ones(4), reset=True)


@pytest.mark.parametrize("columns", [[1.0, 1.02, 1.04], ["a", 1, 2.5], ["a", "b", "c"]])
def test_reordered_columns_are_detected_whatever_their_type(columns):
    frame, holder = pd.DataFrame(X, columns=columns), Holder()
    check_X(holder, frame, reset=True)
    check_X(holder, frame, reset=False)
    with pytest.raises(ValueError, match="feature names should match"):
        check_X(holder, frame[columns[::-1]], reset=False)


def test_different_number_of_columns_is_detected():
    holder = Holder()
    check_X(holder, X, reset=True)
    with pytest.raises(ValueError, match="expecting 3 features"):
        check_X(holder, X[:, :2], reset=False)


def test_index_in_another_order_is_refused_with_the_remedy():
    frame, target = pd.DataFrame(X, index=list("abcd")), pd.Series(Y, index=list("badc"))
    with pytest.raises(ValueError, match=r"different order.*y = y\.loc\[X\.index\]"):
        check_same_index(frame, target)
    check_same_index(frame, target.loc[frame.index])


@pytest.mark.parametrize("labels", [[0, 1, 2, 3], ["a", 1, 2, 3]])
def test_different_index_labels_are_refused_with_the_remedy(labels):
    frame, target = pd.DataFrame(X, index=[5, 6, 7, 8]), pd.Series(Y, index=labels)
    with pytest.raises(ValueError, match=r"different index labels.*reset_index\(drop=True\)"):
        check_same_index(frame, target)


def test_mixed_labels_in_another_order_are_recognized():
    frame, target = pd.DataFrame(X, index=["a", 1, "b", 2]), pd.Series(Y, index=[1, "a", "b", 2])
    with pytest.raises(ValueError, match="different order"):
        check_same_index(frame, target)


def test_index_is_ignored_when_one_side_is_not_pandas():
    check_same_index(X, pd.Series(Y, index=list("abcd")))
    check_same_index(pd.DataFrame(X, index=list("abcd")), Y)


@pytest.mark.parametrize("value", [2, -1, 0.5, True, "1", None])
def test_invalid_ddof(value):
    with pytest.raises(ValueError, match="ddof"):
        check_ddof(value)
