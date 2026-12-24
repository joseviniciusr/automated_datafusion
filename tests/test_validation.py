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
        (np.where(X == 4, np.nan, X), ValueError, r"1 missing value \(NaN\), in row 1, column 1 \("),
        (np.where(X == 4, np.inf, X), ValueError, r"1 infinite value \(infinity\), in row 1, column 1 \("),
        (np.where(X > 8, -np.inf, X), ValueError, r"3 infinite values .*, the first one in row 3, column 0 \("),
        (np.where(X == 4, np.nan, np.where(X > 9, np.inf, X)), ValueError, r"1 missing value .* and 2 infinite"),
        (X[0], ValueError, r"Expected 2D array, got 1D array instead, of size 3\. Reshape your data: np"),
        (X[0].tolist(), ValueError, "got 1D array instead, of size 3"),
        (5.0, ValueError, "got 0D array instead"),
        (X[None], ValueError, "dim 3"),
        (pd.Series(Y), ValueError, r"X is a Series.*2-dimensional.*X\.iloc\[\[0\]\]"),
        (pd.DataFrame(X)[[]], ValueError, r"X has no columns: its shape is \(4, 0\)"),
        (None, ValueError, "X is None, but a matrix"),
        ({"xrf": X, "nir": X}, TypeError, r"X is a dictionary.*HighLevelFusion.*X\['xrf'\]"),
        (sparse.csr_matrix(X), TypeError, "toarray"),
        (np.full((4, 3), "a"), ValueError, r"3 columns that are not numeric: 0, 1, 2 \(e\.g\. 'a'\)"),
        (X * 1j, ValueError, r"Complex data not supported\. Use.*np\.abs\(X\)\.$"),
        ([[1, 2], [3, {"a": 1}]], TypeError, "not 'dict'"),
        ("abc", ValueError, "could not convert"),
    ],
)
def test_refused_features(data, error, message):
    with pytest.raises(error, match=message):
        check_X(Holder(), data, reset=True)


def _table(**columns):
    """Table with four samples, three valid variables and the columns that are given."""
    return pd.DataFrame(X, columns=["a", 1.02, "c"], index=list("wxyz")).assign(**columns)


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (_table(Sample=["S1", "S2", "S3", "S4"]), r"a column that is not numeric: 'Sample' \(e\.g\. 'S1'\)\. Keep"),
        (_table(c=["1", "2.5", "x7", "x8"]), r"a column that is not numeric: 'c' \(e\.g\. 'x7'\)"),
        (
            _table(b=["1,5"] * 4, c=["2", "3", "-4,25", "5"]),
            r"2 columns .*: 'c', 'b' \(e\.g\. '-4,25'\).*decimal=','",
        ),
        (_table(**{k: list("mnop") for k in "defg"}), r"4 columns that are not numeric: 'd', 'e', 'f', \.\.\. "),
        (_table().set_axis(["a", "b", "a"], axis=1), r"repeated column names: 'a'\. Each variable needs"),
        (_table().set_axis([1, "1", 2], axis=1), "repeated column names: '1'"),
        (_table(day=pd.Timestamp("2020-01-02")), r"not numeric: 'day' \(e\.g\. '2020-01-02"),
        (_table(kind=pd.Categorical(list("mnmn"))), r"not numeric: 'kind' \(e\.g\. 'm'\)"),
        (
            _table(c=[1, 2, np.nan, np.nan]),
            r"2 missing values \(NaN\), the first one in sample 'y', variable 'c'\. Fill",
        ),
        (_table().mask(X == 7), r"1 missing value \(NaN\), in sample 'y', variable 1\.02\."),
        (_table(c=[1, None, 2, 3]).reset_index(drop=True), r"in sample 1, variable 'c'"),
    ],
)
def test_message_about_a_table_states_where_the_mistake_is(data, message):
    with pytest.raises(ValueError, match=message):
        check_X(Holder(), data, reset=True)


def test_numbers_written_as_text_and_large_numbers_are_accepted():
    np.testing.assert_array_equal(check_X(Holder(), pd.DataFrame(X).astype(str), reset=True), X)
    large = np.full((3, 2), 1.5e308)  # The sum cannot be represented, but the values are valid.
    np.testing.assert_array_equal(check_X(Holder(), large, reset=True), large)


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (None, "y is None"),
        (np.c_[Y, Y], "one target at a time"),
        ([1, np.nan, 3, 4], r"1 missing value \(NaN\), in row 1 \(.*\)\. Remove the corresponding samples"),
        ([1, 2, np.inf, np.inf], r"2 infinite values \(infinity\), the first one in row 2 \("),
        (pd.Series([1, 2, np.nan, 4], index=list("abcd")), r"in sample 'c'\. Remove"),
        (pd.DataFrame({"k": [1, 2, 3, np.nan]}, index=[7, 8, 9, 6]), "in sample 6\\. Remove"),
        (list("abcd"), r"y is not numeric \(e\.g\. 'a'\)\. Select"),
        (["1.5", "2", "3,75", "4"], r"y is not numeric \(e\.g\. '3,75'\).*decimal=','"),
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
    with pytest.raises(ValueError, match=r"(?s)feature names should match.*order.*X_new\[X_cal\.columns\]\.$"):
        check_X(holder, frame[columns[::-1]], reset=False)


def test_different_number_of_columns_is_detected():
    holder = Holder()
    check_X(holder, X, reset=True)
    with pytest.raises(ValueError, match="(?s)expecting 3 features.*same as those of the calibration.*order\\.$"):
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
