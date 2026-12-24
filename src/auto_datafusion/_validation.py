"""Input validation shared by every public entry point (internal module).

Purpose
-------
Each transformer, model and tuner of the package receives data directly from the
user. This module is the single place where such data are checked and converted, so
that all of them accept the same formats and fail with the same messages.

Position in the architecture
----------------------------
``_validation`` sits at the bottom of the package: it is imported by
``preprocessing``, ``metrics``, ``models``, ``tuning`` and ``results`` and imports
none of them.

Accepted formats
----------------
The conventions of scikit-learn are followed:

* ``X``: two-dimensional NumPy array, :class:`pandas.DataFrame` or numeric nested list;
* ``y``: vector, :class:`pandas.Series` or a single column of shape ``(n, 1)``.

Protections beyond scikit-learn
-------------------------------
Two mistakes are silently accepted by scikit-learn and are refused here:

1. **Misaligned indexes.** When ``X`` and ``y`` are both pandas objects, their
   indexes must be identical. scikit-learn pairs rows by position and ignores the
   index, which may associate each spectrum with the reference value of another sample.
2. **Reordered numeric columns.** scikit-learn verifies column names only if all of
   them are strings. Spectral channels are frequently numbers (``1.02``, ``1.04``),
   therefore names are converted to strings and always verified.

Messages
--------
The most frequent mistakes in tables read from files are explained with their place and correction:
a column of text or dates among the variables, numbers with decimal commas, missing or infinite values
and columns that differ from those of the calibration data. Messages of scikit-learn that would print
all the data are shortened. The expressions required by its conventions for estimators are preserved.

Workflow
--------
1. :func:`check_X` converts the features to a ``float64`` array and records (``fit``)
   or verifies (``predict``) the number and the names of the columns.
2. :func:`check_same_index` compares the pandas indexes.
3. :func:`check_y` converts the target to a one-dimensional ``float64`` array.
4. :func:`check_test_set` compares a test set with the calibration data. It is called before any
   model is fitted, so that a mistake does not appear only at the end of a long search.

The arrays returned may share memory with the user's data. No function of the package
writes into them, hence the original data are never modified.
"""

from __future__ import annotations

import contextlib
import re
from collections.abc import Iterator, Mapping
from datetime import date
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.utils.validation import check_array, validate_data

__all__ = [
    "check_X",
    "check_y",
    "check_same_index",
    "check_X_y",
    "check_test_set",
    "check_ddof",
    "located",
]


def check_X(estimator: Any, X: Any, *, reset: bool) -> np.ndarray:
    """Validate the feature matrix and return it as a ``float64`` array.

    Parameters
    ----------
    estimator : object
        Estimator on whose behalf the data are checked. ``n_features_in_`` and, for
        DataFrames, ``feature_names_in_`` are stored in it when ``reset`` is true.
    X : array-like of shape (n_samples, n_features)
        Feature matrix.
    reset : bool
        ``True`` during ``fit`` (the layout is learned) and ``False`` afterwards (the
        layout is compared with the one learned).

    Returns
    -------
    numpy.ndarray of shape (n_samples, n_features)
        Validated data. It may share memory with ``X`` and must not be modified.

    Raises
    ------
    TypeError
        If ``X`` is sparse or a dictionary.
    ValueError
        If ``X`` is ``None``, is not two-dimensional, is not numeric, contains missing or infinite
        values, has repeated column names or columns that differ from those seen during ``fit``.
        The message states where the mistake is and how to correct it.
    """
    data = X
    if X is None:
        raise ValueError(
            "X is None, but a matrix with one row per sample and one column per variable is required."
        )
    if isinstance(X, Mapping):
        raise TypeError(
            "X is a dictionary, but a single matrix is required here. To join several sources, use "
            "LowLevelFusion, MidLevelFusion or HighLevelFusion. For one of them, give e.g. "
            f"X[{next(iter(X), 'xrf')!r}]."
        )
    if sparse.issparse(X):
        raise TypeError(
            "Sparse data was passed, but dense data is required: centering a sparse "
            "matrix would make it dense. Convert it with X.toarray()."
        )
    if isinstance(X, pd.DataFrame):
        # String names make scikit-learn verify numeric and mixed labels as well.
        X = X.set_axis([str(column) for column in X.columns], axis=1)
        if X.shape[1] == 0:
            raise ValueError(f"X has no columns: its shape is {X.shape}. Check how they were selected.")
        repeated = X.columns[X.columns.duplicated()].unique()
        if len(repeated):
            listed = ", ".join(map(repr, repeated[:3])) + ", ..." * (len(repeated) > 3)
            raise ValueError(
                f"X has repeated column names: {listed}. Each variable needs its own name, e.g. "
                "X.columns = range(X.shape[1])."
            )
    try:
        # A fixed memory layout makes sums, and hence results, identical to the last bit
        # whether the data come from an array, a DataFrame or a list.
        values = validate_data(
            estimator, X, reset=reset, dtype=np.float64, order="C", ensure_all_finite=False
        )
    except (ValueError, TypeError) as error:
        if (description := _not_numeric(data)) is not None:
            raise ValueError(f"X has {description}") from error
        if (explanation := _restated(str(error), data, reset)) is not None:
            raise ValueError(explanation) from error
        raise
    _require_finite(values, data, "X")
    return values


def _restated(message: str, data: Any, reset: bool) -> str | None:
    """Rewrite messages of scikit-learn that print the data or do not state the correction.

    Parameters
    ----------
    message : str
        Original message.
    data : object
        Features given by the user.
    reset : bool
        Whether the layout of the columns was being learned.

    Returns
    -------
    str or None
        New text, which preserves the expressions required by the conventions of scikit-learn.
        ``None`` if the original message is adequate.
    """
    if isinstance(data, pd.Series):
        return (
            "X is a Series, but a 2-dimensional table is required. A single sample is selected with "
            "two pairs of brackets, X.iloc[[0]], and a single variable as well, X[['name']]."
        )
    if "Expected 2D array" in message:
        return (
            f"Expected 2D array, got {np.ndim(data)}D array instead, of size {np.size(data)}. "
            "Reshape your data: np.reshape(X, (1, -1)) is a single sample and np.reshape(X, (-1, 1)) "
            "is a single variable."
        )
    if "Complex data" in message:
        return "Complex data not supported. Use real values, such as the magnitude, np.abs(X)."
    if not reset and re.search("feature names should match|features as input", message):
        example = ", e.g. X_new[X_cal.columns]" if isinstance(data, pd.DataFrame) else ""
        return (
            f"{message.rstrip()}\nThe columns must be the same as those of the calibration data, in "
            f"the same order{example}."
        )
    return None


def _not_numeric(data: Any) -> str | None:
    """Describe the columns that contain text or dates instead of numbers.

    Parameters
    ----------
    data : object
        Features given by the user, which could not be converted to numbers.

    Returns
    -------
    str or None
        Names of the columns, an example and the correction. ``None`` if there are no such columns,
        in which case the reason is another one.
    """
    try:
        table = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
    except (ValueError, TypeError):
        return None
    found = {}
    for position, label in enumerate(table.columns):
        column = table.iloc[:, position]
        if not pd.api.types.is_numeric_dtype(column):
            example = next((str(value) for value in column if _is_text(value)), None)
            if example is not None:
                found[label] = example
    if not found:
        return None
    names = [_shown(label) for label in found]
    listed = ", ".join(names[:3]) + (", ..." if len(names) > 3 else "")
    amount = "a column that is" if len(names) == 1 else f"{len(names)} columns that are"
    example = next(iter(found.values()))
    advice = _decimal_comma(example) or "Keep only the measured variables, with numeric values."
    return f"{amount} not numeric: {listed} (e.g. {example!r}). {advice}"


def _is_text(value: Any) -> bool:
    """Tell whether a value is a date or a text that does not represent a number."""
    if not isinstance(value, str):
        return isinstance(value, date)
    try:
        float(value)
    except ValueError:
        return True
    return False


def _decimal_comma(example: str) -> str:
    """Return the correction for numbers with decimal commas, or an empty text in other cases."""
    if re.fullmatch(r"\s*[-+]?\d*,\d+([eE][-+]?\d+)?\s*", example):
        return "These numbers have decimal commas: read the file with pandas.read_csv(..., decimal=',')."
    return ""


def _shown(label: Any) -> str:
    """Write a label of pandas as it is read: texts between quotation marks and plain numbers."""
    return repr(label) if isinstance(label, str) else str(label)


def _require_finite(values: np.ndarray, data: Any, name: str) -> None:
    """Refuse missing and infinite values, stating how many there are and where the first one is.

    Parameters
    ----------
    values : numpy.ndarray of shape (n_samples, n_features) or (n_samples,)
        Converted data.
    data : object
        Data given by the user. The labels of pandas objects are used in the message.
    name : {"X", "y"}
        Name of the data in the message.

    Raises
    ------
    ValueError
        If any value is missing or infinite.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        if np.isfinite(values.sum()):  # Much faster than examining each value.
            return
    invalid = ~np.isfinite(values)
    total = int(invalid.sum())
    if total == 0:  # The sum exceeded the largest number that can be represented.
        return
    missing = int(np.isnan(values).sum())
    amounts = [(missing, "missing value", "NaN"), (total - missing, "infinite value", "infinity")]
    described = " and ".join(
        f"{count} {kind}{'s' * (count > 1)} ({symbol})" for count, kind, symbol in amounts if count
    )
    row, *column = (int(position) for position in np.argwhere(invalid)[0])
    labelled = isinstance(data, (pd.DataFrame, pd.Series))
    place = f"sample {_shown(data.index[row])}" if labelled else f"row {row}"
    if column:
        label = f"variable {_shown(data.columns[column[0]])}" if labelled else f"column {column[0]}"
        place = f"{place}, {label}"
    place += "" if labelled else " (counted from 0)"
    # Reference values are never to be filled in, since the models would learn invented answers.
    remedy = (
        "Fill in these values or remove the samples or variables that contain them."
        if column
        else "Remove the corresponding samples from X and y."
    )
    raise ValueError(f"{name} contains {described}, {'the first one ' * (total > 1)}in {place}. {remedy}")


def check_y(y: Any, *, n_samples: int | None = None, allow_constant: bool = True) -> np.ndarray:
    """Validate the target and return it as a one-dimensional ``float64`` array.

    Parameters
    ----------
    y : array-like of shape (n_samples,) or (n_samples, 1)
        Target values.
    n_samples : int, optional
        Expected number of samples.
    allow_constant : bool, default=True
        Whether identical values are acceptable. Models use ``False``, because there
        is nothing to be learned from a constant target.

    Returns
    -------
    numpy.ndarray of shape (n_samples,)
        Validated target.

    Raises
    ------
    ValueError
        If ``y`` is missing, holds several targets, is not numeric, contains missing or
        infinite values, has an unexpected length or is constant when not allowed.
    """
    if y is None:
        raise ValueError("This estimator requires y to be passed, but the target y is None.")
    if sparse.issparse(y):
        raise TypeError("Sparse targets are not supported. Convert y with y.toarray().")
    values = np.asarray(y)
    if values.ndim == 2 and values.shape[1] == 1:
        values = values[:, 0]
    if values.ndim == 2:
        raise ValueError(
            f"y should be a 1d array, got an array of shape {values.shape} instead. "
            "Models are fitted for one target at a time: select a single column, "
            "e.g. y['target_1']."
        )
    try:
        values = check_array(
            values, ensure_2d=False, dtype=np.float64, ensure_all_finite=False, input_name="y"
        )
    except ValueError as error:
        example = next((value for value in values.ravel() if _is_text(value)), None)
        if example is None:
            raise
        advice = _decimal_comma(str(example)) or "Select the column with the reference values."
        raise ValueError(f"y is not numeric (e.g. {str(example)!r}). {advice}") from error
    if values.ndim != 1:
        raise ValueError(f"y should be a 1d array, got an array of shape {values.shape} instead.")
    _require_finite(values, y.iloc[:, 0] if isinstance(y, pd.DataFrame) else y, "y")
    if n_samples is not None and values.shape[0] != n_samples:
        raise ValueError(
            "Found input variables with inconsistent numbers of samples: "
            f"X has {n_samples} and y has {values.shape[0]}."
        )
    if not allow_constant and values.size > 1 and np.ptp(values) == 0:
        raise ValueError(
            f"y is constant (all values equal {values[0]:g}): there is no variation to be "
            "modelled. Check whether the correct target column was selected."
        )
    return values


def check_same_index(a: Any, b: Any, *, names: tuple[str, str] = ("X", "y")) -> None:
    """Require identical pandas indexes in two objects.

    The comparison is performed only when both objects are pandas structures. If either
    of them is an array or a list there is no index to compare and rows are paired by
    position.

    Parameters
    ----------
    a, b : object
        Objects whose rows are going to be paired.
    names : tuple of str, default=("X", "y")
        Names used in the error message.

    Raises
    ------
    ValueError
        If the indexes hold the same labels in another order or different labels.
    """
    pandas_types = (pd.DataFrame, pd.Series)
    if not (isinstance(a, pandas_types) and isinstance(b, pandas_types)):
        return
    if len(a) != len(b) or a.index.equals(b.index):
        return  # Different lengths are reported by the length check.
    first, second = names
    if _same_labels(a.index, b.index):
        raise ValueError(
            f"{first} and {second} have the same index labels in a different order, so rows "
            f"would be paired incorrectly. Align them with {second} = {second}.loc[{first}.index]."
        )
    raise ValueError(
        f"{first} and {second} have different index labels, so it is not possible to confirm "
        "that their rows correspond to the same samples. If they are already in the same "
        f"order, call reset_index(drop=True) on both {first} and {second}."
    )


def _same_labels(a: pd.Index, b: pd.Index) -> bool:
    """Tell whether two indexes hold the same labels, irrespective of their order."""
    try:
        return bool(a.sort_values().equals(b.sort_values()))
    except TypeError:  # Labels of mixed types cannot be sorted.
        return set(a) == set(b)


def check_X_y(estimator: Any, X: Any, y: Any, *, reset: bool) -> tuple[np.ndarray, np.ndarray]:
    """Validate features and target together.

    Parameters
    ----------
    estimator : object
        Estimator on whose behalf the data are checked.
    X : array-like of shape (n_samples, n_features)
        Feature matrix.
    y : array-like of shape (n_samples,) or (n_samples, 1)
        Target values.
    reset : bool
        ``True`` during ``fit``. A constant target is refused only in this case, since
        an evaluation set may legitimately hold a single or repeated value.

    Returns
    -------
    X : numpy.ndarray of shape (n_samples, n_features)
        Validated features.
    y : numpy.ndarray of shape (n_samples,)
        Validated target.
    """
    features = check_X(estimator, X, reset=reset)
    check_same_index(X, y)
    target = check_y(y, n_samples=features.shape[0], allow_constant=not reset)
    return features, target


def check_test_set(estimator: Any, X: Any, y: Any = None) -> tuple[np.ndarray, np.ndarray | None]:
    """Validate a test set against the layout learned from the calibration data.

    Parameters
    ----------
    estimator : object
        Object that recorded the calibration layout in a previous call with ``reset=True``.
    X : array-like of shape (n_test, n_features)
        Test features.
    y : array-like of shape (n_test,), optional
        Test target.

    Returns
    -------
    X : numpy.ndarray of shape (n_test, n_features)
        Validated features.
    y : numpy.ndarray of shape (n_test,) or None
        Validated target, or ``None`` when it was not given.

    Raises
    ------
    ValueError
        If the test set is invalid or incompatible. The message states which argument is wrong.
    """
    with located("X_test"):
        features = check_X(estimator, X, reset=False)
    if y is None:
        return features, None
    check_same_index(X, y, names=("X_test", "y_test"))
    with located("y_test"):
        return features, check_y(y, n_samples=features.shape[0])


@contextlib.contextmanager
def located(name: str) -> Iterator[None]:
    """Add the name of the argument to the errors raised within the context.

    Parameters
    ----------
    name : str
        Argument of the user being verified.

    Raises
    ------
    ValueError or TypeError
        The original error, preceded by the name of the argument.
    """
    try:
        yield
    except (ValueError, TypeError) as error:
        # The errors of scikit-learn about hyperparameters belong to both types.
        kind = ValueError if isinstance(error, ValueError) else TypeError
        raise kind(f"{name}: {error}") from error


def check_ddof(ddof: Any) -> int:
    """Require ``ddof`` to be 0 or 1.

    Parameters
    ----------
    ddof : int
        Delta degrees of freedom of a standard deviation, whose divisor is ``n - ddof``.

    Returns
    -------
    int
        The validated value.

    Raises
    ------
    ValueError
        If ``ddof`` is neither 0 nor 1.
    """
    if isinstance(ddof, bool) or ddof not in (0, 1):
        raise ValueError(f"ddof must be 1 (divisor n - 1) or 0 (divisor n), got {ddof!r}.")
    return int(ddof)
