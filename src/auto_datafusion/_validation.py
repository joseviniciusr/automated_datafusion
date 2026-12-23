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

Workflow
--------
1. :func:`check_X` converts the features to a ``float64`` array and records (``fit``)
   or verifies (``predict``) the number and the names of the columns.
2. :func:`check_same_index` compares the pandas indexes.
3. :func:`check_y` converts the target to a one-dimensional ``float64`` array.

The arrays returned may share memory with the user's data. No function of the package
writes into them, hence the original data are never modified.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.utils.validation import check_array, validate_data

__all__ = ["check_X", "check_y", "check_same_index", "check_X_y", "check_ddof"]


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
        If ``X`` is sparse.
    ValueError
        If ``X`` is not two-dimensional, is not numeric, contains missing or infinite
        values, or has columns that differ from those seen during ``fit``.
    """
    if sparse.issparse(X):
        raise TypeError(
            "Sparse data was passed, but dense data is required: centering a sparse "
            "matrix would make it dense. Convert it with X.toarray()."
        )
    if isinstance(X, pd.DataFrame):
        # String names make scikit-learn verify numeric and mixed labels as well.
        X = X.set_axis([str(column) for column in X.columns], axis=1)
    # A fixed memory layout makes sums, and hence results, identical to the last bit
    # whether the data come from an array, a DataFrame or a list.
    return validate_data(estimator, X, reset=reset, dtype=np.float64, order="C")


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
    values = check_array(values, ensure_2d=False, dtype=np.float64, input_name="y")
    if values.ndim != 1:
        raise ValueError(f"y should be a 1d array, got an array of shape {values.shape} instead.")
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
