"""Figures of merit for regression models.

Purpose
-------
This module is the only place of the package in which performance figures are computed.
Calibration, cross-validation and prediction results of every model go through
:func:`compute_regression_metrics`, which guarantees that they are comparable.

Position in the architecture
----------------------------
``metrics`` depends only on the internal validation module. It is used by
:meth:`Regressor.evaluate <auto_datafusion.models.base.Regressor.evaluate>`, by the
regression :class:`~auto_datafusion.tasks.TaskProfile` and by
:func:`~auto_datafusion.results.fit_report`.

Definitions
-----------
Let :math:`e_i = y_i - \\hat{y}_i` be the residual of sample *i* among *n* samples.

================  =====================================================================
Figure            Definition
================  =====================================================================
``RMSE``          ``sqrt(sum(e**2) / n)``
``MAE``           ``sum(|e|) / n``
``R2``            ``1 - sum(e**2) / sum((y - mean(y))**2)``; may be negative
``r2_pearson``    squared Pearson correlation between ``y`` and ``y_hat``
``Bias``          ``mean(e)``; **positive when the model underestimates**
``SEP``           ``sqrt(sum((e - Bias)**2) / (n - 1))``, bias-corrected error
``tBias``         ``|Bias| * sqrt(n) / SEP``, Student's *t* statistic of the bias
``RPD``           ``std(y, ddof) / RMSE``
``RPIQ``          ``(Q3 - Q1) / RMSE``, quartiles by linear interpolation
================  =====================================================================

The RMSE is named according to the set on which it is computed: RMSEC (calibration),
RMSECV (cross-validation) and RMSEP (prediction). The definition is the same.

``R2`` and ``r2_pearson`` answer different questions. The former measures agreement with
the reference values, the latter only measures linear association: predictions that are
systematically twice the reference values have ``r2_pearson = 1`` and a poor ``R2``.

Degrees of freedom
------------------
``ddof`` affects only the standard deviation of ``y`` used by ``RPD``. RMSE is divided by
*n* by definition, and ``SEP`` and ``tBias`` always use *n - 1*, as required by the *t*
statistic.

Undefined values
----------------
Figures that cannot be computed are returned as ``nan`` (for instance ``R2`` of a single
sample). ``RPD`` and ``RPIQ`` of perfect predictions are ``inf``.

Examples
--------
>>> from auto_datafusion.metrics import compute_regression_metrics
>>> metrics = compute_regression_metrics([1.0, 2.0, 3.0, 4.0], [1.1, 1.9, 3.2, 3.8])
>>> round(metrics.RMSE, 4), round(metrics.R2, 4)
(0.1581, 0.98)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from ._validation import check_ddof, check_same_index, check_y

__all__ = ["RegressionMetrics", "compute_regression_metrics"]


@dataclass(frozen=True)
class RegressionMetrics:
    """Immutable set of regression figures of merit.

    Instances are produced by :func:`compute_regression_metrics`; the definitions are
    given in the documentation of :mod:`auto_datafusion.metrics`.

    Parameters
    ----------
    n : int
        Number of samples.
    RMSE : float
        Root mean squared error, in the unit of the target.
    MAE : float
        Mean absolute error, in the unit of the target.
    R2 : float
        Coefficient of determination.
    r2_pearson : float
        Squared Pearson correlation coefficient.
    Bias : float
        Mean residual (reference minus predicted).
    SEP : float
        Standard error of prediction, corrected for bias.
    tBias : float
        Student's *t* statistic of the bias, with ``n - 1`` degrees of freedom.
    RPD : float
        Ratio of performance to deviation.
    RPIQ : float
        Ratio of performance to interquartile range.

    Examples
    --------
    >>> from auto_datafusion.metrics import compute_regression_metrics
    >>> metrics = compute_regression_metrics([1.0, 2.0, 3.0], [1.0, 2.0, 4.0])
    >>> metrics.to_dict()["n"]
    3
    """

    n: int
    RMSE: float
    MAE: float
    R2: float
    r2_pearson: float
    Bias: float
    SEP: float
    tBias: float
    RPD: float
    RPIQ: float

    def to_dict(self) -> dict[str, float]:
        """Return the figures as a dictionary, in their display order.

        Returns
        -------
        dict
            Mapping from the name of each figure to its value.
        """
        return asdict(self)

    def __str__(self) -> str:
        """Return a compact single-line summary."""
        figures = ", ".join(
            f"{name}={value:.4g}" for name, value in self.to_dict().items() if name != "n"
        )
        return f"n={self.n}, {figures}"


def compute_regression_metrics(y_true: Any, y_pred: Any, ddof: int = 1) -> RegressionMetrics:
    """Compute all regression figures of merit of a set of predictions.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        Reference values.
    y_pred : array-like of shape (n_samples,)
        Predicted values, in the same order as ``y_true``.
    ddof : {1, 0}, default=1
        Delta degrees of freedom of the standard deviation used by ``RPD``.

    Returns
    -------
    RegressionMetrics
        Computed figures.

    Raises
    ------
    ValueError
        If the lengths or the pandas indexes differ, if any value is missing or infinite,
        or if ``ddof`` is neither 0 nor 1.

    Notes
    -----
    The definitions are listed in the documentation of this module.

    Examples
    --------
    A constant offset is entirely captured by the bias:

    >>> from auto_datafusion.metrics import compute_regression_metrics
    >>> metrics = compute_regression_metrics([1.0, 2.0, 3.0], [0.5, 1.5, 2.5])
    >>> metrics.Bias, metrics.SEP, metrics.r2_pearson
    (0.5, 0.0, 1.0)
    """
    ddof = check_ddof(ddof)
    check_same_index(y_true, y_pred, names=("y_true", "y_pred"))
    reference = check_y(y_true)
    predicted = check_y(y_pred, n_samples=reference.size)

    n = reference.size
    residuals = reference - predicted
    bias = float(residuals.mean())
    rmse = float(np.sqrt(np.mean(residuals**2)))

    # Figures based on dispersion require at least two samples.
    sep = float(np.sqrt(np.sum((residuals - bias) ** 2) / (n - 1))) if n > 1 else np.nan
    deviation = float(reference.std(ddof=ddof)) if n > ddof else np.nan
    first_quartile, third_quartile = np.percentile(reference, [25, 75])
    total = float(np.sum((reference - reference.mean()) ** 2))
    determination = 1.0 - float(np.sum(residuals**2)) / total if total > 0 else np.nan

    return RegressionMetrics(
        n=n,
        RMSE=rmse,
        MAE=float(np.mean(np.abs(residuals))),
        R2=determination,
        r2_pearson=_squared_correlation(reference, predicted),
        Bias=bias,
        SEP=sep,
        tBias=_ratio(abs(bias) * np.sqrt(n), sep),
        RPD=_ratio(deviation, rmse),
        RPIQ=_ratio(float(third_quartile - first_quartile), rmse),
    )


def _squared_correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Return the squared Pearson correlation, or ``nan`` if a variable is constant."""
    if a.size < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    centered_a, centered_b = a - a.mean(), b - b.mean()
    covariance = float(centered_a @ centered_b)
    return covariance**2 / float((centered_a @ centered_a) * (centered_b @ centered_b))


def _ratio(numerator: float, denominator: float) -> float:
    """Divide two non-negative numbers; ``x / 0`` is ``inf`` and ``0 / 0`` is ``nan``."""
    if denominator == 0:
        return np.inf if numerator > 0 else np.nan
    return float(numerator / denominator)
