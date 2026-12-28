"""Interpretation of models of partial least squares.

Purpose
-------
PLS projects the predictors onto a few **latent variables** chosen to have maximum covariance with the
target. This module answers two questions about a fitted model: which variables matter
(:func:`vip_scores`) and how much of the data each latent variable describes
(:func:`explained_variance`).

Position in the architecture
----------------------------
The functions are applied after the training, to a model obtained in any way: a
:class:`~auto_datafusion.models.base.Regressor`, a tuner, a source of a fusion or a
:class:`sklearn.cross_decomposition.PLSRegression` fitted directly. They are the only part of the package
that is specific to one model, and refuse any other.

Examples
--------
>>> from sklearn.cross_decomposition import PLSRegression
>>> from auto_datafusion import Regressor, SNV, explained_variance, vip_scores
>>> from auto_datafusion.datasets import load_recipe
>>> data = load_recipe("reference_linear")
>>> X, y = data.X["source_2"], data.y
>>> model = Regressor(PLSRegression(3, scale=False), SNV()).fit(X, y)
>>> vip_scores(model).shape == (X.shape[1],)
True
>>> explained_variance(model, X, y).index.tolist()
['LV1', 'LV2', 'LV3']
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.utils.validation import check_is_fitted

from ._validation import check_X_y
from .models.base import Regressor, name_of
from .tuning import Tuner

__all__ = ["explained_variance", "vip_scores"]


def vip_scores(model: Any) -> np.ndarray:
    """Compute the variable importance in projection.

    Parameters
    ----------
    model : Regressor, Tuner or PLSRegression
        Fitted model of partial least squares.

    Returns
    -------
    numpy.ndarray of shape (n_features,)
        VIP score of each variable delivered by the preprocessing steps.

    Raises
    ------
    TypeError
        If the model is not of partial least squares.

    Notes
    -----
    .. math::
        VIP_j = \\sqrt{p \\, \\frac{\\sum_a w_{ja}^2 \\, SS_a}{\\sum_a SS_a}}, \\qquad
        SS_a = q_a^2 \\, t_a^T t_a

    The mean of the squared scores is 1, hence variables above 1 are usually regarded as relevant.

    Examples
    --------
    >>> import numpy as np
    >>> from sklearn.cross_decomposition import PLSRegression
    >>> from auto_datafusion import vip_scores
    >>> X = np.random.RandomState(0).normal(size=(30, 4))
    >>> scores = vip_scores(PLSRegression(2).fit(X, X[:, 1]))
    >>> int(scores.argmax()), round(float(np.mean(scores**2)), 6)
    (1, 1.0)
    """
    pls = _fitted_pls(model, "vip_scores")
    weights, explained = pls.x_weights_, _explained_y(pls)
    return np.sqrt(weights.shape[0] * (weights**2 @ explained) / explained.sum())


def explained_variance(model: Any, X: Any, y: Any) -> pd.DataFrame:
    """Compute the variance of ``X`` and ``y`` explained by each latent variable.

    Parameters
    ----------
    model : Regressor, Tuner or PLSRegression
        Fitted model of partial least squares.
    X : array-like of shape (n_samples, n_features)
        **The same calibration data** given to ``fit``, before preprocessing.
    y : array-like of shape (n_samples,)
        The same calibration target.

    Returns
    -------
    pandas.DataFrame
        Percentages of the calibration set, with one row per latent variable and the
        columns ``X``, ``X_cumulative``, ``y`` and ``y_cumulative``.

    Raises
    ------
    TypeError
        If the model is not of partial least squares.
    ValueError
        If the data are not those of the calibration.

    Notes
    -----
    Total sums of squares refer to centered data, which are also scaled when ``scale=True``.
    Consequently, ``y_cumulative`` in the last row equals 100 times the calibration ``R2``.

    Examples
    --------
    >>> import numpy as np
    >>> from sklearn.cross_decomposition import PLSRegression
    >>> from auto_datafusion import explained_variance
    >>> X = np.random.RandomState(0).normal(size=(30, 3))
    >>> model = PLSRegression(3, scale=False).fit(X, X[:, 1])
    >>> explained_variance(model, X, X[:, 1])["X_cumulative"].round(6).tolist()[-1]
    100.0
    """
    pls = _fitted_pls(model, "explained_variance")
    owner = model.best_model_ if isinstance(model, Tuner) else model
    if isinstance(owner, Regressor):
        features, target = check_X_y(owner, X, y, reset=False)
        features = owner.preprocessing_.transform(features)
    else:
        features, target = np.asarray(X, dtype=float), np.asarray(y, dtype=float).ravel()
    if len(features) != len(pls.x_scores_) or not np.allclose(pls.transform(features), pls.x_scores_):
        raise ValueError(
            "explained_variance requires the same calibration data given to fit, because the percentages "
            "refer to them."
        )
    x_total = np.sum((features - features.mean(axis=0)) ** 2)
    y_total = np.sum((target - target.mean()) ** 2)
    if pls.scale:  # The scaled variables have a variance of 1, except for the constant ones.
        x_total = (len(target) - 1.0) * np.count_nonzero(np.ptp(features, axis=0) > 0)
        y_total = len(target) - 1.0
    explained_x = np.sum(pls.x_scores_**2, axis=0) * np.sum(pls.x_loadings_**2, axis=0)
    table = pd.DataFrame(
        {"X": 100 * explained_x / x_total, "y": 100 * _explained_y(pls) / y_total},
        index=pd.Index([f"LV{a + 1}" for a in range(explained_x.size)], name="component"),
    )
    table["X_cumulative"] = table["X"].cumsum()
    table["y_cumulative"] = table["y"].cumsum()
    return table[["X", "X_cumulative", "y", "y_cumulative"]]


def _fitted_pls(model: Any, function: str) -> PLSRegression:
    """Return the fitted PLSRegression that a model contains."""
    if isinstance(model, Tuner):
        check_is_fitted(model, "best_model_")
        model = model.best_model_
    kind = model.model if isinstance(model, Regressor) else model
    if not isinstance(kind, PLSRegression):
        raise TypeError(f"{function} is specific to PLSRegression, got {name_of(model)}.")
    if isinstance(model, Regressor):
        check_is_fitted(model, "estimator_")
        return model.estimator_
    check_is_fitted(model)
    return model


def _explained_y(pls: PLSRegression) -> np.ndarray:
    """Return the sum of squares of ``y`` explained by each latent variable."""
    return np.sum(pls.x_scores_**2, axis=0) * pls.y_loadings_.ravel() ** 2
