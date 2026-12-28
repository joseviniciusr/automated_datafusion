"""Partial least squares regression.

Purpose
-------
PLS projects the predictors onto a few **latent variables** (LVs) chosen to have maximum
covariance with the target, and performs linear regression on them. It is the reference method
for spectra, whose variables are numerous and highly correlated.

Position in the architecture
----------------------------
:class:`PLSRegressor` wraps :class:`sklearn.cross_decomposition.PLSRegression`. Besides the
interface common to all models it provides the scores of the samples, which are the input of
mid-level data fusion, and two interpretation tools: VIP scores and explained variance.

Scaling
-------
The algorithm centers ``X`` and ``y`` internally, as required by the method, and returns predictions in
the original unit. By default it does not scale them: ``scale=False``, unlike scikit-learn, because
scaling is a decision about preprocessing. Use
:class:`~auto_datafusion.preprocessing.AutoScaler` in ``preprocessing`` or ``scale=True``, which give
the same predictions.

Hyperparameters
---------------
The number of latent variables is the only one that is optimized. As it assumes few integer values, the
:class:`~auto_datafusion.tuning.Tuner` always tries all of them, with one complete fit for each number
and fold. ``scale`` may only be fixed, since it is a step of preprocessing. ``max_iter``, ``tol`` and
``copy`` do not change the predictions when there is a single target.

Examples
--------
>>> from auto_datafusion import AutoScaler, PLSRegressor
>>> from auto_datafusion.datasets import load_recipe
>>> data = load_recipe("reference_linear")
>>> X, y = data.X["source_2"], data.y
>>> model = PLSRegressor(n_components=3, preprocessing=AutoScaler()).fit(X, y)
>>> model.transform(X).shape
(120, 3)
"""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
import pandas as pd
from sklearn.base import RegressorMixin, TransformerMixin
from sklearn.cross_decomposition import PLSRegression
from sklearn.utils.validation import check_is_fitted

from ..spaces import Integer
from .base import BaseModel

__all__ = ["PLSRegressor"]


class PLSRegressor(RegressorMixin, TransformerMixin, BaseModel):
    """Partial least squares regression with preprocessing.

    Parameters
    ----------
    n_components : int, default=2
        Number of latent variables.
    preprocessing : None, transformer or list of transformers, default=None
        Steps applied to ``X``. **The order of the list is the order of execution**: with
        ``[SNV(), MeanCenter()]``, SNV is applied first. The steps are learned from calibration
        and propagated to new data in the same order.
    scale : bool, default=False
        Whether to divide the variables and the target by their standard deviations before the
        calculation. The predictions are those of ``preprocessing=AutoScaler()``. scikit-learn uses
        ``True`` by default.
    max_iter : int, default=500
        Maximum number of iterations of the algorithm that finds each latent variable. A single
        iteration is executed when there is one target.
    tol : float, default=1e-6
        Tolerance of the same algorithm, without effect when there is one target.
    copy : bool, default=True
        Whether scikit-learn copies the data before the calculation. The data given to this class are
        never modified, whatever the value.

    Attributes
    ----------
    estimator_ : sklearn.cross_decomposition.PLSRegression
        Fitted estimator.
    preprocessing_ : PreprocessingChain
        Fitted preprocessing steps.
    preprocessing_steps_ : list of str
        Names of the steps in the order of execution.
    n_iter_ : int
        Largest number of iterations among the latent variables.

    Examples
    --------
    >>> from auto_datafusion import PLSRegressor
    >>> from auto_datafusion.datasets import load_recipe
    >>> data = load_recipe("reference_linear")
    >>> X, y = data.X["source_2"], data.y
    >>> model = PLSRegressor(n_components=5).fit(X[:80], y[:80])
    >>> model.evaluate(X[80:], y[80:]).n
    40
    """

    parameter_kinds: ClassVar[dict[str, str]] = {
        "n_components": "integer",
        "scale": "categorical",
        "max_iter": "integer",
        "tol": "real",
        "copy": "categorical",
    }
    main_parameters: ClassVar[tuple[str, ...]] = ("n_components",)
    technical_parameters: ClassVar[tuple[str, ...]] = ("max_iter", "tol", "copy")
    exhaustive_search_only: ClassVar[bool] = True

    def __init__(
        self,
        n_components: int = 2,
        preprocessing: Any = None,
        *,
        scale: bool = False,
        max_iter: int = 500,
        tol: float = 1e-6,
        copy: bool = True,
    ):
        self.n_components = n_components
        self.preprocessing = preprocessing
        self.scale = scale
        self.max_iter = max_iter
        self.tol = tol
        self.copy = copy

    @classmethod
    def default_space(cls) -> dict[str, Any]:
        """Return the default search space: 1 to 10 latent variables.

        Returns
        -------
        dict
            Search space. The tuner lowers the upper limit when the folds are too small.
        """
        return {"n_components": Integer(1, 10)}

    def transform(self, X: Any) -> np.ndarray:
        """Compute the scores of the samples on the latent variables.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Data, before preprocessing.

        Returns
        -------
        numpy.ndarray of shape (n_samples, n_components)
            Scores, one column per latent variable.
        """
        processed = self._process(X)  # It also verifies that the model has been fitted.
        return self.estimator_.transform(processed)

    def vip_scores(self) -> np.ndarray:
        """Compute the variable importance in projection.

        Returns
        -------
        numpy.ndarray of shape (n_features,)
            VIP score of each variable delivered by the preprocessing steps.

        Notes
        -----
        .. math::
            VIP_j = \\sqrt{p \\, \\frac{\\sum_a w_{ja}^2 \\, SS_a}{\\sum_a SS_a}}, \\qquad
            SS_a = q_a^2 \\, t_a^T t_a

        The mean of the squared scores is 1, hence variables above 1 are usually regarded as
        relevant.
        """
        check_is_fitted(self, "estimator_")
        weights = self.estimator_.x_weights_
        explained = self._explained_y()
        return np.sqrt(weights.shape[0] * (weights**2 @ explained) / explained.sum())

    def explained_variance(self) -> pd.DataFrame:
        """Compute the variance of ``X`` and ``y`` explained by each latent variable.

        Returns
        -------
        pandas.DataFrame
            Percentages of the calibration set, with one row per latent variable and the
            columns ``X``, ``X_cumulative``, ``y`` and ``y_cumulative``.

        Notes
        -----
        Total sums of squares refer to centered data, which are also scaled when ``scale=True``.
        Consequently, ``y_cumulative`` in the last row equals 100 times the calibration ``R2``.
        """
        check_is_fitted(self, "estimator_")
        scores_ss = np.sum(self.estimator_.x_scores_**2, axis=0)
        explained_x = scores_ss * np.sum(self.estimator_.x_loadings_**2, axis=0)
        table = pd.DataFrame(
            {
                "X": 100 * explained_x / self._x_total,
                "y": 100 * self._explained_y() / self._y_total,
            },
            index=pd.Index([f"LV{a + 1}" for a in range(scores_ss.size)], name="component"),
        )
        table["X_cumulative"] = table["X"].cumsum()
        table["y_cumulative"] = table["y"].cumsum()
        return table[["X", "X_cumulative", "y", "y_cumulative"]]

    def _make_estimator(self) -> PLSRegression:
        """Create the estimator."""
        return PLSRegression(**self._estimator_parameters())

    def _check_variation(self, X: np.ndarray) -> None:
        """Require at least one variable that varies, without which there are no latent variables."""
        if len(X) > 1 and not np.ptp(X, axis=0).any():
            raise ValueError(
                "PLSRegressor cannot be fitted, because X is constant: after preprocessing, each "
                "variable has the same value in all samples."
            )

    def _after_fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Store the sums of squares of the data as the algorithm sees them, and the iterations."""
        x_total, y_total = np.sum((X - X.mean(axis=0)) ** 2, axis=0), np.sum((y - y.mean()) ** 2)
        if self.scale:
            # The scaled variables have a variance of 1, except for the constant ones.
            x_total, y_total = (len(y) - 1.0) * (np.ptp(X, axis=0) > 0), len(y) - 1.0
        self._x_total = float(np.sum(x_total))
        self._y_total = float(y_total)
        self.n_iter_ = int(np.max(self.estimator_.n_iter_))

    def _space_limits(self, n_samples: int, n_features: int) -> dict[str, int]:
        """Centered data with ``n`` samples have at most ``n - 1`` latent variables."""
        return {"n_components": max(1, min(n_samples - 1, n_features))}

    def _explained_y(self) -> np.ndarray:
        """Return the sum of squares of ``y`` explained by each latent variable."""
        scores_ss = np.sum(self.estimator_.x_scores_**2, axis=0)
        return scores_ss * self.estimator_.y_loadings_.ravel() ** 2
