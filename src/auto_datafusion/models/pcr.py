"""Principal component regression, the model of :class:`~auto_datafusion.fusion.extractors.PCRExtractor`.

Purpose
-------
A principal component analysis (PCA) describes ``X`` by a few scores, without using ``y``. It cannot tell how many
of them matter to the target. :class:`PCR` adds a linear regression between the scores and ``y``, whose
cross-validation error answers this question, as in PLS::

    X (n x p) --PCA--> scores (n x k) --linear regression--> prediction of y

Position in the architecture
----------------------------
It is an ordinary regressor of scikit-learn, with ``transform``. Its default space is in
:mod:`auto_datafusion.models.profiles`. The user configures it with
:class:`~auto_datafusion.fusion.extractors.PCRExtractor` and finds it, fitted, in the results of a mid-level fusion.

Examples
--------
>>> import numpy as np
>>> from auto_datafusion.models.pcr import PCR
>>> X = np.random.RandomState(0).normal(size=(30, 4))
>>> model = PCR(2).fit(X, X[:, 0])
>>> model.transform(X).shape, model.predict(X).shape
((30, 2), (30,))
"""

from __future__ import annotations

from numbers import Integral
from typing import Any, ClassVar

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.utils._param_validation import Interval
from sklearn.utils.validation import check_is_fitted

__all__ = ["PCR"]


class PCR(RegressorMixin, BaseEstimator):
    """Fit a linear regression to the scores of a principal component analysis.

    Parameters
    ----------
    n_components : int, default=2
        Number of principal components.

    Attributes
    ----------
    pca_ : sklearn.decomposition.PCA
        Fitted analysis. ``components_`` contains the loadings, one row per component, and
        ``explained_variance_ratio_`` the proportion of the variance of ``X`` that each one describes.
    regression_ : sklearn.linear_model.LinearRegression
        Regression between the scores and the target.
    rank_ : int
        Number of components that the data really have, at most ``n_components``.

    Notes
    -----
    The complete singular value decomposition is always computed. The default algorithm of scikit-learn is random
    for more than 500 variables, so that its result would depend on a seed.

    Data with little variety, such as mixtures of 3 components without noise, have fewer components than variables.
    The following ones contain only rounding errors, which an autoscaling of the scores would turn into columns as
    large as the others. Their scores are hence exactly zero.

    Examples
    --------
    >>> import numpy as np
    >>> from auto_datafusion.models.pcr import PCR
    >>> X = np.random.RandomState(0).normal(size=(30, 4))
    >>> PCR(3).fit(X, X[:, 0]).pca_.explained_variance_ratio_.shape
    (3,)
    """

    _parameter_constraints: ClassVar[dict[str, list[Any]]] = {
        "n_components": [Interval(Integral, 1, None, closed="left")]
    }

    def __init__(self, n_components: int = 2):
        self.n_components = n_components

    def fit(self, X: Any, y: Any) -> "PCR":
        """Compute the principal components of ``X`` and the regression between their scores and ``y``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Data, which are centered here.
        y : array-like of shape (n_samples,)
            Target.

        Returns
        -------
        PCR
            The fitted object itself.
        """
        self._validate_params()
        self.pca_ = PCA(self.n_components, svd_solver="full").fit(X)
        values = self.pca_.singular_values_
        negligible = max(np.shape(X)) * np.finfo(values.dtype).eps * values[0]
        self.rank_ = max(1, int(np.count_nonzero(values > negligible)))
        self.n_features_in_ = self.pca_.n_features_in_
        self.regression_ = LinearRegression().fit(self.transform(X)[:, : self.rank_], y)
        return self

    def transform(self, X: Any) -> np.ndarray:
        """Return the scores.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Data with the same variables.

        Returns
        -------
        numpy.ndarray of shape (n_samples, n_components)
            Coordinates of the samples on the principal components.
        """
        check_is_fitted(self, "pca_")
        scores = np.array(self.pca_.transform(X))
        scores[:, self.rank_ :] = 0.0
        return scores

    def predict(self, X: Any) -> np.ndarray:
        """Predict the target.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Data with the same variables.

        Returns
        -------
        numpy.ndarray of shape (n_samples,)
            Predicted values.
        """
        check_is_fitted(self, "regression_")
        return self.regression_.predict(self.transform(X)[:, : self.rank_])
