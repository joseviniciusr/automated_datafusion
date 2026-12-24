"""Common behaviour of all models.

Purpose
-------
:class:`BaseModel` implements once everything that models have in common: validation of the
data, preprocessing, fitting, prediction and evaluation. It is an abstract class.

Position in the architecture
----------------------------
::

    X, y --> validation --> PreprocessingChain --> estimator of scikit-learn --> prediction
             (_validation)  (preprocessing)        (PLSRegression, SVR, ...)

The preprocessing steps are part of the model. Whoever clones and fits the model again, as
happens in every fold of cross-validation, also fits the preprocessing again, only with the
training samples of that fold. This prevents the held-out samples from influencing means,
scales or reference spectra.

Adding another model
--------------------
1. Create a subclass whose constructor only stores its arguments, ``preprocessing`` included.
2. Declare ``parameter_kinds``, i.e. whether each hyperparameter is ``"real"``, ``"integer"`` or
   ``"categorical"``.
3. Implement ``default_space`` and ``_make_estimator``. Continuous intervals must state the number
   of ``points`` that represent them in an exhaustive search.
4. Export the class in ``models/__init__.py`` and add it to the list of models of the tests.

The tuner, the reports and the common tests then work without modification.

Examples
--------
>>> from auto_datafusion import MeanCenter, PLSRegressor, SNV
>>> from auto_datafusion.datasets import load_recipe
>>> data = load_recipe("reference_linear")
>>> X, y = data.X["source_2"], data.y
>>> model = PLSRegressor(n_components=4, preprocessing=[SNV(), MeanCenter()])
>>> model.fit(X[:80], y[:80]).preprocessing_steps_
['SNV', 'MeanCenter']
>>> model.predict(X[80:]).shape
(40,)
"""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_is_fitted

from .._validation import check_X, check_X_y
from ..preprocessing import PreprocessingChain
from ..tasks import get_task_profile

__all__ = ["BaseModel"]


class BaseModel(BaseEstimator):
    """Abstract model made of preprocessing steps and one estimator.

    Subclasses define the constructor, :attr:`parameter_kinds`, :meth:`default_space` and
    ``_make_estimator``.

    Attributes
    ----------
    estimator_ : estimator
        Fitted scikit-learn estimator.
    preprocessing_ : PreprocessingChain
        Fitted preprocessing steps.
    preprocessing_steps_ : list of str
        Names of the steps in the order of execution.
    n_features_in_ : int
        Number of variables seen during ``fit``.
    feature_names_in_ : numpy.ndarray of str
        Names of the variables, when ``X`` is a DataFrame.

    Examples
    --------
    >>> from auto_datafusion import RFRegressor
    >>> from auto_datafusion.models import BaseModel
    >>> isinstance(RFRegressor(), BaseModel)
    True
    """

    #: Type of each hyperparameter: "real", "integer" or "categorical".
    parameter_kinds: ClassVar[dict[str, str]] = {}

    #: Whether the only hyperparameter is an integer with few values. In this case the tuner
    #: always tries all of them, whatever the search strategy requested.
    exhaustive_search_only: ClassVar[bool] = False

    #: Number of candidates of the default random search.
    default_n_iter: ClassVar[int] = 60

    def fit(self, X: Any, y: Any) -> "BaseModel":
        """Fit the preprocessing steps and the estimator to the calibration set.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Calibration data, before preprocessing.
        y : array-like of shape (n_samples,)
            Calibration target. It is never transformed.

        Returns
        -------
        BaseModel
            The fitted model.
        """
        features, target = check_X_y(self, X, y, reset=True)
        chain = PreprocessingChain(self.preprocessing)
        processed = chain.fit_transform(features, target)
        self._check_size(*processed.shape)
        self._check_variation(processed)
        self.estimator_ = self._make_estimator().fit(processed, target)
        self.preprocessing_ = chain
        self.preprocessing_steps_ = chain.names
        self._after_fit(processed, target)
        return self

    def predict(self, X: Any) -> np.ndarray:
        """Predict the target of new samples.

        The preprocessing steps are applied with the values learned from calibration.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            New data, before preprocessing.

        Returns
        -------
        numpy.ndarray of shape (n_samples,)
            Predicted values.
        """
        processed = self._process(X)  # It also verifies that the model has been fitted.
        return np.asarray(self.estimator_.predict(processed)).ravel()

    def evaluate(self, X: Any, y: Any, ddof: int = 1) -> Any:
        """Predict a set of samples and compute the figures of merit.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Data, before preprocessing.
        y : array-like of shape (n_samples,)
            Reference values.
        ddof : {1, 0}, default=1
            Delta degrees of freedom of the standard deviation used by the RPD.

        Returns
        -------
        RegressionMetrics
            Figures of merit of the set.
        """
        check_is_fitted(self, "estimator_")
        _, target = check_X_y(self, X, y, reset=False)
        return get_task_profile(self).compute_metrics(target, self.predict(X), ddof=ddof)

    @classmethod
    def default_space(cls) -> dict[str, Any]:
        """Return the default search space.

        Returns
        -------
        dict
            Mapping from hyperparameters to dimensions of :mod:`auto_datafusion.spaces`.
        """
        raise NotImplementedError

    def _make_estimator(self) -> Any:
        """Create the scikit-learn estimator from the hyperparameters."""
        raise NotImplementedError

    def _after_fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Store additional quantities of the calibration set, if the model needs any."""

    def _space_limits(self, n_samples: int, n_features: int) -> dict[str, int]:
        """Return the largest admissible value of integers limited by the size of the data."""
        return {}

    def _check_size(self, n_samples: int, n_features: int) -> None:
        """Refuse hyperparameters that the size of the data does not allow."""
        for name, limit in self._space_limits(n_samples, n_features).items():
            if getattr(self, name) > limit:
                raise ValueError(
                    f"{type(self).__name__} received {name}={getattr(self, name)}, but its maximum "
                    f"is {limit} for n_samples = {n_samples} and n_features = {n_features}."
                )

    def _check_variation(self, X: np.ndarray) -> None:
        """Refuse preprocessed data without variation, in models that cannot be fitted to them."""

    @staticmethod
    def _inactive_parameters(params: dict[str, Any]) -> tuple[str, ...]:
        """Name the hyperparameters that have no effect when combined with the others."""
        return ()

    def _check_hyperparameters(self) -> None:
        """Verify the hyperparameters with the rules of scikit-learn, without fitting."""
        try:
            estimator = self._make_estimator()
        except Exception:
            return  # The fit itself reports estimators that cannot be created.
        verify = getattr(estimator, "_validate_params", None)
        if verify is not None:
            verify()

    def _process(self, X: Any) -> np.ndarray:
        """Validate and preprocess new data."""
        check_is_fitted(self, "estimator_")
        return self.preprocessing_.transform(check_X(self, X, reset=False))
