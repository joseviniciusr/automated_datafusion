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
1. Create a subclass whose constructor contains **every parameter** of the scikit-learn estimator and
   only stores the arguments, ``preprocessing`` included.
2. Declare ``parameter_kinds``, i.e. whether each hyperparameter is ``"real"``, ``"integer"``,
   ``"number"`` (an integer is a number, and a fraction is a proportion) or ``"categorical"``.
3. Declare ``main_parameters``, the hyperparameters that are always shown in the results, and
   ``technical_parameters``, those that do not change the predictions.
4. Implement ``default_space`` and ``_make_estimator``. Continuous intervals must state the number
   of ``points`` that represent them in an exhaustive search.
5. Export the class in ``models/__init__.py`` and add it to the lists of models of the tests, one of
   which compares the constructor with that of scikit-learn.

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

from .._logging import format_params, same_value
from .._validation import check_X, check_X_y
from ..preprocessing import PreprocessingChain, changed_arguments
from ..tasks import get_task_profile

__all__ = ["BaseModel", "describe_model", "reported_parameters"]


class BaseModel(BaseEstimator):
    """Abstract model made of preprocessing steps and one estimator.

    Subclasses define the constructor, :attr:`parameter_kinds`, :attr:`main_parameters`,
    :meth:`default_space` and ``_make_estimator``.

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

    #: Type of each hyperparameter: "real", "integer", "number" or "categorical". A "number" is a
    #: quantity when it is written as an integer and a proportion when it is written as a fraction.
    parameter_kinds: ClassVar[dict[str, str]] = {}

    #: Hyperparameters that are always shown in the results. The others are shown only when their
    #: values differ from the default ones.
    main_parameters: ClassVar[tuple[str, ...]] = ()

    #: Hyperparameters that do not change the predictions, only how they are computed. They are
    #: omitted from tables and messages, but stored in the metadata of the results.
    technical_parameters: ClassVar[tuple[str, ...]] = ()

    #: Whether only the hyperparameter of the default space, an integer with few values, is searched.
    #: The tuner then always tries all of its values, whatever the search strategy requested.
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
        given = (processed, target)
        if False in (getattr(self, "copy", True), getattr(self, "copy_X", True)):
            given = (processed.copy(), target.copy())  # scikit-learn overwrites what it receives.
        self.estimator_ = self._make_estimator().fit(*given)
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

    def _estimator_parameters(self) -> dict[str, Any]:
        """Return the arguments of the scikit-learn estimator, i.e. all but the preprocessing."""
        parameters = self.get_params(deep=False)
        parameters.pop("preprocessing")
        return parameters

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

    def _reported_parameters(self, inactive: Any = None) -> dict[str, Any]:
        """Return the hyperparameters that describe the model, without those that have no effect."""
        current, changed = self.get_params(deep=False), self._changed_parameters()
        useless = self._inactive_parameters(current) if inactive is None else inactive
        hidden = {*useless, *self.technical_parameters}
        return {
            name: current[name]
            for name in self.parameter_kinds
            if name not in hidden and (name in self.main_parameters or name in changed)
        }

    def _changed_parameters(self) -> dict[str, Any]:
        """Return the hyperparameters that differ from the default values of the library."""
        current = self.get_params(deep=False)
        standard = type(self)().get_params(deep=False)
        return {
            name: current[name]
            for name in self.parameter_kinds
            if not same_value(name, current[name], standard[name])
        }

    @staticmethod
    def _effective_value(name: str, value: Any, n_features: int) -> Any:
        """Return the value that has the same effect as ``value`` in data with ``n_features`` columns.

        Two values with the same result give the same model, so that comparing them is useless.
        """
        return value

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


def reported_parameters(model: Any) -> dict[str, Any]:
    """Return the hyperparameters that identify a model in tables and messages.

    Parameters
    ----------
    model : estimator
        Model of this package or of another library.

    Returns
    -------
    dict
        The main hyperparameters and those that differ from the default ones. Those without effect,
        such as ``gamma`` with the linear kernel, are omitted. For models of other libraries, only the
        ones that differ.

    Examples
    --------
    >>> from auto_datafusion import SVMRegressor
    >>> from auto_datafusion.models.base import reported_parameters
    >>> reported_parameters(SVMRegressor(kernel="linear", C=5, tol=0.01))
    {'kernel': 'linear', 'C': 5, 'epsilon': 0.1, 'tol': 0.01}
    """
    if isinstance(model, BaseModel):
        return model._reported_parameters()
    changed = changed_arguments(model)
    return {name: value for name, value in changed.items() if name != "random_state"}


def describe_model(model: Any) -> str:
    """Write a model with the hyperparameters that identify it.

    Parameters
    ----------
    model : estimator
        Model of this package or of another library.

    Returns
    -------
    str
        Text such as ``"PLSRegressor(n_components=4)"``.

    Examples
    --------
    >>> from auto_datafusion import MLRRegressor, PLSRegressor
    >>> from auto_datafusion.models.base import describe_model
    >>> describe_model(PLSRegressor(4)), describe_model(MLRRegressor())
    ('PLSRegressor(n_components=4)', 'MLRRegressor()')
    """
    return f"{type(model).__name__}({format_params(reported_parameters(model))})"
