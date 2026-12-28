"""The generic model: preprocessing steps followed by any regressor.

Purpose
-------
:class:`Regressor` gives any regressor what the pipelines of the package require: validation of the
data, preprocessing learned from calibration, prediction and evaluation. The regressor itself is not
modified, and its default values are those of its own library.

Position in the architecture
----------------------------
::

    X, y --> validation --> PreprocessingChain --> regressor --> prediction
             (_validation)  (preprocessing)        (PLSRegression, SVR, ...)

The preprocessing steps are part of the model. Whoever clones and fits the model again, as
happens in every fold of cross-validation, also fits the preprocessing again, only with the
training samples of that fold. This prevents the held-out samples from influencing means,
scales or reference spectra.

Which regressors are accepted
-----------------------------
Those with the four methods below, whatever the library:

=================================  ===============================================================
Method                             Purpose
=================================  ===============================================================
``fit(X, y)``                      train
``predict(X)``                     return one value per sample
``get_params`` / ``set_params``    copy the model and change its hyperparameters
``transform(X)``, optional         provide scores, to be used as the extractor of mid-level fusion
=================================  ===============================================================

Model without preprocessing
---------------------------
Wherever a model is expected, a regressor may be given directly. ``Tuner(SVR())`` and
``Tuner(Regressor(SVR()))`` are the same. :class:`Regressor` is necessary only to state preprocessing
steps.

Examples
--------
>>> from sklearn.cross_decomposition import PLSRegression
>>> from auto_datafusion import MeanCenter, Regressor, SNV
>>> from auto_datafusion.datasets import load_recipe
>>> data = load_recipe("reference_linear")
>>> X, y = data.X["source_2"], data.y
>>> model = Regressor(PLSRegression(n_components=4, scale=False), [SNV(), MeanCenter()])
>>> model.fit(X[:80], y[:80]).preprocessing_steps_
['SNV', 'MeanCenter']
>>> model.predict(X[80:]).shape
(40,)
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.utils import TransformerTags
from sklearn.utils.metaestimators import available_if
from sklearn.utils.validation import check_is_fitted

from .._logging import format_params, same_value
from .._validation import check_X, check_X_y
from ..preprocessing import PreprocessingChain, changed_arguments
from ..tasks import get_task_profile
from .profiles import (
    TECHNICAL,
    Profile,
    effective_value,
    infer_kinds,
    profile_of,
    standard_values,
)

__all__ = ["Regressor", "as_model", "as_models", "describe_model", "name_of", "reported_parameters"]


def _provides_scores(model: "Regressor") -> bool:
    """Tell whether the regressor computes scores of the samples."""
    return hasattr(model.model, "transform")


class Regressor(RegressorMixin, BaseEstimator):
    """Preprocessing steps followed by any regressor.

    Parameters
    ----------
    model : regressor
        **Instance** of a regressor with ``fit``, ``predict``, ``get_params`` and ``set_params``, such as
        ``SVR(C=10)``. It is not modified. Its hyperparameters, including the default values, are those of
        its own library.
    preprocessing : None, transformer or list of transformers, default=None
        Steps applied to ``X``. **The order of the list is the order of execution**: with
        ``[SNV(), MeanCenter()]``, SNV is applied first. The steps are learned from calibration
        and propagated to new data in the same order.

    Attributes
    ----------
    estimator_ : regressor
        Fitted copy of ``model``.
    preprocessing_ : PreprocessingChain
        Fitted preprocessing steps.
    preprocessing_steps_ : list of str
        Names of the steps in the order of execution.
    n_features_in_ : int
        Number of variables seen during ``fit``.
    feature_names_in_ : numpy.ndarray of str
        Names of the variables, when ``X`` is a DataFrame.

    Notes
    -----
    The hyperparameters of the regressor are read and changed directly by their names: ``model.C`` and
    ``model.set_params(C=10)``. The names of scikit-learn for nested objects, such as ``model__C``, are
    also valid.

    If the regressor provides ``transform``, so does this class.

    Examples
    --------
    >>> from sklearn.svm import SVR
    >>> from auto_datafusion import AutoScaler, Regressor
    >>> from auto_datafusion.datasets import load_recipe
    >>> data = load_recipe("reference_linear")
    >>> X, y = data.X["source_2"], data.y
    >>> model = Regressor(SVR(C=10), AutoScaler()).fit(X[:80], y[:80])
    >>> model.C, model.evaluate(X[80:], y[80:]).n
    (10, 40)
    """

    def __init__(self, model: Any, preprocessing: Any = None):
        self.model = model
        self.preprocessing = preprocessing

    # ------------------------------------------------------------------------------------- training
    def fit(self, X: Any, y: Any) -> "Regressor":
        """Fit the preprocessing steps and the regressor to the calibration set.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Calibration data, before preprocessing.
        y : array-like of shape (n_samples,)
            Calibration target. It is never transformed.

        Returns
        -------
        Regressor
            The fitted model.
        """
        get_task_profile(self)
        features, target = check_X_y(self, X, y, reset=True)
        chain = PreprocessingChain(self.preprocessing)
        processed = chain.fit_transform(features, target)
        self._check_size(*processed.shape)
        self._check_variation(processed)
        given = (processed, target)
        if any(self.hyperparameters().get(name) is False for name in ("copy", "copy_X")):
            given = (processed.copy(), target.copy())  # scikit-learn overwrites what it receives.
        self.estimator_ = clone(self.model).fit(*given)
        self.preprocessing_ = chain
        self.preprocessing_steps_ = chain.names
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

        Raises
        ------
        ValueError
            If the regressor does not return one finite value per sample.
        """
        processed = self._process(X)  # It also verifies that the model has been fitted.
        values = np.asarray(self.estimator_.predict(processed))
        if values.size != len(processed):
            raise ValueError(
                f"{self.name} returned predictions of shape {values.shape} for {len(processed)} samples. "
                "One value per sample is required."
            )
        invalid = np.count_nonzero(~np.isfinite(values.astype(float)))
        if invalid:
            raise ValueError(
                f"{self.name} predicted missing or infinite values for {invalid} of {len(processed)} "
                "samples. Review its hyperparameters and the scale of the data."
            )
        return values.ravel()

    @available_if(_provides_scores)
    def transform(self, X: Any) -> np.ndarray:
        """Compute the scores of the samples, if the regressor provides them.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Data, before preprocessing.

        Returns
        -------
        numpy.ndarray of shape (n_samples, n_components)
            Scores, one column per component.
        """
        processed = self._process(X)  # It also verifies that the model has been fitted.
        return np.asarray(self.estimator_.transform(processed))

    @available_if(_provides_scores)
    def fit_transform(self, X: Any, y: Any) -> np.ndarray:
        """Fit the model and compute the scores of the same samples.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Calibration data, before preprocessing.
        y : array-like of shape (n_samples,)
            Calibration target.

        Returns
        -------
        numpy.ndarray of shape (n_samples, n_components)
            Scores, one column per component.
        """
        return self.fit(X, y).transform(X)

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

    # ------------------------------------------------------------------------------ hyperparameters
    def hyperparameters(self) -> dict[str, Any]:
        """Return the hyperparameters of the regressor, without the preprocessing.

        Returns
        -------
        dict
            All values, including those of models within the model, such as ``regressor__alpha``.
        """
        return self.model.get_params()

    def default_space(self) -> dict[str, Any]:
        """Return the default search space.

        Returns
        -------
        dict
            Mapping from hyperparameters to dimensions of :mod:`auto_datafusion.spaces`; empty for a
            regressor without a profile. To change one item and keep the others, use
            ``{**Regressor(SVR()).default_space(), "kernel": "rbf"}``.
        """
        return dict(self.profile.space)

    def set_params(self, **params: Any) -> "Regressor":
        """Change the preprocessing or, by their names, the hyperparameters of the regressor.

        Parameters
        ----------
        **params : dict
            ``model``, ``preprocessing`` or names of hyperparameters, such as ``C`` or ``model__C``.

        Returns
        -------
        Regressor
            The same object.
        """
        inner = self.model.get_params() if "model" not in params and hasattr(self.model, "get_params") else {}
        own = {
            name: value
            for name, value in params.items()
            if name in ("model", "preprocessing")
            or name.startswith("preprocessing__")
            or (name.startswith("model__") and name not in inner)
        }
        if len(own) < len(params):
            self.model.set_params(**{name: params[name] for name in params if name not in own})
        return super().set_params(**own)

    @property
    def name(self) -> str:
        """Name of the class of the regressor, which identifies it in tables and in the space."""
        return type(self.model).__name__

    @property
    def profile(self) -> Profile:
        """Optional knowledge about the regressor."""
        return profile_of(self.model)

    @property
    def parameter_kinds(self) -> dict[str, str]:
        """Type of each hyperparameter: ``"real"``, ``"integer"``, ``"number"`` or ``"categorical"``."""
        return infer_kinds(self.model)

    @property
    def main_parameters(self) -> tuple[str, ...]:
        """Hyperparameters that are always shown in the results."""
        return self.profile.main

    @property
    def technical_parameters(self) -> tuple[str, ...]:
        """Hyperparameters that do not change the predictions, only how they are computed."""
        names = {*TECHNICAL, *self.profile.technical}
        return tuple(name for name in self.hyperparameters() if name.split("__")[-1] in names)

    @property
    def exhaustive_search_only(self) -> bool:
        """Whether all values of the only hyperparameter of the default space are always tried."""
        return self.profile.exhaustive

    @property
    def default_n_iter(self) -> int:
        """Number of candidates of the default random search."""
        return self.profile.n_iter

    def __getattr__(self, name: str) -> Any:
        """Give access to the hyperparameters of the regressor and to its number of iterations."""
        model = self.__dict__.get("model")
        if not name.startswith("_") and hasattr(model, "get_params") and not isinstance(model, type):
            values = model.get_params(deep=False)
            if name in values:
                return values[name]
        if name == "n_iter_" and "estimator_" in self.__dict__:
            return int(np.max(self.estimator_.n_iter_))
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def __sklearn_tags__(self) -> Any:
        """Present the model as a transformer as well, if the regressor provides scores."""
        tags = super().__sklearn_tags__()
        if _provides_scores(self):
            tags.transformer_tags = TransformerTags()
        return tags

    # ------------------------------------------------------------------------- used by the pipelines
    def _set_seed(self, seed: int) -> None:
        """Give a seed to each part of the regressor that needs one and has none."""
        missing = [
            name
            for name, value in self.hyperparameters().items()
            if name.split("__")[-1] == "random_state" and value is None
        ]
        self.set_params(**dict.fromkeys(missing, seed))

    def _standard_values(self) -> dict[str, Any]:
        """Return the default values of the hyperparameters."""
        return standard_values(self.model)

    def _changed_parameters(self) -> dict[str, Any]:
        """Return the hyperparameters that differ from the default values of the library."""
        current, standard = self.hyperparameters(), self._standard_values()
        return {
            name: current[name]
            for name in self.parameter_kinds
            if name not in standard or not same_value(name, current[name], standard[name])
        }

    def _inactive_parameters(self, params: Mapping[str, Any]) -> tuple[str, ...]:
        """Name the hyperparameters that have no effect when combined with the others."""
        rule = self.profile.inactive
        return () if rule is None else tuple(rule({**self.hyperparameters(), **params}))

    def _reported_parameters(self, inactive: Any = None) -> dict[str, Any]:
        """Return the hyperparameters that describe the model, without those that have no effect."""
        current, changed = self.hyperparameters(), self._changed_parameters()
        useless = self._inactive_parameters(current) if inactive is None else inactive
        hidden = {*useless, *self.technical_parameters}
        # A model within the model is already described with its own hyperparameters.
        described = tuple(f"{name}__" for name, value in changed.items() if hasattr(value, "get_params"))
        return {
            name: current[name]
            for name in self.parameter_kinds
            if name not in hidden
            and (name in self.main_parameters or name in changed)
            and not name.startswith(described)
            and not _is_composition(current[name])
        }

    def _space_limits(self, n_samples: int, n_features: int) -> dict[str, int]:
        """Return the largest admissible value of integers limited by the size of the data."""
        rule = self.profile.limits
        return {} if rule is None else rule(n_samples, n_features)

    @staticmethod
    def _effective_value(name: str, value: Any, n_features: int) -> Any:
        """Return the value that has the same effect as ``value`` in data with ``n_features`` columns."""
        return effective_value(name, value, n_features)

    def _check_size(self, n_samples: int, n_features: int) -> None:
        """Refuse sizes of the data that the regressor or its hyperparameters do not allow."""
        if self.profile.fewer_variables and n_features >= n_samples:
            raise ValueError(
                f"{self.name} requires fewer variables than samples, got n_samples = {n_samples} and "
                f"n_features = {n_features}. Use PLSRegression for data with many variables."
            )
        current = self.hyperparameters()
        for name, limit in self._space_limits(n_samples, n_features).items():
            if current[name] > limit:
                raise ValueError(
                    f"{self.name} received {name}={current[name]}, but its maximum is {limit} for "
                    f"n_samples = {n_samples} and n_features = {n_features}."
                )

    def _check_variation(self, X: np.ndarray) -> None:
        """Refuse preprocessed data without variation, in models that cannot be fitted to them."""
        if self.profile.needs_variation and len(X) > 1 and not np.ptp(X, axis=0).any():
            raise ValueError(
                f"{self.name} cannot be fitted, because X is constant: after preprocessing, each "
                "variable has the same value in all samples."
            )

    def _check_hyperparameters(self) -> None:
        """Verify the hyperparameters with the rules of scikit-learn, without fitting."""
        for item in (self.model, *self.hyperparameters().values()):
            if hasattr(item, "_validate_params") and hasattr(item, "_parameter_constraints"):
                item._validate_params()

    def _refuse_name(self, name: str) -> None:
        """Raise the error of the library about a hyperparameter that does not exist."""
        clone(self.model).set_params(**{name: None})

    def _process(self, X: Any) -> np.ndarray:
        """Validate and preprocess new data."""
        check_is_fitted(self, "estimator_")
        return self.preprocessing_.transform(check_X(self, X, reset=False))


def _is_composition(value: Any) -> bool:
    """Recognize lists such as ``steps`` of a Pipeline, whose items are also hyperparameters."""
    return (
        isinstance(value, (list, tuple))
        and len(value) > 0
        and all(isinstance(item, tuple) and len(item) > 1 and hasattr(item[1], "get_params") for item in value)
    )


# ---------------------------------------------------------------------------------------- conversion
def as_model(value: Any) -> Any:
    """Convert a regressor of any library to a :class:`Regressor`.

    Parameters
    ----------
    value : object
        Model given by the user.

    Returns
    -------
    object
        ``Regressor(value)`` for a regressor. Anything else, such as ``None``, a tuner or a mistake of the
        user, is returned as it is, to be explained by the subsequent verifications.

    Examples
    --------
    >>> from sklearn.svm import SVR
    >>> from auto_datafusion.models.base import as_model
    >>> as_model(SVR(C=5))
    Regressor(model=SVR(C=5))
    """
    from ..tuning import Tuner  # The tuner itself depends on this module.

    is_estimator = hasattr(value, "fit") or hasattr(value, "predict")
    if not is_estimator or isinstance(value, (type, Regressor, Tuner)):
        return value
    return Regressor(value)


def as_models(value: Any) -> Any:
    """Convert a model, or each model of a dictionary or list, with :func:`as_model`.

    Parameters
    ----------
    value : object
        Argument given by the user.

    Returns
    -------
    object
        Argument of the same type, whose original is not modified.

    Examples
    --------
    >>> from sklearn.svm import SVR
    >>> from auto_datafusion.models.base import as_models
    >>> as_models({"nir": SVR()})
    {'nir': Regressor(model=SVR())}
    """
    if isinstance(value, Mapping):
        return {name: as_model(item) for name, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [as_model(item) for item in value]
    return as_model(value)


# --------------------------------------------------------------------------------------- description
def name_of(model: Any) -> str:
    """Return the name that identifies a model in tables, messages and spaces.

    Parameters
    ----------
    model : estimator
        A :class:`Regressor` or an object of any library.

    Returns
    -------
    str
        Name of the class of the regressor.

    Examples
    --------
    >>> from sklearn.svm import SVR
    >>> from auto_datafusion import Regressor
    >>> from auto_datafusion.models.base import name_of
    >>> name_of(Regressor(SVR())), name_of(SVR())
    ('SVR', 'SVR')
    """
    return model.name if isinstance(model, Regressor) else type(model).__name__


def reported_parameters(model: Any) -> dict[str, Any]:
    """Return the hyperparameters that identify a model in tables and messages.

    Parameters
    ----------
    model : estimator
        A :class:`Regressor` or an object of any library.

    Returns
    -------
    dict
        The main hyperparameters and those that differ from the default ones. Those without effect,
        such as ``gamma`` with the linear kernel, are omitted.

    Examples
    --------
    >>> from sklearn.svm import SVR
    >>> from auto_datafusion.models.base import reported_parameters
    >>> reported_parameters(SVR(kernel="linear", C=5, tol=0.01))
    {'kernel': 'linear', 'C': 5, 'epsilon': 0.1, 'tol': 0.01}
    """
    model = as_model(model)
    if isinstance(model, Regressor):
        return model._reported_parameters()
    changed = changed_arguments(model)
    return {name: value for name, value in changed.items() if name != "random_state"}


def describe_model(model: Any) -> str:
    """Write a model with the hyperparameters that identify it.

    Parameters
    ----------
    model : estimator
        A :class:`Regressor` or an object of any library.

    Returns
    -------
    str
        Text such as ``"PLSRegression(n_components=4, scale=False)"``.

    Examples
    --------
    >>> from sklearn.cross_decomposition import PLSRegression
    >>> from sklearn.linear_model import LinearRegression
    >>> from auto_datafusion.models.base import describe_model
    >>> describe_model(PLSRegression(4, scale=False)), describe_model(LinearRegression())
    ('PLSRegression(n_components=4, scale=False)', 'LinearRegression()')
    """
    return f"{name_of(model)}({format_params(reported_parameters(model))})"
