"""Rules that depend on the type of problem being solved.

Purpose
-------
The :class:`~auto_datafusion.tuning.Tuner` and
:func:`~auto_datafusion.results.fit_report` do not know whether they are dealing with
regression or classification. Everything that depends on it is gathered in a
:class:`TaskProfile`: how folds are built, which criteria may be optimized and which figures
of merit are reported.

Position in the architecture
----------------------------
:func:`get_task_profile` inspects the model and returns the corresponding profile. Regression
is the only task available at present. Classification will be supported by adding another
profile, without modifying the tuner.

Criteria
--------
A :class:`Criterion` is defined by the loss of each sample. Losses are added over **all** the
held-out samples and only then averaged:

* ``rmsecv = sqrt(sum_i (y_i - y_hat_i)**2 / n)``
* ``maecv = sum_i |y_i - y_hat_i| / n``

This is not the same as averaging the error of each fold. When folds have different sizes the
average of folds gives more weight to the samples of small folds and may select another
candidate. With the definition adopted here, the value that is optimized is exactly the
cross-validation error that is reported.

``R2``, ``RPD`` and ``RPIQ`` are not offered as criteria because, for a given target, they are
monotonic functions of the RMSECV and would select the same model.

Examples
--------
>>> from sklearn.svm import SVR
>>> from auto_datafusion.tasks import get_task_profile
>>> profile = get_task_profile(SVR())
>>> profile.name, sorted(profile.criteria)
('regression', ['maecv', 'rmsecv'])
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.base import is_classifier
from sklearn.model_selection import KFold

from .metrics import compute_regression_metrics

__all__ = ["Criterion", "TaskProfile", "get_task_profile", "make_folds", "resolve_seed"]

Folds = list[tuple[np.ndarray, np.ndarray]]

# What the pipelines require from a model of any library.
_REQUIRED_METHODS = ("fit", "predict", "get_params", "set_params")


@dataclass(frozen=True)
class Criterion:
    """Quantity minimized during the search for hyperparameters.

    Parameters
    ----------
    name : str
        Identifier used in the ``criterion`` argument.
    label : str
        Name displayed in messages.
    sample_loss : callable
        Function of the reference and predicted values that returns the loss of each sample.
    finalize : callable
        Function that converts the mean loss into the reported value.

    Examples
    --------
    >>> import numpy as np
    >>> from auto_datafusion.tasks import CRITERIA_REGRESSION
    >>> float(CRITERIA_REGRESSION["rmsecv"].evaluate(np.array([1.0, 2.0]), np.array([1.0, 4.0])))
    1.4142135623730951
    """

    name: str
    label: str
    sample_loss: Callable[[np.ndarray, np.ndarray], np.ndarray]
    finalize: Callable[[Any], Any]

    def evaluate(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Compute the criterion from the held-out predictions of all samples.

        Parameters
        ----------
        y_true : numpy.ndarray of shape (n_samples,)
            Reference values.
        y_pred : numpy.ndarray of shape (n_samples,)
            Held-out predictions.

        Returns
        -------
        float
            Value of the criterion.
        """
        return self.finalize(np.mean(self.sample_loss(y_true, y_pred)))


@dataclass(frozen=True)
class TaskProfile:
    """Set of rules of one type of problem.

    Parameters
    ----------
    name : str
        Name of the task.
    criteria : dict of str to Criterion
        Criteria that may be optimized. The first one is the default.
    splitter : callable
        Function of the number of folds and of the seed that returns a scikit-learn splitter.
    compute_metrics : callable
        Function of ``(y_true, y_pred, ddof)`` that returns the figures of merit.

    Examples
    --------
    >>> from auto_datafusion.tasks import REGRESSION
    >>> REGRESSION.get_criterion("rmsecv").label
    'RMSECV'
    """

    name: str
    criteria: dict[str, Criterion]
    splitter: Callable[[int, int | None], Any]
    compute_metrics: Callable[..., Any]

    def get_criterion(self, name: str) -> Criterion:
        """Return a criterion by name.

        Parameters
        ----------
        name : str
            Identifier of the criterion.

        Returns
        -------
        Criterion
            The criterion requested.

        Raises
        ------
        ValueError
            If the criterion does not exist for this task.
        """
        if name not in self.criteria:
            raise ValueError(
                f"Unknown criterion {name!r} for {self.name}. Valid criteria: "
                f"{', '.join(self.criteria)}."
            )
        return self.criteria[name]


# Named functions, instead of lambdas, allow fitted searches to be saved to disk.
def _squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Return the squared error of each sample."""
    return (y_true - y_pred) ** 2


def _absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Return the absolute error of each sample."""
    return np.abs(y_true - y_pred)


def _identity(value: Any) -> Any:
    """Return the value unchanged."""
    return value


def _shuffled_kfold(n_splits: int, seed: int | None) -> KFold:
    """Return K-fold cross-validation with shuffled samples."""
    return KFold(n_splits, shuffle=True, random_state=seed)


CRITERIA_REGRESSION = {
    "rmsecv": Criterion("rmsecv", "RMSECV", _squared_error, np.sqrt),
    "maecv": Criterion("maecv", "MAECV", _absolute_error, _identity),
}

REGRESSION = TaskProfile(
    name="regression",
    criteria=CRITERIA_REGRESSION,
    splitter=_shuffled_kfold,
    compute_metrics=compute_regression_metrics,
)


def get_task_profile(model: Any) -> TaskProfile:
    """Identify the task of a model and return its profile.

    The object is also verified, before any fit: it must be an instance of a regressor with the methods
    that the pipelines require.

    Parameters
    ----------
    model : estimator
        Regressor of any library, :class:`~auto_datafusion.models.base.Regressor` or tuner.

    Returns
    -------
    TaskProfile
        Rules of the task.

    Raises
    ------
    NotImplementedError
        If the model is a classifier; this task is not available yet.
    TypeError
        If the object cannot be used as a model.
    ValueError
        If a tuner has no model.

    Examples
    --------
    >>> from sklearn.cross_decomposition import PLSRegression
    >>> from auto_datafusion.tasks import get_task_profile
    >>> get_task_profile(PLSRegression(scale=False)).name
    'regression'
    """
    from .models.base import Regressor  # The models depend on this module.
    from .tuning import Tuner

    if isinstance(model, Tuner):
        if model.model is None:
            raise ValueError(
                "This Tuner has no model. Give one, e.g. Tuner(SVR()). A tuner without a model can only be "
                "given to a data fusion class, in the argument 'tuner'."
            )
        return get_task_profile(model.model)
    if isinstance(model, Regressor):
        _refuse_misplaced(model.model)
        model = model.model
    refuse_settings(model)
    if isinstance(model, type):
        raise TypeError(
            f"Expected a model, got the class {model.__name__}. Create an instance: {model.__name__}()."
        )
    if not (hasattr(model, "fit") or hasattr(model, "predict")):
        short = model is None or isinstance(model, str)
        given = repr(model) if short else f"an object of the type {type(model).__name__}"
        raise TypeError(f"Expected a model, such as SVR(), got {given}.")
    name = type(model).__name__
    if missing := [method for method in _REQUIRED_METHODS if not hasattr(model, method)]:
        raise TypeError(
            f"{name} cannot be used as a model, because it has no {' and no '.join(missing)}. A model needs "
            f"the methods {', '.join(_REQUIRED_METHODS)}."
        )
    if _is_classifier(model):
        raise NotImplementedError(
            f"{name} is a classifier. Only regression is available in this version of the package."
        )
    return REGRESSION


def refuse_settings(model: Any) -> None:
    """Refuse the objects that contain only settings, such as those of an extractor, in place of a model.

    Parameters
    ----------
    model : object
        Object given by the user. Only those with the text ``_refusal`` are refused.

    Returns
    -------
    None
        Nothing, if the object is not one of them.

    Raises
    ------
    TypeError
        With this text, which states where the object is used.

    Examples
    --------
    >>> from auto_datafusion import PLSExtractor
    >>> from auto_datafusion.tasks import refuse_settings
    >>> try:
    ...     refuse_settings(PLSExtractor())
    ... except TypeError as error:
    ...     print(str(error)[:31])
    PLSExtractor is not a model: it
    """
    text = getattr(type(model), "_refusal", None)
    if isinstance(text, str):
        raise TypeError(text)


def _refuse_misplaced(model: Any) -> None:
    """Explain what cannot be placed inside a :class:`~auto_datafusion.models.base.Regressor`."""
    from .models.base import Regressor
    from .tuning import Tuner

    if model is None:
        raise TypeError("Regressor received no model. Give one, e.g. Regressor(SVR(), preprocessing=[...]).")
    if isinstance(model, Regressor):
        raise TypeError(
            "Regressor received another Regressor. Give the model itself and all steps in one list: "
            f"Regressor({model.name}(), preprocessing=[...])."
        )
    if isinstance(model, Tuner):
        raise TypeError(
            "Regressor received a Tuner. Do the opposite: Tuner(Regressor(SVR(), preprocessing=[...]))."
        )
    if hasattr(type(model), "_refusal"):
        name = type(model).__name__
        raise TypeError(
            f"Regressor received {name}, which is not a model and already accepts steps. Give them to it, in "
            f"the argument 'extractor' of MidLevelFusion: {name}(preprocessing=[...])."
        )


def _is_classifier(model: Any) -> bool:
    """Tell whether a model declares that it is a classifier; models of other libraries may not."""
    try:
        return bool(is_classifier(model))
    except AttributeError:
        return False


def make_folds(
    cv: Any, X: np.ndarray, y: np.ndarray, profile: TaskProfile, random_state: int | None
) -> Folds:
    """Build the list of training and held-out positions.

    The folds are generated once and reused for all candidates, so that candidates are always
    compared on the same samples.

    Parameters
    ----------
    cv : int or splitter
        Number of folds or a scikit-learn splitter. The splitter must hold out each sample
        exactly once, which is necessary to obtain one cross-validated prediction per sample.
    X : numpy.ndarray of shape (n_samples, n_features)
        Features.
    y : numpy.ndarray of shape (n_samples,)
        Target.
    profile : TaskProfile
        Rules of the task.
    random_state : int or None
        Seed used to shuffle the samples when ``cv`` is an integer.

    Returns
    -------
    list of tuple of numpy.ndarray
        Pairs of training and held-out positions.

    Raises
    ------
    ValueError
        If the number of folds is invalid, if the splitter cannot be used with these data or if the
        held-out sets do not form a partition.
    TypeError
        If a class was given instead of an instance.

    Examples
    --------
    >>> import numpy as np
    >>> from auto_datafusion.tasks import REGRESSION, make_folds
    >>> folds = make_folds(5, np.zeros((12, 1)), np.arange(12.0), REGRESSION, random_state=0)
    >>> [test.size for _, test in folds]
    [3, 3, 2, 2, 2]
    """
    n_samples = X.shape[0]
    own_folds = (
        "To define the folds yourself, e.g. to keep the replicates of a sample together, use "
        "PredefinedSplit(numbers), with the number of the fold of each row."
    )
    if inspect.isclass(cv):
        raise TypeError(
            f"cv received the class {cv.__name__}; create an instance of it, e.g. KFold(5)."
        )
    if isinstance(cv, (int, np.integer)) and not isinstance(cv, bool):
        if not 2 <= cv <= n_samples:
            raise ValueError(
                f"cv must be between 2 and the number of samples, got cv={cv} with "
                f"n_samples = {n_samples}."
            )
        cv = profile.splitter(int(cv), random_state)
    message = "cv must be an integer or a scikit-learn splitter, got"
    if cv is None or isinstance(cv, (str, bool, float)):
        raise ValueError(f"{message} {cv!r}.")
    if not hasattr(cv, "split"):
        raise ValueError(f"{message} an object of the type {type(cv).__name__}. {own_folds}")
    try:
        folds = [(np.asarray(train), np.asarray(test)) for train, test in cv.split(X, y)]
    except (ValueError, TypeError) as error:  # E.g. splitters that require groups or classes.
        raise ValueError(f"{type(cv).__name__} cannot be used here: {error} {own_folds}") from error
    if len(folds) < 2:
        raise ValueError(
            f"cv must create at least 2 folds, got {type(cv).__name__} with {len(folds)}."
        )
    held_out = np.concatenate([test for _, test in folds])
    if not np.array_equal(np.sort(held_out), np.arange(n_samples)):
        raise ValueError(
            f"{type(cv).__name__} does not hold out each sample exactly once. Use an integer, "
            "KFold, PredefinedSplit or LeaveOneOut."
        )
    return folds


def resolve_seed(random_state: Any) -> int:
    """Return the seed given by the user, or draw one.

    A concrete seed is always used, so that the folds, the search, the held-out predictions and the
    final model are consistent with one another and may be reproduced later.

    Parameters
    ----------
    random_state : int or None
        Seed given by the user.

    Returns
    -------
    int
        Seed to be used.

    Raises
    ------
    ValueError
        If the value is neither an integer nor ``None``.

    Examples
    --------
    >>> from auto_datafusion.tasks import resolve_seed
    >>> resolve_seed(7)
    7
    """
    if random_state is None:
        return int(np.random.randint(2**31 - 1))
    if isinstance(random_state, bool) or not isinstance(random_state, (int, np.integer)):
        raise ValueError(f"random_state must be an integer or None, got {random_state!r}.")
    return int(random_state)
