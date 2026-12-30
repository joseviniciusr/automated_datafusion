"""What the package knows about some regressors.

Purpose
-------
Any regressor may be used, but some decisions require knowledge that the regressor itself does not
provide: which intervals are worth searching, which hyperparameters identify the model in a table and
which values the size of the data allows. A :class:`Profile` gathers this knowledge, and
:data:`PROFILES` associates it with the class of the regressor.

Everything in a profile is **optional**. A regressor without a profile runs through the same pipelines,
with two differences: the search space must be given, since there is no default one, and values that the
data do not allow are discovered only when the candidate is fitted.

Position in the architecture
----------------------------
:class:`~auto_datafusion.models.base.Regressor` consults the profile of its model and offers the
answers to the tuner, to the fusions and to the reports. Only this module mentions specific
regressors.

Reasons for the default spaces
------------------------------
**PLSRegression.** The number of latent variables is an integer with few values, so all of them are
always tried, with one complete fit for each number and fold. ``scale`` may only be fixed, because it is
a step of preprocessing. ``max_iter``, ``tol`` and ``copy`` do not change the predictions when there is a
single target.

**PCR.** The regression of the principal components, used only as the extractor of a mid-level fusion
(:class:`~auto_datafusion.fusion.extractors.PCRExtractor`), follows the same rule: the number of components is
the only hyperparameter, and all numbers from 1 to 10 are tried.

**SVR.** ``C`` and ``epsilon`` have the unit of ``y``, and ``gamma`` is the inverse of the squared unit of
``X``. An ``epsilon`` of 0.1 is negligible for a target whose standard deviation is 47 and excessive for one
whose standard deviation is 0.25. This is why the default limits are multiplied by factors computed from
the calibration data (see :mod:`auto_datafusion.spaces`). The target itself is not standardized. During
a search, ``max_iter`` is limited to 100,000, because scikit-learn sets no limit and a few unfavorable
candidates might take longer than all the others together.

**RandomForestRegressor.** The number of trees is not a hyperparameter in the usual sense: more trees
never worsen the expected error, they only take longer. It is searched only when requested. Forests are
slow, hence the default random search tries 30 candidates instead of 60.

**LinearRegression.** Ordinary least squares does not need any hyperparameter. It requires fewer
variables than samples: with more variables than that, infinitely many models describe the calibration
data perfectly, and the choice among them says nothing about new samples.

Adding a profile
----------------
A profile for another regressor is an **advanced and optional** resource::

    PROFILES[Ridge] = Profile(space={"alpha": Real(1e-3, 1e3, log=True, points=7)}, main=("alpha",))

It is valid for the current session and also applies to the subclasses of the regressor.

Examples
--------
>>> from sklearn.linear_model import Ridge
>>> from sklearn.svm import SVR
>>> from auto_datafusion.models.profiles import profile_of
>>> profile_of(SVR()).main
('kernel', 'C', 'epsilon', 'gamma', 'degree', 'coef0')
>>> profile_of(Ridge()).space
{}
"""

from __future__ import annotations

import inspect
import numbers
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.utils._param_validation import Interval, make_constraint

from ..spaces import Choice, Integer, Real
from .pcr import PCR

__all__ = [
    "NO_PROFILE",
    "PROFILES",
    "TECHNICAL",
    "Profile",
    "effective_value",
    "infer_kinds",
    "profile_of",
    "standard_values",
]

# Hyperparameters that, in any library, change only how the calculation is made.
TECHNICAL = (
    "cache_size",
    "copy",
    "copy_X",
    "n_jobs",
    "oob_score",
    "verbose",
    "verbosity",
    "warm_start",
)

# Hyperparameters without effect for each kernel of a support vector machine.
_UNUSED_BY_KERNEL = {
    "linear": ("gamma", "degree", "coef0"),
    "rbf": ("degree", "coef0"),
    "sigmoid": ("degree",),
}


# --------------------------------------------------------------------------------- rules of a profile
def _unused_by_the_kernel(params: dict[str, Any]) -> tuple[str, ...]:
    """Name the hyperparameters that the kernel does not use."""
    return _UNUSED_BY_KERNEL.get(params["kernel"], ()) if isinstance(params["kernel"], str) else ()


def _unused_with_positive_coefficients(params: dict[str, Any]) -> tuple[str, ...]:
    """Name the hyperparameter that the algorithm of non-negative coefficients does not use."""
    return ("tol",) if params["positive"] else ()


def _components(n_samples: int, n_features: int) -> dict[str, int]:
    """Centered data with ``n`` samples have at most ``n - 1`` latent variables or principal components."""
    return {"n_components": max(1, min(n_samples - 1, n_features))}


@dataclass(frozen=True)
class Profile:
    """Optional knowledge about one regressor.

    Parameters
    ----------
    space : dict, optional
        Default search space, with dimensions of :mod:`auto_datafusion.spaces`. Continuous intervals must
        state the number of ``points`` that represent them in an exhaustive search. Empty: the
        regressor is optimized only when the user gives a space.
    n_iter : int, default=60
        Number of candidates of the default random search.
    main : tuple of str, default=()
        Hyperparameters that are always shown in tables and messages. The others are shown only when
        their values differ from the default ones of the library.
    technical : tuple of str, default=()
        Hyperparameters that do not change the predictions, only how they are computed. They are
        omitted from tables and messages, but stored in the metadata of the results. Usual names, such as
        ``n_jobs`` and ``verbose``, are recognized without being listed.
    fixed : dict, optional
        Values used **only during a search**, unless the user writes others in the constructor or in the
        space.
    inactive : callable, optional
        Function that receives the hyperparameters and returns the names of those that have no effect
        when combined with the others, such as ``gamma`` with the linear kernel.
    limits : callable, optional
        Function that receives the numbers of samples and variables and returns the largest value of the
        integers that they limit.
    exhaustive : bool, default=False
        Whether ``space`` has a single integer, whose values are always all tried, whatever the search
        strategy. The order of its values is that of complexity, which allows the rule of one standard
        error.
    components : str, default="latent variables"
        What this integer counts, for the messages. The initials name the columns of the scores of a mid-level
        fusion, such as ``LV1``.
    rescales : bool, default=False
        Whether the argument ``scale=True`` of the regressor autoscales the columns.
    needs_variation : bool, default=False
        Whether the regressor cannot be fitted to constant data.
    fewer_variables : bool, default=False
        Whether the regressor requires fewer variables than samples.

    Examples
    --------
    >>> from auto_datafusion import Profile
    >>> from auto_datafusion.spaces import Real
    >>> Profile(space={"alpha": Real(0.01, 100, log=True, points=5)}, main=("alpha",)).n_iter
    60
    """

    space: dict[str, Any] = field(default_factory=dict)
    n_iter: int = 60
    main: tuple[str, ...] = ()
    technical: tuple[str, ...] = ()
    fixed: dict[str, Any] = field(default_factory=dict)
    inactive: Callable[[dict[str, Any]], tuple[str, ...]] | None = None
    limits: Callable[[int, int], dict[str, int]] | None = None
    exhaustive: bool = False
    components: str = "latent variables"
    rescales: bool = False
    needs_variation: bool = False
    fewer_variables: bool = False


#: Profile of each class of regressor. Entries may be added by the user.
PROFILES: dict[type, Profile] = {
    PLSRegression: Profile(
        space={"n_components": Integer(1, 10)},
        main=("n_components", "scale"),
        technical=("max_iter", "tol"),
        limits=_components,
        exhaustive=True,
        rescales=True,
        needs_variation=True,
    ),
    PCR: Profile(
        space={"n_components": Integer(1, 10)},
        main=("n_components",),
        limits=_components,
        exhaustive=True,
        components="principal components",
        needs_variation=True,
    ),
    SVR: Profile(
        space={
            "kernel": Choice(("rbf", "linear")),
            "C": Real(0.1, 100, log=True, scale="y_std", points=4),
            "epsilon": Real(0.01, 0.5, log=True, scale="y_std", points=3),
            "gamma": Real(0.01, 10, log=True, scale="x_gamma", unscaled=(1e-5, 1.0), points=4),
        },
        main=("kernel", "C", "epsilon", "gamma", "degree", "coef0"),
        fixed={"max_iter": 100_000},
        inactive=_unused_by_the_kernel,
    ),
    RandomForestRegressor: Profile(
        space={
            "max_features": Real(0.05, 0.5, log=True, points=4),
            "min_samples_leaf": Integer(1, 10, points=4),
            # The size of the leaves already limits the trees in an exhaustive search.
            "max_depth": Choice((None, 4, 8, 12), grid=(None,)),
        },
        n_iter=30,
        main=("n_estimators", "max_depth", "min_samples_leaf", "max_features"),
    ),
    LinearRegression: Profile(inactive=_unused_with_positive_coefficients, fewer_variables=True),
}

#: Profile of the regressors that have none.
NO_PROFILE = Profile()


def profile_of(estimator: Any) -> Profile:
    """Return the profile of a regressor.

    Parameters
    ----------
    estimator : regressor
        Object whose class, or a class from which it inherits, is searched in :data:`PROFILES`.

    Returns
    -------
    Profile
        Its profile, or :data:`NO_PROFILE`.

    Examples
    --------
    >>> from sklearn.linear_model import Ridge
    >>> from auto_datafusion.models.profiles import NO_PROFILE, profile_of
    >>> profile_of(Ridge()) is NO_PROFILE
    True
    """
    return next((PROFILES[kind] for kind in type(estimator).__mro__ if kind in PROFILES), NO_PROFILE)


# ----------------------------------------------------------------- facts obtained from the regressor
def standard_values(estimator: Any) -> dict[str, Any]:
    """Return the default values of the hyperparameters.

    Parameters
    ----------
    estimator : regressor
        Object with ``get_params``.

    Returns
    -------
    dict
        Default values of its constructor and of those of the objects that it contains, whose
        hyperparameters have names such as ``regressor__alpha``. Arguments without a default value are
        absent.

    Examples
    --------
    >>> from sklearn.compose import TransformedTargetRegressor
    >>> from sklearn.linear_model import Ridge
    >>> from auto_datafusion.models.profiles import standard_values
    >>> standard_values(TransformedTargetRegressor(Ridge(alpha=5)))["regressor__alpha"]
    1.0
    """
    values = _constructor_values(estimator)
    for name, item in estimator.get_params(deep=True).items():
        if hasattr(item, "get_params") and not isinstance(item, type):
            values |= {f"{name}__{key}": value for key, value in _constructor_values(item).items()}
    return values


def _constructor_values(estimator: Any) -> dict[str, Any]:
    """Return the default values of the arguments of a constructor."""
    try:
        return type(estimator)().get_params()
    except TypeError:  # Some arguments are mandatory.
        arguments = inspect.signature(type(estimator).__init__).parameters
        return {
            name: item.default for name, item in arguments.items() if item.default is not item.empty
        }


def infer_kinds(estimator: Any) -> dict[str, str]:
    """Deduce the type of each hyperparameter.

    Parameters
    ----------
    estimator : regressor
        Object with ``get_params``.

    Returns
    -------
    dict of str to str
        ``"real"``, ``"integer"``, ``"number"`` or ``"categorical"`` for each hyperparameter, except the
        seed. A ``"number"`` is a quantity when it is written as an integer and a proportion when it is
        written as a fraction. The main ones come first, followed by the order of the constructor.

    Notes
    -----
    The rules with which scikit-learn verifies its own arguments state the types. For other libraries,
    the type is that of the default value. If it is ``None``, nothing is known, and the interval written
    by the user determines the type.

    Examples
    --------
    >>> from sklearn.ensemble import RandomForestRegressor
    >>> from auto_datafusion.models.profiles import infer_kinds
    >>> kinds = infer_kinds(RandomForestRegressor())
    >>> kinds["n_estimators"], kinds["max_features"], kinds["criterion"], kinds["ccp_alpha"]
    ('integer', 'number', 'categorical', 'real')
    """
    current, standard = estimator.get_params(), standard_values(estimator)
    signature = [name for name in inspect.signature(type(estimator).__init__).parameters if name in current]
    names = dict.fromkeys([*profile_of(estimator).main, *signature, *current])
    return {
        name: _kind(estimator, name, current[name], standard.get(name))
        for name in names
        if name in current and name.split("__")[-1] != "random_state"
    }


def _kind(estimator: Any, name: str, current: Any, standard: Any) -> str:
    """Deduce the type of one hyperparameter."""
    *path, last = name.split("__")
    for step in path:  # The hyperparameter may belong to a model within the model.
        estimator = estimator.get_params(deep=False).get(step) if hasattr(estimator, "get_params") else None
    rules = getattr(type(estimator), "_parameter_constraints", {}).get(last, "no_validation")
    if rules != "no_validation":
        parts = [make_constraint(rule) for rule in rules]
        types = {part.type for part in parts if isinstance(part, Interval)}
        types |= {numbers.Integral} & {getattr(part, "type", None) for part in parts}
        if len(types) > 1:
            return "number"
        return {numbers.Integral: "integer"}.get(*types, "real") if types else "categorical"
    value = current if standard is None else standard
    if value is None:
        return "number"
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Number):
        return "categorical"
    return "integer" if isinstance(value, numbers.Integral) else "real"


def effective_value(name: str, value: Any, n_features: int) -> Any:
    """Return the value that has the same effect as another one in data with few columns.

    Two values with the same result give the same model, so that comparing them is useless.

    Parameters
    ----------
    name : str
        Hyperparameter. Only ``max_features`` depends on the number of columns.
    value : object
        Its value.
    n_features : int
        Number of columns that reach the regressor.

    Returns
    -------
    object
        Number of variables, by the rules of scikit-learn, or ``value`` itself.

    Examples
    --------
    >>> from auto_datafusion.models.profiles import effective_value
    >>> effective_value("max_features", 0.3, 5), effective_value("max_features", "sqrt", 9)
    (1, 3)
    """
    if name != "max_features" or (isinstance(value, int) and not isinstance(value, bool)):
        return value
    if value is None:
        return n_features
    if isinstance(value, float):
        return max(1, int(value * n_features))
    functions = {"sqrt": np.sqrt, "log2": np.log2}
    return max(1, int(functions[value](n_features))) if value in functions else value
