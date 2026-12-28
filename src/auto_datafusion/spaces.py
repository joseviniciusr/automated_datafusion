"""Search spaces of hyperparameters.

Purpose
-------
A search space states which values of each hyperparameter may be tried. This module defines a
neutral description of these values, reads the compact notation used in the ``space`` argument
of the :class:`~auto_datafusion.tuning.Tuner`, and translates the result into the objects
required by each search strategy. Every default space is therefore declared only once.

Position in the architecture
----------------------------
Profiles of models (:mod:`auto_datafusion.models.profiles`) declare the default spaces with
:class:`Real`, :class:`Integer` and :class:`Choice`.
:func:`resolve_space` chooses between them and the values given by the user, and the strategies of
:mod:`auto_datafusion.search` convert each dimension to their own format.

What is optimized
-----------------
**The tuner states whether a model is optimized; the space states what is optimized in it.**

====================================  ============================  ================================
Value of ``space``                    Optimized                     Other hyperparameters
====================================  ============================  ================================
not given                             the default intervals         value of the model
``{"epsilon": (0.01, 1, "log")}``     ``epsilon`` only              value of the model
``{"epsilon": (...), "C": 10}``       ``epsilon`` only              ``C=10``; the rest, value of the
                                                                    model
====================================  ============================  ================================

The *value of the model* is the one given to its constructor or, in its absence, the default value of
the library. To change one item and keep the default intervals of the others, start from them::

    space={**Regressor(SVR()).default_space(), "kernel": "rbf"}

Only ``PLSRegression``, ``SVR`` and ``RandomForestRegressor`` have default intervals. For any other model,
``space`` must be given.

Limit of iterations of support vector machines
----------------------------------------------
``SVR`` has no limit of iterations by default, and a single unfavorable candidate might take longer than
all the others together. **During a search**, ``max_iter=100000`` is therefore used, unless the user wrote
another value in the constructor or in ``space``. As ``SVR(max_iter=-1)`` cannot be distinguished from
``SVR()``, the limit is removed with ``"max_iter": -1`` in ``space``.

Hyperparameters without effect are never searched: ``gamma`` is left out when the kernel is fixed as
linear.

Notation accepted in ``space``
------------------------------
==============================  ==========================================================
Value                           Meaning
==============================  ==========================================================
``(0.1, 100, "log")``           interval sampled uniformly on a logarithmic scale
``(2, 10)``                     interval, limits included
``["rbf", "linear"]``           list of options
``0.1``, ``"rbf"``, ``None``    fixed value
SciPy distribution              accepted by ``RandomSearch`` only
``sklearn_genetic.space``       accepted by ``GeneticSearch`` only
==============================  ==========================================================

Every hyperparameter of the model may be part of ``space``, except ``random_state``. Those of a model within
the model have names such as ``regressor__alpha``. Names and values are verified by scikit-learn itself,
before any model is fitted.

Whether an interval is continuous or integer depends on the **parameter**, not on how the
limits were typed: ``"C": (1, 100)`` is continuous although both limits are integers.

The exceptions are the parameters that scikit-learn interprets as a number when they are integers and
as a fraction when they are decimals: ``max_features``, ``max_samples``, ``min_samples_leaf`` and
``min_samples_split`` of random forests. The same rule applies to their intervals:

==============================  ==========================================================
Interval                        Values
==============================  ==========================================================
``(1, 5)``                      the numbers 1, 2, 3, 4 and 5
``(0.05, 0.5)``, ``(0.5, 1)``   fractions; a single decimal limit is enough
``(0, 1)``                      fractions, since 0 is not a valid number for them
==============================  ==========================================================

``PLSRegression`` optimizes only the number of latent variables. Its other parameters accept a single
value in ``space``.

Default ranges proportional to the data
---------------------------------------
Three hyperparameters of support vector machines are expressed in the units of the data, so
that no fixed interval suits all cases:

* ``C`` and ``epsilon`` follow the unit of ``y``. Their default limits are multiplied by the
  standard deviation of the calibration target (``ddof=1``);
* ``gamma`` follows the unit of ``X``. Its default limits are multiplied by ``1 / (p Var(X))``,
  where ``p`` is the number of variables and ``X`` has already been preprocessed. This is the
  value that scikit-learn calls ``"scale"``.

The data themselves are not modified: only the limits are. The effect on the model is the same
as that of standardizing the target. The intervals copied from ``default_space()`` are multiplied as
well. Limits typed by the user never are, and ``scale_space_to_data=False`` disables the mechanism.

Points of the exhaustive search
-------------------------------
A continuous interval has infinitely many values, hence :class:`~auto_datafusion.search.GridSearch`
needs a rule to select some of them. Every default dimension states how many **points** represent
it. They are equally spaced, on a logarithmic scale for logarithmic intervals, and include both
limits. As they are taken from the same intervals that the other strategies explore, the three
strategies search the same region.

==============================  ==========================================================
Value of the hyperparameter     Values tried by ``GridSearch``
==============================  ==========================================================
default interval                its points
list                            exactly the values listed
interval of a continuous        points inside the interval given, as many as in the
parameter                       default interval of that parameter
interval of an integer          all integers of the interval
parameter
==============================  ==========================================================

A continuous parameter without a default interval, such as ``tol``, has no number of points. Its
values must be listed.

Examples
--------
>>> from sklearn.svm import SVR
>>> from auto_datafusion import Regressor
>>> from auto_datafusion.spaces import resolve_space
>>> space = {**Regressor(SVR()).default_space(), "C": (1, 50), "kernel": "rbf"}
>>> resolved = resolve_space(Regressor(SVR()), space, {"y_std": 2.0, "x_gamma": 1.0})
>>> resolved.dimensions["C"]
Real(low=1.0, high=50.0, log=False)
>>> resolved.dimensions["epsilon"]
Real(low=0.02, high=1.0, log=True)
>>> resolved.fixed
{'kernel': 'rbf', 'max_iter': 100000}
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from itertools import product
from typing import Any

import numpy as np
from scipy import stats
from sklearn.base import clone
from sklearn_genetic import space as genetic_space

from ._logging import format_params

__all__ = [
    "Real",
    "Integer",
    "Choice",
    "External",
    "ResolvedSpace",
    "resolve_space",
    "kept_values",
    "describe_use",
    "to_notation",
    "ineffective_names",
    "deciding_options",
    "unit_dependent_values",
    "probe_values",
]

# Hyperparameters that only state when the calculation ends, which are not examples of what to optimize.
_RULES_OF_THE_SOLVER = ("max_iter", "tol")

# Parameters of the models that are not hyperparameters.
_NOT_SEARCHABLE = {
    "preprocessing": "searching for preprocessing steps is not supported in this version",
    "random_state": "a seed is not a hyperparameter; set it in the model or in the Tuner",
}


@dataclass(frozen=True)
class Real:
    """Continuous interval.

    Parameters
    ----------
    low, high : float
        Limits of the interval.
    log : bool, default=False
        Whether values are drawn uniformly on a logarithmic scale.
    scale : {None, "y_std", "x_gamma"}, default=None
        Factor computed from the calibration data by which the limits are multiplied.
    unscaled : tuple of float, optional
        Limits used when scaling is disabled. By default, ``(low, high)``.
    points : int, optional
        Number of values, both limits included, that represent the interval in an exhaustive
        search. Without it, the interval cannot be enumerated.

    Examples
    --------
    >>> from auto_datafusion.spaces import Real
    >>> interval = Real(0.1, 100, log=True, scale="y_std", points=4).resolve({"y_std": 10.0})
    >>> interval
    Real(low=1.0, high=1000.0, log=True)
    >>> interval.to_list()
    [1.0, 10.0, 100.0, 1000.0]
    """

    low: float
    high: float
    log: bool = False
    scale: str | None = field(default=None, repr=False)
    unscaled: tuple[float, float] | None = field(default=None, repr=False)
    points: int | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Validate the limits."""
        if not (np.isfinite(self.low) and np.isfinite(self.high) and self.low < self.high):
            raise ValueError(
                f"The lower limit must be smaller than the upper limit, got ({self.low}, {self.high})."
            )
        if self.log and self.low <= 0:
            raise ValueError(f"A logarithmic interval requires positive limits, got {self.low}.")

    def resolve(self, factors: Mapping[str, float] | None) -> "Real":
        """Return the interval with the factor of the data applied.

        Parameters
        ----------
        factors : mapping of str to float or None
            Factors computed from the calibration data; ``None`` disables scaling.

        Returns
        -------
        Real
            Interval that no longer depends on the data.
        """
        if self.scale is None:
            return self
        if factors is None:
            low, high = self.unscaled or (self.low, self.high)
            return Real(low, high, self.log, points=self.points)
        factor = factors[self.scale]
        return Real(self.low * factor, self.high * factor, self.log, points=self.points)

    def to_scipy(self) -> Any:
        """Return the equivalent SciPy distribution.

        Returns
        -------
        scipy.stats distribution
            Frozen distribution.
        """
        if self.log:
            return stats.loguniform(self.low, self.high)
        return stats.uniform(self.low, self.high - self.low)

    def to_genetic(self) -> Any:
        """Return the equivalent dimension of sklearn-genetic-opt.

        Returns
        -------
        sklearn_genetic.space.Continuous
            Dimension of the genetic search.
        """
        distribution = "log-uniform" if self.log else "uniform"
        return genetic_space.Continuous(self.low, self.high, distribution=distribution)

    def to_list(self) -> list[Any]:
        """Return the points that represent the interval in an exhaustive search.

        Returns
        -------
        list of float
            Equally spaced values, on a logarithmic scale if ``log`` is true, both limits
            included.

        Raises
        ------
        ValueError
            If the number of points is unknown, since a continuous interval has infinitely many
            values.
        """
        if self.points is None:
            raise ValueError(
                "it is a continuous interval without a default number of points, which GridSearch "
                "cannot enumerate. Give a list of values, e.g. [0.1, 1, 10], or use RandomSearch "
                "or GeneticSearch"
            )
        return _spaced(self.low, self.high, self.points, self.log)


@dataclass(frozen=True)
class Integer:
    """Interval of integers, limits included.

    Parameters
    ----------
    low, high : int
        Limits of the interval.
    points : int, optional
        Number of values, both limits included, that represent the interval in an exhaustive
        search. They are spaced on a logarithmic scale and rounded. By default, all integers are
        tried.

    Examples
    --------
    >>> from auto_datafusion.spaces import Integer
    >>> Integer(1, 4).to_list()
    [1, 2, 3, 4]
    >>> Integer(1, 10, points=4).to_list()
    [1, 2, 5, 10]
    """

    low: int
    high: int
    points: int | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Validate the limits."""
        if self.low > self.high:
            raise ValueError(
                "The lower limit must not exceed the upper limit, got "
                f"({self.low}, {self.high})."
            )

    def resolve(self, factors: Mapping[str, float] | None) -> "Integer":
        """Return the interval itself, which never depends on the data.

        Parameters
        ----------
        factors : mapping or None
            Ignored.

        Returns
        -------
        Integer
            The same object.
        """
        return self

    def to_scipy(self) -> Any:
        """Return the equivalent SciPy distribution.

        Returns
        -------
        scipy.stats distribution
            Frozen distribution.
        """
        return stats.randint(self.low, self.high + 1)

    def to_genetic(self) -> Any:
        """Return the equivalent dimension of sklearn-genetic-opt.

        Returns
        -------
        sklearn_genetic.space.Integer
            Dimension of the genetic search.
        """
        return genetic_space.Integer(self.low, self.high)

    def to_list(self) -> list[int]:
        """Enumerate the interval, or the points that represent it.

        Returns
        -------
        list of int
            All values, or the rounded points when ``points`` was given.
        """
        if self.points is None:
            return list(range(self.low, self.high + 1))
        values = _spaced(self.low, self.high, self.points, self.low > 0)
        return sorted({round(value) for value in values})


@dataclass(frozen=True)
class Choice:
    """Unordered set of options.

    Parameters
    ----------
    options : tuple
        Values that may be tried.
    grid : tuple, optional
        Subset of the options tried by an exhaustive search. By default, all of them.

    Examples
    --------
    >>> from auto_datafusion.spaces import Choice
    >>> Choice(("rbf", "linear")).to_list()
    ['rbf', 'linear']
    """

    options: tuple[Any, ...]
    grid: tuple[Any, ...] | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Refuse an empty set."""
        if not self.options:
            raise ValueError("The list of options is empty.")

    def resolve(self, factors: Mapping[str, float] | None) -> "Choice":
        """Return the options themselves, which never depend on the data.

        Parameters
        ----------
        factors : mapping or None
            Ignored.

        Returns
        -------
        Choice
            The same object.
        """
        return self

    def to_scipy(self) -> list[Any]:
        """Return the options as a list, sampled uniformly by scikit-learn.

        Returns
        -------
        list
            The options.
        """
        return list(self.options)

    def to_genetic(self) -> Any:
        """Return the equivalent dimension of sklearn-genetic-opt.

        Returns
        -------
        sklearn_genetic.space.Categorical
            Dimension of the genetic search.
        """
        return genetic_space.Categorical(list(self.options))

    def to_list(self) -> list[Any]:
        """Enumerate the options of an exhaustive search.

        Returns
        -------
        list
            All options, or the subset given in ``grid``.
        """
        return list(self.options if self.grid is None else self.grid)


@dataclass(frozen=True)
class External:
    """Object of SciPy or sklearn-genetic-opt used without translation.

    Parameters
    ----------
    value : object
        SciPy distribution or dimension of ``sklearn_genetic.space``.

    Examples
    --------
    >>> from scipy.stats import loguniform
    >>> from auto_datafusion.spaces import External
    >>> distribution = loguniform(1, 10)
    >>> External(distribution).to_scipy() is distribution
    True
    """

    value: Any

    def resolve(self, factors: Mapping[str, float] | None) -> "External":
        """Return the object itself: values given by the user are never scaled.

        Parameters
        ----------
        factors : mapping or None
            Ignored.

        Returns
        -------
        External
            The same object.
        """
        return self

    def to_scipy(self) -> Any:
        """Return the distribution, if it is one.

        Returns
        -------
        scipy.stats distribution
            The original object.
        """
        if _is_genetic(self.value):
            raise ValueError("it is a sklearn_genetic dimension, which requires GeneticSearch")
        return self.value

    def to_genetic(self) -> Any:
        """Return the genetic dimension, if it is one.

        Returns
        -------
        sklearn_genetic.space dimension
            The original object.
        """
        if not _is_genetic(self.value):
            raise ValueError("it is a SciPy distribution, which requires RandomSearch")
        return self.value

    def to_list(self) -> list[Any]:
        """Enumerate integer distributions with finite limits.

        Returns
        -------
        list of int
            All values.

        Raises
        ------
        ValueError
            If the values cannot be enumerated.
        """
        if isinstance(self.value, genetic_space.Integer):
            return list(range(self.value.lower, self.value.upper + 1))
        if isinstance(self.value, genetic_space.Categorical):
            return list(self.value.choices)
        if hasattr(getattr(self.value, "dist", None), "pmf"):
            low, high = self.value.support()
            if np.isfinite(low) and np.isfinite(high):
                return list(range(int(low), int(high) + 1))
        raise ValueError("it is a distribution; GridSearch requires a list of values")


@dataclass(frozen=True)
class ResolvedSpace:
    """Search space ready to be used.

    Parameters
    ----------
    dimensions : dict
        Hyperparameters to be searched.
    fixed : dict
        Hyperparameters with a fixed value.
    unused : tuple of str, default=()
        Hyperparameters that were left out of the search because they have no effect, such as
        ``gamma`` with the linear kernel.

    Examples
    --------
    >>> from auto_datafusion.spaces import Integer, ResolvedSpace
    >>> space = ResolvedSpace({"n_components": Integer(1, 3)}, {})
    >>> space.convert("to_list", "GridSearch")
    {'n_components': [1, 2, 3]}
    """

    dimensions: dict[str, Any]
    fixed: dict[str, Any]
    unused: tuple[str, ...] = ()

    def convert(self, method: str, owner: str) -> dict[str, Any]:
        """Translate all dimensions to the format of a search strategy.

        Parameters
        ----------
        method : {"to_scipy", "to_genetic", "to_list"}
            Conversion requested.
        owner : str
            Name of the strategy, used in messages.

        Returns
        -------
        dict
            Converted dimensions.

        Raises
        ------
        ValueError
            If a dimension is not compatible with the strategy.
        """
        converted = {}
        for name, dimension in self.dimensions.items():
            try:
                converted[name] = getattr(dimension, method)()
            except ValueError as error:
                raise ValueError(f"{owner} cannot search {name!r}: {error}.") from error
        return converted


def resolve_space(
    model: Any,
    space: Mapping[str, Any] | None,
    factors: Mapping[str, float] | None,
    allow_fixed: bool = False,
) -> ResolvedSpace:
    """Separate what is going to be searched from what is fixed.

    Parameters
    ----------
    model : Regressor
        Model to be tuned. It provides the defaults and the type of each hyperparameter.
    space : mapping or None
        Values given by the user, in the notation described in this module. Only what it contains is
        searched or fixed. With ``None``, the default space of the model is searched.
    factors : mapping of str to float or None
        Factors applied to the default limits, or ``None`` to disable scaling.
    allow_fixed : bool, default=False
        Whether a space without anything to be searched is acceptable. The data fusion classes use
        it to keep one model fixed while the same tuner optimizes others.

    Returns
    -------
    ResolvedSpace
        Dimensions to be searched and fixed values.

    Raises
    ------
    ValueError
        If a parameter does not exist, cannot be searched or has an invalid value, or if
        nothing is left to be searched.

    Notes
    -----
    Values of the constructor that the space replaces are explained by the tuner and by the data
    fusion classes, not by this function.

    Examples
    --------
    >>> from sklearn.cross_decomposition import PLSRegression
    >>> from auto_datafusion import Regressor
    >>> from auto_datafusion.spaces import resolve_space
    >>> resolve_space(Regressor(PLSRegression()), {"n_components": (1, 8)}, None).dimensions
    {'n_components': Integer(low=1, high=8)}
    """
    owner = model.name
    given = model.default_space() if space is None else space
    if not isinstance(given, Mapping):
        raise TypeError(
            f"space must be a dictionary such as {{'C': (0.1, 100, 'log')}}, got {space!r}."
        )
    if owner in given:
        raise ValueError(
            f"space must contain the hyperparameters themselves, e.g. space={given[owner]!r}. The "
            f"name of the model ({owner!r}) is used only by the data fusion classes, whose tuner "
            "serves several models."
        )
    defaults = model.default_space()
    for name in given:
        _check_name(name, model)

    dimensions: dict[str, Any] = {}
    fixed: dict[str, Any] = {}
    for name, value in given.items():
        kind = model.parameter_kinds[name]
        try:
            parsed = _parse(value, kind, factors)
        except ValueError as error:
            raise ValueError(f"Invalid space for {name!r}: {error}") from error
        if isinstance(parsed, Real) and parsed.points is None:
            # An interval of the user is represented by as many points as the default one.
            parsed = replace(parsed, points=getattr(defaults.get(name), "points", None))
        if not isinstance(parsed, (Real, Integer, Choice, External)):
            fixed[name] = parsed[0]
        elif model.exhaustive_search_only and name not in defaults:
            raise ValueError(_refusal_of_options(name, value, defaults, owner))
        else:
            dimensions[name] = parsed
    inactive = _without_effect(model, dimensions, fixed)
    unused = tuple(name for name in dimensions if name in inactive)
    dimensions = {name: value for name, value in dimensions.items() if name not in unused}
    if not dimensions and not allow_fixed:
        _refuse_empty(model, space is None, fixed, unused, owner)
    if dimensions:
        fixed = {**_values_of_a_search(model, dimensions), **fixed}
    order = list(model.parameter_kinds)
    return ResolvedSpace(_sorted_by(order, dimensions), _sorted_by(order, fixed), unused)


def _values_of_a_search(model: Any, dimensions: Mapping[str, Any]) -> dict[str, Any]:
    """Return the values used only while many candidates are fitted, unless the user wrote others."""
    written = {*dimensions, *model._changed_parameters()}
    return {name: value for name, value in model.profile.fixed.items() if name not in written}


def kept_values(model: Any, space: ResolvedSpace) -> dict[str, Any]:
    """Return the hyperparameters that are not searched, with the values that will be used.

    Parameters
    ----------
    model : Regressor
        Model whose constructor provides the values that ``space`` does not mention.
    space : ResolvedSpace
        Space of the search.

    Returns
    -------
    dict
        Main hyperparameters of the model and those changed by the user, without the ones that have
        no effect.

    Examples
    --------
    >>> from sklearn.svm import SVR
    >>> from auto_datafusion import Regressor
    >>> from auto_datafusion.spaces import kept_values, resolve_space
    >>> model = Regressor(SVR(C=5))
    >>> kept_values(model, resolve_space(model, {"gamma": (0.1, 1)}, None))
    {'kernel': 'rbf', 'C': 5, 'epsilon': 0.1, 'max_iter': 100000}
    """
    complete = clone(model).set_params(**space.fixed)
    inactive = _without_effect(model, space.dimensions, space.fixed)
    values = complete._reported_parameters(inactive)
    return {name: value for name, value in values.items() if name not in space.dimensions}


def describe_use(model: Any, space: ResolvedSpace) -> str:
    """Write in one line what is optimized and what is fixed.

    Parameters
    ----------
    model : Regressor
        Model whose constructor provides the values that ``space`` does not mention.
    space : ResolvedSpace
        Space of the search.

    Returns
    -------
    str
        Text for the progress messages.

    Examples
    --------
    >>> from sklearn.svm import SVR
    >>> from auto_datafusion import Regressor
    >>> from auto_datafusion.spaces import describe_use, resolve_space
    >>> model = Regressor(SVR(C=5))
    >>> describe_use(model, resolve_space(model, {"epsilon": (0.1, 1), "kernel": "linear"}, None))
    'optimized: epsilon | fixed: kernel=linear, C=5, max_iter=100000'
    """
    fixed = kept_values(model, space)
    parts = [f"optimized: {', '.join(space.dimensions) or 'nothing'}"]
    if fixed:
        parts.append(f"fixed: {format_params(fixed)}")
    if space.unused:
        parts.append(f"without effect: {', '.join(space.unused)}")
    return " | ".join(parts)


def to_notation(dimension: Any, enumerated: bool = False) -> Any:
    """Write a dimension in the notation of ``space``, to be stored in the results.

    Parameters
    ----------
    dimension : Real, Integer, Choice or External
        Dimension of a resolved space.
    enumerated : bool, default=False
        Whether the search was exhaustive, in which case an interval represented by some points is
        written as the list of these points.

    Returns
    -------
    tuple, list or str
        Interval, options, or the description of an object of another library.

    Examples
    --------
    >>> from auto_datafusion.spaces import Real, to_notation
    >>> interval = Real(0.1, 10, log=True, points=3)
    >>> to_notation(interval), to_notation(interval, enumerated=True)
    ((0.1, 10, 'log'), [0.1, 1.0, 10.0])
    """
    if enumerated and not (isinstance(dimension, Integer) and dimension.points is None):
        return dimension.to_list()
    value = dimension.value if isinstance(dimension, External) else dimension
    if isinstance(value, Choice):
        return list(value.options)
    if isinstance(value, genetic_space.Categorical):
        return list(value.choices)
    if isinstance(value, Integer):
        return value.low, value.high
    if isinstance(value, genetic_space.Integer):
        return value.lower, value.upper
    if isinstance(value, Real):
        return (value.low, value.high, "log") if value.log else (value.low, value.high)
    if isinstance(value, genetic_space.Continuous):
        limits = (value.lower, value.upper)
        return (*limits, "log") if value.distribution == "log-uniform" else limits
    name = getattr(getattr(value, "dist", None), "name", type(value).__name__)
    arguments = [*map(repr, getattr(value, "args", ()))]
    arguments += [f"{key}={item!r}" for key, item in getattr(value, "kwds", {}).items()]
    return f"{name}({', '.join(arguments)})"


def ineffective_names(model: Any, space: ResolvedSpace) -> list[str]:
    """Name the hyperparameters that have no effect, whatever the options that are searched.

    Parameters
    ----------
    model : Regressor
        Model whose constructor provides the values that ``space`` does not mention.
    space : ResolvedSpace
        Space of the search, without dimensions if nothing is searched.

    Returns
    -------
    list of str
        Names in the order in which the model declares them.

    Examples
    --------
    >>> from sklearn.svm import SVR
    >>> from auto_datafusion import Regressor
    >>> from auto_datafusion.spaces import ResolvedSpace, ineffective_names
    >>> ineffective_names(Regressor(SVR(kernel="linear")), ResolvedSpace({}, {}))
    ['gamma', 'degree', 'coef0']
    """
    inactive = _without_effect(model, space.dimensions, space.fixed)
    return [name for name in model.parameter_kinds if name in inactive]


def deciding_options(model: Any, space: ResolvedSpace) -> dict[str, list[Any]]:
    """Return the options in use of the hyperparameters that decide which others have an effect.

    Parameters
    ----------
    model : Regressor
        Model whose constructor provides the values that ``space`` does not mention.
    space : ResolvedSpace
        Space of the search, without dimensions if nothing is searched.

    Returns
    -------
    dict
        Options of the main categorical hyperparameters, a single one for those that are not searched.

    Examples
    --------
    >>> from sklearn.svm import SVR
    >>> from auto_datafusion import Regressor
    >>> from auto_datafusion.spaces import ResolvedSpace, deciding_options
    >>> deciding_options(Regressor(SVR(kernel="linear")), ResolvedSpace({}, {}))
    {'kernel': ['linear']}
    """
    values = {**model.hyperparameters(), **space.fixed}
    return {
        name: probe_values(space.dimensions[name]) if name in space.dimensions else [values[name]]
        for name in model.main_parameters
        if model.parameter_kinds[name] == "categorical"
    }


def unit_dependent_values(model: Any, space: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return the values that depend on the unit of the target and were chosen by nobody.

    Parameters
    ----------
    model : Regressor
        Model to be tuned.
    space : mapping or None
        Values given by the user.

    Returns
    -------
    dict
        Hyperparameters in the unit of ``y`` that ``space`` does not mention and that have the default
        value of the library. Empty when the default space is used.

    Examples
    --------
    >>> from sklearn.svm import SVR
    >>> from auto_datafusion import Regressor
    >>> from auto_datafusion.spaces import unit_dependent_values
    >>> unit_dependent_values(Regressor(SVR(C=20)), {"gamma": (0.1, 1)})
    {'epsilon': 0.1}
    """
    if space is None:
        return {}
    current = model.hyperparameters()
    standard = model._standard_values()
    return {
        name: current[name]
        for name, dimension in model.default_space().items()
        if getattr(dimension, "scale", None) == "y_std"
        and name not in space
        and current[name] == standard[name]
    }


def probe_values(dimension: Any) -> list[Any]:
    """Return values that show whether the model accepts a dimension.

    Parameters
    ----------
    dimension : Real, Integer, Choice or External
        Dimension of a resolved space.

    Returns
    -------
    list
        All options of a list, the limits of an interval of integers, or two values next to the
        limits of a continuous interval. The limits themselves are not used in the last case,
        because an interval such as ``(0, 100)`` is legitimate for a parameter that must be
        positive: the value 0 is never drawn. A SciPy distribution provides one value.

    Examples
    --------
    >>> from auto_datafusion.spaces import Choice, Integer, probe_values
    >>> probe_values(Integer(2, 9)), probe_values(Choice(("rbf", "linear")))
    ([2, 9], ['rbf', 'linear'])
    """
    value = dimension.value if isinstance(dimension, External) else dimension
    if isinstance(value, Choice):
        return list(value.options)
    if isinstance(value, genetic_space.Categorical):
        return list(value.choices)
    if isinstance(value, Integer):
        return [value.low, value.high]
    if isinstance(value, genetic_space.Integer):
        return [value.lower, value.upper]
    if isinstance(value, Real):
        low, high = value.low, value.high
    elif isinstance(value, genetic_space.Continuous):
        low, high = value.lower, value.upper
    else:
        drawn = value.rvs(random_state=0)
        return [drawn.item() if isinstance(drawn, np.generic) else drawn]
    margin = 1e-9 * (high - low)
    return [low + margin, high - margin]


def _spaced(low: float, high: float, points: int, log: bool) -> list[float]:
    """Return equally spaced values that include both limits exactly."""
    inner = (np.geomspace if log else np.linspace)(low, high, points)[1:-1]
    return [float(low), *(float(value) for value in inner), float(high)]


def _sorted_by(order: list[str], values: dict[str, Any]) -> dict[str, Any]:
    """Present the hyperparameters in the order in which the model declares them."""
    return {name: values[name] for name in sorted(values, key=order.index)}


def _without_effect(
    model: Any, dimensions: Mapping[str, Any], fixed: Mapping[str, Any]
) -> set[str]:
    """Name the hyperparameters without effect, whatever the options of the others."""
    values = {**model.hyperparameters(), **fixed}
    searched = [name for name in dimensions if model.parameter_kinds[name] == "categorical"]
    options = [probe_values(dimensions[name]) for name in searched]
    inactive = [
        set(model._inactive_parameters({**values, **dict(zip(searched, chosen, strict=True))}))
        for chosen in product(*options)
    ]
    return set.intersection(*inactive)


def _refusal_of_options(name: str, value: Any, defaults: Mapping[str, Any], owner: str) -> str:
    """Explain that a model that tries all values of one hyperparameter does not compare others."""
    text = (
        f"{owner} optimizes only {', '.join(defaults)}, so {name!r} must have a single value in space, "
        f"got {value!r}."
    )
    if name == "scale":
        return (
            f"{text} Scaling is a step of preprocessing: write {{..., 'scale': True}}, or its equivalent "
            f"Regressor({owner}(), AutoScaler()), and compare the result with that of another model."
        )
    return f"{text} To compare its options, fit one model with each of them."


def _refuse_empty(
    model: Any, omitted: bool, fixed: dict[str, Any], unused: tuple[str, ...], owner: str
) -> None:
    """Explain why there is nothing to be searched, after verifying the values that were given."""
    try:
        clone(model).set_params(**fixed)._check_hyperparameters()
    except (ValueError, TypeError) as error:
        raise ValueError(
            f"The space of {owner} contains values that cannot be used, so no model was fitted. "
            f"{error}"
        ) from error
    if omitted:
        reason = f"{owner} optimizes no hyperparameter by default"
    elif unused:
        reason = f"{', '.join(unused)} has no effect with the other values"
    elif fixed:
        reason = "space contains only fixed values"
    else:
        reason = "space is empty"
    direct = f"{owner}({format_params(fixed)})" if fixed else owner
    if model.exhaustive_search_only:
        # The default space completed with a value of its only hyperparameter would also be fixed.
        ((name, interval),) = model.default_space().items()
        example = {**fixed, name: to_notation(interval)}
        raise ValueError(
            f"There is nothing to be optimized: {reason}. Give an interval or a list of options, e.g. "
            f"space={example!r}, omit space to search the default "
            f"interval, or use {direct} directly, without a tuner."
        )
    if not model.default_space():
        raise ValueError(
            f"There is nothing to be optimized: {reason}. State in space what to optimize"
            f"{_example_of_space(model)} or use {direct} directly, without a tuner."
        )
    example = "".join(f", {name!r}: {value!r}" for name, value in fixed.items()) or ", ..."
    raise ValueError(
        f"There is nothing to be optimized: {reason}, and hyperparameters that space does not "
        "mention keep the values of the model. Give an interval or a list of options, start from "
        f"the default intervals with space={{**Regressor({owner}()).default_space(){example}}}, or use {owner} "
        "directly, without a tuner."
    )


def _example_of_space(model: Any) -> str:
    """Suggest a space for a model without a default one, from its own hyperparameters."""
    current, technical = model.hyperparameters(), model.technical_parameters
    names = [
        name
        for name in model.parameter_kinds
        if name not in technical and name.split("__")[-1] not in _RULES_OF_THE_SOLVER
    ]
    numbers = [name for name in names if model.parameter_kinds[name] != "categorical"]
    # The hyperparameters of the model itself are more relevant than those of a model within it.
    if numbers := [name for name in numbers if "__" not in name] or numbers:
        listed = format_params({name: current[name] for name in numbers})
        return (
            f". Its numeric hyperparameters are {listed}. For instance, use "
            f"space={{{numbers[0]!r}: (low, high)}},"
        )
    switches = [name for name in names if current[name] is False]
    return f", e.g. space={{{switches[0]!r}: [True, False]}}," if switches else ""


def _parse(value: Any, kind: str, factors: Mapping[str, float] | None) -> Any:
    """Convert one value of the notation; fixed values are returned in a 1-tuple."""
    if isinstance(value, (Real, Integer, Choice)):
        return value.resolve(factors)
    if _is_genetic(value) or hasattr(value, "rvs"):
        return External(value)
    if isinstance(value, (list, range, np.ndarray)):
        options = value.tolist() if isinstance(value, np.ndarray) else list(value)
        return (options[0],) if len(options) == 1 else Choice(tuple(options))
    if not isinstance(value, tuple):
        if isinstance(value, (Mapping, set)):
            raise ValueError(f"unsupported notation {value!r}. Use a tuple, a list or a value.")
        return (value,)

    # From here on, the value is an interval.
    if kind == "categorical":
        raise ValueError(f"this parameter has no intervals; give a list of options, got {value!r}.")
    log = len(value) == 3 and value[2] == "log"
    limits = value[:2] if log else value
    numeric = all(
        isinstance(limit, (int, float, np.number)) and not isinstance(limit, bool)
        for limit in limits
    )
    if len(limits) != 2 or not numeric:
        raise ValueError(
            f"an interval is written (low, high) or (low, high, 'log'), got {value!r}. Use a "
            "list, with square brackets, to give options."
        )
    if kind == "number":
        # The rule of scikit-learn: integers are quantities and decimals are fractions. Zero is not a
        # valid quantity, so (0, 1) can only be a pair of fractions.
        whole = all(isinstance(limit, (int, np.integer)) for limit in limits)
        kind = "integer" if whole and tuple(limits) != (0, 1) else "real"
    if kind == "real":
        return Real(float(limits[0]), float(limits[1]), log)
    if log:
        raise ValueError("integer parameters do not support 'log'; give (low, high) or a list.")
    if any(float(limit) != int(limit) for limit in limits):
        raise ValueError(f"this parameter requires integer limits, got {value!r}.")
    return Integer(int(limits[0]), int(limits[1]))


def _check_name(name: Any, model: Any) -> None:
    """Refuse the names that cannot be searched and, with the text of scikit-learn, the unknown ones."""
    if name in model.parameter_kinds:
        return
    outer = str(name).partition("__")[0]
    if outer in _NOT_SEARCHABLE:
        raise ValueError(f"{name!r} cannot be part of space: {_NOT_SEARCHABLE[outer]}.")
    if outer not in model.parameter_kinds:
        model._refuse_name(str(name))
    raise ValueError(f"{name!r} cannot be part of space: it is not a hyperparameter of {model.name}.")


def _is_genetic(value: Any) -> bool:
    """Tell whether the object is a dimension of sklearn-genetic-opt."""
    kinds = (genetic_space.Continuous, genetic_space.Integer, genetic_space.Categorical)
    return isinstance(value, kinds)
