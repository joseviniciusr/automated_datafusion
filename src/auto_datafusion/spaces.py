"""Search spaces of hyperparameters.

Purpose
-------
A search space states which values of each hyperparameter may be tried. This module defines a
neutral description of these values, reads the compact notation used in the ``space`` argument
of the :class:`~auto_datafusion.tuning.Tuner`, and translates the result into the objects
required by each search strategy. Every model therefore declares its default space only once.

Position in the architecture
----------------------------
Models declare their defaults with :class:`Real`, :class:`Integer` and :class:`Choice`.
:func:`resolve_space` merges them with the values given by the user, and the strategies of
:mod:`auto_datafusion.search` convert each dimension to their own format.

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

Whether an interval is continuous or integer depends on the **parameter**, not on how the
limits were typed: ``"C": (1, 100)`` is continuous although both limits are integers.
Parameters that are not mentioned keep their default interval.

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
as that of standardizing the target. Limits given by the user are never multiplied, and
``scale_space_to_data=False`` disables the mechanism.

Points of the exhaustive search
-------------------------------
A continuous interval has infinitely many values, hence :class:`~auto_datafusion.search.GridSearch`
needs a rule to select some of them. Every default dimension states how many **points** represent
it. They are equally spaced, on a logarithmic scale for logarithmic intervals, and include both
limits. As they are taken from the same intervals that the other strategies explore, the three
strategies search the same region.

==============================  ==========================================================
Value given in ``space``        Values tried by ``GridSearch``
==============================  ==========================================================
nothing                         points of the default interval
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
>>> from auto_datafusion import SVMRegressor
>>> from auto_datafusion.spaces import resolve_space
>>> resolved = resolve_space(
...     SVMRegressor(), {"C": (1, 50), "kernel": "rbf"}, {"y_std": 2.0, "x_gamma": 1.0}
... )
>>> resolved.dimensions["C"]
Real(low=1.0, high=50.0, log=False)
>>> resolved.dimensions["epsilon"]
Real(low=0.02, high=1.0, log=True)
>>> resolved.fixed
{'kernel': 'rbf'}
"""

from __future__ import annotations

import difflib
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from scipy import stats
from sklearn_genetic import space as genetic_space

__all__ = [
    "Real",
    "Integer",
    "Choice",
    "External",
    "ResolvedSpace",
    "resolve_space",
    "probe_values",
]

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

    Examples
    --------
    >>> from auto_datafusion.spaces import Integer, ResolvedSpace
    >>> space = ResolvedSpace({"n_components": Integer(1, 3)}, {})
    >>> space.convert("to_list", "GridSearch")
    {'n_components': [1, 2, 3]}
    """

    dimensions: dict[str, Any]
    fixed: dict[str, Any]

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
    """Merge the default space of a model with the values given by the user.

    Parameters
    ----------
    model : BaseModel
        Model to be tuned. It provides the defaults and the type of each hyperparameter.
    space : mapping or None
        Values given by the user, in the notation described in this module.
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

    Warns
    -----
    UserWarning
        If a value set in the constructor of the model is going to be searched, and hence
        ignored, because ``space`` does not mention it.

    Examples
    --------
    >>> from auto_datafusion import PLSRegressor
    >>> from auto_datafusion.spaces import resolve_space
    >>> resolve_space(PLSRegressor(), {"n_components": (1, 8)}, None).dimensions
    {'n_components': Integer(low=1, high=8)}
    """
    owner = type(model).__name__
    given = {} if space is None else space
    if not isinstance(given, Mapping):
        raise TypeError(
            f"space must be a dictionary such as {{'C': (0.1, 100, 'log')}}, got {space!r}."
        )
    if not model.parameter_kinds:
        raise ValueError(
            f"{owner} has no hyperparameters, so there is nothing to be optimized. Use it "
            f"directly, e.g. fit_report({owner}(), X, y)."
        )
    if owner in given:
        raise ValueError(
            f"space must contain the hyperparameters themselves, e.g. space={given[owner]!r}. The "
            f"name of the model ({owner!r}) is used only by the data fusion classes, whose tuner "
            "serves several models."
        )
    valid = [name for name in model.get_params(deep=False) if name not in _NOT_SEARCHABLE]
    defaults = model.default_space()
    for name in given:
        _check_name(name, valid, owner)

    dimensions: dict[str, Any] = {
        name: dimension.resolve(factors)
        for name, dimension in defaults.items()
        if name not in given
    }
    _warn_ignored_values(model, dimensions, owner)
    fixed: dict[str, Any] = {}
    for name, value in given.items():
        kind = model.parameter_kinds[name]
        try:
            parsed = _parse(value, kind)
        except ValueError as error:
            raise ValueError(f"Invalid space for {name!r}: {error}") from error
        if isinstance(parsed, Real) and parsed.points is None:
            # An interval of the user is represented by as many points as the default one.
            parsed = replace(parsed, points=getattr(defaults.get(name), "points", None))
        if isinstance(parsed, (Real, Integer, Choice, External)):
            dimensions[name] = parsed
        else:
            fixed[name] = parsed[0]
    if not dimensions and not allow_fixed:
        raise ValueError(
            "All hyperparameters are fixed, so there is nothing to be searched. Use "
            f"{owner} directly or give at least one interval or list of options."
        )
    order = list(model.parameter_kinds)
    return ResolvedSpace(_sorted_by(order, dimensions), _sorted_by(order, fixed))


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


def _parse(value: Any, kind: str) -> Any:
    """Convert one value of the notation; fixed values are returned in a 1-tuple."""
    if isinstance(value, (Real, Integer, Choice)):
        return value.resolve(None)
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
    if kind == "real":
        return Real(float(limits[0]), float(limits[1]), log)
    if log:
        raise ValueError("integer parameters do not support 'log'; give (low, high) or a list.")
    if any(float(limit) != int(limit) for limit in limits):
        raise ValueError(f"this parameter requires integer limits, got {value!r}.")
    return Integer(int(limits[0]), int(limits[1]))


def _check_name(name: str, valid: list[str], owner: str) -> None:
    """Refuse unknown or unsearchable parameters, suggesting the closest valid name."""
    if name in valid:
        return
    if name in _NOT_SEARCHABLE:
        raise ValueError(f"{name!r} cannot be part of space: {_NOT_SEARCHABLE[name]}.")
    by_lowercase = {option.lower(): option for option in valid}
    close = difflib.get_close_matches(str(name).lower(), by_lowercase, n=1)
    hint = f" Did you mean {by_lowercase[close[0]]!r}?" if close else ""
    raise ValueError(
        f"Unknown parameter {name!r} in space for {owner}.{hint} Valid parameters: "
        f"{', '.join(valid)}."
    )


def _warn_ignored_values(model: Any, searched: Mapping[str, Any], owner: str) -> None:
    """Warn when a value chosen in the constructor is about to be replaced by the search."""
    current = model.get_params(deep=False)
    standard = type(model)().get_params(deep=False)
    ignored = {name: current[name] for name in searched if current[name] != standard[name]}
    if ignored:
        warnings.warn(
            f"The values {ignored} set in {owner} are ignored because these hyperparameters are "
            f"part of the default search space. To keep them fixed, use space={ignored}.",
            UserWarning,
            stacklevel=2,
        )


def _is_genetic(value: Any) -> bool:
    """Tell whether the object is a dimension of sklearn-genetic-opt."""
    kinds = (genetic_space.Continuous, genetic_space.Integer, genetic_space.Categorical)
    return isinstance(value, kinds)
