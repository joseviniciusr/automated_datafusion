"""One tuner for all models of a fusion (internal module).

Purpose
-------
The models state **what** is used; the tuner states **how** it is optimized. :class:`SharedTuner`
receives the ``tuner`` argument of a fusion and builds, for each model, an independent
:class:`~auto_datafusion.tuning.Tuner` with the same settings.

Rules
-----
The tuner states whether the models are optimized, and its space states what is optimized. The rule is
the same for all of them, and is applied to each model class separately:

======================================  =======================================================
Entry of the class in ``space``         What is optimized
======================================  =======================================================
absent                                  the default intervals
``{"C": (1, 100, "log")}``              only what the entry contains
``{"C": 10}`` or ``{}``                 nothing: the other values are those of the constructor
======================================  =======================================================

With ``tuner=None``, nothing is optimized. PLS differs only in the strategy: all numbers of latent
variables are tried, whatever the ``search`` of the tuner. ``MLRRegressor`` has no hyperparameters.

The rules follow the attributes ``parameter_kinds`` and ``exhaustive_search_only`` of the models,
not their names, so that they also apply to models added later.
"""

from __future__ import annotations

import inspect
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.base import clone

from .. import models as package_models
from .._logging import format_params
from ..models.base import BaseModel, describe_model
from ..search import GeneticSearch, GridSearch, RandomSearch, SearchStrategy
from ..spaces import (
    Choice,
    ResolvedSpace,
    describe_use,
    ignored_values,
    resolve_space,
    unit_dependent_values,
    unit_warning,
)
from ..tasks import REGRESSION, Folds
from ..tuning import Tuner
from ._checks import Problems, is_off, suggestion

__all__ = ["FixedFolds", "Settings", "SharedTuner"]

# Settings that belong to the fusion class, because they must be the same for all models.
_RESERVED = ("cv", "random_state", "n_jobs", "verbose")


class FixedFolds:
    """Splitter that always returns the same folds, shared by all sources and combinations."""

    def __init__(self, folds: Folds):
        self.folds = folds

    def split(self, X: Any = None, y: Any = None, groups: Any = None) -> Any:
        """Iterate over the training and held-out positions."""
        return iter(self.folds)

    def get_n_splits(self, X: Any = None, y: Any = None, groups: Any = None) -> int:
        """Return the number of folds."""
        return len(self.folds)

    def __deepcopy__(self, memo: Any) -> "FixedFolds":
        """Return the same object, which is never modified."""
        return self


@dataclass(frozen=True)
class Settings:
    """Settings of the fusion class that every optimization receives."""

    folds: Folds
    random_state: int
    n_jobs: int | None
    verbose: int

    @property
    def smallest_fold(self) -> int:
        """Number of samples of the smallest training fold."""
        return min(train.size for train, _ in self.folds)


class SharedTuner:
    """Settings of the optimization, applied to each model of a fusion."""

    def __init__(self, tuner: Any):
        self.active = not is_off(tuner)
        self.tuner = tuner if self.active else Tuner()
        self.criterion = self.tuner.criterion if isinstance(self.tuner, Tuner) else "rmsecv"

    # ---------------------------------------------------------------------------- verification
    def check(self, owner: str, problems: Problems) -> None:
        """Verify the tuner itself, irrespective of the models."""
        tuner = self.tuner
        if inspect.isclass(tuner) and issubclass(tuner, Tuner):
            problems.add(TypeError("tuner received the class Tuner; create an instance: Tuner()."))
            return
        if not isinstance(tuner, Tuner):
            problems.add(
                TypeError(
                    "tuner must be a Tuner without a model, such as Tuner(search=RandomSearch(30)), "
                    f"or None to turn the optimization off, got {tuner!r}."
                )
            )
            return
        if tuner.model is not None:
            problems.add(
                f"tuner contains a model ({type(tuner.model).__name__}). In data fusion, the tuner "
                "states only how to optimize and serves all models: use Tuner(...) without a model "
                f"and give the models in the other arguments of {owner}."
            )
        standard = Tuner()
        for name in _RESERVED:
            value = getattr(tuner, name)
            if value is not getattr(standard, name) and value != getattr(standard, name):
                problems.add(
                    f"{name}={value!r} was set in the tuner, but it belongs to {owner}, because it "
                    f"must be the same for all models. Use {owner}({name}={value!r}, ...)."
                )
        if tuner.search is not None and not isinstance(tuner.search, SearchStrategy):
            problems.add(
                TypeError(
                    "The search of the tuner must be None, RandomSearch(...), GridSearch(...) or "
                    f"GeneticSearch(...), got {tuner.search!r}."
                )
            )
        with problems.record():
            REGRESSION.get_criterion(tuner.criterion)

    def check_space(self, models: Mapping[str, Sequence[BaseModel]], problems: Problems) -> None:
        """Verify the names of the search space, which are those of the model classes."""
        space = self.tuner.space
        if space is None:
            return
        present = {type(model).__name__: model for group in models.values() for model in group}
        known = {
            name: getattr(package_models, name)()
            for name in package_models.__all__
            if name != "BaseModel"
        }
        known.update(present)
        example = next((name for name, model in present.items() if model.parameter_kinds), "SVMRegressor")
        if not isinstance(space, Mapping):
            problems.add(
                TypeError(
                    "The space of the tuner must be a dictionary with one entry per model, such as "
                    f"{{{example!r}: {{...}}}}, got {space!r}."
                )
            )
            return
        if not space:
            problems.add(
                "The space of the tuner is empty, which does not state what to optimize in a data fusion. "
                "To optimize the default space of all models, omit it: tuner=Tuner(). To optimize "
                "nothing, use tuner=None. To optimize nothing in some models only, give each of them an "
                f"empty entry: tuner=Tuner(space={{{example!r}: {{}}}})."
            )
            return
        flat = [name for name in space if any(name in m.parameter_kinds for m in known.values())]
        if flat:
            owners = [name for name, model in present.items() if flat[0] in model.parameter_kinds]
            owner = owners[0] if owners else example
            content = {name: space[name] for name in flat}
            problems.add(
                "In data fusion, the space of the tuner is separated by model, because the tuner "
                f"serves several models. Use space={{{owner!r}: {content!r}}}."
            )
            return
        for name, content in space.items():
            if name not in known:
                problems.add(
                    f"The space of the tuner mentions the model {name!r}, which does not exist."
                    f"{suggestion(name, list(known))} Models of this fusion: {', '.join(present)}."
                )
            elif not isinstance(content, Mapping):
                problems.add(
                    f"space[{name!r}] must be a dictionary of hyperparameters, got {content!r}."
                )
            elif not known[name].parameter_kinds:
                problems.add(f"{name} has no hyperparameters. Remove it from the space of the tuner.")

    def notices(self, models: Mapping[str, Sequence[BaseModel]]) -> tuple[list[str], list[str]]:
        """Return the messages and the warnings that explain what is optimized and what is not."""
        messages, warnings = [], []
        every = [(argument, model) for argument, group in models.items() for model in group]
        with_parameters = [(argument, model) for argument, model in every if model.parameter_kinds]
        by_default: dict[str, dict[str, Any]] = {}
        for argument, model in with_parameters:
            warnings += self._warnings_of(model, argument)
            values = unit_dependent_values(model, self._space_of(model))
            by_default.setdefault(type(model).__name__, {}).update(values)
        warnings += [unit_warning(owner, values) for owner, values in by_default.items() if values]
        warnings += self._numbers_by_default(with_parameters)
        tuned = [model for _, model in with_parameters if self.is_searched(model)]
        fixed = [model for _, model in with_parameters if not self.is_searched(model)]
        for model in tuned:
            messages.append(f"{type(model).__name__}: {describe_use(model, self._resolved(model))}")
        if fixed:
            listed = dict.fromkeys(describe_model(self._effective(model)) for model in fixed)
            reason = "" if self.active else " (tuner turned off)"
            messages.append(f"Not optimized{reason}: {'; '.join(listed)}")

        searched = _class_names(model for model in tuned if not model.exhaustive_search_only)
        exhaustive = _class_names(model for model in tuned if model.exhaustive_search_only)
        search = self.tuner.search
        if exhaustive and isinstance(search, (RandomSearch, GeneticSearch)):
            requested, names = type(search).__name__, ", ".join(exhaustive)
            if searched:
                messages.append(
                    f"{names}: all numbers of latent variables are tried; {requested} applies to "
                    f"{', '.join(searched)}"
                )
            else:
                warnings.append(
                    f"{requested} has no effect in this fusion, since {names} always tries all "
                    "numbers of latent variables and no other model is optimized."
                )
        present = _class_names(model for _, model in every)
        absent = [name for name in (self.tuner.space or {}) if name not in present]
        if absent:
            warnings.append(
                f"The space of the tuner mentions {', '.join(absent)}, which is not used in this "
                f"fusion. Models of this fusion: {', '.join(present)}."
            )
        return list(dict.fromkeys(messages)), list(dict.fromkeys(warnings))

    def _warnings_of(self, model: BaseModel, argument: str) -> list[str]:
        """Return the warnings about the values that one model is going to use."""
        owner, given = type(model).__name__, self._space_of(model)
        if not self.active:
            return []
        if given is None:
            ignored = ignored_values(model)
            if not ignored:
                return []
            text = (
                f"{format_params(ignored)} set in {owner} ({argument}) will be ignored, because the "
                "tuner optimizes all hyperparameters of the default space of a model absent from its "
                f"space. To optimize nothing in {owner}, use tuner=Tuner(space={{{owner!r}: {{}}}})."
            )
            if not model.exhaustive_search_only:
                added = "".join(f", {name!r}: {value!r}" for name, value in ignored.items())
                text += (
                    f" To keep only the value given, use {{{owner!r}: "
                    f"{{**{owner}.default_space(){added}}}}}."
                )
            return [text]
        remaining = set(model.default_space()) - set(given)
        if given and remaining and not self.is_searched(model):
            added = "".join(f", {name!r}: {value!r}" for name, value in given.items())
            return [
                f"{owner} will not be optimized, because its space contains only fixed values. "
                f"To optimize the others, use {{{owner!r}: {{**{owner}.default_space(){added}}}}}."
            ]
        return []

    def _numbers_by_default(self, models: Iterable[tuple[str, BaseModel]]) -> list[str]:
        """Warn about numbers of latent variables that neither the tuner nor the user chose.

        A single number different from the default one shows that the user is aware of the choice.
        """
        groups: dict[type, list[tuple[str, BaseModel]]] = {}
        for argument, model in models:
            fixed = model.exhaustive_search_only and not self.is_searched(model)
            if fixed and not self._space_of(model):
                groups.setdefault(type(model), []).append((argument, model))
        found = []
        for kind, members in groups.items():
            standard = kind()._reported_parameters()
            if all(model._reported_parameters() == standard for _, model in members):
                arguments = ", ".join(dict.fromkeys(argument for argument, _ in members))
                reason = "its space is empty" if self.active else "the tuner is turned off"
                found.append(
                    f"{kind.__name__} ({arguments}) is going to use {format_params(standard)}, the "
                    f"default of the library, because {reason}. Give the number suitable for the data, "
                    f"e.g. {kind.__name__}(4), or let the tuner choose it."
                )
        return found

    def check_strategy(self, models: Mapping[str, Sequence[BaseModel]], problems: Problems) -> None:
        """Verify options of the strategy that depend on the models present."""
        group = [model for models_ in models.values() for model in models_]
        applicable = any(m.exhaustive_search_only and self.is_searched(m) for m in group)
        if self._one_standard_error and not applicable:
            problems.add(
                "GridSearch(one_standard_error=True) applies only to the number of latent variables of "
                "PLSRegressor, which is not optimized in this fusion."
            )

    # ------------------------------------------------------------------------------ application
    def assign(self, model: BaseModel, settings: Settings, n_columns: int | None = None) -> Any:
        """Return the model ready to be trained: within its own tuner, or as it is.

        ``n_columns`` is the number of columns that the model receives. It limits the number of
        latent variables of PLS.
        """
        if not (self.active and model.parameter_kinds):
            return clone(model)
        plain, given = self.without_ignored_values(model), self._space_of(model)
        resolved = resolve_space(plain, given, None, allow_fixed=True)
        if not resolved.dimensions:
            self._check_fixed(plain, resolved.fixed, settings, n_columns)
            return plain.set_params(**resolved.fixed)
        if given is not None:
            # Written explicitly, so that the warning about them is issued once and not per source.
            given = {**given, **unit_dependent_values(plain, given)}
        if model.exhaustive_search_only:
            given = self._possible_space(plain, given, resolved, settings, n_columns)
            search: Any = GridSearch(one_standard_error=self._one_standard_error)
        elif isinstance(self.tuner.search, GridSearch):
            search = GridSearch()
        else:
            search = None if self.tuner.search is None else clone(self.tuner.search)
        return Tuner(
            plain,
            search=search,
            space=given,
            criterion=self.criterion,
            cv=FixedFolds(settings.folds),
            scale_space_to_data=self.tuner.scale_space_to_data,
            random_state=settings.random_state,
            n_jobs=settings.n_jobs,
            verbose=2 if settings.verbose == 2 else 0,
        )

    def is_searched(self, model: BaseModel) -> bool:
        """Tell whether any hyperparameter of a model is subject to a search."""
        if not (self.active and model.parameter_kinds):
            return False
        try:
            return bool(self._resolved(model).dimensions)
        except (ValueError, TypeError):
            return True  # The mistake in the space is reported by the verification of the model.

    def limits(
        self,
        candidates: Mapping[str, Sequence[BaseModel]],
        widths: Mapping[str, int],
        settings: Settings,
    ) -> list[str]:
        """Report the sources that are too small for the interval given by the user."""
        reduced: dict[str, list[str]] = {}
        for source, models in candidates.items():
            for model in models:
                if not (model.exhaustive_search_only and self._space_of(model)):
                    continue
                possible = model._space_limits(settings.smallest_fold, widths[source])
                for name, dimension in self._resolved(model).dimensions.items():
                    limit = possible.get(name)
                    if limit is not None and max(dimension.to_list()) > limit:
                        reduced.setdefault(name, []).append(f"{limit} for {source}")
        return [
            f"{name} is limited by the size of the data to {', '.join(dict.fromkeys(limits))}"
            for name, limits in reduced.items()
        ]

    def smallest_value(self, model: BaseModel, settings: Settings, n_columns: int) -> int:
        """Return the smallest number of latent variables that a model may have.

        An impossible number is replaced, since the verification of the source reports it.
        """
        if not model.exhaustive_search_only:
            return 1
        (name,) = model.parameter_kinds
        if self.is_searched(model):
            number = min(self._resolved(model).dimensions[name].to_list())
        else:
            number = getattr(self._effective(model), name)
        if not isinstance(number, (int, np.integer)):
            return 1
        limits = model._space_limits(settings.smallest_fold, n_columns)
        return max(1, min(number, limits.get(name, number)))

    def without_ignored_values(self, model: BaseModel) -> BaseModel:
        """Return a copy in which the values replaced by the tuner are the default ones."""
        if not self.active:
            return clone(model)
        standard, given = type(model)().get_params(deep=False), self._space_of(model)
        replaced = model.default_space() if given is None and model.parameter_kinds else given
        names = [name for name in (replaced or ()) if name in model.parameter_kinds]
        return clone(model).set_params(**{name: standard[name] for name in names})

    def _resolved(self, model: BaseModel) -> ResolvedSpace:
        """Return what is searched and what is fixed in a model, before the limits of the data."""
        plain, given = self.without_ignored_values(model), self._space_of(model)
        return resolve_space(plain, given, None, allow_fixed=True)

    def _effective(self, model: BaseModel) -> BaseModel:
        """Return a model that is not searched with the values that it is going to use."""
        if not self.active:
            return clone(model)
        return self.without_ignored_values(model).set_params(**self._resolved(model).fixed)

    def _check_fixed(
        self, model: BaseModel, fixed: dict[str, Any], settings: Settings, n_columns: int | None
    ) -> None:
        """Refuse a value fixed for all models of a class that one of them cannot have."""
        if n_columns is None:
            return
        owner = type(model).__name__
        for name, limit in model._space_limits(settings.smallest_fold, n_columns).items():
            number = fixed.get(name)
            if isinstance(number, (int, np.integer)) and number > limit:
                raise ValueError(
                    f"space[{owner!r}][{name!r}] = {fixed[name]!r} is used by every {owner} of the "
                    f"fusion, but this one receives {n_columns} columns and accepts at most {limit}. "
                    f"To use different numbers, give each model its own, e.g. {owner}({limit}), and "
                    f"use tuner=Tuner(space={{{owner!r}: {{}}}})."
                )

    def _possible_space(
        self,
        model: Any,
        given: dict[str, Any] | None,
        resolved: ResolvedSpace,
        settings: Settings,
        n_columns: int | None,
    ) -> dict[str, Any] | None:
        """Restrict the interval given by the user to what the model accepts."""
        if given is None or n_columns is None:
            return given
        owner = type(model).__name__
        limits = model._space_limits(settings.smallest_fold, n_columns)
        for name, dimension in resolved.dimensions.items():
            options, limit = dimension.to_list(), limits.get(name)
            allowed = [option for option in options if limit is None or option <= limit]
            if not allowed:
                raise ValueError(
                    f"space[{owner!r}][{name!r}] = {given[name]!r}: the model receives {n_columns} "
                    f"columns here and accepts at most {limit} latent variables. Start the interval "
                    f"at 1, e.g. (1, {max(options)})."
                )
            if len(allowed) < len(options):
                return {**given, name: Choice(tuple(allowed))}
        return given

    def _space_of(self, model: BaseModel) -> dict[str, Any] | None:
        """Return what the user gave for the class of the model; ``None`` if it is not mentioned."""
        space = self.tuner.space if self.active else None
        entry = space.get(type(model).__name__) if isinstance(space, Mapping) else None
        return None if entry is None else dict(entry)

    @property
    def _one_standard_error(self) -> bool:
        """Whether the simplest model within one standard error was requested."""
        return self.active and bool(getattr(self.tuner.search, "one_standard_error", False))


def _class_names(models: Iterable[BaseModel]) -> list[str]:
    """Return the names of the classes, without repetitions."""
    return list(dict.fromkeys(type(model).__name__ for model in models))
