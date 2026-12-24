"""One tuner for all models of a fusion (internal module).

Purpose
-------
The models state **what** is used; the tuner states **how** it is optimized. :class:`SharedTuner`
receives the ``tuner`` argument of a fusion and builds, for each model, an independent
:class:`~auto_datafusion.tuning.Tuner` with the same settings.

Rules
-----
==================  ==============================  ===========================================
Model               With a tuner                    With ``tuner=None``
==================  ==============================  ===========================================
PLSRegressor        exhaustive search, always       the same exhaustive search
SVMRegressor        strategy requested by the user  values of the constructor
RFRegressor         strategy requested by the user  values of the constructor
MLRRegressor        nothing to be optimized         nothing to be optimized
==================  ==============================  ===========================================

The rules follow the attributes ``parameter_kinds`` and ``exhaustive_search_only`` of the models,
not their names, so that they also apply to models added later.
"""

from __future__ import annotations

import inspect
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from sklearn.base import clone

from .. import models as package_models
from .._logging import format_params
from ..models.base import BaseModel
from ..search import GeneticSearch, GridSearch, RandomSearch, SearchStrategy
from ..spaces import Choice, resolve_space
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
        """Return the messages and the warnings that explain what is not going to be used."""
        messages, warnings = [], []
        unique: dict[str, BaseModel] = {}
        for argument, group in models.items():
            for model in group:
                unique[type(model).__name__] = model
                ignored = self._ignored_values(model)
                if ignored and model.exhaustive_search_only:
                    warnings.append(
                        f"{format_params(ignored)} set in {type(model).__name__} ({argument}) is "
                        "ignored: in data fusion this number is always selected by "
                        "cross-validation. To change the interval, use "
                        f"tuner=Tuner(space={{{type(model).__name__!r}: "
                        f"{{{next(iter(ignored))!r}: (1, 10)}}}})."
                    )
                elif ignored:
                    warnings.append(
                        f"The values {ignored} set in {type(model).__name__} ({argument}) are "
                        "ignored, because the tuner optimizes these hyperparameters. To keep them "
                        f"fixed, use tuner=Tuner(space={{{type(model).__name__!r}: {ignored}}})."
                    )
        searched = [m for m in unique.values() if m.parameter_kinds and not m.exhaustive_search_only]
        exhaustive = [name for name, m in unique.items() if m.exhaustive_search_only]
        search = self.tuner.search
        if self.active and exhaustive and isinstance(search, (RandomSearch, GeneticSearch)):
            requested, names = type(search).__name__, ", ".join(exhaustive)
            if searched:
                messages.append(
                    f"{names}: all numbers of latent variables are tried; {requested} applies to "
                    f"{', '.join(type(model).__name__ for model in searched)}"
                )
            else:
                warnings.append(
                    f"{requested} has no effect in this fusion, since {names} always tries all "
                    "numbers of latent variables and no other model has hyperparameters."
                )
        if not self.active and searched:
            messages.append(
                "Not optimized (tuner turned off): "
                + "; ".join(self._describe_values(model) for model in searched)
            )
        absent = [name for name in (self.tuner.space or {}) if name not in unique]
        if absent:
            warnings.append(
                f"The space of the tuner mentions {', '.join(absent)}, which is not used in this "
                f"fusion. Models of this fusion: {', '.join(unique)}."
            )
        return messages, list(dict.fromkeys(warnings))

    def check_strategy(self, models: Mapping[str, Sequence[BaseModel]], problems: Problems) -> None:
        """Verify options of the strategy that depend on the models present."""
        group = [model for models_ in models.values() for model in models_]
        if self._one_standard_error and not any(model.exhaustive_search_only for model in group):
            problems.add(
                "GridSearch(one_standard_error=True) applies only to PLSRegressor, which is not "
                "used in this fusion."
            )

    # ------------------------------------------------------------------------------ application
    def assign(self, model: BaseModel, settings: Settings, n_columns: int | None = None) -> Any:
        """Return the model ready to be trained: within its own tuner, or as it is.

        ``n_columns`` is the number of columns that the model receives. It limits the number of
        latent variables of PLS.
        """
        exhaustive = model.exhaustive_search_only
        if not self._is_searched(model):
            return clone(model)
        plain = self.without_ignored_values(model)
        given = self._space_of(model)
        resolved = resolve_space(plain, given, None, allow_fixed=True)
        if exhaustive:
            given = self._exhaustive_space(plain, given, resolved, settings, n_columns)
            search: Any = GridSearch(one_standard_error=self._one_standard_error)
        elif not resolved.dimensions:
            return plain.set_params(**resolved.fixed)  # The user fixed all hyperparameters.
        elif isinstance(self.tuner.search, GridSearch):
            search = GridSearch()
        else:
            search = None if self.tuner.search is None else clone(self.tuner.search)
        return Tuner(
            plain,
            search=search,
            space=given or None,
            criterion=self.criterion,
            cv=FixedFolds(settings.folds),
            scale_space_to_data=self.tuner.scale_space_to_data,
            random_state=settings.random_state,
            n_jobs=settings.n_jobs,
            verbose=2 if settings.verbose == 2 else 0,
        )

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
                given = self._space_of(model) if model.exhaustive_search_only else {}
                possible = model._space_limits(settings.smallest_fold, widths[source])
                for name in given:
                    limit = possible.get(name)
                    space = resolve_space(self.without_ignored_values(model), given, None)
                    if limit is not None and max(space.dimensions[name].to_list()) > limit:
                        reduced.setdefault(name, []).append(f"{limit} for {source}")
        return [
            f"{name} is limited by the size of the data to {', '.join(dict.fromkeys(limits))}"
            for name, limits in reduced.items()
        ]

    def smallest_value(self, model: BaseModel) -> int:
        """Return the smallest number of latent variables that the search may select."""
        if not model.exhaustive_search_only:
            return 1
        plain, given = self.without_ignored_values(model), self._space_of(model)
        space = resolve_space(plain, given, None, allow_fixed=True)
        return min((min(dimension.to_list()) for dimension in space.dimensions.values()), default=1)

    def without_ignored_values(self, model: BaseModel) -> BaseModel:
        """Return a copy in which the values that are going to be searched are the default ones."""
        standard, given = type(model)().get_params(deep=False), self._space_of(model)
        searched = [name for name in model.default_space() if name not in given]
        if not self._is_searched(model):
            searched = []
        return clone(model).set_params(**{name: standard[name] for name in searched})

    def _exhaustive_space(
        self, model: Any, given: dict, resolved: Any, settings: Settings, n_columns: int | None
    ) -> dict[str, Any]:
        """Restrict the interval given by the user to what the model accepts."""
        owner = type(model).__name__
        for name, value in given.items():
            dimension = resolved.dimensions.get(name)
            options = [] if dimension is None else dimension.to_list()
            if len(set(options)) < 2:
                raise ValueError(
                    f"space[{owner!r}][{name!r}] = {value!r} leaves nothing to be chosen. In data "
                    "fusion, this number is always selected by cross-validation. Give an interval "
                    "such as (1, 10), or a list with at least 2 options."
                )
            if n_columns is None:
                continue
            limit = model._space_limits(settings.smallest_fold, n_columns).get(name)
            allowed = [option for option in options if limit is None or option <= limit]
            if not allowed:
                raise ValueError(
                    f"space[{owner!r}][{name!r}] = {value!r}: the model receives {n_columns} "
                    f"columns here and accepts at most {limit} latent variables. Start the interval "
                    f"at 1, e.g. (1, {max(options)})."
                )
            if len(allowed) < len(options):
                return {**given, name: Choice(tuple(allowed))}
        return given

    def _space_of(self, model: BaseModel) -> dict[str, Any]:
        """Return what the user gave for the class of the model."""
        space = self.tuner.space if self.active else None
        return dict((space or {}).get(type(model).__name__, {}))

    def _is_searched(self, model: BaseModel) -> bool:
        """Tell whether the hyperparameters of a model are subject to a search."""
        return bool(model.parameter_kinds) and (self.active or model.exhaustive_search_only)

    def _ignored_values(self, model: BaseModel) -> dict[str, Any]:
        """Return the values set in the constructor that the search is going to replace."""
        if not self._is_searched(model):
            return {}
        given = self._space_of(model)
        current, standard = model.get_params(deep=False), type(model)().get_params(deep=False)
        return {
            name: current[name]
            for name in model.default_space()
            if name not in given and current[name] != standard[name]
        }

    @staticmethod
    def _describe_values(model: BaseModel) -> str:
        """Write a model with the values of its main hyperparameters."""
        values = {name: getattr(model, name) for name in model.default_space()}
        return f"{type(model).__name__}({format_params(values)})"

    @property
    def _one_standard_error(self) -> bool:
        """Whether the simplest model within one standard error was requested."""
        return self.active and bool(getattr(self.tuner.search, "one_standard_error", False))
