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

With ``tuner=None``, nothing is optimized. PLS and PCR differ only in the strategy: all numbers of latent
variables, or of principal components, are tried, whatever the ``search`` of the tuner.

The **extractor** of the mid level may declare settings of its own
(:class:`~auto_datafusion.fusion.extractors.PLSExtractor` and
:class:`~auto_datafusion.fusion.extractors.PCRExtractor`). Each one prevails over the corresponding setting
of the tuner, and what is not declared follows the rule above. An interval declared there is searched even with
``tuner=None``.

A model **without default intervals** is optimized only if the space has an entry for it. Otherwise it
keeps its values, and the other models are optimized normally. A warning is issued if these values were
chosen by nobody, as in ``Ridge()``. ``LinearRegression``, which needs no optimization, is the exception.

Names in the space
------------------
The tuner may be the same for several fusions, so that its space may mention models that one of them does
not have. This causes only a warning. Names that are almost certainly mistakes, such as ``"Rigde"`` when
the fusion has a ``Ridge``, or ``"SVM"``, are refused, because the model would silently be optimized
with other intervals.
"""

from __future__ import annotations

import contextlib
import difflib
import inspect
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.base import clone

from .._notices import (
    WHERE,
    explain_equivalent_values,
    explain_fixed_model,
    explain_reduced_search,
    explain_selection_without_effect,
    explain_tuned_model,
    explain_unknown_model,
    explain_unused_entry,
    is_written,
    shortened,
    single_effects,
)
from ..models.base import Regressor, describe_model, name_of
from ..models.profiles import NO_PROFILE, PROFILES
from ..search import GeneticSearch, GridSearch, RandomSearch, SearchStrategy
from ..spaces import Choice, ResolvedSpace, describe_use, resolve_space
from ..tasks import REGRESSION, Folds
from ..tuning import Tuner
from ._checks import Problems, is_off
from .extractors import Extractor, PCRExtractor, PLSExtractor, declared_in, has_own_selection, label_of_model, plain

__all__ = ["FixedFolds", "Settings", "SharedTuner"]

# Settings that belong to the fusion class, because they must be the same for all models.
_RESERVED = ("cv", "random_state", "n_jobs", "verbose")

# Usual abbreviations of the models that have a profile, which are not the names of their classes.
_ABBREVIATIONS = {
    "pls": "PLSRegression",
    "svm": "SVR",
    "rf": "RandomForestRegressor",
    "mlr": "LinearRegression",
}

# Names with which a user may try to give instructions to the extractor in the space of the tuner.
_EXTRACTOR_NAMES = {
    "extractor": PLSExtractor.__name__,
    "plsextractor": PLSExtractor.__name__,
    "pcrextractor": PCRExtractor.__name__,
}

# A name with at least this similarity to that of a model of the fusion is a mistake. Of the 2,970 pairs of
# regressors of scikit-learn, 33 are more similar than this, such as Ridge and RidgeCV.
_SIMILAR = 0.8

# Label of a source or combination, its model and the number of columns that reach the estimator.
Entry = tuple[str, Regressor, int]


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

    @property
    def smallest(self) -> int:
        """Number of samples of the smallest training fold."""
        return min(train.size for train, _ in self.folds)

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
        return FixedFolds(self.folds).smallest


class _SilentTuner(Tuner):
    """Tuner of one model of a fusion, which has already explained the decisions to the user."""

    _explains = False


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
                f"tuner contains a model ({name_of(tuner.model)}). In data fusion, the tuner "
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

    def check_space(self, models: Mapping[str, Sequence[Regressor]], problems: Problems) -> None:
        """Verify the names of the search space, which are those of the model classes."""
        space = self.tuner.space
        if space is None:
            return
        present = {name_of(model): model for group in models.values() for model in group}
        known = {**_models_with_profile(), **present}
        example = next((name for name, model in present.items() if model.default_space()), "SVR")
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
            every = {**present, **known}
            owner = next(name for name, model in every.items() if flat[0] in model.parameter_kinds)
            content = {name: space[name] for name in flat}
            problems.add(
                "In data fusion, the space of the tuner is separated by model, because the tuner "
                f"serves several models. Use space={{{owner!r}: {content!r}}}."
            )
            return
        for name, content in space.items():
            if name not in known and str(name).lower() in _EXTRACTOR_NAMES:
                problems.add(
                    f"The space of the tuner mentions {name!r}, but it is separated by model class. Give the "
                    "settings of the extractor in its own argument: "
                    f"MidLevelFusion(extractor={_EXTRACTOR_NAMES[str(name).lower()]}((1, 15)), ...)."
                )
                continue
            meant = None if name in known else intended_model(name, present)
            if meant or (name not in known and not isinstance(content, Mapping)):
                hint = f" Did you mean {meant!r}?" if meant else ""
                problems.add(
                    f"The space of the tuner mentions {name!r}, which is not a model of this fusion.{hint} "
                    f"Models of this fusion: {', '.join(present)}."
                )
            elif not isinstance(content, Mapping):
                problems.add(
                    f"space[{name!r}] must be a dictionary of hyperparameters, got {content!r}."
                )

    def notices(self, models: Mapping[str, Sequence[Regressor]]) -> tuple[list[str], list[str]]:
        """Return the messages and the warnings that explain what is optimized and what is not."""
        every = [(argument, model) for argument, group in models.items() for model in group]
        concerned = [(argument, model) for argument, model in every if self._concerned(model)]
        # The same explanation is given once, with all the arguments that it concerns.
        places: dict[str, list[str]] = {}
        for argument, model in concerned:
            for text in self._explain(model):
                places.setdefault(text, []).append(argument)
        for argument, model in every:
            unknown = model.profile is NO_PROFILE and self._space_of(model) is None
            if self.active and unknown and not model._changed_parameters():
                places.setdefault(explain_unknown_model(model), []).append(argument)
        warnings = _with_places(places)
        warnings += self._unused_entries([model for _, model in every])
        tuned = [model for _, model in concerned if self.is_searched(model)]
        fixed = [model for _, model in concerned if not self.is_searched(model)]
        described: dict[str, list[str]] = {}
        for argument, model in concerned:
            if self.is_searched(model):
                described.setdefault(self._describe(model), []).append(argument)
                warnings += explain_reduced_search(self.tuner.search, model, self._resolved(model))
        messages = _with_places(described)
        if fixed:
            listed = dict.fromkeys(describe_model(self.effective(model)) for model in fixed)
            reason = "" if self.active else " (tuner turned off)"
            messages.append(f"Not optimized{reason}: {'; '.join(listed)}")

        searched = _class_names(model for model in tuned if not model.exhaustive_search_only)
        complete = [model for model in tuned if model.exhaustive_search_only]
        exhaustive, counted = _class_names(complete), _counted_by(complete)
        search = self.tuner.search
        if exhaustive and isinstance(search, (RandomSearch, GeneticSearch)):
            requested, names = type(search).__name__, ", ".join(exhaustive)
            if searched:
                messages.append(
                    f"{names}: all numbers of {counted} are tried; {requested} applies to "
                    f"{', '.join(searched)}"
                )
            else:
                warnings.append(
                    f"{requested} has no effect in this fusion, since {names} always "
                    f"{'tries' if len(exhaustive) == 1 else 'try'} all "
                    f"numbers of {counted} and no other model is optimized."
                )
        if self.active and search is not None and not tuned:
            warnings.append(
                f"{type(search).__name__} has no effect in this fusion, since no model is optimized."
            )
        if self._one_standard_error and searched:
            messages.append(
                f"one_standard_error applies to {', '.join(exhaustive)}; {', '.join(searched)}: the "
                "candidate with the smallest error is selected"
            )
        present = _class_names(model for _, model in every)
        absent = [name for name in (self.tuner.space or {}) if name not in present]
        if absent:
            warnings.append(
                f"The space of the tuner mentions {', '.join(absent)}, which is not used in this "
                f"fusion. Models of this fusion: {', '.join(present)}."
            )
        return list(dict.fromkeys(messages)), list(dict.fromkeys(warnings))

    def _explain(self, model: Regressor) -> list[str]:
        """Return the warnings about the values that one model is going to use."""
        rewrite = model.rewritten if isinstance(model, Extractor) else None
        if self._decides(model):
            given, resolved = self._space_of(model), self._resolved(model)
            found = explain_tuned_model(model, given, resolved, shared=True, rewrite=rewrite)
        else:
            found = explain_fixed_model(model, shared=True, rewrite=rewrite)
        useless = [name for name in ("criterion", "cv") if name in declared_in(model)]
        if useless and not self.is_searched(model):
            components = model.profile.components
            found.append(explain_selection_without_effect(label_of_model(model), useless, components))
        return found

    def _unused_entries(self, models: Sequence[Regressor]) -> list[str]:
        """Return the warnings about items of the space that the declarations of the extractors replace."""
        found = []
        for owner, content in (self.tuner.space or {}).items():
            group = [declared_in(model) for model in models if name_of(model) == owner]
            unused = [name for name in content if group and all(name in declared for declared in group)]
            if unused:
                found.append(explain_unused_entry(owner, unused))
        return found

    def _describe(self, model: Regressor) -> str:
        """Return the message about what is searched in one model."""
        owner, own = name_of(model), has_own_selection(model)
        text = f"{label_of_model(model)}{WHERE if own else ''}: {describe_use(model, self._resolved(model))}"
        if self.tuner.space and self._space_of(model) is None:
            text += f" | default space, because the space of the tuner has no entry for {owner}"
        if own:
            declared = declared_in(model)
            listed = [f"{name}={declared[name]!r}" for name in ("n_components", "criterion") if name in declared]
            if "cv" in declared:
                listed.append(f"{declared['cv'].get_n_splits()} folds")
            text += f" | declared in the extractor, which prevails over the tuner: {', '.join(listed)}"
        return text

    def check_strategy(self, models: Mapping[str, Sequence[Regressor]], problems: Problems) -> None:
        """Verify options of the strategy that depend on the models present."""
        group = [model for models_ in models.values() for model in models_]
        applicable = any(m.exhaustive_search_only and self.is_searched(m) for m in group)
        if self._one_standard_error and not applicable:
            problems.add(
                "GridSearch(one_standard_error=True) applies only to the number of latent variables of "
                "PLSRegression, or of principal components of PCR, which is not optimized in this fusion."
            )

    # ------------------------------------------------------------------------------ application
    def assign(self, model: Regressor, settings: Settings, n_columns: int | None = None) -> Any:
        """Return the model ready to be trained: within its own tuner, or as it is.

        ``n_columns`` is the number of columns that the model receives. It limits the number of
        latent variables of PLS and of principal components of PCR.
        """
        if not (self._decides(model) and self._concerned(model)):
            return plain(model)
        ready, given = plain(self.without_ignored_values(model)), self._space_of(model)
        resolved, declared = resolve_space(ready, given, None, allow_fixed=True), declared_in(model)
        if not resolved.dimensions:
            self._check_fixed(model, resolved.fixed, settings, n_columns)
            return ready.set_params(**resolved.fixed)
        if model.exhaustive_search_only:
            given = self._possible_space(model, given, resolved, settings, n_columns)
            search: Any = GridSearch(one_standard_error=self._one_standard_error)
        elif isinstance(self.tuner.search, GridSearch):
            search = GridSearch()
        else:
            search = None if self.tuner.search is None else clone(self.tuner.search)
        return _SilentTuner(
            ready,
            search=search,
            space=given,
            criterion=declared.get("criterion", self.criterion),
            cv=declared.get("cv", FixedFolds(settings.folds)),
            scale_space_to_data=self.tuner.scale_space_to_data,
            random_state=settings.random_state,
            n_jobs=settings.n_jobs,
            verbose=2 if settings.verbose == 2 else 0,
        )

    def is_searched(self, model: Regressor) -> bool:
        """Tell whether any hyperparameter of a model is subject to a search."""
        if not (self._decides(model) and self._concerned(model)):
            return False
        try:
            return bool(self._resolved(model).dimensions)
        except (ValueError, TypeError):
            return True  # The mistake in the space is reported by the verification of the model.

    def limits(self, entries: Iterable[Entry], settings: Settings) -> tuple[list[str], list[str]]:
        """Explain which matrices are too small for what is searched.

        There are two cases: intervals of components that exceed the size of the data, and values
        that are all equivalent when there are few columns. The first list contains the messages, about
        the default intervals; the second one, the warnings, about those written by the user.
        """
        reduced: dict[tuple[str, str, bool], dict[int, list[str]]] = {}
        equivalent: dict[tuple[str, str, Any, bool], dict[int, list[str]]] = {}
        enumerated = isinstance(self.tuner.search, GridSearch)
        for label, model, n_columns in entries:
            if not self.is_searched(model):
                continue
            owner, given, resolved = label_of_model(model), self._space_of(model), self._resolved(model)
            possible = model._space_limits(self._smallest_fold(model, settings), n_columns)
            for name, limit in possible.items():
                dimension = resolved.dimensions.get(name)
                if dimension is not None and max(dimension.to_list()) > limit:
                    key = (owner, name, is_written(model, given, name))
                    reduced.setdefault(key, {}).setdefault(limit, []).append(label)
            for name, effect in single_effects(model, resolved, n_columns, enumerated).items():
                found = (owner, name, effect, is_written(model, given, name))
                equivalent.setdefault(found, {}).setdefault(n_columns, []).append(label)
        messages: list[str] = []
        warnings: list[str] = []
        for (owner, name, written), limits in reduced.items():
            listed = "; ".join(f"{limit} for {shortened(labels)}" for limit, labels in limits.items())
            text = f"{owner}: {name} is limited by the size of the data to {listed}"
            (warnings if written else messages).append(text)
        for (owner, name, effect, written), columns in equivalent.items():
            text = explain_equivalent_values(owner, name, effect, columns, written)
            (warnings if written else messages).append(text)
        return messages, warnings

    def possible_sizes(self, model: Regressor, settings: Settings, n_columns: int) -> tuple[int, int]:
        """Return the smallest and the largest number of components that a model may have.

        Impossible numbers are replaced, since the verification of the source reports them. The number of
        scores of a model that is neither PLS nor PCR is unknown until it is trained.
        """
        if not model.exhaustive_search_only:
            return 1, n_columns
        (name,) = model.default_space()
        if self.is_searched(model):
            numbers = self._resolved(model).dimensions[name].to_list()
        else:
            numbers = [self.effective(model).hyperparameters()[name]]
        if not all(isinstance(number, (int, np.integer)) for number in numbers):
            return 1, n_columns
        limit = model._space_limits(self._smallest_fold(model, settings), n_columns).get(name, max(numbers))
        smallest, largest = (max(1, min(number, limit)) for number in (min(numbers), max(numbers)))
        return smallest, largest

    def without_ignored_values(self, model: Regressor) -> Regressor:
        """Return a copy in which the values replaced by the tuner are the default ones."""
        if not self._decides(model):
            return clone(model)
        standard, given = model._standard_values(), self._space_of(model)
        replaced = model.default_space() if given is None else given
        names = [name for name in replaced if name in model.parameter_kinds]
        return clone(model).set_params(**{name: standard[name] for name in names})

    def _resolved(self, model: Regressor) -> ResolvedSpace:
        """Return what is searched and what is fixed in a model, before the limits of the data."""
        plain, given = self.without_ignored_values(model), self._space_of(model)
        return resolve_space(plain, given, None, allow_fixed=True)

    def effective(self, model: Regressor) -> Regressor:
        """Return a model with the values that it is going to use, except those that are searched."""
        if not self._decides(model):
            return clone(model)
        return self.without_ignored_values(model).set_params(**self._resolved(model).fixed)

    def _check_fixed(
        self, model: Regressor, fixed: dict[str, Any], settings: Settings, n_columns: int | None
    ) -> None:
        """Refuse a value fixed for all models of a class that one of them cannot have."""
        if n_columns is None:
            return
        owner = name_of(model)
        limits = model._space_limits(self._smallest_fold(model, settings), n_columns)
        for name, limit in limits.items():
            number = fixed.get(name)
            if isinstance(number, (int, np.integer)) and number > limit:
                if isinstance(model, Extractor):
                    interval = f"(1, {number})"
                    if name in declared_in(model):
                        interval = f"{model.settings_name}({interval})"
                    raise ValueError(
                        f"{name}={number!r} is too large: this source has {n_columns} columns and accepts at most "
                        f"{limit} {model.profile.components}. The extractor is the same for all sources: use a "
                        f"number up to {limit}, or an interval, e.g. {interval}, in which each source tries only "
                        "the numbers that it accepts."
                    )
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
        declared = declared_in(model)
        if given is None and "cv" in declared:  # Its folds may accept more than those of the fusion.
            given = model.default_space()
        if given is None or n_columns is None:
            return given
        owner = name_of(model)
        limits = model._space_limits(self._smallest_fold(model, settings), n_columns)
        for name, dimension in resolved.dimensions.items():
            options, limit = dimension.to_list(), limits.get(name)
            allowed = [option for option in options if limit is None or option <= limit]
            if not allowed:
                place = f"{name}=" if name in declared else f"space[{owner!r}][{name!r}] = "
                raise ValueError(
                    f"{place}{given[name]!r}: the model receives {n_columns} "
                    f"columns here and accepts at most {limit} {model.profile.components}. Start the interval "
                    f"at 1, e.g. (1, {max(options)})."
                )
            if len(allowed) < len(options):
                return {**given, name: Choice(tuple(allowed))}
        return given

    def _concerned(self, model: Regressor) -> bool:
        """Tell whether there is anything to optimize, to replace or to explain in a model.

        It is false for a model without a default space that keeps the values of the library, such as
        ``LinearRegression()`` when the space of the tuner does not mention it.
        """
        return bool(model.default_space() or self._space_of(model) or model._changed_parameters())

    def _decides(self, model: Regressor) -> bool:
        """Tell whether the tuner, or the model itself, states what to do with the hyperparameters."""
        return self.active or "n_components" in declared_in(model)

    def _space_of(self, model: Regressor) -> dict[str, Any] | None:
        """Return what the user gave for the model; ``None`` if it is not mentioned.

        It is the entry of its class in the space of the tuner, whose items are replaced by those that an
        extractor declares. The scaling that it declares is already in the model.
        """
        space, declared = self.tuner.space if self.active else None, declared_in(model)
        entry = space.get(name_of(model)) if isinstance(space, Mapping) else None
        own = {name: declared[name] for name in ("n_components",) if name in declared}
        if entry is None and not own:
            return None
        given = {} if entry is None else dict(entry)
        return {name: value for name, value in given.items() if name not in declared} | own

    def uses_own_folds(self, model: Regressor) -> bool:
        """Tell whether the search of a model is done in other folds than those of the fusion."""
        return "cv" in declared_in(model) and self.is_searched(model)

    @staticmethod
    def _smallest_fold(model: Regressor, settings: Settings) -> int:
        """Return the size of the smallest training fold in which the model is going to be fitted."""
        own = declared_in(model).get("cv")
        return settings.smallest_fold if own is None else min(own.smallest, settings.smallest_fold)

    @property
    def _one_standard_error(self) -> bool:
        """Whether the simplest model within one standard error was requested."""
        return self.active and bool(getattr(self.tuner.search, "one_standard_error", False))


def intended_model(name: Any, present: Iterable[str]) -> str | None:
    """Return the model that a wrong name certainly means, ``None`` if it may be another model.

    ``present`` contains the names of the models of the fusion.
    """
    given, options = str(name).lower(), {option.lower(): option for option in present}
    if usual := _ABBREVIATIONS.get(given.removesuffix("regressor")):  # "SVM" or "SVMRegressor"
        return usual
    close = [option for option in options if given and option.startswith(given)]
    close = close or difflib.get_close_matches(given, options, n=1, cutoff=_SIMILAR)
    return options[close[0]] if close else None


def _models_with_profile() -> dict[str, Regressor]:
    """Return one model of each class that has a profile, by name."""
    found = {}
    for kind in PROFILES:
        with contextlib.suppress(TypeError):  # The constructor has mandatory arguments.
            found[kind.__name__] = Regressor(kind())
    return found


def _with_places(texts: Mapping[str, Iterable[str]]) -> list[str]:
    """Write in each text the arguments that it concerns, without repetitions."""
    return [
        text.replace(WHERE, f" ({', '.join(dict.fromkeys(arguments))})") for text, arguments in texts.items()
    ]


def _counted_by(models: Iterable[Regressor]) -> str:
    """Return what the numbers tried in some models count, such as latent variables."""
    return " or ".join(dict.fromkeys(model.profile.components for model in models))


def _class_names(models: Iterable[Regressor]) -> list[str]:
    """Return the names of the classes, without repetitions."""
    return list(dict.fromkeys(name_of(model) for model in models))
