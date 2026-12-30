"""Explanations of values that are not used as they were written (internal module).

Purpose
-------
The value of a hyperparameter may come from three places: the space of the tuner, the constructor of
the model and the default of the library. This module compares what the user wrote with what is going
to be used, and explains each difference. Individual models and data fusion use the same functions, so
that a situation is always described in the same way.

Warnings and messages
---------------------
========  ==========================================================================================
Kind      Situation
========  ==========================================================================================
warning   something written by the user is ignored, replaced or reduced, or nobody chose an important
          value; issued whatever the value of ``verbose``
message   the package describes what it does by default; shown if ``verbose`` is at least 1
========  ==========================================================================================

Rules
-----
The explanations follow what each :class:`~auto_datafusion.models.base.Regressor` states about its model
(``parameter_kinds``, ``technical_parameters``, ``default_space``, ``exhaustive_search_only``,
``_inactive_parameters`` and ``_effective_value``), and never the name of its class. They hence apply to any
model.

A value equal to the default of the library is treated as if it had not been written, because
scikit-learn stores the values of a constructor, not whether they were given. In a data fusion, the same
is true of ``PLSRegression(scale=False)``, which is the default model of its arguments.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any

from sklearn.base import clone

from ._logging import format_params, format_value, same_value
from ._steps import explain_undone_scaling
from .search import RandomSearch, SearchStrategy, possible_combinations
from .spaces import (
    Choice,
    Integer,
    Real,
    ResolvedSpace,
    deciding_options,
    ineffective_names,
    probe_values,
    unit_dependent_values,
)

__all__ = [
    "WHERE",
    "explain_equivalent_values",
    "explain_fixed_model",
    "explain_reduced_search",
    "explain_selection_without_effect",
    "explain_tuned_model",
    "explain_unknown_model",
    "explain_unused_entry",
    "is_written",
    "shortened",
    "single_effects",
]

# Mark placed after the name of the model, replaced by the arguments of a fusion that contain it.
WHERE = "<where>"

# Function that writes the same values in the class of the settings (PLSExtractor or PCRExtractor), for a model in
# the argument ``extractor``. It returns ``None`` if that class cannot represent the model.
Rewrite = Callable[[Mapping[str, Any]], str | None]

_DELIBERATE = "If this choice is deliberate, disregard this warning."

# Difference between the default PLS of the data fusion classes and that of scikit-learn.
_DEFAULT_OF_THE_FUSIONS = {"scale": False}


# ------------------------------------------------------------------------------------ constructor
def explain_fixed_model(
    model: Any, shared: bool = False, rewrite: Rewrite | None = None
) -> list[str]:
    """Explain the values of a model that is used without a tuner.

    ``shared`` tells whether the model belongs to a data fusion. In the texts, :data:`WHERE` marks the
    place of the arguments of the fusion. ``rewrite`` is given for the extractors, whose solutions mention
    their own class.
    """
    owner = model.name
    reason = "the tuner is turned off" if shared else "there is no tuner"
    nothing = ResolvedSpace({}, {})
    found = _without_effect(model, None, nothing)
    if values := _chosen_by_nobody(model, {}, nothing):
        tuner = "tuner=Tuner()" if shared else f"Tuner({owner}())"
        found.append(
            f"{owner}{WHERE} is going to use {format_params(values)}, the default of the library, "
            f"because {reason}. {_unit_of_y(values)} Give {_listed(values)} in the constructor, or "
            f"optimize {'it' if len(values) == 1 else 'them'} with {tuner}. {_DELIBERATE}"
        )
    found += _number_by_default(model, reason, shared, rewrite)
    # In a data fusion, the steps depend on the source and are explained by the fusion itself.
    return found if shared else found + explain_undone_scaling([("", model)])


def explain_tuned_model(
    model: Any,
    given: Mapping[str, Any] | None,
    space: ResolvedSpace,
    shared: bool = False,
    rewrite: Rewrite | None = None,
) -> list[str]:
    """Explain the values of a model that is given to a tuner.

    ``given`` is the space written by the user for this model, ``None`` if there is none, and ``space``
    is what is going to be searched and fixed. In a data fusion (``shared``), the tuner serves several
    models, and :data:`WHERE` marks the place of the arguments that contain this one. ``rewrite`` is given for
    the extractors, whose solutions mention their own class.
    """
    owner = model.name
    found = _replaced(model, given, space, shared, rewrite) + _without_effect(model, given, space)
    found += _technical(model, space)
    if shared and given and not space.dimensions and not _useless_entries(model, given, space):
        found += _only_fixed_values(model, given)
    if values := _chosen_by_nobody(model, given, space):
        found.append(
            f"{owner}{WHERE} is going to use {format_params(values)}, the default of the library, "
            f"because space does not mention {_listed(values)}. {_unit_of_y(values)} Give intervals or "
            "values of your own in space, values in the constructor, or start from the default "
            f"intervals: {{**Regressor({owner}()).default_space(), ...}}."
        )
    if shared and given is not None and not given:
        found += _number_by_default(model, "its space is empty", shared, rewrite)
    # The space may contain the value of ``scale``.
    complete = clone(model).set_params(**space.fixed)
    return found if shared else found + explain_undone_scaling([("", complete)])


def explain_unknown_model(model: Any) -> str:
    """Explain that a model without a default space keeps its values in a data fusion."""
    owner = model.name
    return (
        f"{owner}{WHERE} is not going to be optimized, because the package has no default space for it, and "
        "is going to use the default values of its library. State what to optimize, e.g. "
        f"tuner=Tuner(space={{{owner!r}: {{...}}}}), write the values in the constructor, or confirm the "
        f"default ones with an empty entry: {{{owner!r}: {{}}}}."
    )


def explain_selection_without_effect(owner: str, names: Iterable[str], components: str) -> str:
    """Explain that the criterion or the folds of an extractor are not used, because nothing is searched.

    ``components`` is what the extractor counts, such as latent variables.
    """
    names = list(names)
    return (
        f"{_listed(names)} declared in {owner}{WHERE} {_has(names)} no effect, because its number of "
        f"{components} is not searched. Declare the numbers to be tried, e.g. {owner}((1, 10), ...), or remove "
        f"{_listed(names)}."
    )


def explain_unused_entry(owner: str, names: Iterable[str]) -> str:
    """Explain that items of the space are not used, because every extractor declares its own."""
    names = list(names)
    return (
        f"The space of the tuner gives {_listed(names)} to {owner}, but no model of this fusion uses "
        f"{'it' if len(names) == 1 else 'them'}, because the extractor declares its own. Remove "
        f"{_listed(names)} from the entry {owner!r} of space."
    )


def _replaced(
    model: Any,
    given: Mapping[str, Any] | None,
    space: ResolvedSpace,
    shared: bool,
    rewrite: Rewrite | None,
) -> list[str]:
    """Explain the values of the constructor that the space replaces."""
    owner, changed = model.name, model._changed_parameters()
    if shared and changed == _DEFAULT_OF_THE_FUSIONS:
        return []  # The user did not write this value.
    useless = ineffective_names(model, space)
    searched = {name: value for name, value in changed.items() if name in space.dimensions}
    fixed = {
        name: value
        for name, value in changed.items()
        if name in space.fixed and name not in useless and not same_value(name, value, space.fixed[name])
    }
    names = [*searched, *fixed]
    if not names:
        return []
    if given is None:
        return [_replaced_by_the_default_space(model, searched, shared, rewrite)]
    if own := rewrite and rewrite({name: changed[name] for name in names}):
        solution = f"To keep the {_value(names)}, use {own} instead of {owner}."
    elif shared and set(names) >= set(given):
        solution = f"To use the values of the constructors, use tuner=Tuner(space={{{owner!r}: {{}}}})."
    elif shared:
        solution = (
            f"To use the values of the constructors, remove {_listed(names)} from the entry {owner!r} "
            "of space."
        )
    elif set(searched) >= set(space.dimensions):
        solution = f"To keep the {_value(searched)}, use {owner} directly, without a tuner."
    else:
        solution = f"To keep the {_value(names)}, remove {_listed(names)} from space."
    found = []
    if searched:
        found.append(
            f"{format_params(searched)} set in {owner}{WHERE} will be ignored, because space "
            f"optimizes {_listed(searched)}. {solution}"
        )
    if fixed:
        new = format_params({name: space.fixed[name] for name in fixed})
        text = f"{format_params(fixed)} set in {owner}{WHERE} will be replaced by {new}, fixed in space"
        found.append(
            f"{text} for every {owner} of the fusion. {solution}"
            if shared
            else f"{text}. To avoid ambiguity, write the value in only one place."
        )
    return found


def _replaced_by_the_default_space(
    model: Any, values: Mapping[str, Any], shared: bool, rewrite: Rewrite | None
) -> str:
    """Explain the values that are ignored because the space does not mention the model."""
    owner = model.name
    added = "".join(f", {name!r}: {value!r}" for name, value in values.items())
    text = (
        f"{format_params(values)} set in {owner}{WHERE} will be ignored, because the tuner optimizes "
    )
    if own := rewrite and rewrite(values):
        return text + (
            f"all hyperparameters of the default space when space has no entry for {owner}. To keep the "
            f"{_value(values)}, use {own} instead of {owner}."
        )
    if shared:
        text += (
            f"all hyperparameters of the default space when space has no entry for {owner}. To optimize "
            f"nothing in this model, use tuner=Tuner(space={{{owner!r}: {{}}}})."
        )
        if not model.exhaustive_search_only:
            text += (
                f" To keep only the {_value(values)} given, use {{{owner!r}: "
                f"{{**Regressor({owner}()).default_space(){added}}}}}."
            )
        return text
    if model.exhaustive_search_only:
        return text + f"this hyperparameter. To keep the value, use {owner} directly, without a tuner."
    return text + (
        f"all hyperparameters of the default space when space is not given. To keep the {_value(values)} "
        f"and optimize the others, use space={{**Regressor({owner}()).default_space(){added}}}."
    )


def _only_fixed_values(model: Any, given: Mapping[str, Any]) -> list[str]:
    """Explain that a space without intervals prevents the optimization of a model of a fusion."""
    owner = model.name
    if not set(model.default_space()) - set(given):
        return []
    added = "".join(f", {name!r}: {value!r}" for name, value in given.items())
    return [
        f"{owner} will not be optimized, because its space contains only fixed values. "
        f"To optimize the others, use {{{owner!r}: {{**Regressor({owner}()).default_space(){added}}}}}."
    ]


def _number_by_default(
    model: Any, reason: str, shared: bool, rewrite: Rewrite | None = None
) -> list[str]:
    """Explain the use of a number of latent variables, or of principal components, that nobody chose."""
    number = {name: model.hyperparameters()[name] for name in model.default_space()}
    if not model.exhaustive_search_only or number.keys() & model._changed_parameters().keys():
        return []
    owner = model.name
    kept = "".join(f", {name}={value!r}" for name, value in model._changed_parameters().items())
    tuner = "let the tuner choose it" if shared else f"let Tuner({owner}({kept[2:]})) choose it"
    example = f"{owner}(4{kept})"
    if own := rewrite and rewrite(dict.fromkeys(number, 4)):
        example = f"{own}, or an interval, e.g. {rewrite(dict.fromkeys(number, (1, 10)))}"
    return [
        f"{owner}{WHERE} is going to use {format_params(number)}, the default of "
        f"the library, because {reason}. Give the number suitable for the data, e.g. {example}, or "
        f"{tuner}. {_DELIBERATE}"
    ]


def _chosen_by_nobody(
    model: Any, given: Mapping[str, Any] | None, space: ResolvedSpace
) -> dict[str, Any]:
    """Return the values of the library that depend on the unit of ``y`` and have an effect."""
    useless = ineffective_names(model, space)
    values = unit_dependent_values(model, given)
    return {name: value for name, value in values.items() if name not in useless}


def _unit_of_y(names: Iterable[str]) -> str:
    """Explain why a value of the library may be unsuitable for the target."""
    return (
        f"Suitable values of {_listed(names)} depend on the unit of y, so the errors may be much larger "
        "than necessary."
    )


def _technical(model: Any, space: ResolvedSpace) -> list[str]:
    """Explain that the values of a technical parameter to be compared give the same predictions."""
    names = [name for name in space.dimensions if name in model.technical_parameters]
    if not names:
        return []
    owner, one = model.name, len(names) == 1
    return [
        f"The space of the tuner optimizes {_listed(names)}, which {'does' if one else 'do'} not change "
        f"the predictions of {owner}{WHERE}, so all {'its' if one else 'their'} options are equivalent. "
        f"Remove {_listed(names)} from space, or give {'it' if one else 'each of them'} a single value."
    ]


# --------------------------------------------------------------------------- values without effect
def _without_effect(
    model: Any, given: Mapping[str, Any] | None, space: ResolvedSpace
) -> list[str]:
    """Explain the values that others make useless, such as ``gamma`` with the linear kernel."""
    owner, useless = model.name, ineffective_names(model, space)
    values = {
        name: value
        for name, value in model._changed_parameters().items()
        if name in useless and name not in (given or {})
    }
    options = deciding_options(model, space)
    reason = " and ".join(f"{key}={' or '.join(map(str, chosen))}" for key, chosen in options.items())
    reason = reason or "the other hyperparameters"
    change = f", or choose another value of {_listed(options)}" if options else ""
    found = []
    if values:
        found.append(
            f"{format_params(values)} set in {owner}{WHERE} {_has(values)} no effect with {reason}. "
            f"Remove {_listed(values)}{change}."
        )
    if entries := _useless_entries(model, given, space):
        nothing = "" if space.dimensions else ", so nothing will be optimized in this model"
        found.append(
            f"The space of the tuner contains {_listed(entries)}, which {_has(entries)} no effect on "
            f"{owner}{WHERE} with {reason}{nothing}. Remove {_listed(entries)} from space{change}."
        )
    return found


def _useless_entries(
    model: Any, given: Mapping[str, Any] | None, space: ResolvedSpace
) -> list[str]:
    """Name the items without effect that the user wrote in the space."""
    standard = model._standard_values()
    return [
        name
        for name in ineffective_names(model, space)
        if is_written(model, given, name)
        and not (name in space.fixed and same_value(name, space.fixed[name], standard[name]))
    ]


def single_effects(
    model: Any, space: ResolvedSpace, n_features: int, enumerated: bool = False
) -> dict[str, Any]:
    """Return the hyperparameters whose values are all equivalent in data with few columns.

    An example is ``max_features`` from 0.05 to 0.5 with 2 columns: any fraction corresponds to one
    variable. The dictionary contains the equivalent value of each of them. ``enumerated`` tells whether
    the search is exhaustive, in which case only the points tried are examined.
    """
    found = {}
    for name, dimension in space.dimensions.items():
        options = dimension.to_list() if enumerated else probe_values(dimension)
        effects = [model._effective_value(name, value, n_features) for value in options]
        if len(set(map(repr, options))) > 1 and len(set(map(repr, effects))) == 1:
            found[name] = effects[0]
    return found


def explain_equivalent_values(
    owner: str, name: str, effect: Any, columns: Mapping[int, Iterable[str]], written: bool
) -> str:
    """Explain that the values of a hyperparameter to be compared give the same model.

    ``columns`` contains, for each number of columns, the sources or combinations that have it; there
    are none in an individual model. ``written`` tells whether the user wrote the interval, in which
    case the text includes the solution.
    """
    sizes = " or ".join(
        f"{number} column{'s' * (number > 1)}" + (f" ({shortened(labels)})" if labels else "")
        for number, labels in sorted((number, list(labels)) for number, labels in columns.items())
    )
    text = (
        f"{owner}: with {sizes}, all values of {name} in the space are equivalent to "
        f"{name}={format_value(effect, name)}, so optimizing it has no effect"
    )
    if not written:
        return text
    smallest = min(columns)
    if smallest == 1 or not isinstance(effect, int):
        return f"{text}. Remove {name} from space."
    return f"{text}. To compare different models, write integers, e.g. {name!r}: [1, {smallest}]."


# ------------------------------------------------------------------------------------------ search
def explain_reduced_search(
    search: SearchStrategy | None, model: Any, space: ResolvedSpace
) -> list[str]:
    """Explain that the number of candidates chosen by the user exceeds those that exist.

    It does not concern the models whose values are all tried, to which the strategy does not apply.
    """
    if not isinstance(search, RandomSearch) or search.n_iter == RandomSearch().n_iter:
        return []
    if model.exhaustive_search_only:
        return []
    possible = possible_combinations(space)
    if possible is None or possible >= search.n_iter:
        return []
    return [
        f"{search!r} is going to evaluate only {possible} candidates of {model.name}, which are "
        "all the combinations of its space. To evaluate more, give intervals or longer lists."
    ]


def is_written(model: Any, given: Mapping[str, Any] | None, name: str) -> bool:
    """Tell whether the user wrote an item of the space, instead of copying the default one."""
    if given is None or name not in given:
        return False
    value = given[name]
    copied = isinstance(value, (Real, Integer, Choice)) and value == model.default_space().get(name)
    return not copied


# -------------------------------------------------------------------------------------------- text
def _listed(names: Iterable[str]) -> str:
    """Write names as in a sentence: ``C, epsilon and gamma``."""
    *others, last = names
    return f"{', '.join(others)} and {last}" if others else last


def _value(names: Any) -> str:
    """Return the noun that agrees with the number of names."""
    return "value" if len(names) == 1 else "values"


def _has(names: Any) -> str:
    """Return the verb that agrees with the number of names."""
    return "has" if len(names) == 1 else "have"


def shortened(labels: Iterable[str], most: int = 5) -> str:
    """Join labels, without listing dozens of combinations."""
    labels = list(dict.fromkeys(labels))
    rest = f" and {len(labels) - most} more" if len(labels) > most else ""
    return ", ".join(labels[:most]) + rest
