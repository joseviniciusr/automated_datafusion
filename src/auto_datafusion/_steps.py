"""Explanations of the preprocessing steps (internal module).

Purpose
-------
The steps that reach a model may be written in several arguments: those of a data fusion, for each source
and for the fused matrix, and that of the model itself. This module tells the user, before the training,
**which steps are going to be executed, in which order, where each one was written and what they do to one
another**. Individual models, tuners and data fusion use the same functions.

What is explained
-----------------
========  ==========================================================================================
Kind      Content
========  ==========================================================================================
list      all steps in the order of execution, followed by the model that receives the result
note      a step without effect, undone by others or repeated; placed at the end of the list
warning   the same step written in the fusion **and** in the model of a source, or a scaling that the
          model itself undoes; issued whatever the value of ``verbose``
========  ==========================================================================================

How the notes are obtained
--------------------------
The steps are applied to the calibration data, with and without each of them. The rules therefore depend
on what the steps **do**, not on their names, and are also valid for transformers of other libraries:

* a step has no effect if the final matrix is the same without it;
* a step is undone if it gave all columns mean 0 or equal deviations and the final matrix does not have
  this property.

The notes only describe. No step is ever added, removed or reordered, and a failure in the calculation of a
note is ignored.
"""

from __future__ import annotations

import contextlib
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import Any

import joblib
import numpy as np

from .models.base import name_of
from .preprocessing import (
    AutoScaler,
    FrobeniusScaler,
    MeanCenter,
    MinMaxScaler,
    ParetoScaler,
    PoissonScaler,
    PreprocessingChain,
    as_steps,
    describe_step,
)
from .search import preserved_random_state

__all__ = [
    "COLUMN_STEPS",
    "autoscales",
    "describe_path",
    "explain_crossed_steps",
    "explain_undone_scaling",
    "find_notes",
    "group_by_text",
    "in_parentheses",
    "quiet_calculation",
    "same_in_each_source",
    "scaling_undone_afterwards",
    "treats_each_column",
]

# Steps that multiply or shift whole columns, whose scale is replaced by a later autoscaling.
COLUMN_STEPS = (MeanCenter, AutoScaler, ParetoScaler, PoissonScaler, MinMaxScaler, FrobeniusScaler)

# Two matrices are the same if they differ by less than this fraction of their largest value.
_SAME = 1e-8


# ----------------------------------------------------------------------------------------------- list
def describe_path(
    steps: Iterable[Any],
    model: Any = None,
    origins: Sequence[str] | None = None,
    per_source: bool | None = None,
) -> str:
    """Write the steps in the order of execution, followed by the model that receives the result.

    ``origins`` contains the argument in which each step was written. ``per_source`` states whether the
    steps of a fused matrix are executed in each source. It is mentioned only where it matters.
    """
    scopes = {None: "", True: " (each source separately)", False: " (all columns together)"}
    texts = [
        describe_step(step) + ("" if same_in_each_source(step) else scopes[per_source]) for step in steps
    ]
    if origins is not None:
        texts = [f"{text} [{origin}]" for text, origin in zip(texts, origins, strict=True)]
    texts = texts or ["none"]
    if model is not None:
        texts.append(name_of(model))
    path = " -> ".join(texts)
    return f"{path}, which also autoscales the columns (scale=True)" if autoscales(model) else path


def group_by_text(entries: Iterable[tuple[str, str]]) -> list[str]:
    """Join the labels that have the same text: ``"xrf, nir: SNV()"``."""
    groups: dict[str, list[str]] = {}
    for label, text in entries:
        groups.setdefault(text, []).append(label)
    return [
        f"{', '.join(dict.fromkeys(filter(None, labels)))}: {text}" if any(labels) else text
        for text, labels in groups.items()
    ]


# ---------------------------------------------------------------------------------------------- notes
@contextlib.contextmanager
def quiet_calculation() -> Iterator[None]:
    """Execute steps only to examine them: without their warnings and without spending random numbers.

    The training must be the same whether or not the steps are examined.
    """
    with warnings.catch_warnings(), preserved_random_state():
        warnings.simplefilter("ignore")
        yield


def find_notes(
    steps: Sequence[Any],
    X: Any,
    y: Any = None,
    model: Any = None,
    finish: Callable[[np.ndarray], np.ndarray] | None = None,
    own: slice = slice(None),
    explained: Iterable[int] = (),
    arrange: Callable[[list[Any]], list[Any]] = list,
) -> list[str]:
    """Describe the steps that have no effect, are undone by others or are repeated.

    Parameters
    ----------
    steps : sequence of transformers
        Steps in the order of execution.
    X, y : array-like
        Data that reach the first step, and the target.
    model : Regressor, optional
        Model that receives the result. If it autoscales the columns, this counts as a last step.
    finish : callable, optional
        What happens to the matrix after the steps, such as the union with other sources.
    own : slice, optional
        Columns of the result of ``finish`` that come from ``X``.
    explained : iterable of int, optional
        Positions of the steps that a warning has already explained.
    arrange : callable, optional
        How some of the steps are prepared for the execution, such as in each source separately.
    """
    steps = list(steps)
    if len(steps) + autoscales(model) + (finish is not None) < 2:
        return []
    with quiet_calculation():
        try:
            return _find_notes(steps, X, y, model, finish, own, set(explained), arrange)
        except Exception:  # The training explains any mistake. The notes never prevent it.
            return []


def _find_notes(
    steps: list[Any],
    X: Any,
    y: Any,
    model: Any,
    finish: Callable[[np.ndarray], np.ndarray] | None,
    own: slice,
    explained: set[int],
    arrange: Callable[[list[Any]], list[Any]],
) -> list[str]:
    """Compare the final matrix with the one obtained without each step."""

    def partial(chosen: list[Any]) -> np.ndarray:
        """Apply some of the steps."""
        if not chosen:
            return np.asarray(X, dtype=float)
        return PreprocessingChain(arrange(chosen)).fit_transform(X, y)

    def complete(chosen: list[Any]) -> np.ndarray:
        """Apply some of the steps and everything that follows them."""
        matrix = partial(chosen)
        matrix = matrix if finish is None else finish(matrix)
        return AutoScaler().fit_transform(matrix) if autoscales(model) else matrix

    def same_without(removed: Iterable[int]) -> bool | None:
        """Tell whether the final matrix is the same without some steps; ``None`` if it cannot be obtained."""
        try:
            return _same(complete([step for place, step in enumerate(steps) if place not in removed]), final)
        except Exception:  # Another step requires those that were removed.
            return None

    final = complete(steps)
    notes, repeated = [], _repeated_positions(steps)
    for first, others in repeated.items():
        if explained & {first, *others}:
            continue
        times = "twice" if len(others) == 1 else f"{len(others) + 1} times"
        text = f"{describe_step(steps[first])} is executed {times}"
        if same_without(others):
            text += ", and only the first time changes the data"
        notes.append(text)
    handled = explained | {position for first, others in repeated.items() for position in (first, *others)}
    for position, step in enumerate(steps):
        if position in handled:
            continue
        name = describe_step(step)
        before, after = partial(steps[:position]), partial(steps[: position + 1])
        if _same(before, after):
            if position:
                notes.append(f"{name} has no effect, because of the steps that precede it")
            continue  # The first step does not change these data, whatever the others.
        unchanged = same_without([position])
        if unchanged is None:
            continue
        if unchanged:
            notes.append(f"{name} has no effect, because of {_what_follows(steps, position, model, finish)}")
        elif lost := _lost_properties(before, after, final, own):
            notes.append(
                f"{name} is partly undone by {_what_follows(steps, position, model, finish)}: the columns no "
                f"longer have {' and '.join(lost)}"
            )
    return notes


def _what_follows(steps: list[Any], position: int, model: Any, finish: Any) -> str:
    """Name what happens after a step."""
    if position < len(steps) - 1:
        return "the steps that follow it"
    if finish is not None:
        return "what is done to the fused matrix"
    return f"the autoscaling of {name_of(model)} (scale=True)"


def _identify(step: Any) -> Any:
    """Return a value that is the same for two steps with the same class and the same arguments."""
    try:
        return joblib.hash(step)
    except Exception:  # Functions defined within others and lambdas cannot be converted to bytes.
        arguments = step.get_params(deep=False) if hasattr(step, "get_params") else {}
        values = [(name, id(v) if callable(v) else repr(v)) for name, v in arguments.items()]
        return type(step).__name__, *values


def _repeated_positions(steps: list[Any]) -> dict[int, list[int]]:
    """Associate the first occurrence of each repeated step with the others."""
    seen: dict[Any, int] = {}
    repeated: dict[int, list[int]] = {}
    for position, step in enumerate(steps):
        first = seen.setdefault(_identify(step), position)
        if first != position:
            repeated.setdefault(first, []).append(position)
    return repeated


def _lost_properties(
    before: np.ndarray, after: np.ndarray, final: np.ndarray, own: slice
) -> list[str]:
    """Name what a step gave to the columns and the final matrix does not have."""
    final = final[:, own]
    if final.shape != after.shape:
        return []  # A later step changes the number of columns, which have no correspondence.
    properties = {"mean 0": _is_centered, "equal deviations": _has_equal_deviations}
    return [
        name for name, has in properties.items() if has(after) and not has(before) and not has(final)
    ]


def _same(one: np.ndarray, other: np.ndarray) -> bool:
    """Tell whether two matrices are equal, except for rounding."""
    if one.shape != other.shape:
        return False
    return bool(np.abs(one - other).max(initial=0) <= _SAME * np.abs(one).max(initial=0))


def _is_centered(X: np.ndarray) -> bool:
    """Tell whether the mean of every column is 0."""
    return bool(np.abs(X.mean(axis=0)).max(initial=0) <= _SAME * np.abs(X).max(initial=0))


def _has_equal_deviations(X: np.ndarray) -> bool:
    """Tell whether all columns that vary have the same standard deviation."""
    deviations = X.std(axis=0)
    deviations = deviations[deviations > _SAME * deviations.max(initial=0)]
    return deviations.size > 1 and bool(np.ptp(deviations) <= 1e-6 * deviations.max())


# ------------------------------------------------------------------------------------------- warnings
def autoscales(model: Any) -> bool:
    """Tell whether a model divides the columns by their deviations by itself, as ``scale=True`` of PLS."""
    profile = getattr(model, "profile", None)
    return bool(profile is not None and profile.rescales and model.hyperparameters().get("scale"))


def same_in_each_source(step: Any) -> bool:
    """Tell whether a step gives the same result in each source and in all columns together.

    This is certain for the steps of the package that use only the values of the column itself. Their
    subclasses, and the transformers of other libraries, may do anything.
    """
    return type(step) in COLUMN_STEPS and type(step) is not FrobeniusScaler


def treats_each_column(steps: Iterable[Any]) -> bool:
    """Tell whether all steps treat each column separately."""
    return all(isinstance(step, COLUMN_STEPS) for step in steps)


def scaling_undone_afterwards(steps: Sequence[Any]) -> list[int]:
    """Return the positions of the scaling steps that an autoscaling placed after all of them undoes.

    Centering and autoscaling are not included, because repeating them is harmless.
    """
    found = []
    for position in reversed(range(len(steps))):
        if not isinstance(steps[position], COLUMN_STEPS):
            break  # The scale influenced the result of this step and is not entirely lost.
        if not isinstance(steps[position], (MeanCenter, AutoScaler)):
            found.append(position)
    return found[::-1]


def explain_undone_scaling(models: Iterable[tuple[str, Any]]) -> list[str]:
    """Explain that a model with ``scale=True`` undoes a scaling chosen by the user.

    Each model, with all the steps that precede it, is accompanied by the name of its source, or by an
    empty text if there is only one.
    """
    undone: dict[tuple[str, str], list[str]] = {}
    for label, model in models:
        steps = as_steps(model.preprocessing)
        for position in scaling_undone_afterwards(steps) if autoscales(model) else ():
            undone.setdefault((type(steps[position]).__name__, name_of(model)), []).append(label)
    return [
        f"The scaling of {scaler}{in_parentheses(labels)} has no effect: {owner}(scale=True) gives all "
        "columns the same variance afterwards, and True is the default value of scikit-learn. To preserve "
        f"the scaling, use {owner}(scale=False)."
        for (scaler, owner), labels in undone.items()
    ]


def in_parentheses(labels: Iterable[str]) -> str:
    """Write the sources, if there are any: ``" (xrf, nir)"``."""
    names = list(dict.fromkeys(filter(None, labels)))
    return f" ({', '.join(names)})" if names else ""


def explain_crossed_steps(
    shared: Mapping[str, Sequence[Any]], models: Mapping[str, Sequence[Any]], argument: str
) -> tuple[list[str], dict[tuple[str, int], set[int]]]:
    """Explain the steps written both in the fusion and in the model of a source.

    Parameters
    ----------
    shared : mapping
        Steps of the argument ``preprocessing``, for each source.
    models : mapping
        Models of each source, with **all** their steps, i.e. those of the fusion followed by their own.
    argument : str
        Argument that contains the models.

    Returns
    -------
    tuple
        The warnings and, for each source and number of the model, the positions of the steps concerned.
    """
    found: dict[tuple[str, str], list[str]] = {}
    positions: dict[tuple[str, int], set[int]] = {}
    for source, candidates in models.items():
        count = len(shared[source])
        given = [_identify(step) for step in shared[source]]
        for number, model in enumerate(candidates):
            steps = as_steps(model.preprocessing)
            origins = ["preprocessing"] * count + [argument] * (len(steps) - count)
            for position in range(count, len(steps)):
                key = _identify(steps[position])
                if key not in given:
                    continue
                same = {position, *(place for place, other in enumerate(given) if other == key)}
                positions.setdefault((source, number), set()).update(same)
                text = describe_path(steps, model, origins)
                sources = found.setdefault((describe_step(steps[position]), text), [])
                if source not in sources:
                    sources.append(source)
    return [
        f"{step} is executed twice in {', '.join(sources)}: once from preprocessing and once from the model "
        f"given in {argument}. Order of execution: {path}. If this is not intended, keep it in only one of "
        "them."
        for (step, path), sources in found.items()
    ], positions
