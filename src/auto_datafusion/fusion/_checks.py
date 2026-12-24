"""Verifications of the data fusion classes (internal module).

Purpose
-------
A fusion may take a long time, hence everything that can be verified is verified before the first
model is fitted. :class:`Problems` gathers independent mistakes, so that all of them are reported at
once instead of one per attempt.

Contents
--------
* :class:`Problems` collects the errors;
* :class:`SourceLayout` records the columns of each source and joins sources in a single table;
* the remaining functions verify the arguments of the user, one at a time.
"""

from __future__ import annotations

import contextlib
import difflib
import inspect
import warnings
from collections.abc import Iterator, Mapping, Sequence
from itertools import combinations as all_combinations
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

from .._logging import PACKAGE_FOLDER
from .._validation import check_same_index, check_X, check_y, located
from ..models.base import BaseModel
from ..preprocessing import as_steps
from ..tasks import get_task_profile
from ..tuning import Tuner

__all__ = [
    "Problems",
    "SourceLayout",
    "check_calibration",
    "check_combinations",
    "check_model",
    "check_steps",
    "check_test",
    "distribute",
    "is_off",
    "is_valid_model",
    "label_of",
    "suggestion",
]

# Text added by the chain to the errors of the internal stage, of no use to the user.
_INTERNAL_PREFIX = "Preprocessing failed at SourceStage (step 1 of 1): "


class Problems:
    """Collection of independent mistakes, reported together.

    ``consequence`` is a sentence added to the title of the list, such as "No model was trained.".
    """

    def __init__(self, consequence: str = "") -> None:
        self._consequence = consequence
        self._found: list[Exception] = []
        self._isolated = 0

    def __len__(self) -> int:
        """Return the number of mistakes found so far."""
        return len(self._found)

    @property
    def blocking(self) -> bool:
        """Whether there are mistakes that prevent the verifications that follow."""
        return len(self._found) > self._isolated

    @contextlib.contextmanager
    def isolated(self) -> Iterator[None]:
        """Mark the mistakes found within the context as harmless to the other verifications."""
        before = len(self._found)
        yield
        self._isolated += len(self._found) - before

    def add(self, error: Exception | str) -> None:
        """Include a mistake, unless the same text is already present."""
        error = ValueError(error) if isinstance(error, str) else error
        if clean_message(error) not in map(clean_message, self._found):
            self._found.append(error)

    @contextlib.contextmanager
    def record(self) -> Iterator[None]:
        """Collect the error raised within the context, if any, and continue after it."""
        try:
            yield
        except (ValueError, TypeError, NotImplementedError) as error:
            self.add(error)

    def stop(self) -> None:
        """Raise what has been collected; do nothing if there are no mistakes."""
        if not self._found:
            return
        messages = [clean_message(error) for error in self._found]
        if len(messages) == 1:
            kind = type(self._found[0])
            kind = kind if kind in (ValueError, TypeError, NotImplementedError) else ValueError
            raise kind(messages[0]) from self._found[0]
        listed = "\n".join(
            f"  {number}. " + "\n     ".join(filter(None, message.splitlines()))
            for number, message in enumerate(messages, start=1)
        )
        title = f"{len(messages)} problems were found. {self._consequence}".rstrip()
        raise ValueError(f"{title}\n{listed}")


def clean_message(error: Exception) -> str:
    """Return the text of an error without references to internal objects."""
    return str(error).replace(_INTERNAL_PREFIX, "")


class _Record(BaseEstimator):
    """Object in which the number and the names of the columns of one source are stored."""


class SourceLayout:
    """Sources and their columns, as found in the calibration data.

    Attributes
    ----------
    names : tuple of str
        Sources, in the order of the dictionary.
    widths : dict of str to int
        Number of columns of each source.
    labels : dict of str to list
        Original labels of the columns, or positions when there are none.
    """

    def __init__(self, names: Sequence[str]):
        self.names = tuple(names)
        self.widths: dict[str, int] = {}
        self.labels: dict[str, list[Any]] = {}
        self._records = {name: _Record() for name in self.names}

    def learn(self, name: str, data: Any) -> np.ndarray:
        """Validate the calibration data of a source and record its columns."""
        values = check_X(self._records[name], data, reset=True)
        self.widths[name] = values.shape[1]
        given = isinstance(data, pd.DataFrame)
        self.labels[name] = list(data.columns) if given else list(range(values.shape[1]))
        return values

    def verify(self, name: str, data: Any, argument: str) -> np.ndarray:
        """Validate new data of a source against the columns recorded."""
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*feature names", category=UserWarning)
            with located(argument):
                try:
                    values = check_X(self._records[name], data, reset=False)
                except ValueError as error:  # The message of scikit-learn contains the class.
                    raise ValueError(str(error).replace(_Record.__name__, "the fusion")) from error
        named = hasattr(self._records[name], "feature_names_in_")
        if named != isinstance(data, pd.DataFrame):
            without, reference = (argument, "calibration data") if named else (
                f"The calibration data of {name!r}", "new data"
            )
            warnings.warn(
                f"{without} had no column names, so their order could not be compared with that of "
                f"the {reference}. Only the number of columns was verified.",
                UserWarning,
                skip_file_prefixes=PACKAGE_FOLDER,
            )
        return values

    def as_given(self, name: str, block: np.ndarray) -> Any:
        """Return the values of a source as a DataFrame if the calibration data were one."""
        names = getattr(self._records[name], "feature_names_in_", None)
        return block if names is None else pd.DataFrame(block, columns=names)

    def columns(self, combination: Sequence[str]) -> list[str]:
        """Return the names of the columns of the joined table, e.g. ``xrf:1.02``."""
        return [f"{name}:{label}" for name in combination for label in self.labels[name]]

    def join(self, blocks: Mapping[str, np.ndarray], combination: Sequence[str], index: Any = None):
        """Place the sources of a combination side by side in a single table."""
        values = np.hstack([blocks[name] for name in combination])
        return pd.DataFrame(values, columns=self.columns(combination), index=index)

    def __deepcopy__(self, memo: Any) -> "SourceLayout":
        """Return the same object: it does not change after the calibration data are known."""
        return self


def label_of(combination: Sequence[str]) -> str:
    """Return the text that identifies a combination in tables and messages."""
    return "+".join(combination)


def is_off(value: Any) -> bool:
    """Tell whether an optional part was turned off with ``None`` or ``False``."""
    return value is None or value is False


def suggestion(name: Any, options: Sequence[str]) -> str:
    """Return a sentence with the option most similar to ``name``, or an empty text."""
    by_lowercase = {option.lower(): option for option in options}
    given = str(name).lower()
    close = [option for option in by_lowercase if given and option.startswith(given)]
    close = close or difflib.get_close_matches(given, by_lowercase, n=1)
    return f" Did you mean {by_lowercase[close[0]]!r}?" if close else ""


# ------------------------------------------------------------------------------------- arguments
def check_model(model: Any, argument: str, default: Any) -> None:
    """Require one model of the package, not wrapped in a tuner."""
    if is_off(model):
        raise ValueError(
            f"{argument} is indispensable and cannot be {model!r}. Omit it to use the default, "
            f"{default!r}."
        )
    if isinstance(model, Tuner):
        raise ValueError(
            f"{argument} received a Tuner. Give the model itself, e.g. {argument}="
            f"{type(model.model).__name__ if model.model is not None else 'SVMRegressor'}(), and "
            "the settings of the optimization in the argument 'tuner', which serves all models."
        )
    if inspect.isclass(model):
        raise TypeError(
            f"{argument} received the class {model.__name__}; create an instance of it: "
            f"{model.__name__}()."
        )
    if not isinstance(model, BaseModel):
        raise TypeError(
            f"{argument} must be a model of this package, such as {default!r}, got {model!r}."
        )
    with located(argument):
        get_task_profile(model)
        as_steps(model.preprocessing)


def is_valid_model(model: Any) -> bool:
    """Tell whether :func:`check_model` accepts the model."""
    try:
        check_model(model, "", None)
    except (ValueError, TypeError, NotImplementedError):
        return False
    return True


def check_steps(steps: Any, argument: str) -> list[Any]:
    """Return a list of steps, empty if they were turned off."""
    if is_off(steps):
        return []
    if isinstance(steps, Mapping):
        raise TypeError(
            f"{argument} must be a transformer or a list of transformers, got a dictionary. Only "
            "the argument 'preprocessing' accepts one entry per source."
        )
    with located(argument):
        return as_steps(steps)


def distribute(
    value: Any, names: Sequence[str], argument: str, required: bool, problems: Problems
) -> dict[str, Any]:
    """Assign an argument to each source: the same for all, or the one of the dictionary."""
    if not isinstance(value, Mapping):
        return dict.fromkeys(names, value)
    for name in value:
        if name not in names:
            problems.add(
                f"{argument} mentions the source {name!r}, which is not part of the data."
                f"{suggestion(name, names)} Sources: {', '.join(names)}."
            )
    missing = [name for name in names if name not in value]
    if required and missing:
        listed = ", ".join(map(repr, missing))
        problems.add(
            f"{argument} has no model for the source{'s' * (len(missing) > 1)} {listed}. Add it to "
            "the dictionary, or give a single model to be used by all sources."
        )
    return {name: value.get(name) for name in names if name in value or not required}


def check_combinations(value: Any, names: Sequence[str]) -> list[tuple[str, ...]]:
    """Return the combinations, each with the sources in the order of the dictionary."""
    if isinstance(value, str) and value == "all":
        return [
            chosen
            for size in range(2, len(names) + 1)
            for chosen in all_combinations(names, size)
        ]
    example = f"[({', '.join(repr(name) for name in names[:2])})]"
    if isinstance(value, (str, Mapping)) or not isinstance(value, Sequence) or not value:
        raise ValueError(
            f"combinations must be 'all' or a list of tuples such as {example}, got {value!r}."
        )
    found: list[tuple[str, ...]] = []
    for item in value:
        if isinstance(item, str) or not isinstance(item, (tuple, list, set, frozenset)):
            raise ValueError(
                f"Each combination must be a tuple of sources, got {item!r}. Example: "
                f"combinations={example}."
            )
        for name in item:
            if name not in names:
                raise ValueError(
                    f"combinations mentions the source {name!r}, which is not part of the data."
                    f"{suggestion(name, names)} Sources: {', '.join(names)}."
                )
        if len(set(item)) != len(item) or len(item) < 2:
            raise ValueError(
                f"Each combination needs at least 2 different sources, got {tuple(item)}. The "
                "sources are always evaluated on their own as well."
            )
        ordered = tuple(name for name in names if name in item)
        if ordered in found:
            raise ValueError(
                f"The combination {ordered} is repeated in combinations. The order of the sources "
                "is irrelevant."
            )
        found.append(ordered)
    return found


# ------------------------------------------------------------------------------------------ data
def check_calibration(
    X: Any, y: Any, problems: Problems
) -> tuple[SourceLayout, dict[str, np.ndarray], np.ndarray | None]:
    """Verify the sources and the target used for calibration."""
    _require_dictionary(X, "X_cal")
    names = list(X)
    if len(names) < 2:
        raise ValueError(
            f"Data fusion requires at least 2 sources, got {len(names)}. For a single source, use "
            "fit_report."
        )
    for name in names:
        if not isinstance(name, str) or not name.strip() or set("+:") & set(name):
            raise ValueError(
                f"The names of the sources must be texts without '+' or ':', which are used to "
                f"identify combinations and columns, got {name!r}."
            )
    layout = SourceLayout(names)
    blocks: dict[str, np.ndarray] = {}
    for name in names:
        with problems.record(), located(f"X_cal[{name!r}]"):
            blocks[name] = layout.learn(name, X[name])
            if not np.ptp(blocks[name], axis=0).any():
                raise ValueError(
                    "X is constant: each variable has the same value in all samples, so nothing can be "
                    "learned from this source. Check whether the correct file was read or remove it."
                )
    _check_rows(X, blocks, y, "X_cal", "y_cal", problems)
    target = None
    sizes = {block.shape[0] for block in blocks.values()}
    if len(sizes) == 1:
        with problems.record(), located("y_cal"):
            target = check_y(y, n_samples=sizes.pop(), allow_constant=False)
    return layout, blocks, target


def check_test(
    layout: SourceLayout, X: Any, y: Any, problems: Problems
) -> tuple[dict[str, np.ndarray] | None, np.ndarray | None]:
    """Verify the test set against the columns of the calibration data."""
    if X is None:
        if y is not None:
            problems.add("y_test was given without X_test.")
        return None, None
    _require_dictionary(X, "X_test")
    missing = [name for name in layout.names if name not in X]
    extra = [name for name in X if name not in layout.names]
    if missing or extra:
        details = [f"missing: {', '.join(missing)}"] * bool(missing)
        details += [f"unknown: {', '.join(map(str, extra))}"] * bool(extra)
        raise ValueError(
            f"X_test must contain the same sources as X_cal ({'; '.join(details)})."
        )
    blocks: dict[str, np.ndarray] = {}
    for name in layout.names:
        with problems.record():
            blocks[name] = layout.verify(name, X[name], f"X_test[{name!r}]")
    _check_rows(X, blocks, y, "X_test", "y_test", problems)
    reference = None
    sizes = {block.shape[0] for block in blocks.values()}
    if y is not None and len(sizes) == 1:
        with problems.record(), located("y_test"):
            reference = check_y(y, n_samples=sizes.pop())
    return blocks, reference


def check_new_data(layout: SourceLayout, X: Mapping[str, Any], combination: Sequence[str]) -> Any:
    """Verify a dictionary given to ``predict`` and return the joined table."""
    unknown = [name for name in X if name not in layout.names]
    missing = [name for name in combination if name not in X]
    if unknown:
        raise ValueError(
            f"Unknown source {unknown[0]!r}.{suggestion(unknown[0], layout.names)} Sources: "
            f"{', '.join(layout.names)}."
        )
    if missing:
        raise ValueError(
            f"This model needs the sources {', '.join(combination)}, but the data have no "
            f"{', '.join(map(repr, missing))}."
        )
    problems = Problems()
    blocks: dict[str, np.ndarray] = {}
    for name in combination:
        with problems.record():
            blocks[name] = layout.verify(name, X[name], f"X[{name!r}]")
    _check_rows({name: X[name] for name in combination}, blocks, None, "X", "y", problems)
    problems.stop()
    index = next((X[n].index for n in combination if isinstance(X[n], pd.DataFrame)), None)
    return layout.join(blocks, combination, index)


def _require_dictionary(X: Any, argument: str) -> None:
    """Refuse data that are not separated by source."""
    if not isinstance(X, Mapping):
        raise TypeError(
            f"{argument} must be a dictionary with one matrix per source, such as "
            f"{{'xrf': X1, 'nir': X2}}, got {type(X).__name__}."
        )


def _check_rows(
    X: Mapping[str, Any],
    blocks: Mapping[str, np.ndarray],
    y: Any,
    argument: str,
    target: str,
    problems: Problems,
) -> None:
    """Require the same samples, in the same order, in all sources and in the target."""
    sizes = {name: block.shape[0] for name, block in blocks.items()}
    if len(set(sizes.values())) > 1:
        listed = ", ".join(f"{name} has {size}" for name, size in sizes.items())
        problems.add(
            f"The sources of {argument} have different numbers of samples: {listed}. Each row must "
            "be the same sample in all sources."
        )
        return
    tables = [name for name in blocks if isinstance(X[name], pd.DataFrame)]
    for name in tables[1:]:
        names = (f"{argument}[{tables[0]!r}]", f"{argument}[{name!r}]")
        with problems.record():
            check_same_index(X[tables[0]], X[name], names=names)
    if tables:
        with problems.record():
            check_same_index(X[tables[0]], y, names=(f"{argument}[{tables[0]!r}]", target))
