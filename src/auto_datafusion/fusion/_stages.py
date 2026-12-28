"""Calculations of a fusion that precede the final model (internal module).

Purpose
-------
:class:`SourceStage` receives the joined table and executes the first three parts of a fusion:

1. the preprocessing of each source;
2. what each source delivers: its own variables, its scores or its predictions;
3. ``fused_preprocessing``, applied to the fused matrix.

Position in the architecture
----------------------------
The stage is a transformer and is given to the final model as its preprocessing step. The tuner and
the reports already learn the preprocessing again within every fold and propagate it to new data.
Fusion inherits this protection without any special treatment.

Repeated calculations
---------------------
The same source is needed by several combinations, and by every candidate of a search, always with
the same training samples. :class:`FitMemory` keeps what was learned in each case. An entry is
identified by the **content** of the data and by the settings, never by the number of a fold, so
that one training set cannot be taken for another. The memory exists only during ``run``. Models that
cannot be identified, such as those that contain a ``lambda``, are fitted again each time.
"""

from __future__ import annotations

import hashlib
import threading
from collections.abc import Callable, Sequence
from typing import Any

import joblib
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.utils.validation import check_is_fitted

from .._validation import located
from ..preprocessing import PreprocessingChain, as_steps

__all__ = ["FitMemory", "PerSource", "SourceStage", "apply_per_source", "content_key"]


class FitMemory:
    """Temporary store of calculations shared by all copies of a stage."""

    def __init__(self) -> None:
        self._values: dict[Any, Any] = {}
        self._locks: dict[Any, threading.Lock] = {}
        self._guard = threading.Lock()
        self._open = True

    def get(self, key: Any, compute: Callable[[], Any]) -> Any:
        """Return the stored value, computing it if it is requested for the first time."""
        if not self._open:
            return compute()
        with self._guard:
            lock = self._locks.setdefault(key, threading.Lock())
        with lock:  # Threads that need the same value wait for it instead of repeating the work.
            if key not in self._values:
                self._values[key] = compute()
            return self._values[key]

    def close(self) -> None:
        """Discard the content and store nothing from now on."""
        self._open = False
        self._values, self._locks = {}, {}

    def __deepcopy__(self, memo: Any) -> "FitMemory":
        """Return the same object, so that all clones of a stage share it."""
        return self

    def __reduce__(self) -> Any:
        """Save an empty memory: the content is never written to a file."""
        return _closed_memory, ()


def _closed_memory() -> FitMemory:
    """Return a memory that stores nothing."""
    memory = FitMemory()
    memory.close()
    return memory


def content_key(model: Any) -> Any:
    """Return a value that is equal only for objects with the same content.

    Functions and classes defined within others, and functions without a name, cannot be converted to
    bytes. The value returned for them is never equal to another one, so that nothing is reused.
    """
    try:
        return joblib.hash(model)
    except Exception:  # The type of the error depends on the object and on the version of Python.
        return object()


class PerSource(TransformerMixin, BaseEstimator):
    """Apply a step to the columns of each source separately.

    Attributes
    ----------
    steps_ : dict of str to transformer
        Copy of the step fitted to each source.
    """

    def __init__(self, step: Any, sources: Sequence[str], widths: Sequence[int]):
        self.step = step
        self.sources = sources
        self.widths = widths

    def fit(self, X: Any, y: Any = None) -> "PerSource":
        """Fit one copy of the step to each source."""
        X = np.asarray(X)
        if X.shape[1] != sum(self.widths):
            raise ValueError(
                f"{type(self.step).__name__} treats each source separately, but the preceding "
                f"steps changed the number of columns from {sum(self.widths)} to {X.shape[1]}, so "
                "that it is no longer known which source each column belongs to. Place it first."
            )
        blocks = _split(X, self.widths)
        self.steps_ = {
            name: clone(self.step).fit(block, y)
            for name, block in zip(self.sources, blocks, strict=True)
        }
        return self

    def transform(self, X: Any) -> np.ndarray:
        """Transform each source with its own copy of the step."""
        check_is_fitted(self, "steps_")
        blocks = _split(np.asarray(X), self.widths)
        return np.hstack(
            [step.transform(block) for step, block in zip(self.steps_.values(), blocks, strict=True)]
        )


def apply_per_source(steps: Any, sources: Sequence[str], widths: Sequence[int]) -> list[Any]:
    """Prepare ``fused_preprocessing``: some steps act on each source, others on all columns."""
    return [
        PerSource(step, tuple(sources), tuple(widths)) if getattr(step, "per_source", False) else step
        for step in as_steps(steps)
    ]


class SourceStage(TransformerMixin, BaseEstimator):
    """Transform the joined table into the matrix used by the final model.

    Parameters
    ----------
    layout : SourceLayout
        Columns of each source.
    combination : tuple of str
        Sources present in the joined table, in order.
    encoders : list
        One object per source: preprocessing steps (low level) or a model (mid and high level).
    method : {"transform", "predict"}
        Method of the encoders that provides the content of the fused matrix.
    fused_steps : list
        Steps applied to the fused matrix.
    memory : FitMemory or None
        Store of repeated calculations.

    Attributes
    ----------
    encoders_ : dict of str to object
        Fitted encoder of each source.
    widths_ : tuple of int
        Number of columns delivered by each source.
    fused_chain_ : PreprocessingChain
        Fitted steps of the fused matrix.
    """

    def __init__(
        self,
        layout: Any,
        combination: tuple[str, ...],
        encoders: list[Any],
        method: str = "transform",
        fused_steps: Any = None,
        memory: FitMemory | None = None,
    ):
        self.layout = layout
        self.combination = combination
        self.encoders = encoders
        self.method = method
        self.fused_steps = fused_steps
        self.memory = memory

    def fit(self, X: Any, y: Any = None) -> "SourceStage":
        """Fit the encoders of all sources and the steps of the fused matrix."""
        encoders, keys = {}, {}
        target = b"" if y is None else _digest(np.asarray(y))
        for name, encoder, block in self._blocks(X, self.encoders):
            key = (name, content_key(encoder), _digest(block), target)
            data = self.layout.as_given(name, block)
            with located(f"source {name!r}"):
                encoders[name] = self._remember(
                    key, lambda encoder=encoder, data=data: clone(encoder).fit(data, y)
                )
            keys[name] = key
        return self._complete(encoders, keys, X, y)

    def adopt(self, encoders: dict[str, Any], X: Any) -> "SourceStage":
        """Use encoders that have already been fitted, instead of fitting copies."""
        return self._complete(dict(encoders), {name: None for name in encoders}, X, None)

    def transform(self, X: Any) -> np.ndarray:
        """Return the matrix that reaches the final model."""
        check_is_fitted(self, "encoders_")
        return self.fused_chain_.transform(np.hstack(self.encode(X)))

    def encode(self, X: Any) -> list[np.ndarray]:
        """Return what each source delivers, before the steps of the fused matrix."""
        outputs = []
        for name, encoder, block in self._blocks(X, list(self.encoders_.values())):
            data = self.layout.as_given(name, block)

            def compute(encoder: Any = encoder, data: Any = data) -> np.ndarray:
                """Apply the encoder of one source."""
                output = np.asarray(getattr(encoder, self.method)(data))
                return output.reshape(-1, 1) if output.ndim == 1 else output

            key = self._keys[name]
            with located(f"source {name!r}"):
                if key is None:
                    outputs.append(compute())
                else:
                    outputs.append(self._remember((key, _digest(block)), compute))
        return outputs

    def _complete(self, encoders: dict[str, Any], keys: dict[str, Any], X: Any, y: Any) -> Any:
        """Fit the steps of the fused matrix, once the encoders are known."""
        self.encoders_, self._keys = encoders, keys
        outputs = self.encode(X)
        self.widths_ = tuple(output.shape[1] for output in outputs)
        steps = apply_per_source(self.fused_steps, self.combination, self.widths_)
        with located("fused_preprocessing"):
            self.fused_chain_ = PreprocessingChain(steps).fit(np.hstack(outputs), y)
        return self

    def _blocks(self, X: Any, encoders: list[Any]) -> Any:
        """Iterate over the sources, separating their columns."""
        widths = [self.layout.widths[name] for name in self.combination]
        return zip(self.combination, encoders, _split(np.asarray(X), widths), strict=True)

    def _remember(self, key: Any, compute: Callable[[], Any]) -> Any:
        """Obtain a value from the memory, if there is one."""
        return compute() if self.memory is None else self.memory.get(key, compute)


def _split(X: np.ndarray, widths: Sequence[int]) -> list[np.ndarray]:
    """Separate consecutive groups of columns."""
    return np.split(X, np.cumsum(widths)[:-1], axis=1)


def _digest(data: np.ndarray) -> bytes:
    """Identify an array by its shape and content."""
    return hashlib.blake2b(np.ascontiguousarray(data).tobytes(), key=str(data.shape).encode()).digest()
