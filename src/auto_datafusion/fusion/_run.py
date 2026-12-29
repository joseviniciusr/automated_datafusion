"""State of one execution of a fusion (internal module).

Purpose
-------
The data fusion classes keep no state: ``run`` may be called several times, with different data.
Everything that belongs to one execution is held by :class:`Run`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .._logging import Reporter
from ..models.base import Regressor, name_of
from ..results import ModelResult, Training
from ..tasks import Criterion, TaskProfile
from ._checks import SourceLayout, clean_message, label_of
from ._optimization import Entry, Settings, SharedTuner
from ._stages import FitMemory

__all__ = ["FAILURE_COLUMNS", "Run"]

# Columns of the table of failures, which exist even when it is empty.
FAILURE_COLUMNS = ["target", "level", "combination", "model", "stage", "error", "message"]


@dataclass
class Run:
    """Verified data and settings of one execution, and what has been obtained so far."""

    reporter: Reporter
    shared: SharedTuner
    final: Regressor
    fused_steps: list[Any]
    layout: SourceLayout
    blocks: dict[str, np.ndarray]
    target: np.ndarray
    labels: list[Any]
    test_blocks: dict[str, np.ndarray] | None
    test_labels: list[Any]
    reference: np.ndarray | None
    combinations: list[tuple[str, ...]]
    source_steps: dict[str, list[Any]]
    settings: Settings
    profile: TaskProfile
    criterion: Criterion
    ddof: int
    memory: FitMemory
    level: str = ""
    target_name: str | None = None
    candidates: dict[str, list[Regressor]] = field(default_factory=dict)
    # Models that represent the sources on their own, where the candidates cannot do it.
    references: dict[str, Regressor] = field(default_factory=dict)
    entries: list[Entry] = field(default_factory=list)
    # Models that take part in the fusions, with their results, and results of the sources on their own.
    trainings: dict[str, Training] = field(default_factory=dict)
    chosen: dict[str, ModelResult] = field(default_factory=dict)
    sources: dict[str, ModelResult] = field(default_factory=dict)
    selection: list[dict[str, Any]] = field(default_factory=list)
    failures: list[dict[str, Any]] = field(default_factory=list)
    causes: dict[str, Exception] = field(default_factory=dict)

    def joined(self, combination: Sequence[str]) -> pd.DataFrame:
        """Return the calibration data of a combination in a single table."""
        return self.layout.join(self.blocks, combination)

    def joined_test(self, combination: Sequence[str]) -> pd.DataFrame | None:
        """Return the test data of a combination in a single table, if there are any."""
        if self.test_blocks is None:
            return None
        return self.layout.join(self.test_blocks, combination)

    def fail(
        self, combination: Sequence[str], stage: str, model: Regressor, error: Exception, note: str = ""
    ) -> None:
        """Register a model that could not be fitted."""
        self.failures.append(
            {
                "target": self.target_name or "",
                "level": self.level,
                "combination": label_of(combination),
                "model": name_of(model),
                "stage": stage,
                "error": type(error).__name__,
                "message": note + clean_message(error),
            }
        )
        self.reporter.info(f"FAILED {label_of(combination)}: {note}{clean_message(error)}")

    def failure_notice(self) -> str:
        """Summarize the failures, since the absence of a model may change the conclusions."""
        total = len(self.failures)
        labels = list(dict.fromkeys(failure["combination"] for failure in self.failures))
        listed = ", ".join(labels[:5]) + (f" and {len(labels) - 5} more" if len(labels) > 5 else "")
        return (
            f"{total} model{'s' * (total > 1)} could not be trained and {'are' if total > 1 else 'is'} "
            f"absent from the comparison ({listed}). First reason: "
            f"{self.failures[0]['message'].rstrip('.')}. The table result.failures contains all reasons."
        )
