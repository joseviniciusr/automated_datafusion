"""Messages shown to the user (internal module).

Purpose
-------
All progress messages of the package pass through this module, which uses the standard
:mod:`logging` library with the logger ``"auto_datafusion"``.

Verbosity
---------
=====  =============================================================================
Level  Content
=====  =============================================================================
0      nothing; genuine warnings and errors are still issued
1      beginning, progress, winner and elapsed time
2      the above and every candidate evaluated
=====  =============================================================================

Destination
-----------
By default, messages are written to the standard output, so that they are visible in terminals
and notebooks without any configuration. As soon as the application configures logging (for
instance with :func:`logging.basicConfig`), the messages follow that configuration instead and
can be saved to a file. To silence the package regardless of ``verbose``::

    logging.getLogger("auto_datafusion").setLevel(logging.WARNING)

Third-party output
------------------
``sklearn-genetic-opt`` prints a few sentences even when asked to be silent.
:func:`filter_genetic_output` removes them, without affecting what is printed by callbacks of the
user.
"""

from __future__ import annotations

import contextlib
import io
import logging
import re
import sys
import time
import warnings
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.exceptions import FitFailedWarning

__all__ = ["LOGGER_NAME", "PACKAGE_FOLDER", "Reporter", "filter_genetic_output"]

LOGGER_NAME = "auto_datafusion"

# Hyperparameters that accept a number (integer) or a fraction (real number). The two have different
# meanings even when they are equal: 1 is one variable, and 1.0 is all of them.
FRACTIONS = ("max_features", "max_samples", "min_samples_leaf", "min_samples_split")

# Warnings point to the line of the user, never to a line of the package.
PACKAGE_FOLDER = (str(Path(__file__).parent),)

# Beginnings of the sentences printed by sklearn-genetic-opt.
_GENETIC_SENTENCES = ("INFO:", "sklearn-genetic-opt closed prematurely")


# End of the warnings that were issued more than once.
_OCCURRENCES = re.compile(r" \(issued (\d+) times during the search\)$")


class _DirectHandler(logging.Handler):
    """Write to the current standard output unless the application configured logging."""

    def emit(self, record: logging.LogRecord) -> None:
        """Write one message."""
        if logging.getLogger().handlers:
            return  # The message reaches the handlers of the application by propagation.
        stream = sys.stdout
        if isinstance(stream, _FilteredStream):
            stream = stream.target
        stream.write(self.format(record) + "\n")
        stream.flush()


def _get_logger() -> logging.Logger:
    """Return the logger of the package, preparing it on first use."""
    logger = logging.getLogger(LOGGER_NAME)
    if not any(isinstance(handler, _DirectHandler) for handler in logger.handlers):
        logger.addHandler(_DirectHandler())
        if logger.level == logging.NOTSET:
            logger.setLevel(logging.INFO)
    return logger


class Reporter:
    """Send messages according to the verbosity and measure the elapsed time.

    Parameters
    ----------
    verbose : {0, 1, 2}
        Amount of information.
    prefix : str
        Text placed in brackets before each message.
    """

    def __init__(self, verbose: int, prefix: str):
        if isinstance(verbose, bool) or verbose not in (0, 1, 2):
            raise ValueError(
                f"verbose must be 0 (silent), 1 (progress) or 2 (every candidate), got {verbose!r}."
            )
        self.verbose = verbose
        self.prefix = prefix
        self._start = time.perf_counter()
        self._logger = _get_logger()

    def info(self, message: str, level: int = 1) -> None:
        """Send a message if the verbosity is at least ``level``."""
        if self.verbose >= level:
            self._logger.info("[%s] %s", self.prefix, message)

    def warn(self, message: str) -> None:
        """Issue a warning of the package, regardless of the verbosity."""
        warnings.warn(message, UserWarning, stacklevel=3)

    @contextlib.contextmanager
    def collected_warnings(self) -> Iterator[None]:
        """Merge the warnings repeated within the context.

        Warnings are issued at the end, once each, with the number of occurrences. The filters of
        the user apply normally at that moment. When an error occurs, they are discarded, since the
        error already explains the problem. Contexts may be nested, in which case the numbers of
        occurrences are added.
        """
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always")
            yield
        counts: Counter[tuple[type[Warning], str]] = Counter()
        for item in recorded:
            message, occurrences = str(item.message), 1
            if inner := _OCCURRENCES.search(message):  # Already merged by a context within this one.
                message, occurrences = message[: inner.start()], int(inner[1])
            counts[item.category, message] += occurrences
        for (category, message), count in counts.items():
            if issubclass(category, FitFailedWarning):
                continue  # Failures of candidates are reported by the search itself.
            if count > 1:
                message += f" (issued {count} times during the search)"
            # Level 3 is the first line outside the package and outside ``contextlib``.
            warnings.warn(message, category, stacklevel=3, skip_file_prefixes=PACKAGE_FOLDER)

    @property
    def elapsed(self) -> str:
        """Time since the creation of the object, in a readable format."""
        seconds = time.perf_counter() - self._start
        if seconds < 60:
            return f"{seconds:.1f}s"
        minutes, seconds = divmod(round(seconds), 60)
        hours, minutes = divmod(minutes, 60)
        return f"{hours}h{minutes:02d}m" if hours else f"{minutes}m{seconds:02d}s"


class _FilteredStream(io.TextIOBase):
    """Text stream that discards the sentences of sklearn-genetic-opt."""

    def __init__(self, target: Any):
        self.target = target
        self._pending = ""

    def write(self, text: str) -> int:
        """Forward complete lines, except those of the library."""
        self._pending += text
        *lines, self._pending = self._pending.split("\n")
        for line in lines:
            if not line.startswith(_GENETIC_SENTENCES):
                self.target.write(line + "\n")
        return len(text)

    def flush(self) -> None:
        """Flush the original stream."""
        self.target.flush()

    def finish(self) -> None:
        """Forward an unfinished line, if any."""
        if self._pending and not self._pending.startswith(_GENETIC_SENTENCES):
            self.target.write(self._pending)
        self._pending = ""


@contextlib.contextmanager
def filter_genetic_output() -> Iterator[None]:
    """Hide the sentences printed by sklearn-genetic-opt within the context."""
    stream = _FilteredStream(sys.stdout)
    try:
        with contextlib.redirect_stdout(stream):
            yield
    finally:
        stream.finish()


def format_params(params: dict[str, Any]) -> str:
    """Write hyperparameters compactly, e.g. ``C=18.1, kernel=rbf``."""
    return ", ".join(f"{name}={format_value(value, name)}" for name, value in params.items())


def format_value(value: Any, name: str = "") -> str:
    """Write a value with at most four significant digits if it is a real number.

    ``name`` is the hyperparameter. The fraction 1.0 is written in full, to be distinguished from the
    number 1. A function is identified by its name.
    """
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if not isinstance(value, float):
        return getattr(value, "__name__", str(value))
    return "1.0" if name in FRACTIONS and value == 1 else f"{value:.4g}"


def same_value(name: str, one: Any, other: Any) -> bool:
    """Tell whether two values of a hyperparameter have the same meaning."""
    if name in FRACTIONS and isinstance(one, float) != isinstance(other, float):
        return False
    return bool(np.array_equal(one, other))
