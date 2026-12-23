"""Automated regression models for chemometrics and data fusion."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("auto-data-fusion")
except PackageNotFoundError:  # The source folder is being used without installation.
    __version__ = "0+unknown"

__all__ = [
    "__version__",
]
