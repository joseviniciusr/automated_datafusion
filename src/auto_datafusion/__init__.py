"""Automated regression models for chemometrics and data fusion."""

from importlib.metadata import PackageNotFoundError, version

from .metrics import RegressionMetrics, compute_regression_metrics
from .preprocessing import MSC, SNV, AutoScaler, MeanCenter, ParetoScaler, PoissonScaler

try:
    __version__ = version("auto-data-fusion")
except PackageNotFoundError:  # The source folder is being used without installation.
    __version__ = "0+unknown"

__all__ = [
    "MeanCenter",
    "AutoScaler",
    "ParetoScaler",
    "PoissonScaler",
    "MSC",
    "SNV",
    "compute_regression_metrics",
    "RegressionMetrics",
    "__version__",
]
