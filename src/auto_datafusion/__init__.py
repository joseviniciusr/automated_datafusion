"""Automated regression models for chemometrics and data fusion.

Purpose
-------
The package optimizes regression models for spectra and other multivariate measurements and fuses the data
of several techniques at three levels. The models are those of scikit-learn, or any other with the same
methods. Everything that is computed from the data, preprocessing included, is learned from calibration
samples only, during cross-validation as well.

Modules
-------
=====================  =====================================================================
Module                 Content
=====================  =====================================================================
``preprocessing``      MeanCenter, AutoScaler, ParetoScaler, PoissonScaler, MinMaxScaler,
                       FrobeniusScaler, MSC, SNV and SavitzkyGolay
``models``             Regressor, which joins a model to its preprocessing steps, and the profiles
                       of PLS, SVM, RF and MLR
``interpretation``     vip_scores and explained_variance, for PLS
``tuning``             Tuner, which optimizes hyperparameters
``search``             RandomSearch, GridSearch and GeneticSearch
``spaces``             notation of the search spaces
``metrics``            figures of merit
``results``            fit_report, ModelResult and load_result
``fusion``             LowLevelFusion, MidLevelFusion, HighLevelFusion, compare_levels, and
                       PLSExtractor and PCRExtractor, for the mid level
``export``             gather_results, which joins results and writes them to CSV files
``datasets``           synthetic data with known ground truth
``tasks``              rules of each type of problem, regression at present
=====================  =====================================================================

Typical workflow
----------------
1. Create or load the data and separate calibration from test samples.
2. Choose a model and join it to its preprocessing steps with :class:`Regressor`. **They are executed in
   the order of the list.** A model without steps may be used directly.
3. Optionally wrap the model in a :class:`Tuner`.
4. Call :func:`fit_report` to obtain calibration, cross-validation and test results together.
5. With several sources, use one of the fusion classes, which evaluate all combinations.
6. Join everything with :func:`gather_results` and write the tables with ``to_csv``.

Examples
--------
>>> from auto_datafusion import MeanCenter, Regressor, SNV, Tuner, fit_report
>>> from sklearn.cross_decomposition import PLSRegression
>>> from auto_datafusion.datasets import load_recipe
>>> data = load_recipe("reference_linear")
>>> X, y = data.X["source_2"], data.y
>>> tuner = Tuner(
...     Regressor(PLSRegression(scale=False), [SNV(), MeanCenter()]), random_state=0, verbose=0
... )
>>> result = fit_report(tuner, X[:90], y[:90], X[90:], y[90:])
>>> result.metrics.shape
(3, 10)
"""

from importlib.metadata import PackageNotFoundError, version

from .datasets import SourceSpec, list_recipes, load_recipe, make_multisource_regression
from .export import GatheredResults, gather_results
from .fusion import (
    FusedModel,
    FusionResult,
    HighLevelFusion,
    LowLevelFusion,
    MidLevelFusion,
    PCRExtractor,
    PLSExtractor,
    compare_levels,
)
from .interpretation import explained_variance, vip_scores
from .metrics import RegressionMetrics, compute_regression_metrics
from .models import PROFILES, Profile, Regressor
from .preprocessing import (
    MSC,
    SNV,
    AutoScaler,
    FrobeniusScaler,
    MeanCenter,
    MinMaxScaler,
    ParetoScaler,
    PoissonScaler,
    SavitzkyGolay,
)
from .results import ModelResult, fit_report, load_result
from .search import GeneticSearch, GridSearch, RandomSearch
from .tuning import Tuner

try:
    __version__ = version("auto-data-fusion")
except PackageNotFoundError:  # The source folder is being used without installation.
    __version__ = "0+unknown"

__all__ = [
    "MeanCenter",
    "AutoScaler",
    "ParetoScaler",
    "PoissonScaler",
    "MinMaxScaler",
    "FrobeniusScaler",
    "MSC",
    "SNV",
    "SavitzkyGolay",
    "Regressor",
    "Profile",
    "PROFILES",
    "vip_scores",
    "explained_variance",
    "Tuner",
    "RandomSearch",
    "GridSearch",
    "GeneticSearch",
    "fit_report",
    "ModelResult",
    "load_result",
    "LowLevelFusion",
    "MidLevelFusion",
    "HighLevelFusion",
    "PLSExtractor",
    "PCRExtractor",
    "FusionResult",
    "FusedModel",
    "compare_levels",
    "gather_results",
    "GatheredResults",
    "compute_regression_metrics",
    "RegressionMetrics",
    "make_multisource_regression",
    "SourceSpec",
    "load_recipe",
    "list_recipes",
    "__version__",
]
