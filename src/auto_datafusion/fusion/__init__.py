"""Data fusion at three levels.

Purpose
-------
Several techniques often describe the same samples. The classes of this subpackage join their data
in different ways, evaluate all combinations of sources and compare them with each source alone.

==========================  =============================  ==============================
Class                       What each source delivers      Default final model
==========================  =============================  ==============================
:class:`LowLevelFusion`     its variables                  ``PLSRegression(scale=False)``
:class:`MidLevelFusion`     its scores, of PLS or PCA      ``LinearRegression()``
:class:`HighLevelFusion`    the predictions of a model     ``LinearRegression()``
==========================  =============================  ==============================

All of them receive a dictionary with one matrix per source and return a :class:`FusionResult`.
:class:`PLSExtractor` and :class:`PCRExtractor` contain the settings that belong only to the extractor of the
mid level.
:func:`compare_levels` compares several fusions, and
:func:`~auto_datafusion.export.gather_results` joins their tables and writes them to files.

Position in the architecture
----------------------------
The subpackage uses the models, the tuner and the reports of the individual models. None of them
depends on it.

Examples
--------
>>> from auto_datafusion import LowLevelFusion
>>> from auto_datafusion.datasets import load_recipe
>>> data = load_recipe("small_sample")
>>> result = LowLevelFusion(random_state=0, verbose=0).run(data.X, data.y)
>>> len(result.ranking)
3
"""

from .extractors import PCRExtractor, PLSExtractor
from .high import HighLevelFusion
from .low import LowLevelFusion
from .mid import MidLevelFusion
from .model import FusedModel
from .results import FusionResult, compare_levels

__all__ = [
    "LowLevelFusion",
    "MidLevelFusion",
    "HighLevelFusion",
    "PLSExtractor",
    "PCRExtractor",
    "FusionResult",
    "FusedModel",
    "compare_levels",
]
