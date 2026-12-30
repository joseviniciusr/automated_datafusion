"""The model of every pipeline.

Purpose
-------
:class:`~auto_datafusion.models.base.Regressor` joins preprocessing steps and **any regressor** that
follows the conventions of scikit-learn. No regressor needs a class of its own in this package.

Four of them have a **profile**, with what is known about them: default search space, hyperparameters
that are always shown and limits imposed by the data. They are the standardized models of the package
and the ones tested most extensively.

==========================  ===================================  =================================
Model of scikit-learn       Method                               Searched by default
==========================  ===================================  =================================
``PLSRegression``           partial least squares                number of latent variables
``SVR``                     support vector machine               kernel, C, epsilon, gamma
``RandomForestRegressor``   random forest                        max_features, max_depth,
                                                                 min_samples_leaf
``LinearRegression``        multiple linear regression           nothing, unless requested
==========================  ===================================  =================================

Any other regressor is used in the same way, except that the search space must be given. The principal component
regression (:mod:`auto_datafusion.models.pcr`) also has a profile. It is the model of the extractor
:class:`~auto_datafusion.fusion.extractors.PCRExtractor`.

Position in the architecture
----------------------------
:mod:`auto_datafusion.models.base` contains the class and :mod:`auto_datafusion.models.profiles` the
profiles. The tuner, the reports and the fusions convert a model given without preprocessing to a
:class:`~auto_datafusion.models.base.Regressor`, and handle only this class.
"""

from .base import Regressor
from .profiles import PROFILES, Profile

__all__ = ["Regressor", "Profile", "PROFILES"]
