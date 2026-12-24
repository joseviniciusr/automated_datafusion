"""Regression models of the package.

Purpose
-------
This subpackage gathers the models that can be used directly, with the hyperparameters chosen
by the user, or handed to the :class:`~auto_datafusion.tuning.Tuner`.

==================  =============================================  =========================
Model               Method                                         Searched by default
==================  =============================================  =========================
``PLSRegressor``    partial least squares                          number of latent variables
``SVMRegressor``    support vector machine (epsilon-SVR)           kernel, C, epsilon, gamma
``RFRegressor``     random forest                                  max_features, max_depth,
                                                                   min_samples_leaf
``MLRRegressor``    multiple linear regression                     nothing, it cannot be tuned
==================  =============================================  =========================

Position in the architecture
----------------------------
All models inherit from :class:`~auto_datafusion.models.base.BaseModel`, which implements
validation, preprocessing, prediction and evaluation. A model only declares its estimator and
its search space. See :mod:`auto_datafusion.models.base` for the steps required to add
another model.
"""

from .base import BaseModel
from .mlr import MLRRegressor
from .pls import PLSRegressor
from .rf import RFRegressor
from .svm import SVMRegressor

__all__ = ["BaseModel", "PLSRegressor", "SVMRegressor", "RFRegressor", "MLRRegressor"]
