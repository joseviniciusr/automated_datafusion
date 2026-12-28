"""Support vector machine regression.

Purpose
-------
Epsilon-SVR seeks the smoothest function whose errors do not exceed ``epsilon``, tolerating
larger errors at a cost controlled by ``C``. Through the kernel it describes nonlinear
relationships even when variables outnumber samples.

Position in the architecture
----------------------------
:class:`SVMRegressor` wraps :class:`sklearn.svm.SVR`.

Hyperparameters and units
-------------------------
============  =======================================  =================================
Parameter     Meaning                                  Unit
============  =======================================  =================================
``C``         penalty of errors larger than epsilon    unit of ``y``
``epsilon``   error that is ignored                    unit of ``y``
``gamma``     inverse width of the kernel              inverse of the squared unit of X
============  =======================================  =================================

An ``epsilon`` of 0.1 is negligible for a target whose standard deviation is 47 and excessive for
one whose standard deviation is 0.25. This is why the **default search limits** of these three
parameters are multiplied by factors computed from the calibration data. The target itself is not
standardized. See :mod:`auto_datafusion.spaces`.

Examples
--------
>>> from auto_datafusion import AutoScaler, SVMRegressor
>>> from auto_datafusion.datasets import load_recipe
>>> data = load_recipe("reference_linear")
>>> X, y = data.X["source_2"], data.y
>>> model = SVMRegressor(C=10, epsilon=0.1, preprocessing=AutoScaler()).fit(X, y)
>>> model.predict(X).shape
(120,)
"""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
from sklearn.base import RegressorMixin
from sklearn.svm import SVR

from ..spaces import Choice, Real
from .base import BaseModel

__all__ = ["SVMRegressor"]

# Hyperparameters without effect for each kernel.
_UNUSED_BY_KERNEL = {
    "linear": ("gamma", "degree", "coef0"),
    "rbf": ("degree", "coef0"),
    "sigmoid": ("degree",),
}


class SVMRegressor(RegressorMixin, BaseModel):
    """Epsilon-support vector regression with preprocessing.

    Parameters
    ----------
    kernel : {"rbf", "linear", "poly", "sigmoid", "precomputed"} or callable, default="rbf"
        Kernel function. A function of your own must be defined with ``def`` at the level of a module,
        not as a ``lambda``, to be used in the sources of a data fusion and saved with the results.
    C : float, default=1.0
        Penalty of errors larger than ``epsilon``, in the unit of the target.
    epsilon : float, default=0.1
        Error that is not penalized, in the unit of the target.
    gamma : float or {"scale", "auto"}, default="scale"
        Kernel coefficient of ``"rbf"``, ``"poly"`` and ``"sigmoid"``. ``"scale"`` corresponds to
        ``1 / (n_features * X.var())``.
    degree : int, default=3
        Degree of the ``"poly"`` kernel.
    coef0 : float, default=0.0
        Independent term of the ``"poly"`` and ``"sigmoid"`` kernels.
    shrinking : bool, default=True
        Whether to use the shrinking heuristic, which affects only the speed.
    tol : float, default=1e-3
        Tolerance of the stopping criterion of the solver.
    max_iter : int, default=100000
        Maximum number of iterations, which prevents extremely long fits. A
        ``ConvergenceWarning`` is issued when it is reached. Use -1 to remove the limit.
    preprocessing : None, transformer or list of transformers, default=None
        Steps applied to ``X``. **The order of the list is the order of execution**: with
        ``[SNV(), MeanCenter()]``, SNV is applied first. The steps are learned from calibration
        and propagated to new data in the same order.
    cache_size : float, default=200
        Memory available to the kernel, in MB, which affects only the speed.
    verbose : bool, default=False
        Whether the solver prints its progress.

    Attributes
    ----------
    estimator_ : sklearn.svm.SVR
        Fitted estimator.
    preprocessing_ : PreprocessingChain
        Fitted preprocessing steps.
    preprocessing_steps_ : list of str
        Names of the steps in the order of execution.
    n_iter_ : int
        Number of iterations of the solver.

    Examples
    --------
    >>> from auto_datafusion import SVMRegressor
    >>> SVMRegressor(kernel="linear", C=5).get_params()["C"]
    5
    """

    parameter_kinds: ClassVar[dict[str, str]] = {
        "kernel": "categorical",
        "C": "real",
        "epsilon": "real",
        "gamma": "real",
        "degree": "integer",
        "coef0": "real",
        "shrinking": "categorical",
        "tol": "real",
        "max_iter": "integer",
        "cache_size": "real",
        "verbose": "categorical",
    }
    main_parameters: ClassVar[tuple[str, ...]] = (
        "kernel",
        "C",
        "epsilon",
        "gamma",
        "degree",
        "coef0",
    )
    technical_parameters: ClassVar[tuple[str, ...]] = ("cache_size", "verbose")

    def __init__(
        self,
        kernel: str = "rbf",
        C: float = 1.0,
        epsilon: float = 0.1,
        gamma: float | str = "scale",
        degree: int = 3,
        coef0: float = 0.0,
        shrinking: bool = True,
        tol: float = 1e-3,
        max_iter: int = 100_000,
        preprocessing: Any = None,
        *,
        cache_size: float = 200,
        verbose: bool = False,
    ):
        self.kernel = kernel
        self.C = C
        self.epsilon = epsilon
        self.gamma = gamma
        self.degree = degree
        self.coef0 = coef0
        self.shrinking = shrinking
        self.tol = tol
        self.max_iter = max_iter
        self.preprocessing = preprocessing
        self.cache_size = cache_size
        self.verbose = verbose

    @classmethod
    def default_space(cls) -> dict[str, Any]:
        """Return the default search space.

        Returns
        -------
        dict
            Kernels ``rbf`` and ``linear``; ``C`` from 0.1 to 100 and ``epsilon`` from 0.01 to 0.5
            times the standard deviation of ``y``; ``gamma`` from 0.01 to 10 times
            ``1 / (p Var(X))``. All intervals are logarithmic. Without scaling, ``gamma`` ranges
            from 1e-5 to 1. An exhaustive search represents them by 4 values of ``C``, 3 of
            ``epsilon`` and 4 of ``gamma``, that is, 48 candidates with the ``rbf`` kernel and 12
            with the ``linear`` one, which does not use ``gamma``.
        """
        return {
            "kernel": Choice(("rbf", "linear")),
            "C": Real(0.1, 100, log=True, scale="y_std", points=4),
            "epsilon": Real(0.01, 0.5, log=True, scale="y_std", points=3),
            "gamma": Real(0.01, 10, log=True, scale="x_gamma", unscaled=(1e-5, 1.0), points=4),
        }

    @staticmethod
    def _inactive_parameters(params: dict[str, Any]) -> tuple[str, ...]:
        """Name the hyperparameters that the kernel does not use."""
        return _UNUSED_BY_KERNEL.get(params["kernel"], ())

    def _make_estimator(self) -> SVR:
        """Create the estimator."""
        return SVR(**self._estimator_parameters())

    def _after_fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Store the number of iterations of the solver."""
        self.n_iter_ = int(np.max(self.estimator_.n_iter_))
