"""Multiple linear regression.

Purpose
-------
Ordinary least squares, by default with an intercept and free coefficients. Each coefficient can be
read directly, which makes it suitable for few variables that are not redundant, such as the scores or
the predictions of several sources in data fusion.

Position in the architecture
----------------------------
:class:`MLRRegressor` wraps :class:`sklearn.linear_model.LinearRegression`. It is the default final
model of mid-level and high-level fusion. In high-level fusion, its coefficients are the weights
given to the sources.

Hyperparameters
---------------
None is optimized by default, because ordinary least squares does not need any. ``positive=True``
prevents negative coefficients, and ``fit_intercept=False`` removes the intercept. They may be given in
the constructor or compared by the tuner, e.g. ``space={"positive": [True, False]}``.

Limitation
----------
The number of variables must be smaller than the number of samples. With more variables than that,
infinitely many models describe the calibration data perfectly, and the choice among them says
nothing about new samples. Spectra should be modelled with
:class:`~auto_datafusion.models.pls.PLSRegressor`.

Examples
--------
>>> from auto_datafusion import MLRRegressor
>>> model = MLRRegressor().fit([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 0.0]], [3.0, 4.0, 6.0, 1.0])
>>> model.estimator_.coef_.round(6).tolist()
[2.0, 3.0]
>>> round(float(model.estimator_.intercept_), 6)
1.0
"""

from __future__ import annotations

from typing import Any, ClassVar

from sklearn.base import RegressorMixin
from sklearn.linear_model import LinearRegression

from .base import BaseModel

__all__ = ["MLRRegressor"]


class MLRRegressor(RegressorMixin, BaseModel):
    """Multiple linear regression with preprocessing.

    By default, the coefficients are free: they may be negative and need not add up to 1. No
    hyperparameter is optimized unless ``space`` states which.

    Parameters
    ----------
    preprocessing : None, transformer or list of transformers, default=None
        Steps applied to ``X``. **The order of the list is the order of execution**: with
        ``[SNV(), MeanCenter()]``, SNV is applied first. The steps are learned from calibration
        and propagated to new data in the same order.
    fit_intercept : bool, default=True
        Whether to include an intercept. Without it, the prediction is 0 when all variables are 0.
    positive : bool, default=False
        Whether the coefficients must not be negative. In high-level fusion, they are the weights of
        the sources.
    tol : float, default=1e-6
        Relative size below which a direction of ``X`` is ignored in the solution. It is not used with
        ``positive=True``.
    copy_X : bool, default=True
        Whether scikit-learn copies the data before the calculation. The data given to this class are
        never modified, whatever the value.
    n_jobs : int or None, default=None
        Number of threads, without effect when there is a single target.

    Attributes
    ----------
    estimator_ : sklearn.linear_model.LinearRegression
        Fitted estimator, with the attributes ``coef_`` and ``intercept_``.
    preprocessing_ : PreprocessingChain
        Fitted preprocessing steps.
    preprocessing_steps_ : list of str
        Names of the steps in the order of execution.

    Raises
    ------
    ValueError
        During ``fit``, if the number of variables is not smaller than the number of samples.

    Notes
    -----
    Scaling the variables changes the coefficients but not the predictions, because each coefficient
    compensates for the scale of its variable.

    Examples
    --------
    >>> from auto_datafusion import MLRRegressor
    >>> model = MLRRegressor().fit([[1.0], [2.0], [3.0]], [5.0, 7.0, 9.0])
    >>> model.predict([[10.0]]).round(6).tolist()
    [23.0]
    """

    parameter_kinds: ClassVar[dict[str, str]] = {
        "positive": "categorical",
        "fit_intercept": "categorical",
        "tol": "real",
        "copy_X": "categorical",
        "n_jobs": "integer",
    }
    technical_parameters: ClassVar[tuple[str, ...]] = ("copy_X", "n_jobs")

    def __init__(
        self,
        preprocessing: Any = None,
        *,
        fit_intercept: bool = True,
        positive: bool = False,
        tol: float = 1e-6,
        copy_X: bool = True,
        n_jobs: int | None = None,
    ):
        self.preprocessing = preprocessing
        self.fit_intercept = fit_intercept
        self.positive = positive
        self.tol = tol
        self.copy_X = copy_X
        self.n_jobs = n_jobs

    @classmethod
    def default_space(cls) -> dict[str, Any]:
        """Return an empty search space, since nothing is optimized by default.

        Returns
        -------
        dict
            Empty dictionary.
        """
        return {}

    @staticmethod
    def _inactive_parameters(params: dict[str, Any]) -> tuple[str, ...]:
        """Name the hyperparameter that the algorithm of non-negative coefficients does not use."""
        return ("tol",) if params["positive"] else ()

    def _make_estimator(self) -> LinearRegression:
        """Create the estimator."""
        return LinearRegression(**self._estimator_parameters())

    def _check_size(self, n_samples: int, n_features: int) -> None:
        """Require fewer variables than samples."""
        if n_features >= n_samples:
            raise ValueError(
                "MLRRegressor requires fewer variables than samples, got n_samples = "
                f"{n_samples} and n_features = {n_features}. Use PLSRegressor for data with many "
                "variables."
            )
