"""Multiple linear regression.

Purpose
-------
Ordinary least squares with an intercept. It has no hyperparameters and each coefficient can be read
directly, which makes it suitable for few variables that are not redundant, such as the scores or
the predictions of several sources in data fusion.

Position in the architecture
----------------------------
:class:`MLRRegressor` wraps :class:`sklearn.linear_model.LinearRegression`. It is the default final
model of mid-level and high-level fusion. In high-level fusion, its coefficients are the weights
given to the sources.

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

    The coefficients are free: they may be negative and need not add up to 1. There are no
    hyperparameters, so that the model cannot be given to a :class:`~auto_datafusion.tuning.Tuner`.

    Parameters
    ----------
    preprocessing : None, transformer or list of transformers, default=None
        Steps applied to ``X``. **The order of the list is the order of execution**: with
        ``[SNV(), MeanCenter()]``, SNV is applied first. The steps are learned from calibration
        and propagated to new data in the same order.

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

    parameter_kinds: ClassVar[dict[str, str]] = {}

    def __init__(self, preprocessing: Any = None):
        self.preprocessing = preprocessing

    @classmethod
    def default_space(cls) -> dict[str, Any]:
        """Return an empty search space, since there are no hyperparameters.

        Returns
        -------
        dict
            Empty dictionary.
        """
        return {}

    def _make_estimator(self) -> LinearRegression:
        """Create the estimator."""
        return LinearRegression()

    def _check_size(self, n_samples: int, n_features: int) -> None:
        """Require fewer variables than samples."""
        if n_features >= n_samples:
            raise ValueError(
                "MLRRegressor requires fewer variables than samples, got n_samples = "
                f"{n_samples} and n_features = {n_features}. Use PLSRegressor for data with many "
                "variables."
            )
