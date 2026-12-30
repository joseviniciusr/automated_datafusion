"""Preprocessing of the predictor matrix.

Purpose
-------
This module provides the scaling, centering, scatter-correction and smoothing methods most used
in chemometrics, implemented as scikit-learn transformers. They are applied to ``X`` only;
the target is never transformed by the package.

Position in the architecture
----------------------------
Transformers may be used on their own or, preferably, handed to a model through its
``preprocessing`` argument. In the latter case a :class:`PreprocessingChain` is fitted
together with the model, which takes care of propagation and cross-validation.

Propagation to new data
-----------------------
Whatever is computed **across samples** must be learned from the calibration set and
reused unchanged for every other set. Otherwise the new data would lie in a different
space, and the result for one sample would depend on the samples accompanying it.

========================  ===============================================  ==================
Transformer               Learned during ``fit``                           Depends on the set
========================  ===============================================  ==================
:class:`MeanCenter`       mean of each variable                            yes
:class:`AutoScaler`       standard deviation; mean of the scaled variable  yes
:class:`ParetoScaler`     its square root; mean of the scaled variable     yes
:class:`PoissonScaler`    root of the mean; mean of the scaled variable    yes
:class:`MinMaxScaler`     minimum and range of each variable               yes
:class:`FrobeniusScaler`  one scale; mean of each scaled variable          yes
:class:`MSC`              reference spectrum                               yes
:class:`SNV`              nothing, each spectrum is handled by itself      no
:class:`SavitzkyGolay`    nothing, each spectrum is handled by itself      no
========================  ===============================================  ==================

The pattern is therefore always the same::

    scaler = PoissonScaler()
    X_cal_pre = scaler.fit_transform(X_cal)   # learns and applies
    X_new_pre = scaler.transform(X_new)       # only applies

Scaling methods
---------------
:class:`AutoScaler`, :class:`ParetoScaler` and :class:`PoissonScaler` follow the same two
stages and differ only in the scale:

1. each variable is divided by its scale;
2. the calibration mean **of the scaled variable** is subtracted.

For autoscaling and Pareto scaling, this is algebraically the same as subtracting the original
mean and then dividing, since the mean of ``x / s`` is ``mean(x) / s``.

:class:`FrobeniusScaler` follows the same stages with **a single scale for the whole matrix**.
Differences between the variables are therefore preserved, while the matrix as a whole receives a
total variance of 1. It is intended for matrices of different origins that are going to be joined.
:class:`MinMaxScaler` subtracts the minimum of each variable and divides by its range.

Order of the steps
------------------
**Steps are executed from left to right, exactly as written.** The package never sorts,
removes or inserts steps. During ``fit``, step 1 learns from the original data, step 2
learns from the output of step 1, and so on. During ``predict`` the same steps are applied
in the same order with the values learned from calibration.

The order changes the result, and some orders are mathematically meaningless:

=============================================  =========================================
Sequence                                       Outcome
=============================================  =========================================
``PoissonScaler -> MeanCenter``                valid
``SNV -> MeanCenter``                          valid, and different from the reverse
``MeanCenter -> PoissonScaler``                error: the means used for scaling are zero
``MeanCenter -> MSC``                          error: the reference spectrum is zero
derivative ``-> PoissonScaler``                error whenever a mean is negative
=============================================  =========================================

Invalid sequences are recognized from the data that reach the step rather than from the
names of the preceding steps. Data centered beforehand by the user, or by a transformer of
another library, are thus detected as well.

Examples
--------
>>> import numpy as np
>>> from auto_datafusion.preprocessing import AutoScaler
>>> X_cal = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])
>>> scaler = AutoScaler().fit(X_cal)
>>> scaler.transform(X_cal).tolist()
[[-1.0, -1.0], [0.0, 0.0], [1.0, 1.0]]
>>> scaler.transform([[4.0, 40.0]]).tolist()
[[2.0, 2.0]]
"""

from __future__ import annotations

import functools
import inspect
import math
import re
from numbers import Integral
from typing import Any

import numpy as np
from scipy import sparse
from scipy.ndimage import correlate1d
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin, clone
from sklearn.utils.validation import check_is_fitted

from ._validation import check_ddof, check_X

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
    "PreprocessingChain",
    "changed_arguments",
    "describe_step",
    "describe_value",
]

# A mean (or a slope) smaller than this fraction of the magnitude of the data is the
# residue of a cancellation in floating-point arithmetic, not information.
_CANCELLATION = 1e-9

# Sequences of numbers with more elements than this are summarized in the descriptions.
_LONG = 6


class _XTransformer(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Common ``fit``/``transform`` protocol of the transformers of this module.

    Subclasses implement ``_learn(X)``, which stores the fitted attributes, and
    ``_apply(X)``, which returns a new array. Neither may modify its argument.
    """

    def fit(self, X: Any, y: Any = None) -> "_XTransformer":
        """Learn from the calibration data whatever the method requires.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Calibration data.
        y : None
            Ignored; present for compatibility with scikit-learn.

        Returns
        -------
        object
            The fitted transformer.
        """
        self._learn(check_X(self, X, reset=True))
        return self

    def transform(self, X: Any) -> np.ndarray:
        """Apply the method with the values learned during ``fit``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Data with the same variables as the calibration data.

        Returns
        -------
        numpy.ndarray of shape (n_samples, n_features)
            Preprocessed data. The input is not modified.
        """
        check_is_fitted(self)
        return self._apply(check_X(self, X, reset=False))

    def _learn(self, X: np.ndarray) -> None:
        """Store the attributes learned from ``X``."""
        raise NotImplementedError

    def _apply(self, X: np.ndarray) -> np.ndarray:
        """Return the transformed copy of ``X``."""
        raise NotImplementedError


class MeanCenter(_XTransformer):
    """Subtract from each variable its calibration mean.

    Attributes
    ----------
    mean_ : numpy.ndarray of shape (n_features,)
        Calibration mean of each variable.

    Notes
    -----
    .. math:: x'_{ij} = x_{ij} - \\bar{x}_j

    Examples
    --------
    >>> from auto_datafusion.preprocessing import MeanCenter
    >>> centering = MeanCenter().fit([[1.0, 4.0], [3.0, 8.0]])
    >>> centering.transform([[2.0, 7.0]]).tolist()
    [[0.0, 1.0]]
    """

    def _learn(self, X: np.ndarray) -> None:
        """Store the mean of each variable."""
        self.mean_ = X.mean(axis=0)

    def _apply(self, X: np.ndarray) -> np.ndarray:
        """Subtract the calibration mean."""
        return X - self.mean_


class _ColumnScaler(_XTransformer):
    """Common calculation of the methods that scale variables and then center them.

    Subclasses implement ``_compute_scale(X)``. Those with the parameter ``center`` allow the
    second stage to be omitted.
    """

    def _learn(self, X: np.ndarray) -> None:
        """Store the scale and the mean of each scaled variable."""
        self.scale_ = self._compute_scale(X)
        scaled = _divide(X, self.scale_)
        centered = getattr(self, "center", True)
        self.center_ = scaled.mean(axis=0) if centered else np.zeros(X.shape[1])

    def _apply(self, X: np.ndarray) -> np.ndarray:
        """Scale and subtract the mean of the scaled calibration data."""
        return _divide(X, self.scale_) - self.center_

    def _compute_scale(self, X: np.ndarray) -> np.ndarray:
        """Return the divisor of each variable; zero for those without information."""
        raise NotImplementedError


class AutoScaler(_ColumnScaler):
    """Divide each variable by its standard deviation and center the result.

    Parameters
    ----------
    ddof : {1, 0}, default=1
        Delta degrees of freedom of the standard deviation (divisor ``n - ddof``).

    Attributes
    ----------
    scale_ : numpy.ndarray of shape (n_features,)
        Calibration standard deviation of each variable; zero for constant variables.
    center_ : numpy.ndarray of shape (n_features,)
        Calibration mean of each scaled variable.

    Notes
    -----
    .. math:: x'_{ij} = x_{ij} / s_j - c_j, \\qquad c_j = \\bar{x}_j / s_j

    Here ``c_j`` is the mean of the variable already divided by ``s_j``. The result has zero
    mean and unit standard deviation in the calibration set, and equals the standard score
    ``(x - mean) / s``.

    Variables that are constant in the calibration set carry no information and are set to
    zero in every set.

    Examples
    --------
    >>> from auto_datafusion.preprocessing import AutoScaler
    >>> AutoScaler().fit_transform([[1.0], [2.0], [3.0]]).ravel().tolist()
    [-1.0, 0.0, 1.0]
    """

    def __init__(self, ddof: int = 1):
        self.ddof = ddof

    def _compute_scale(self, X: np.ndarray) -> np.ndarray:
        """Return the standard deviation of each variable."""
        return _column_deviation(X, self.ddof, type(self).__name__)


class ParetoScaler(_ColumnScaler):
    """Divide each variable by the square root of its standard deviation and center the result.

    Pareto scaling is a compromise between no scaling and :class:`AutoScaler`: intense
    variables lose part of their dominance without amplifying the noise of weak ones.

    Parameters
    ----------
    center : bool, default=True
        Whether to subtract the calibration mean of the scaled variables.
    ddof : {1, 0}, default=1
        Delta degrees of freedom of the standard deviation (divisor ``n - ddof``).

    Attributes
    ----------
    scale_ : numpy.ndarray of shape (n_features,)
        Square root of the calibration standard deviation; zero for constant variables.
    center_ : numpy.ndarray of shape (n_features,)
        Calibration mean of each scaled variable; zero when ``center`` is false.

    Notes
    -----
    .. math:: x'_{ij} = x_{ij} / \\sqrt{s_j} - c_j, \\qquad c_j = \\bar{x}_j / \\sqrt{s_j}

    Here ``c_j`` is the mean of the variable already divided by the root of ``s_j``.
    Variables that are constant in the calibration set are set to zero.

    Examples
    --------
    >>> from auto_datafusion.preprocessing import ParetoScaler
    >>> ParetoScaler().fit_transform([[0.0], [4.0], [8.0]]).ravel().tolist()
    [-2.0, 0.0, 2.0]
    """

    def __init__(self, center: bool = True, ddof: int = 1):
        self.center = center
        self.ddof = ddof

    def _compute_scale(self, X: np.ndarray) -> np.ndarray:
        """Return the square root of the standard deviation of each variable."""
        return np.sqrt(_column_deviation(X, self.ddof, type(self).__name__))


class PoissonScaler(_ColumnScaler):
    """Divide each variable by the square root of its calibration mean and center the result.

    Recommended for counting data (XRF, gamma-ray spectrometry), in which the variance of
    the noise equals the expected number of counts. Scaling makes the noise of intense and
    weak channels comparable.

    Parameters
    ----------
    center : bool, default=True
        Whether to subtract the calibration mean of the scaled variables.

    Attributes
    ----------
    mean_ : numpy.ndarray of shape (n_features,)
        Calibration mean of each variable in the original space.
    scale_ : numpy.ndarray of shape (n_features,)
        Square root of ``mean_``.
    center_ : numpy.ndarray of shape (n_features,)
        Calibration mean of each scaled variable; zero when ``center`` is false.

    Raises
    ------
    ValueError
        During ``fit``, if any variable has a negative mean or a mean that vanishes by
        cancellation, which indicates data centered or differentiated beforehand.

    Notes
    -----
    .. math:: x'_{ij} = x_{ij} / \\sqrt{\\bar{x}_j} - c_j

    Here ``c_j`` is the mean of the variable already divided by the root of its mean.

    Channels without counts in the calibration set are set to zero in every set. **This
    transformer must precede any centering step.**

    Examples
    --------
    >>> from auto_datafusion.preprocessing import PoissonScaler
    >>> scaler = PoissonScaler().fit([[2.0, 0.0], [6.0, 0.0]])
    >>> scaler.transform([[10.0, 3.0]]).tolist()
    [[3.0, 0.0]]
    """

    def __init__(self, center: bool = True):
        self.center = center

    def __sklearn_tags__(self):
        """Declare that the method is intended for non-negative data."""
        tags = super().__sklearn_tags__()
        tags.input_tags.positive_only = True
        return tags

    def _compute_scale(self, X: np.ndarray) -> np.ndarray:
        """Store the mean and return its square root, refusing unsuitable data."""
        mean = X.mean(axis=0)
        magnitude = np.abs(X).mean(axis=0)
        # Channels that are entirely zero have zero magnitude and are acceptable.
        invalid = (magnitude > 0) & (mean <= _CANCELLATION * magnitude)
        if invalid.any():
            raise ValueError(
                f"PoissonScaler received data in which {int(invalid.sum())} of {mean.size} "
                "column means are zero or negative, probably because a centering or "
                "derivative step was applied before it. Poisson scaling requires "
                "non-negative intensities: place PoissonScaler before any centering step, "
                "e.g. preprocessing=[PoissonScaler(), MeanCenter()]."
            )
        self.mean_ = mean
        return np.sqrt(mean)


class MinMaxScaler(_XTransformer):
    """Subtract from each variable its minimum and divide by its range.

    Attributes
    ----------
    minimum_ : numpy.ndarray of shape (n_features,)
        Calibration minimum of each variable.
    scale_ : numpy.ndarray of shape (n_features,)
        Calibration range (maximum minus minimum) of each variable; zero for constant variables.

    Notes
    -----
    .. math:: x'_{ij} = \\frac{x_{ij} - \\min_j}{\\max_j - \\min_j}

    Calibration values lie between 0 and 1. New data may lie outside this interval when they
    exceed the calibration limits. This is correct: clipping them would hide that the model is
    extrapolating.

    The limits are defined by two samples only, so that a single extreme value compresses all the
    others. :class:`AutoScaler` is less sensitive to this situation. Variables that are constant in
    the calibration set are set to zero in every set.

    Examples
    --------
    >>> from auto_datafusion.preprocessing import MinMaxScaler
    >>> scaler = MinMaxScaler().fit([[2.0], [4.0], [6.0]])
    >>> scaler.transform([[3.0], [8.0]]).ravel().tolist()
    [0.25, 1.5]
    """

    def _learn(self, X: np.ndarray) -> None:
        """Store the minimum and the range of each variable."""
        self.minimum_ = X.min(axis=0)
        self.scale_ = X.max(axis=0) - self.minimum_

    def _apply(self, X: np.ndarray) -> np.ndarray:
        """Express each value as a fraction of the calibration range."""
        return _divide(X - self.minimum_, self.scale_)


class FrobeniusScaler(_ColumnScaler):
    """Give the whole matrix a total variance of 1 and center the result.

    All variables are divided by the **same number**. The shape of the spectra and the differences
    between intense and weak variables are preserved. What is removed is the difference between
    matrices: a source with 700 variables or with large units no longer dominates another with 30
    variables or with small units.

    In data fusion, it balances the sources when it is applied to each of them: in ``preprocessing``, or
    in ``fused_preprocessing`` with ``fused_per_source=True``, which is the default.

    Attributes
    ----------
    scale_ : float
        Frobenius norm of the centered calibration matrix divided by ``sqrt(n - 1)``; zero if all
        variables are constant.
    center_ : numpy.ndarray of shape (n_features,)
        Calibration mean of each scaled variable.

    Notes
    -----
    .. math::
        x'_{ij} = x_{ij} / s - c_j, \\qquad
        s = \\frac{\\lVert X - \\bar{X} \\rVert_F}{\\sqrt{n - 1}}
          = \\sqrt{\\sum_j s_j^2}

    Here ``s_j`` is the standard deviation of variable *j* and ``c_j`` is the mean of the variable
    already divided by ``s``. The sum of the variances of the scaled variables is 1.

    With a single variable, the result equals that of :class:`AutoScaler`.

    Examples
    --------
    Two variables with variances 9 and 16 are divided by ``sqrt(9 + 16) = 5``:

    >>> import numpy as np
    >>> from auto_datafusion.preprocessing import FrobeniusScaler
    >>> X = np.array([[10.0, 1.0], [13.0, 5.0], [16.0, 9.0]])
    >>> scaler = FrobeniusScaler().fit(X)
    >>> float(scaler.scale_)
    5.0
    >>> scaler.transform(X).var(axis=0, ddof=1).round(2).tolist()
    [0.36, 0.64]
    """

    def _compute_scale(self, X: np.ndarray) -> np.ndarray:
        """Return the root of the total variance."""
        deviation = _column_deviation(X, 1, type(self).__name__)
        return np.sqrt(np.sum(deviation**2))


class MSC(_XTransformer):
    """Multiplicative scatter correction.

    Each spectrum is regressed against a reference spectrum. The intercept (additive
    effect) and the slope (multiplicative effect) are then removed.

    Parameters
    ----------
    reference : array-like of shape (n_features,), optional
        Reference spectrum. By default the mean spectrum of the calibration set is used.

    Attributes
    ----------
    reference_ : numpy.ndarray of shape (n_features,)
        Reference spectrum, applied to every set.

    Raises
    ------
    ValueError
        If the reference has no variation along the variables (as happens after a centering
        step) or if a spectrum is flat or unrelated to the reference.

    Notes
    -----
    For each spectrum, ordinary least squares gives ``x = a + b * reference`` and the
    corrected spectrum is

    .. math:: x' = (x - a) / b

    Unlike :class:`SNV`, the result depends on the calibration set through the reference.

    Examples
    --------
    Spectra that differ only in gain and offset become identical:

    >>> import numpy as np
    >>> from auto_datafusion.preprocessing import MSC
    >>> spectrum = np.array([1.0, 3.0, 2.0])
    >>> corrected = MSC().fit_transform([spectrum, 2 * spectrum + 1])
    >>> bool(np.allclose(corrected[0], corrected[1]))
    True
    """

    def __init__(self, reference: Any = None):
        self.reference = reference

    def _learn(self, X: np.ndarray) -> None:
        """Store the reference spectrum."""
        _require_several_features(X, "MSC")
        if self.reference is None:
            reference = X.mean(axis=0)
        else:
            reference = np.array(self.reference, dtype=np.float64).ravel()
            if reference.size != X.shape[1] or not np.isfinite(reference).all():
                raise ValueError(
                    f"The reference spectrum of MSC must hold {X.shape[1]} finite values, "
                    f"one per variable, got {reference.size}."
                )
        variation = np.sqrt(np.mean((reference - reference.mean()) ** 2))
        magnitude = np.sqrt(np.mean(X**2))
        if variation == 0 or (self.reference is None and variation <= _CANCELLATION * magnitude):
            raise ValueError(
                "The reference spectrum of MSC has no variation along the variables, probably "
                "because a centering step was applied before it. Place MSC before any "
                "centering step, e.g. preprocessing=[MSC(), MeanCenter()]."
            )
        self.reference_ = reference

    def _apply(self, X: np.ndarray) -> np.ndarray:
        """Remove the intercept and the slope of each spectrum."""
        centered_reference = self.reference_ - self.reference_.mean()
        norm = float(centered_reference @ centered_reference)
        means = X.mean(axis=1, keepdims=True)
        centered = X - means
        slopes = (centered @ centered_reference)[:, None] / norm
        spread = np.sqrt(np.sum(centered**2, axis=1, keepdims=True))
        invalid = (np.ptp(X, axis=1) == 0) | (
            np.abs(slopes) * np.sqrt(norm) <= _CANCELLATION * spread
        ).ravel()
        if invalid.any():
            raise ValueError(
                f"MSC cannot correct the spectra at positions {_positions(invalid)}: they are "
                "flat or unrelated to the reference spectrum (zero slope)."
            )
        intercepts = means - slopes * self.reference_.mean()
        return (X - intercepts) / slopes


class SNV(_XTransformer):
    """Standard normal variate: center and scale each spectrum by itself.

    Parameters
    ----------
    ddof : {1, 0}, default=1
        Delta degrees of freedom of the standard deviation (divisor ``p - ddof``, where
        ``p`` is the number of variables).

    Raises
    ------
    ValueError
        If a spectrum is flat, in which case its standard deviation is zero.

    Notes
    -----
    .. math:: x'_{ij} = (x_{ij} - \\bar{x}_i) / s_i

    where the mean and the standard deviation are computed along the variables of sample
    *i*. Nothing is learned from the calibration set, so that the result for a sample never
    depends on other samples. ``fit`` only records the number of variables.

    Examples
    --------
    >>> from auto_datafusion.preprocessing import SNV
    >>> SNV().fit_transform([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]]).tolist()
    [[-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]]
    """

    def __init__(self, ddof: int = 1):
        self.ddof = ddof

    def _learn(self, X: np.ndarray) -> None:
        """Check the configuration; no attribute is learned."""
        check_ddof(self.ddof)
        _require_several_features(X, "SNV")

    def _apply(self, X: np.ndarray) -> np.ndarray:
        """Standardize each row."""
        flat = np.ptp(X, axis=1) == 0
        if flat.any():
            raise ValueError(
                f"SNV cannot be applied to the spectra at positions {_positions(flat)}: all "
                "their values are equal, hence their standard deviation is zero."
            )
        centered = X - X.mean(axis=1, keepdims=True)
        return centered / X.std(axis=1, ddof=self.ddof, keepdims=True)


class SavitzkyGolay(_XTransformer):
    """Smooth each spectrum, or calculate its derivative, with a moving polynomial.

    A polynomial is fitted by least squares to the channels of a window. Its value, or that of its
    derivative, at the central channel is the result, and the window moves on to the next channel.

    The window and the order have no default values, because the best ones depend on the width of the
    bands and on the noise of the technique.

    Parameters
    ----------
    window_length : int
        Number of channels of the window: an odd number, not larger than the number of variables.
        Longer windows remove more noise and flatten narrow bands.
    polyorder : int
        Order of the polynomial, smaller than ``window_length``. Higher orders preserve narrow bands
        and remove less noise.
    deriv : int, default=0
        Order of the derivative, at most ``polyorder``; 0 only smooths.

    Attributes
    ----------
    weights_ : numpy.ndarray of shape (window_length, window_length)
        Weights of the channels of the window. Row *i* gives the result at the channel *i* of the
        window. The central row is used along the whole spectrum, and the others only at its ends.

    Raises
    ------
    ValueError
        During ``fit``, if the arguments are not compatible with one another or with the data.

    Notes
    -----
    .. math:: x'_{ij} = \\sum_{k=-h}^{h} w_k \\, x_{i,\\,j+k}

    where ``h`` is ``window_length // 2`` and the weights ``w`` are the same for all spectra and
    channels. Nothing is learned from the samples: ``fit`` only calculates the weights.

    The first and the last ``h`` channels have no complete window around them. They are obtained from
    the polynomial of the first and of the last window, so that no channel is lost and no value is
    invented beyond the ends. The result equals that of :func:`scipy.signal.savgol_filter`.

    Channels must be in order and equally spaced. Derivatives are expressed per channel. For another
    unit, divide the first derivative by the distance between the channels, the second derivative by
    its square, and so on.

    Examples
    --------
    With 5 channels and order 2, the weights are (-3, 12, 17, 12, -3) / 35:

    >>> import numpy as np
    >>> from auto_datafusion.preprocessing import SavitzkyGolay
    >>> spectra = np.array([[10.0, 12.0, 20.0, 14.0, 11.0, 10.0, 9.0]])
    >>> SavitzkyGolay(5, 2).fit_transform(spectra).round(2).tolist()
    [[9.17, 14.71, 16.83, 15.54, 11.09, 9.34, 9.31]]

    The derivative of ``x ** 2`` is ``2 * x``, also at the ends:

    >>> squares = np.arange(7.0) ** 2
    >>> SavitzkyGolay(5, 2, deriv=1).fit_transform([squares]).round(6).tolist()
    [[0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0]]
    """

    def __init__(self, window_length: int, polyorder: int, deriv: int = 0):
        self.window_length = window_length
        self.polyorder = polyorder
        self.deriv = deriv

    def _learn(self, X: np.ndarray) -> None:
        """Check the configuration and store the weights."""
        self._check(X.shape[1])
        half = self.window_length // 2
        # Positions between -1 and 1 avoid the loss of precision caused by large powers.
        position = np.arange(-half, half + 1)[:, None] / half
        powers = np.arange(self.polyorder + 1)
        coefficients = np.linalg.pinv(position**powers)
        # The derivative of x ** p is p * (p - 1) * ... * x ** (p - deriv), and zero if p < deriv.
        factors = np.array([math.perm(power, self.deriv) for power in powers.tolist()], dtype=float)
        derivatives = factors * position ** np.maximum(powers - self.deriv, 0)
        self.weights_ = derivatives @ coefficients / half**self.deriv

    def _apply(self, X: np.ndarray) -> np.ndarray:
        """Move the window along each spectrum."""
        window = self.weights_.shape[0]
        half = window // 2
        result = correlate1d(X, self.weights_[half], axis=1)
        result[:, :half] = X[:, :window] @ self.weights_[:half].T
        result[:, -half:] = X[:, -window:] @ self.weights_[half + 1 :].T
        return result

    def _check(self, n_features: int) -> None:
        """Refuse what would give a misleading result, or an error that does not explain the cause."""
        for name, least in (("window_length", 3), ("polyorder", 0), ("deriv", 0)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < least:
                raise ValueError(f"{name} must be an integer of at least {least}, got {value!r}.")
        window, order, deriv = self.window_length, self.polyorder, self.deriv
        if window % 2 == 0:
            raise ValueError(
                f"window_length must be odd, got {window}. An even window has no central channel, and "
                f"the spectra would be shifted by half a channel. Use {window - 1} or {window + 1}."
            )
        if order >= window - (deriv == 0):
            raise ValueError(
                f"polyorder={order} is too large for window_length={window}: the polynomial would pass "
                "through all points, without any smoothing. Reduce polyorder or increase window_length."
            )
        if deriv > order:
            raise ValueError(
                f"deriv={deriv} requires a polyorder of at least {deriv}, got {order}. Otherwise, the "
                "derivative of the polynomial is zero in all channels."
            )
        if window > n_features:
            raise ValueError(
                f"window_length={window} is larger than the number of variables, {n_features}. The "
                "filter requires spectra, i.e. several channels in order."
            )


class PreprocessingChain(TransformerMixin, BaseEstimator):
    """Ordered sequence of preprocessing steps.

    Models build this object from their ``preprocessing`` argument. It behaves as a
    :class:`sklearn.pipeline.Pipeline` made of transformers only, with two additions: errors
    state **which step** failed, and the output of every step is verified, so that a step
    that generates missing or infinite values is identified immediately.

    Parameters
    ----------
    steps : None, transformer or sequence of transformers, default=None
        Steps in the order in which they must be executed. Any object that implements the
        scikit-learn ``fit``/``transform`` protocol is accepted.

    Attributes
    ----------
    steps_ : list of transformers
        Fitted copies of the steps. The objects given by the user are not modified.
    n_features_in_ : int
        Number of variables received.
    n_features_out_ : int
        Number of variables delivered by the last step.

    Notes
    -----
    Steps are executed strictly from left to right. Step *k* is fitted to the output of step
    *k - 1*. The same class may appear more than once.

    Examples
    --------
    >>> from auto_datafusion.preprocessing import MeanCenter, PreprocessingChain, SNV
    >>> chain = PreprocessingChain([SNV(), MeanCenter()])
    >>> chain.names
    ['SNV', 'MeanCenter']
    >>> chain.fit_transform([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]]).tolist()
    [[-1.0, 0.0, 1.0], [1.0, 0.0, -1.0]]
    """

    def __init__(self, steps: Any = None):
        self.steps = steps

    @property
    def names(self) -> list[str]:
        """Names of the steps, in the order of execution."""
        return [_step_name(step) for step in _written_steps(self.steps)]

    @property
    def descriptions(self) -> list[str]:
        """Names of the steps with the arguments that differ from the default ones."""
        return [describe_step(step) for step in _written_steps(self.steps)]

    def fit(self, X: Any, y: Any = None) -> "PreprocessingChain":
        """Fit every step to the output of the preceding one.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Calibration data.
        y : array-like, optional
            Target, forwarded to the steps. The transformers of this module ignore it.

        Returns
        -------
        PreprocessingChain
            The fitted chain.
        """
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X: Any, y: Any = None) -> np.ndarray:
        """Fit the chain and return the preprocessed calibration data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Calibration data.
        y : array-like, optional
            Target, forwarded to the steps.

        Returns
        -------
        numpy.ndarray
            Output of the last step.
        """
        data = check_X(self, X, reset=True)
        fitted = [clone(step) for step in as_steps(self.steps)]
        for position, step in enumerate(fitted, start=1):
            data = self._run(
                position, len(fitted), step, lambda s, d: s.fit(d, y).transform(d), data
            )
        self.steps_ = fitted
        self.n_features_out_ = data.shape[1]
        return data

    def transform(self, X: Any) -> np.ndarray:
        """Apply the fitted steps, in the same order, to new data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Data with the same variables as the calibration data.

        Returns
        -------
        numpy.ndarray
            Output of the last step.
        """
        check_is_fitted(self, "steps_")
        data = check_X(self, X, reset=False)
        for position, step in enumerate(self.steps_, start=1):
            data = self._run(
                position, len(self.steps_), step, lambda s, d: s.transform(d), data
            )
        return data

    @staticmethod
    def _run(position: int, total: int, step: Any, action: Any, data: np.ndarray) -> np.ndarray:
        """Execute one step, adding its position to any error and checking its output."""
        label = f"{_step_name(step)} (step {position} of {total})"
        try:
            result = action(step, data)
        except (ValueError, TypeError) as error:
            if hasattr(step, "written_steps"):
                raise  # The message already states the source and the step.
            kind = ValueError if isinstance(error, ValueError) else TypeError
            raise kind(f"Preprocessing failed at {label}: {error}") from error
        if sparse.issparse(result):
            raise TypeError(f"Preprocessing failed at {label}: sparse output is not supported.")
        result = np.asarray(result, dtype=np.float64)
        if result.ndim != 2 or result.shape[0] != data.shape[0]:
            raise ValueError(
                f"Preprocessing failed at {label}: expected {data.shape[0]} rows in two "
                f"dimensions, got an output of shape {result.shape}."
            )
        if not np.isfinite(result).all():
            raise ValueError(
                f"Preprocessing failed at {label}: the output contains missing or infinite "
                "values. Check whether the step is suitable for the data it receives."
            )
        return result


def as_steps(preprocessing: Any) -> list[Any]:
    """Convert the ``preprocessing`` argument into an ordered list of transformers.

    Parameters
    ----------
    preprocessing : None, transformer or sequence of transformers
        Value given by the user.

    Returns
    -------
    list
        Steps in the original order; empty when ``preprocessing`` is ``None``.

    Raises
    ------
    TypeError
        If an element is not a transformer instance, for example when a class is given
        instead of an object (``SNV`` instead of ``SNV()``).

    Examples
    --------
    >>> from auto_datafusion.preprocessing import SNV, as_steps
    >>> as_steps(None), as_steps(SNV())
    ([], [SNV()])
    """
    if preprocessing is None:
        return []
    is_sequence = isinstance(preprocessing, (list, tuple))
    steps = list(preprocessing) if is_sequence else [preprocessing]
    for step in steps:
        if inspect.isclass(step):
            raise TypeError(
                f"preprocessing received the class {step.__name__}; create an instance of it: "
                f"{step.__name__}()."
            )
        if not (hasattr(step, "fit") and hasattr(step, "transform")):
            raise TypeError(
                "Every preprocessing step must implement fit and transform, got "
                f"{step!r}. Plain functions can be wrapped with "
                "sklearn.preprocessing.FunctionTransformer."
            )
    return steps


def describe_step(step: Any) -> str:
    """Write a step, or another object of scikit-learn, with the arguments that define it.

    Two steps with different arguments, such as two windows of a Savitzky-Golay filter, receive
    different descriptions. Arguments equal to the default ones are omitted.

    Parameters
    ----------
    step : object
        Transformer, model or any object with ``get_params``. For a function wrapped with
        :class:`sklearn.preprocessing.FunctionTransformer`, the function itself is described.

    Returns
    -------
    str
        Text such as ``"AutoScaler(ddof=0)"``.

    Examples
    --------
    >>> from scipy.signal import savgol_filter
    >>> from sklearn.preprocessing import FunctionTransformer
    >>> from auto_datafusion.preprocessing import SNV, describe_step
    >>> smoothing = FunctionTransformer(savgol_filter, kw_args={"window_length": 11, "polyorder": 2})
    >>> describe_step(smoothing), describe_step(SNV())
    ('savgol_filter(window_length=11, polyorder=2)', 'SNV()')
    """
    if callable(getattr(step, "func", None)):
        arguments = dict(getattr(step, "kw_args", None) or {})
        return _describe_call(describe_value(step.func), arguments)
    return _describe_call(type(step).__name__, changed_arguments(step))


def changed_arguments(item: Any) -> dict[str, Any]:
    """Return the arguments of an object of scikit-learn that differ from the default ones.

    Parameters
    ----------
    item : object
        Object with ``get_params``. For any other object, the result is empty.

    Returns
    -------
    dict
        Arguments, in the order of the constructor.

    Examples
    --------
    >>> from auto_datafusion.preprocessing import AutoScaler, changed_arguments
    >>> changed_arguments(AutoScaler()), changed_arguments(AutoScaler(ddof=0))
    ({}, {'ddof': 0})
    """
    if not hasattr(item, "get_params"):
        return {}
    values = item.get_params(deep=False)
    signature = inspect.signature(type(item).__init__).parameters
    return {
        name: values[name]
        for name, parameter in signature.items()
        if name in values and describe_value(values[name]) != describe_value(parameter.default)
    }


def describe_value(value: Any) -> str:
    """Write an argument in one line, without addresses of the memory of the computer.

    Parameters
    ----------
    value : object
        Argument of a step, of a model or of a fusion.

    Returns
    -------
    str
        Readable text. Long sequences of numbers are summarized by their size and limits.

    Examples
    --------
    >>> import numpy as np
    >>> from auto_datafusion.preprocessing import describe_value
    >>> describe_value({"xrf": np.diff, "nir": None})
    "{'xrf': diff, 'nir': None}"
    >>> describe_value(np.arange(60.0))
    '<60 values from 0 to 59>'
    """
    if isinstance(value, dict):
        content = (f"{key!r}: {describe_value(item)}" for key, item in value.items())
        return "{" + ", ".join(content) + "}"
    if isinstance(value, np.ndarray) and value.ndim == 0:
        return describe_value(value.item())
    if isinstance(value, (list, tuple, np.ndarray)) and len(value) > _LONG:
        try:
            numbers = np.asarray(value)
        except ValueError:  # Items of different sizes, such as pairs and trios of sources.
            numbers = np.empty(0, dtype=object)
        if numbers.dtype.kind in "iuf":
            shape = " x ".join(map(str, numbers.shape))
            return f"<{shape} values from {np.min(numbers):.6g} to {np.max(numbers):.6g}>"
    if isinstance(value, (list, np.ndarray)):
        return "[" + ", ".join(map(describe_value, value)) + "]"
    if type(value) is tuple:
        return "(" + ", ".join(map(describe_value, value)) + ("," * (len(value) == 1)) + ")"
    if isinstance(value, functools.partial):
        name = describe_value(value.func)
        positional = list(map(describe_value, value.args))
        named = [f"{key}={describe_value(item)}" for key, item in value.keywords.items()]
        return f"{name}({', '.join([*positional, *named])})"
    if hasattr(value, "get_params") and not inspect.isclass(value):
        return describe_step(value)
    if callable(value) and hasattr(value, "__name__"):
        return value.__name__
    if isinstance(value, np.generic):
        value = value.item()
    text = " ".join(repr(value).split())
    return type(value).__name__ if re.search(r" at 0x[0-9A-Fa-f]+", text) else text


def _describe_call(name: str, arguments: dict[str, Any]) -> str:
    """Write a name followed by its arguments."""
    return f"{name}({', '.join(f'{key}={describe_value(item)}' for key, item in arguments.items())})"


def _written_steps(steps: Any) -> list[Any]:
    """Return the steps as the user wrote them, also when a fusion executes them in each source."""
    return [each for step in as_steps(steps) for each in getattr(step, "written_steps", [step])]


def _step_name(step: Any) -> str:
    """Return a readable name; wrapped functions are shown by the name of the function."""
    function = getattr(step, "func", None)
    return getattr(function, "__name__", None) or type(step).__name__


def _column_deviation(X: np.ndarray, ddof: int, owner: str) -> np.ndarray:
    """Return the standard deviation of each variable, exactly zero for constant ones."""
    ddof = check_ddof(ddof)
    if X.shape[0] <= ddof:
        raise ValueError(
            f"{owner} requires at least {ddof + 1} samples to compute a standard deviation "
            f"with ddof={ddof}, got n_samples = {X.shape[0]}."
        )
    # Rounding may give a tiny non-zero deviation to a constant column.
    return np.where(np.ptp(X, axis=0) == 0, 0.0, X.std(axis=0, ddof=ddof))


def _divide(X: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Divide by ``scale``, returning zero for variables whose scale is zero."""
    return np.divide(X, scale, out=np.zeros_like(X), where=scale > 0)


def _require_several_features(X: np.ndarray, owner: str) -> None:
    """Refuse matrices with a single variable, for which row statistics are undefined."""
    if X.shape[1] < 2:
        raise ValueError(
            f"{owner} is computed along the variables of each spectrum and requires at least "
            "2 of them, got n_features = 1."
        )


def _positions(mask: np.ndarray) -> str:
    """List the first positions at which ``mask`` is true."""
    found = np.flatnonzero(mask)
    return ", ".join(map(str, found[:5])) + (", ..." if found.size > 5 else "")
