"""Savitzky-Golay filter: agreement with references, ends of the spectra, mistakes and use in the models."""

import math
from fractions import Fraction

import numpy as np
import pytest
from factories import pls_model
from numpy.testing import assert_allclose, assert_array_equal
from scipy.signal import savgol_filter
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import SVR

from auto_datafusion import (
    SNV, AutoScaler, HighLevelFusion, LowLevelFusion, MeanCenter, MidLevelFusion, PLSExtractor, PoissonScaler,
    Regressor, SavitzkyGolay, Tuner, fit_report, load_recipe, load_result,
)
from auto_datafusion.preprocessing import PreprocessingChain, describe_step

# Windows, orders and derivatives of usual applications.
USUAL = [
    (window, order, deriv)
    for window in (5, 7, 11, 21, 31)
    for order in range(1, 5)
    for deriv in range(3)
    if order < window - 1 and deriv <= order
]


def scipy_filter(window, order, deriv=0):
    """Return the filter of SciPy as a step."""
    return FunctionTransformer(
        savgol_filter, kw_args={"window_length": window, "polyorder": order, "deriv": deriv}
    )


@pytest.fixture(scope="module")
def spectra():
    """Smooth curves with noise and a large offset."""
    rng = np.random.RandomState(0)
    return 50 + np.cumsum(rng.normal(size=(12, 80)), axis=1)


# ------------------------------------------------------------------------------------ correctness
@pytest.mark.parametrize(
    "window, order, deriv, numerators, denominator",
    [
        (5, 2, 0, [-3, 12, 17, 12, -3], 35),
        (7, 2, 0, [-2, 3, 6, 7, 6, 3, -2], 21),
        (9, 2, 0, [-21, 14, 39, 54, 59, 54, 39, 14, -21], 231),
        (5, 2, 1, [-2, -1, 0, 1, 2], 10),
        (5, 2, 2, [2, -1, -2, -1, 2], 7),
    ],
)
def test_weights_of_the_published_tables(window, order, deriv, numerators, denominator):
    weights = SavitzkyGolay(window, order, deriv).fit(np.zeros((1, 20))).weights_
    assert weights.shape == (window, window)
    assert_allclose(weights[window // 2], np.array(numerators) / denominator, atol=1e-15)


@pytest.mark.parametrize("window, order, deriv", USUAL)
def test_whole_spectrum_equals_scipy(window, order, deriv, spectra):
    ours = SavitzkyGolay(window, order, deriv).fit_transform(spectra)
    reference = savgol_filter(spectra, window, order, deriv=deriv, axis=1)
    assert_allclose(ours, reference, rtol=0, atol=1e-11 * np.abs(spectra).max())


def exact_weights(window, order, deriv):
    """Calculate all weights with fractions, i.e. without any rounding."""
    half, size = window // 2, order + 1
    positions = range(-half, half + 1)
    rows = [
        [Fraction(sum(x ** (i + j) for x in positions)) for j in range(size)]
        + [Fraction(int(i == j)) for j in range(size)]
        for i in range(size)
    ]
    for column in range(size):  # Gauss-Jordan elimination.
        pivot = next(row for row in range(column, size) if rows[row][column])
        rows[column], rows[pivot] = rows[pivot], rows[column]
        rows[column] = [value / rows[column][column] for value in rows[column]]
        for row in range(size):
            if row != column:
                factor = rows[row][column]
                rows[row] = [a - factor * b for a, b in zip(rows[row], rows[column], strict=True)]
    fit = [[sum(rows[i][size + j] * x**j for j in range(size)) for x in positions] for i in range(size)]
    return [
        [
            float(sum(math.perm(p, deriv) * Fraction(x) ** (p - deriv) * fit[p][c] for p in range(deriv, size)))
            for c in range(window)
        ]
        for x in positions
    ]


@pytest.mark.parametrize("window, order, deriv", [*USUAL, (51, 6, 3), (101, 8, 2)])
def test_weights_equal_exact_arithmetic(window, order, deriv):
    exact = np.array(exact_weights(window, order, deriv))
    weights = SavitzkyGolay(window, order, deriv).fit(np.zeros((1, window))).weights_
    assert_allclose(weights, exact, rtol=0, atol=1e-12 * np.abs(exact).max())


@pytest.mark.parametrize("order", [1, 2, 3, 4])
def test_polynomials_are_recovered_in_all_channels(order):
    """A polynomial of the same order is not changed, and its derivatives are exact, also at the ends."""
    curve = np.polynomial.Polynomial([3.0, -0.5, 0.2, 0.01, -0.001][: order + 1])
    channels = np.arange(30.0)
    for deriv in range(order + 1):
        expected = curve.deriv(deriv)(channels) if deriv else curve(channels)
        result = SavitzkyGolay(9, order, deriv).fit_transform([curve(channels)])[0]
        assert_allclose(result, expected, rtol=1e-9, atol=1e-9)


def test_ends_use_the_polynomial_of_the_nearest_window(spectra):
    result = SavitzkyGolay(7, 2).fit_transform(spectra)
    for side, positions in ((slice(0, 7), range(3)), (slice(-7, None), range(4, 7))):
        window = np.arange(80)[side]
        for place in positions:
            coefficients = np.polynomial.polynomial.polyfit(np.arange(7), spectra[:, side].T, 2)
            expected = np.polynomial.polynomial.polyval(place, coefficients)
            assert_allclose(result[:, window[place]], expected)


def test_remaining_noise_is_larger_at_the_ends():
    """The numbers are mentioned in the documentation."""
    weights = SavitzkyGolay(5, 2).fit(np.zeros((1, 9))).weights_
    remaining = np.sqrt((weights**2).sum(axis=1))
    assert remaining[[0, 2]].round(2).tolist() == [0.94, 0.70]


def test_window_with_all_channels(spectra):
    data = spectra[:, :11]
    assert_allclose(
        SavitzkyGolay(11, 3, 1).fit_transform(data), savgol_filter(data, 11, 3, deriv=1), atol=1e-11
    )


# ----------------------------------------------------------------------------------- independence
def test_nothing_is_learned_from_the_samples(spectra):
    one = SavitzkyGolay(9, 2, 1).fit(spectra[:3])
    other = SavitzkyGolay(9, 2, 1).fit(1000 * spectra[5:])
    assert_array_equal(one.transform(spectra), other.transform(spectra))
    assert_allclose(one.transform(spectra[[4]])[0], one.transform(spectra)[4], rtol=0, atol=1e-13)


def test_filter_and_centering_may_be_exchanged(spectra):
    new, calibration = spectra[8:], spectra[:8]
    chains = [PreprocessingChain(steps).fit(calibration) for steps in (
        [SavitzkyGolay(7, 2, 1), MeanCenter()], [MeanCenter(), SavitzkyGolay(7, 2, 1)]
    )]
    assert_allclose(chains[0].transform(new), chains[1].transform(new), atol=1e-12)


# --------------------------------------------------------------------------------------- mistakes
@pytest.mark.parametrize(
    "arguments, message",
    [
        ((10, 2), r"window_length must be odd, got 10.*half a channel. Use 9 or 11\."),
        ((4, 1), "Use 3 or 5"),
        ((5, 2, 3), "deriv=3 requires a polyorder of at least 3, got 2.*zero in all channels"),
        ((5, 4), "polyorder=4 is too large for window_length=5.*without any smoothing"),
        ((5, 5, 1), "polyorder=5 is too large for window_length=5"),
        ((81, 2), "window_length=81 is larger than the number of variables, 80"),
        ((1, 0), "window_length must be an integer of at least 3, got 1"),
        ((-5, 2), "window_length must be an integer of at least 3, got -5"),
        ((5.0, 2), r"window_length must be an integer of at least 3, got 5\.0"),
        (("11", 2), "window_length must be an integer of at least 3, got '11'"),
        ((None, 2), "window_length must be an integer of at least 3, got None"),
        ((True, 0), "window_length must be an integer of at least 3, got True"),
        ((5, -1), "polyorder must be an integer of at least 0, got -1"),
        ((5, 2.0), r"polyorder must be an integer of at least 0, got 2\.0"),
        ((5, 2, True), "deriv must be an integer of at least 0, got True"),
        ((5, 2, -1), "deriv must be an integer of at least 0, got -1"),
        ((5, 2, None), "deriv must be an integer of at least 0, got None"),
    ],
)
def test_misleading_arguments_are_refused(arguments, message, spectra):
    with pytest.raises(ValueError, match=message):
        SavitzkyGolay(*arguments).fit(spectra)


def test_window_and_order_have_no_default():
    with pytest.raises(TypeError, match="window_length"):
        SavitzkyGolay()
    with pytest.raises(TypeError, match="polyorder"):
        SavitzkyGolay(11)


def test_limits_of_the_arguments_are_accepted(spectra):
    """What gives a valid result is not refused."""
    for arguments in ((3, 1), (3, 0), (5, 4, 1), (5, 4, 4), (79, 2), (np.int64(5), np.int32(2), np.int8(1))):
        expected = savgol_filter(spectra, *arguments[:2], deriv=arguments[2] if len(arguments) > 2 else 0)
        assert_allclose(SavitzkyGolay(*arguments).fit_transform(spectra), expected, atol=1e-10)


def test_mistakes_are_located_before_any_training(fits):
    data = load_recipe("small_sample")
    X, y = data.X["source_1"], data.y
    model = Regressor(PLSRegression(3, scale=False), [SNV(), SavitzkyGolay(10, 2)])
    with pytest.raises(ValueError, match=r"SavitzkyGolay \(step 2 of 2\): window_length must be odd"):
        fit_report(model, X, y)
    with pytest.raises(ValueError, match=r"SavitzkyGolay \(step 1 of 2\): window_length must") as error:
        LowLevelFusion(preprocessing={"source_2": SavitzkyGolay(10, 2)}, verbose=0).run(data.X, y)
    assert "'source_2'" in str(error.value) and "'source_1'" not in str(error.value)
    assert fits == []
    with pytest.raises(ValueError, match="zero or negative"):
        PreprocessingChain([SavitzkyGolay(5, 2, 1), PoissonScaler()]).fit(X)


def test_description():
    assert describe_step(SavitzkyGolay(11, 2)) == "SavitzkyGolay(window_length=11, polyorder=2)"
    assert repr(SavitzkyGolay(11, 2, deriv=1)) == "SavitzkyGolay(deriv=1, polyorder=2, window_length=11)"
    assert PreprocessingChain([SavitzkyGolay(5, 2, 1)]).names == ["SavitzkyGolay"]


# ------------------------------------------------------------------------------- use in the models
FILTERS = [SavitzkyGolay(7, 2, 1), scipy_filter(7, 2, 1)]


@pytest.mark.parametrize("model", [PLSRegression(3, scale=False), SVR(C=5, epsilon=0.2)], ids=["PLS", "SVM"])
def test_models_equal_those_with_the_filter_of_scipy(model):
    data = load_recipe("reference_linear")
    X, y = data.X["source_2"], data.y
    ours, reference = (
        fit_report(Regressor(model, [SNV(), step, AutoScaler()]), X[:90], y[:90], X[90:], y[90:], random_state=0)
        for step in FILTERS
    )
    assert_allclose(ours.predictions["y_pred"], reference.predictions["y_pred"], rtol=1e-9)


def test_optimization_equals_that_with_the_filter_of_scipy():
    data = load_recipe("reference_linear")
    X, y = data.X["source_2"], data.y
    ours, reference = (
        Tuner(Regressor(PLSRegression(scale=False), [step, MeanCenter()]), random_state=0, verbose=0).fit(X, y)
        for step in FILTERS
    )
    assert ours.best_params_ == reference.best_params_
    assert ours.best_score_ == pytest.approx(reference.best_score_, rel=1e-9)


def places(step):
    """Return fusions with the filter in every argument that accepts preprocessing steps."""
    options = {"random_state": 0, "verbose": 0, "tuner": None}
    pls = PLSRegression(3, scale=False)
    return {
        "low-preprocessing": LowLevelFusion(pls, step, **options),
        "low-dictionary": LowLevelFusion(pls, {"source_2": [SNV(), step]}, **options),
        "low-fused": LowLevelFusion(pls, fused_preprocessing=[step, AutoScaler()], **options),
        "mid-preprocessing": MidLevelFusion(extractor=pls, preprocessing=step, **options),
        "mid-extractor": MidLevelFusion(extractor=PLSExtractor(3, preprocessing=step), **options),
        "mid-fused": MidLevelFusion(extractor=PLSExtractor(8), fused_preprocessing=step, **options),
        "high-preprocessing": HighLevelFusion(source_models=pls, preprocessing=step, **options),
        "high-model": HighLevelFusion(source_models=pls_model(3, preprocessing=step), **options),
    }


@pytest.mark.parametrize("place", places(None))
def test_fusions_equal_those_with_the_filter_of_scipy(place):
    data = load_recipe("reference_linear")
    ours, reference = (places(step)[place].run(data.X, data.y) for step in FILTERS)
    assert len(ours.failures) == 0
    assert_allclose(ours.predictions["y_pred"], reference.predictions["y_pred"], rtol=1e-8)
    assert ours.ranking["combination"].tolist() == reference.ranking["combination"].tolist()


def test_saved_model_gives_the_same_predictions(tmp_path):
    data = load_recipe("small_sample")
    X, y = data.X["source_1"], data.y
    result = fit_report(Regressor(PLSRegression(3, scale=False), SavitzkyGolay(7, 2, 1)), X, y)
    result.save(tmp_path / "model.joblib")
    assert_array_equal(load_result(tmp_path / "model.joblib").model.predict(X), result.model.predict(X))
