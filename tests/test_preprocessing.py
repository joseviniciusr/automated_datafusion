"""Preprocessing: numerical correctness, propagation to new data and order of the steps."""

import functools

import numpy as np
import pandas as pd
import pytest
from scipy.signal import savgol_filter
from sklearn.feature_selection import RFE
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler as SklearnMinMaxScaler, StandardScaler

from auto_datafusion.preprocessing import (
    MSC, SNV, AutoScaler, FrobeniusScaler, MeanCenter, MinMaxScaler, ParetoScaler, PoissonScaler,
    PreprocessingChain, SavitzkyGolay, as_steps, describe_step, describe_value,
)

ALL = [
    MeanCenter(),
    AutoScaler(),
    AutoScaler(ddof=0),
    ParetoScaler(),
    ParetoScaler(center=False),
    PoissonScaler(),
    PoissonScaler(center=False),
    MinMaxScaler(),
    FrobeniusScaler(),
    MSC(),
    SNV(),
    SNV(ddof=0),
    SavitzkyGolay(7, 2),
    SavitzkyGolay(5, 3, deriv=1),
]


@pytest.fixture
def spectra():
    """Positive spectra with two peaks of variable height, gain and offset."""
    rng = np.random.RandomState(0)
    axis = np.linspace(0, 1, 40)
    peaks = np.exp(-0.5 * ((axis - np.array([[0.3], [0.7]])) / 0.08) ** 2)
    heights = rng.uniform(1, 3, (30, 2))
    return 5 + rng.uniform(0.8, 1.2, (30, 1)) * (heights @ peaks) + rng.uniform(0, 1, (30, 1))


# --------------------------------------------------------------------------- correctness
def test_mean_center(spectra):
    np.testing.assert_allclose(MeanCenter().fit_transform(spectra).mean(axis=0), 0, atol=1e-13)


@pytest.mark.parametrize("ddof", [0, 1])
def test_auto_scaler_gives_zero_mean_and_unit_deviation(spectra, ddof):
    scaled = AutoScaler(ddof=ddof).fit_transform(spectra * 100 + 1000)
    np.testing.assert_allclose(scaled.mean(axis=0), 0, atol=1e-10)
    np.testing.assert_allclose(scaled.std(axis=0, ddof=ddof), 1)


@pytest.mark.parametrize(
    ("scaler", "scale"),
    [
        (AutoScaler(), lambda X: X.std(axis=0, ddof=1)),
        (AutoScaler(ddof=0), lambda X: X.std(axis=0)),
        (ParetoScaler(), lambda X: np.sqrt(X.std(axis=0, ddof=1))),
        (PoissonScaler(), lambda X: np.sqrt(X.mean(axis=0))),
        (FrobeniusScaler(), lambda X: np.linalg.norm(X - X.mean(axis=0)) / np.sqrt(len(X) - 1)),
    ],
    ids=repr,
)
def test_scaling_methods_divide_and_then_center_the_result(scaler, scale, spectra):
    calibration, new = spectra[:20], spectra[20:]
    divisor = scale(calibration)
    center = (calibration / divisor).mean(axis=0)
    scaler.fit(calibration)
    np.testing.assert_allclose(scaler.scale_, divisor)
    np.testing.assert_allclose(scaler.center_, center)
    np.testing.assert_allclose(scaler.transform(new), new / divisor - center)
    np.testing.assert_allclose(scaler.transform(calibration).mean(axis=0), 0, atol=1e-12)


@pytest.mark.parametrize("method", [ParetoScaler, PoissonScaler])
def test_centering_of_the_scaling_methods_is_optional(method, spectra):
    scaler = method(center=False).fit(spectra)
    np.testing.assert_array_equal(scaler.center_, np.zeros(spectra.shape[1]))
    np.testing.assert_allclose(scaler.transform(spectra), spectra / scaler.scale_)


def test_auto_scaler_matches_scikit_learn(spectra):
    np.testing.assert_allclose(
        AutoScaler(ddof=0).fit(spectra[:20]).transform(spectra[20:]),
        StandardScaler().fit(spectra[:20]).transform(spectra[20:]),
    )


@pytest.mark.parametrize("ddof", [0, 1])
def test_pareto_scaler_leaves_the_root_of_the_deviation(spectra, ddof):
    scaled = ParetoScaler(ddof=ddof).fit_transform(spectra)
    np.testing.assert_allclose(
        scaled.std(axis=0, ddof=ddof), np.sqrt(spectra.std(axis=0, ddof=ddof))
    )


def test_poisson_scaler_matches_the_manual_expressions(spectra):
    calibration, new = spectra[:20], spectra[20:]
    mean = calibration.mean(axis=0)
    mean_scaled = (calibration / np.sqrt(mean)).mean(axis=0)
    scaler = PoissonScaler().fit(calibration)
    np.testing.assert_allclose(
        scaler.transform(calibration), calibration / np.sqrt(mean) - mean_scaled, atol=1e-12
    )
    np.testing.assert_allclose(
        scaler.transform(new), new / np.sqrt(mean) - mean_scaled, atol=1e-12
    )


def test_poisson_scaler_equalizes_counting_noise():
    expected = np.array([5.0, 50.0, 500.0, 5000.0])
    counts = np.random.RandomState(0).poisson(expected, (20000, 4))
    assert np.ptp(counts.std(axis=0)) > 50
    np.testing.assert_allclose(PoissonScaler().fit_transform(counts).std(axis=0), 1, atol=0.03)


def test_frobenius_scaler_gives_a_total_variance_of_one(spectra):
    for data in (spectra, 1000 * spectra[:, :3] + 7, spectra[:, [0]]):
        scaled = FrobeniusScaler().fit_transform(data)
        assert scaled.var(axis=0, ddof=1).sum() == pytest.approx(1)
        # The proportions between the variables are those of the original data.
        ratio = scaled.std(axis=0) / data.std(axis=0)
        np.testing.assert_allclose(ratio, ratio[0])
    single = spectra[:, [0]]
    np.testing.assert_allclose(
        FrobeniusScaler().fit_transform(single), AutoScaler().fit_transform(single), atol=1e-12
    )


def test_min_max_scaler_matches_scikit_learn(spectra):
    calibration, new = spectra[:20], np.vstack([spectra[20:], 2 * spectra.max(axis=0)])
    scaler, original = MinMaxScaler().fit(calibration), SklearnMinMaxScaler().fit(calibration)
    scaled = scaler.transform(calibration)
    np.testing.assert_allclose(scaled.min(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(scaled.max(axis=0), 1)
    np.testing.assert_allclose(scaler.transform(new), original.transform(new))
    assert scaler.transform(new).max() > 1.5  # New data are not clipped.


def test_msc_matches_classical_regression(spectra):
    calibration, new = spectra[:20], spectra[20:]
    reference = calibration.mean(axis=0)
    expected = []
    for row in new:
        slope, intercept = np.polyfit(reference, row, 1)
        expected.append((row - intercept) / slope)
    np.testing.assert_allclose(MSC().fit(calibration).transform(new), expected)


@pytest.mark.parametrize("method", [MSC(), SNV()])
def test_scatter_correction_removes_gain_and_offset(method):
    rng = np.random.RandomState(1)
    shape = np.sin(np.linspace(0, 5, 50))
    data = rng.uniform(0.5, 2, (15, 1)) * shape + rng.uniform(-1, 1, (15, 1))
    assert np.ptp(data, axis=0).max() > 1
    np.testing.assert_allclose(np.ptp(method.fit_transform(data), axis=0), 0, atol=1e-12)


@pytest.mark.parametrize("ddof", [0, 1])
def test_snv_standardizes_each_spectrum(spectra, ddof):
    corrected = SNV(ddof=ddof).fit_transform(spectra)
    np.testing.assert_allclose(corrected.mean(axis=1), 0, atol=1e-12)
    np.testing.assert_allclose(corrected.std(axis=1, ddof=ddof), 1)


def test_msc_accepts_a_reference(spectra):
    reference = spectra[3]
    corrected = MSC(reference=reference).fit(spectra[10:]).transform(spectra[3:4])
    np.testing.assert_allclose(corrected[0], reference)
    with pytest.raises(ValueError, match="must hold 40 finite values"):
        MSC(reference=reference[:5]).fit(spectra)


# --------------------------------------------------------------------------- propagation
@pytest.mark.parametrize("method", ALL, ids=repr)
def test_result_of_a_sample_does_not_depend_on_its_companions(method, spectra):
    fitted = method.fit(spectra[:20])
    batch = fitted.transform(spectra[20:])
    alone = np.vstack([fitted.transform(spectra[[i]]) for i in range(20, 30)])
    np.testing.assert_allclose(alone, batch, atol=1e-12)


@pytest.mark.parametrize(
    "method",
    [
        MeanCenter(),
        AutoScaler(),
        ParetoScaler(),
        PoissonScaler(),
        MinMaxScaler(),
        FrobeniusScaler(),
        MSC(),
    ],
    ids=repr,
)
def test_new_data_use_calibration_values(method, spectra):
    """Fitting again to the new data must give something else, i.e. no silent refit."""
    calibration, new = spectra[:20], spectra[20:] * 1.5
    propagated = method.fit(calibration).transform(new)
    refitted = method.fit(new).transform(new)
    assert np.abs(propagated - refitted).max() > 1e-3


def test_snv_is_independent_of_the_calibration_set(spectra):
    np.testing.assert_array_equal(
        SNV().fit(spectra[:5]).transform(spectra[20:]), SNV().fit_transform(spectra[20:])
    )


@pytest.mark.parametrize("method", ALL, ids=repr)
def test_input_is_preserved_and_container_is_irrelevant(method, spectra):
    original = spectra.copy()
    from_array = method.fit_transform(spectra)
    np.testing.assert_array_equal(spectra, original)
    frame = pd.DataFrame(spectra, columns=np.linspace(1, 2, 40))
    np.testing.assert_array_equal(method.fit_transform(frame), from_array)
    np.testing.assert_array_equal(method.fit_transform(spectra.tolist()), from_array)


# ---------------------------------------------------------------------------- edge cases
@pytest.mark.parametrize(
    "method", [AutoScaler(), ParetoScaler(), ParetoScaler(center=False), MinMaxScaler()]
)
@pytest.mark.parametrize("value", [0.0, 0.1, 1e6 + 0.1])
def test_constant_channels_become_zero_in_every_set(method, value):
    calibration = np.c_[np.full(7, value), np.arange(7.0)]
    fitted = method.fit(calibration)
    np.testing.assert_array_equal(fitted.transform(calibration)[:, 0], 0)
    np.testing.assert_array_equal(fitted.transform([[value + 5, 1.0]])[:, 0], 0)


def test_empty_counting_channels_never_generate_infinities():
    calibration = np.c_[np.zeros(5), np.arange(1.0, 6.0)]
    result = PoissonScaler().fit(calibration).transform([[7.0, 3.0]])
    assert np.isfinite(result).all() and result[0, 0] == 0


def test_flat_spectra_are_reported_by_position():
    data = np.random.RandomState(0).normal(size=(5, 6))
    data[3] = 0.1
    with pytest.raises(ValueError, match="positions 3"):
        SNV().fit_transform(data)
    with pytest.raises(ValueError, match="positions 3"):
        MSC().fit(data[:3]).transform(data)


@pytest.mark.parametrize("method", [AutoScaler(), FrobeniusScaler()])
def test_single_sample_cannot_be_scaled_by_its_deviation(method):
    with pytest.raises(ValueError, match="at least 2 samples"):
        method.fit([[1.0, 2.0]])


def test_constant_matrix_becomes_zero():
    scaler = FrobeniusScaler().fit(np.full((4, 3), 0.1))
    np.testing.assert_array_equal(scaler.transform([[5.0, 6.0, 7.0]]), 0)


# --------------------------------------------------------------------- order of the steps
def test_order_is_the_one_written(spectra):
    """Compare with a manual computation in which each step learns from the previous one."""
    calibration, new = spectra[:20], spectra[20:]

    def snv(X):
        return (X - X.mean(axis=1, keepdims=True)) / X.std(axis=1, ddof=1, keepdims=True)

    forward = PreprocessingChain([SNV(), MeanCenter()]).fit(calibration)
    np.testing.assert_allclose(
        forward.transform(new), snv(new) - snv(calibration).mean(axis=0), atol=1e-12
    )
    backward = PreprocessingChain([MeanCenter(), SNV()]).fit(calibration)
    np.testing.assert_allclose(
        backward.transform(new), snv(new - calibration.mean(axis=0)), atol=1e-12
    )
    assert np.abs(forward.transform(new) - backward.transform(new)).max() > 0.1
    assert forward.names == ["SNV", "MeanCenter"] and backward.names == ["MeanCenter", "SNV"]


def test_fit_transform_and_transform_agree(spectra):
    chain = PreprocessingChain([PoissonScaler(center=False), SNV(), AutoScaler()])
    np.testing.assert_allclose(chain.fit_transform(spectra), chain.transform(spectra))


def test_poisson_then_centering_equals_built_in_centering(spectra):
    np.testing.assert_allclose(
        PreprocessingChain([PoissonScaler(center=False), MeanCenter()]).fit_transform(spectra),
        PoissonScaler().fit_transform(spectra),
        atol=1e-12,
    )


@pytest.mark.parametrize("centering", [MeanCenter(), AutoScaler(), ParetoScaler()])
@pytest.mark.parametrize("follower", [PoissonScaler(), MSC()])
def test_meaningless_orders_are_refused_and_located(centering, follower, spectra):
    with pytest.raises(ValueError, match=r"\(step 2 of 2\).*before any centering step"):
        PreprocessingChain([centering, follower]).fit(spectra)


@pytest.mark.parametrize("seed", range(20))
def test_centered_data_are_always_recognized_by_poisson(seed):
    """Residual means of centered data are around 1e-14 and of either sign."""
    counts = np.random.RandomState(seed).poisson(800, (56, 30)).astype(float)
    with pytest.raises(ValueError, match="Poisson"):
        PoissonScaler().fit(counts - counts.mean(axis=0))


def test_residual_mean_of_a_single_centered_channel_is_recognized():
    """With one channel, the residual mean is often positive and would pass as a valid mean."""
    positive = 0
    for seed in range(30):
        counts = np.random.RandomState(seed).poisson(800, (56, 1)).astype(float)
        centered = counts - counts.mean(axis=0)
        positive += centered.mean() > 0
        with pytest.raises(ValueError, match="Poisson"):
            PoissonScaler().fit(centered)
    assert positive >= 5  # The difficult case was really tested.


def test_derivative_before_poisson_is_refused(spectra):
    derivative = FunctionTransformer(
        savgol_filter, kw_args={"window_length": 5, "polyorder": 1, "deriv": 1}
    )
    chain = PreprocessingChain([derivative, PoissonScaler()])
    assert chain.names == ["savgol_filter", "PoissonScaler"]
    with pytest.raises(ValueError, match="zero or negative"):
        chain.fit(spectra)


def test_repeated_steps_are_independent(spectra):
    step = SNV()
    chain = PreprocessingChain([step, MeanCenter(), step]).fit(spectra)
    assert chain.names == ["SNV", "MeanCenter", "SNV"]
    assert not hasattr(step, "n_features_in_"), "the object of the user must not be fitted"
    assert len({id(fitted) for fitted in chain.steps_}) == 3


def test_empty_chain_returns_the_data(spectra):
    np.testing.assert_array_equal(PreprocessingChain().fit_transform(spectra), spectra)


def test_step_generating_missing_values_is_identified(spectra):
    faulty = FunctionTransformer(lambda X: np.where(X > 0, np.nan, X))
    with pytest.raises(ValueError, match=r"step 2 of 2\).*missing or infinite"):
        PreprocessingChain([MeanCenter(), faulty]).fit(spectra)


def test_configuration_mistakes_are_explained():
    with pytest.raises(TypeError, match=r"received the class SNV.*SNV\(\)"):
        as_steps([SNV])
    with pytest.raises(TypeError, match="FunctionTransformer"):
        as_steps(np.log)
    with pytest.raises(TypeError, match="fit and transform"):
        as_steps("snv")


# ------------------------------------------------------------------------------ descriptions
def halve(X):
    """Function given by the user."""
    return X / 2


@pytest.mark.parametrize(
    "step, expected",
    [
        (AutoScaler(), "AutoScaler()"),
        (AutoScaler(ddof=0), "AutoScaler(ddof=0)"),
        (ParetoScaler(center=False, ddof=0), "ParetoScaler(center=False, ddof=0)"),
        (StandardScaler(with_std=False), "StandardScaler(with_std=False)"),
        (FunctionTransformer(halve), "halve()"),
        (FunctionTransformer(np.log1p), "log1p()"),
        (
            FunctionTransformer(savgol_filter, kw_args={"window_length": 11, "deriv": 1}),
            "savgol_filter(window_length=11, deriv=1)",
        ),
        (
            FunctionTransformer(functools.partial(savgol_filter, polyorder=2)),
            "savgol_filter(polyorder=2)()",
        ),
        (MSC(reference=np.linspace(1, 3, 60)), "MSC(reference=<60 values from 1 to 3>)"),
        (MSC(reference=[1.0, 2.5]), "MSC(reference=[1.0, 2.5])"),
        (RFE(LinearRegression(), step=2), "RFE(estimator=LinearRegression(), step=2)"),
    ],
    ids=lambda value: value if isinstance(value, str) else type(value).__name__,
)
def test_description_of_a_step(step, expected):
    assert describe_step(step) == expected
    assert PreprocessingChain([step, SNV()]).descriptions == [expected, "SNV()"]


def test_descriptions_never_contain_addresses():
    class Custom:
        """Object without a representation of its own."""

    values = [Custom(), halve, lambda X: X, {"a": [Custom(), AutoScaler()], "b": (1, None)}, Custom]
    texts = [describe_value(value) for value in values]
    assert not [text for text in texts if "0x" in text]
    assert texts[:2] == ["Custom", "halve"] and texts[3:] == [
        "{'a': [Custom, AutoScaler()], 'b': (1, None)}",
        "Custom",
    ]
    assert describe_value(np.float64(0.5)) == "0.5" and describe_value((1,)) == "(1,)"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ([("a", "b")] * 6 + [("a", "b", "c")], "[" + "('a', 'b'), " * 6 + "('a', 'b', 'c')]"),
        ([(5,)] * 6 + [(10, 5)], "[" + "(5,), " * 6 + "(10, 5)]"),
        ([np.arange(2), np.arange(3)] * 4, "[" + ", ".join(["[0, 1]", "[0, 1, 2]"] * 4) + "]"),
        ([[1], [2, [3]]] * 4, "[" + ", ".join(["[1]", "[2, [3]]"] * 4) + "]"),
        ([("a", "b")] * 7, "[" + ", ".join(["('a', 'b')"] * 7) + "]"),
        ([(1, 2)] * 7, "<7 x 2 values from 1 to 2>"),
        (tuple(range(7)), "<7 values from 0 to 6>"),
        (np.ones((8, 3)), "<8 x 3 values from 1 to 1>"),
        ([1, "a", None, 2, 3, 4, 5], "[1, 'a', None, 2, 3, 4, 5]"),
    ],
    ids=["pairs-and-trio", "numbers", "matrices", "nested", "pairs", "table", "tuple", "matrix", "mixed-types"],
)
def test_long_lists_are_described(value, expected):
    """Only numbers are summarized. Items of different sizes, which NumPy cannot join, are written one by one."""
    assert describe_value(value) == expected
