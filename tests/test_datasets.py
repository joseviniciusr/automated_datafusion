"""Synthetic data: the generator must deliver what it promises."""

import json

import numpy as np
import pandas as pd
import pytest

from auto_datafusion import SourceSpec, list_recipes, load_recipe, make_multisource_regression


def _r2_with_least_squares(columns, y):
    """Ordinary least squares, independent of the models of the package."""
    design = np.column_stack([np.ones(len(y)), columns])
    residuals = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
    return 1 - residuals.var() / y.var()


def _peak_heights(data, source, interferents=True):
    """Signals of the channels at the peaks."""
    peaks = data.truth.peaks[source]
    chosen = peaks if interferents else peaks[~peaks["interferent"]]
    return data.X[source][chosen["channel"]].to_numpy()


# ----------------------------------------------------------------------------- structure
def test_sources_sizes_and_labels():
    data = make_multisource_regression(n_samples=25, sources=3, n_features=[10, 1000, 2])
    assert [block.shape for block in data.X.values()] == [(25, 10), (25, 1000), (25, 2)]
    assert list(data.X) == ["source_1", "source_2", "source_3"]
    for block in data.X.values():
        assert block.index.equals(data.y.index)
        assert block.columns.is_unique and block.index.is_unique
        assert np.isfinite(block.to_numpy()).all()


def test_seed_determines_the_data():
    first, again, other = (make_multisource_regression(random_state=s) for s in (5, 5, 6))
    pd.testing.assert_series_equal(first.y, again.y)
    for name in first.X:
        pd.testing.assert_frame_equal(first.X[name], again.X[name])
    assert not np.allclose(first.y, other.y)


def test_generation_does_not_touch_the_global_generator():
    np.random.seed(0)
    expected = np.random.random()
    np.random.seed(0)
    make_multisource_regression()
    assert np.random.random() == expected


def test_adding_a_noise_source_preserves_the_others():
    two = make_multisource_regression(sources=2, random_state=1)
    roles = ["complementary", "complementary", "noise"]
    three = make_multisource_regression(sources=3, roles=roles, random_state=1)
    pd.testing.assert_series_equal(two.y, three.y)
    for name in two.X:
        pd.testing.assert_frame_equal(two.X[name], three.X[name])


def test_position_of_a_source_defines_its_random_numbers():
    a, b, noise = SourceSpec("a"), SourceSpec("b"), SourceSpec("noise", role="noise")
    alone, last, first, more = (
        make_multisource_regression(sources=sources)
        for sources in ([a, b], [a, b, noise], [noise, a, b], [a, b, SourceSpec("c")])
    )
    pd.testing.assert_frame_equal(alone.X["a"], last.X["a"])
    pd.testing.assert_series_equal(alone.y, last.y)
    assert not np.allclose(alone.X["a"], first.X["a"])
    assert not np.allclose(alone.y, first.y)
    pd.testing.assert_frame_equal(alone.X["a"], more.X["a"])  # Another complementary source at the end
    assert not np.allclose(alone.y, more.y)  # brings new analytes.


def test_more_samples_are_not_an_extension_of_the_dataset():
    small, large = (make_multisource_regression(n_samples=n) for n in (100, 200))
    np.testing.assert_array_equal(small.truth.concentrations, large.truth.concentrations[:100])
    assert not np.allclose(small.truth.coefficients, large.truth.coefficients)
    assert not np.allclose(small.truth.peaks["source_1"]["center"], large.truth.peaks["source_1"]["center"])


def test_noise_of_the_channels_is_relative_to_the_variation_of_the_spectra():
    empty = SourceSpec("empty", role="noise", n_interferents=0, noise=0.5)
    block = make_multisource_regression(sources=[SourceSpec("a"), empty]).X["empty"]
    np.testing.assert_allclose(block, np.broadcast_to(block.iloc[0], block.shape))


def test_nonlinear_response_of_a_single_analyte_is_linear():
    linear, nonlinear = (
        make_multisource_regression(sources=1, n_shared=1, n_unique=0, response=response)
        for response in ("linear", "nonlinear")
    )
    pd.testing.assert_series_equal(linear.y, nonlinear.y)


# ------------------------------------------------------------------------------ statistics
@pytest.mark.parametrize("r2_max", [0.5, 0.8, 0.99])
def test_noise_of_the_target_respects_r2_max(r2_max):
    data = make_multisource_regression(n_samples=20000, n_features=5, r2_max=r2_max)
    observed = 1 - np.var(data.y - data.truth.signal) / np.var(data.y)
    assert observed == pytest.approx(r2_max, abs=0.01)


def test_linear_target_is_the_declared_combination():
    data = make_multisource_regression(sources=2)
    expected = data.truth.concentrations @ data.truth.coefficients
    np.testing.assert_allclose(data.truth.signal - data.truth.signal.mean(), expected - expected.mean())


@pytest.mark.parametrize("seed", range(3))
def test_complementary_sources_add_information_and_the_others_do_not(seed):
    specs = [
        SourceSpec("a", noise=0.02),
        SourceSpec("b", noise=0.02),
        SourceSpec("copy", noise=0.02, role="redundant"),
        SourceSpec("noise", noise=0.02, role="noise"),
    ]
    data = make_multisource_regression(
        n_samples=600, sources=specs, n_shared=0, r2_max=0.95, random_state=seed
    )
    heights = {name: _peak_heights(data, name) for name in data.X}
    r2 = {name: _r2_with_least_squares(block, data.y) for name, block in heights.items()}
    both = _r2_with_least_squares(np.hstack([heights["a"], heights["b"]]), data.y)
    repeated = _r2_with_least_squares(np.hstack([heights["a"], heights["copy"]]), data.y)
    assert both > 0.85
    assert both > max(r2["a"], r2["b"]) + 0.15
    assert repeated < r2["a"] + 0.03
    assert r2["noise"] < 0.05


def test_counts_follow_poisson_statistics():
    # Without scatter or varying peaks, all samples share the same expectation.
    spec = [
        SourceSpec("counts", 50, kind="counts", role="noise", n_interferents=0),
        SourceSpec("signal", 5),
    ]
    block = make_multisource_regression(n_samples=5000, sources=spec).X["counts"].to_numpy()
    assert (block >= 0).all() and (block == np.rint(block)).all()
    np.testing.assert_allclose(block.var(axis=0) / block.mean(axis=0), 1, atol=0.12)


def test_higher_intensity_means_lower_relative_noise():
    def dispersion(intensity):
        spec = [
            SourceSpec("c", 20, "counts", "noise", n_interferents=0, intensity=intensity),
            SourceSpec("s", 5),
        ]
        block = make_multisource_regression(n_samples=2000, sources=spec).X["c"]
        return (block.std() / block.mean()).mean()

    assert dispersion(100) == pytest.approx(10 * dispersion(10000), rel=0.1)


def test_scatter_multiplies_whole_spectra():
    def variation(scatter):
        data = make_multisource_regression(sources=1, noise=0, scatter=scatter)
        return data.X["source_1"].mean(axis=1).std()

    assert variation(0.3) > 3 * variation(0)


def test_every_peak_is_visible_even_with_few_channels():
    data = make_multisource_regression(n_samples=400, sources=1, n_features=31, noise=0)
    block, truth = data.X["source_1"], data.truth
    for analyte in truth.analytes["source_1"]:
        channel = block[truth.peaks["source_1"].loc[analyte, "channel"]]
        assert np.corrcoef(channel, truth.concentrations[analyte])[0, 1] > 0.5


# --------------------------------------------------------------------------------- recipes
@pytest.mark.parametrize("name", list_recipes())
def test_bundled_recipes_state_every_parameter_and_can_be_repeated(name, tmp_path):
    data = load_recipe(name)
    copy = load_recipe(data.save_recipe(tmp_path / "copy.json"))
    np.testing.assert_allclose(copy.y, data.y, rtol=1e-12)
    for source, block in data.X.items():
        np.testing.assert_allclose(copy.X[source], block, rtol=1e-12)
    content = json.loads((tmp_path / "copy.json").read_text(encoding="utf-8"))
    assert content["recipe_version"] == 1
    assert None not in [content[k] for k in content]


def test_expected_recipes_exist():
    assert set(list_recipes()) == {
        "reference_linear",
        "reference_nonlinear",
        "scatter",
        "redundant_sources",
        "small_sample",
    }


def test_damaged_recipes_are_explained():
    recipe = load_recipe("small_sample").recipe
    incomplete = {key: value for key, value in recipe.items() if key != "r2_max"}
    with pytest.raises(ValueError, match="r2_max"):
        load_recipe(incomplete)
    with pytest.raises(ValueError, match="surprise"):
        load_recipe({**recipe, "surprise": 1})
    with pytest.raises(ValueError, match="version"):
        load_recipe({**recipe, "recipe_version": 99})
    with pytest.raises((ValueError, FileNotFoundError), match="reference_linear"):
        load_recipe("does_not_exist")


# ---------------------------------------------------------------------------------- errors
@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"sources": 0}, "sources"),
        ({"sources": 3, "n_features": [10, 20]}, "n_features"),
        ({"sources": 2, "roles": ["noise", "noise"]}, "complementary"),
        ({"sources": 2, "kinds": "infrared"}, "kind"),
        ({"response": "cubic"}, "response"),
        ({"r2_max": 0}, "r2_max"),
        ({"r2_max": 1.2}, "r2_max"),
        ({"noise": -1}, "noise"),
        ({"n_samples": 1}, "n_samples"),
        ({"sources": [SourceSpec("a"), SourceSpec("a")]}, "unique"),
        ({"sources": [SourceSpec("a")], "n_features": 10}, "n_features"),
        ({"n_shared": 0, "n_unique": 0}, "n_"),
    ],
)
def test_invalid_arguments_are_named(arguments, message):
    with pytest.raises(ValueError, match=message):
        make_multisource_regression(**arguments)


def test_parameters_foreign_to_the_kind_are_refused():
    with pytest.raises(ValueError, match="intensity"):
        SourceSpec("a", kind="counts", noise=0.1)
    with pytest.raises(ValueError, match="noise"):
        SourceSpec("a", kind="spectral", intensity=10)
