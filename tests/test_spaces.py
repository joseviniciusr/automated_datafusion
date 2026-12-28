"""Search spaces: notation, types, mistakes and default intervals."""

import warnings

import numpy as np
import pytest
from scipy.stats import loguniform, randint, uniform
from sklearn_genetic import space as genetic

from auto_datafusion import MLRRegressor, PLSRegressor, RFRegressor, SVMRegressor
from auto_datafusion._logging import FRACTIONS
from auto_datafusion.spaces import (
    Choice,
    External,
    Integer,
    Real,
    describe_use,
    probe_values,
    resolve_space,
    to_notation,
    unit_dependent_values,
)

FACTORS = {"y_std": 10.0, "x_gamma": 0.001}


def resolve(space, model=None, factors=FACTORS, allow_fixed=False):
    """Resolve a space for SVM unless another model is given."""
    return resolve_space(model or SVMRegressor(), space, factors, allow_fixed)


# -------------------------------------------------------------------------------- notation
@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ((1, 100), Real(1.0, 100.0)),
        ((0.1, 100, "log"), Real(0.1, 100.0, log=True)),
        ([1, 10], Choice((1, 10))),
        (np.array([1.0, 10.0]), Choice((1.0, 10.0))),
    ],
)
def test_notation_of_a_continuous_parameter(value, expected):
    assert resolve({"C": value}).dimensions["C"] == expected


def test_type_comes_from_the_parameter():
    drawn = resolve({"C": (1, 100)}).dimensions["C"].to_scipy().rvs(50, random_state=0)
    assert not np.allclose(drawn, np.rint(drawn))


@pytest.mark.parametrize("name", FRACTIONS)
@pytest.mark.parametrize(
    ("value", "whole"),
    [((1, 5), True), ((2, 3), True), ((0, 5), True), ((np.int64(1), np.int64(4)), True),
     ((0.05, 0.5), False), ((0.5, 1), False), ((0, 0.5), False), ((0, 1), False), ((0.0, 1), False)],
    ids=str,
)  # fmt: skip
def test_integers_are_numbers_and_decimals_are_fractions(name, value, whole):
    """The rule of scikit-learn for these parameters, applied to the intervals by the three searches."""
    dimension = resolve({name: value}, RFRegressor()).dimensions[name]
    expected = Integer(*map(int, value)) if whole else Real(*map(float, value))
    assert (type(dimension), dimension.low, dimension.high) == (type(expected), expected.low, expected.high)
    drawn = [*dimension.to_scipy().rvs(50, random_state=0), *(dimension.to_genetic().sample() for _ in "abc")]
    assert all(isinstance(number, (int, np.integer)) == whole for number in drawn)
    if whole:
        assert dimension.to_list() == list(range(value[0], value[1] + 1))


def test_logarithmic_scale_of_a_fraction():
    space = resolve({"max_samples": (0.1, 1.0, "log")}, RFRegressor())
    assert space.dimensions["max_samples"] == Real(0.1, 1.0, log=True)
    with pytest.raises(ValueError, match="do not support 'log'"):
        resolve({"max_samples": (1, 10, "log")}, RFRegressor())


def test_pls_searches_only_the_number_of_latent_variables():
    fixed = {"scale": True, "max_iter": 100, "tol": 1e-4, "copy": [False]}
    space = resolve({"n_components": (1, 5), **fixed}, PLSRegressor())
    assert space.dimensions == {"n_components": Integer(1, 5)}
    assert space.fixed == {**fixed, "copy": False}
    for name, value in {
        "scale": [True, False], "max_iter": (1, 9), "tol": (1e-6, 1e-2), "copy": [True, False]
    }.items():  # fmt: skip
        with pytest.raises(ValueError, match=f"only n_components, so '{name}' must have a single value"):
            resolve({"n_components": (1, 5), name: value}, PLSRegressor())
    # Other models compare the options of the same parameters.
    assert set(resolve({"tol": (1e-6, 1e-2), "shrinking": [True, False]}).dimensions) == {"tol", "shrinking"}


@pytest.mark.parametrize(
    ("space", "message"),
    [
        (None, "MLRRegressor optimizes no hyperparameter by default.*or use MLRRegressor directly"),
        ({}, "space is empty"),
        ({"positive": True}, r"only fixed values.*or use MLRRegressor\(positive=True\) directly"),
        ({"positive": True, "tol": (1e-6, 1e-2)}, "tol has no effect"),
    ],
)
def test_advice_for_a_model_that_optimizes_nothing_by_default(space, message):
    with pytest.raises(ValueError, match=message) as caught:
        resolve(space, MLRRegressor())
    assert "space={'positive': [True, False]}" in str(caught.value)
    assert "default_space" not in str(caught.value)
    assert set(resolve({"positive": [True, False]}, MLRRegressor()).dimensions) == {"positive"}


@pytest.mark.parametrize("value", [5, "rbf", ["rbf"], None])
def test_fixed_values_are_not_searched(value):
    name = "kernel" if value in ("rbf", ["rbf"]) else "C"
    space = resolve({name: value}, allow_fixed=True)
    assert space.dimensions == {}
    assert space.fixed[name] == ("rbf" if name == "kernel" else value)


@pytest.mark.parametrize("log", [False, True])
def test_all_conversions_respect_the_limits(log):
    real, integer = Real(0.5, 8, log=log), Integer(2, 4)
    values = real.to_scipy().rvs(2000, random_state=0)
    assert 0.5 <= values.min() < 0.6 and 7.5 < values.max() <= 8
    if log:  # Half of the values lie below the geometric mean.
        assert np.mean(values < 2) == pytest.approx(0.5, abs=0.05)
    assert set(integer.to_scipy().rvs(200, random_state=0)) == {2, 3, 4} == set(integer.to_list())
    assert {integer.to_genetic().sample() for _ in range(200)} == {2, 3, 4}
    drawn = [real.to_genetic().sample() for _ in range(200)]
    assert 0.5 <= min(drawn) and max(drawn) <= 8


# --------------------------------------------------------------------------------- mistakes
@pytest.mark.parametrize(
    ("space", "message"),
    [
        ({"c": (1, 2)}, "Invalid parameter 'c' for estimator SVMRegressor.*Valid parameters are.*'C'"),
        ({"xyz": 1}, "Invalid parameter 'xyz'"),
        ({"preprocessing__ddof": [0, 1]}, "'preprocessing__ddof' cannot be part of space.*preprocessing"),
        ({"C__x": 1}, "'C__x' cannot be part of space"),
        ({5: 1}, "Invalid parameter '5'"),
        ({"random_state": 1}, "Invalid parameter 'random_state' for estimator SVMRegressor|seed"),
        ({"preprocessing": [None]}, "preprocessing"),
        ({"C": (10, 1)}, "'C'.*lower limit"),
        ({"C": (0, 1, "log")}, "positive"),
        ({"C": (1, 2, 3)}, "square brackets"),
        ({"C": (1, 2, "ln")}, "interval"),
        ({"C": []}, "empty"),
        ({"C": {1, 2}}, "unsupported"),
        ({"kernel": ("rbf", "linear")}, "list of options"),
        ({"degree": (1.5, 3)}, "integer limits"),
        ({"degree": (1, 3, "log")}, "log"),
        ({"C": 1, "epsilon": 1, "gamma": 1, "kernel": "rbf"}, "nothing to be optimized.*only fixed values"),
        ({"C": 10}, r"only fixed values.*\*\*SVMRegressor.default_space\(\), 'C': 10\}, or use SVMRegressor"),
        ({}, "nothing to be optimized: space is empty"),
        ({"kernel": "linear", "gamma": (1, 2)}, "gamma has no effect"),
        # A wrong value is reported before the absence of a search.
        ({"kernel": "rfb"}, "cannot be used.*Got 'rfb'"),
        ({"C": -1}, "cannot be used.*Got -1"),
    ],
)
def test_mistakes_are_explained(space, message):
    with pytest.raises(ValueError, match=message):
        resolve(space)


def test_space_must_be_a_dictionary():
    with pytest.raises(TypeError, match="dictionary"):
        resolve([("C", 1)])


@pytest.mark.parametrize(
    ("space", "message"),
    [
        ({"n_components": 4}, r"only fixed values.*\(1, 10\).*or use PLSRegressor\(n_components=4\) directly"),
        ({"n_components": [4]}, r"only fixed values.*\(1, 10\).*or use PLSRegressor\(n_components=4\) directly"),
        ({}, r"space is empty.*\(1, 10\).*or use PLSRegressor directly"),
        ({"scale": True}, r"space=\{'scale': True, 'n_components': \(1, 10\)\}.*PLSRegressor\(scale=True\)"),
    ],
)
def test_advice_for_a_single_hyperparameter(space, message):
    """Completing the default space with the fixed value would cause the same error."""
    with pytest.raises(ValueError, match=message) as caught:
        resolve(space, PLSRegressor())
    assert "default_space" not in str(caught.value)


def test_resolving_a_space_is_silent():
    """The warnings about the values are issued by the tuner and by the fusion, once."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        resolve(None, SVMRegressor(C=5))
        resolve(None, PLSRegressor(4))
        resolve({"epsilon": (1, 2)}, SVMRegressor(C=5))
        resolve({"C": (1, 10)}, SVMRegressor(C=5))
        resolve(None, SVMRegressor(degree=2))


# ------------------------------------------------------------------------ what is searched
def test_only_the_content_of_the_space_is_searched():
    space = resolve({"epsilon": (0.01, 1, "log"), "C": 10}, SVMRegressor(gamma=0.3))
    assert list(space.dimensions) == ["epsilon"] and space.fixed == {"C": 10}
    assert list(resolve({"max_depth": [2, 4]}, RFRegressor()).dimensions) == ["max_depth"]


@pytest.mark.parametrize("model", [PLSRegressor(), SVMRegressor(), RFRegressor()])
@pytest.mark.parametrize("factors", [FACTORS, None])
def test_default_space_written_explicitly_equals_its_absence(model, factors):
    """The factors of the data and the points of the grid are kept."""
    one, other = resolve(None, model, factors), resolve(model.default_space(), model, factors)
    assert one == other
    assert one.convert("to_list", "GridSearch") == other.convert("to_list", "GridSearch")


def test_hyperparameters_without_effect_are_not_searched():
    default = SVMRegressor.default_space()
    linear = resolve({**default, "kernel": "linear"})
    assert list(linear.dimensions) == ["C", "epsilon"] and linear.unused == ("gamma",)
    assert list(resolve({**default, "kernel": ["linear"]}).dimensions) == ["C", "epsilon"]
    # The kernel of the constructor counts as well, unless another one is searched.
    of_the_model = {"C": (1, 2), "gamma": (1, 2)}
    assert list(resolve(of_the_model, SVMRegressor("linear")).dimensions) == ["C"]
    both = {**of_the_model, "kernel": ["linear", "rbf"], "degree": (2, 4)}
    assert list(resolve(both, SVMRegressor("linear")).dimensions) == ["kernel", "C", "gamma"]
    genetic_kernel = {**of_the_model, "kernel": genetic.Categorical(["linear"])}
    assert resolve(genetic_kernel).unused == ("gamma",)


@pytest.mark.parametrize(
    ("model", "space", "expected"),
    [
        (SVMRegressor(C=5), {"epsilon": (1, 2)}, "optimized: epsilon | fixed: kernel=rbf, C=5, gamma=scale"),
        (SVMRegressor(), {"kernel": "poly", "C": (1, 2), "tol": 0.1},
         "optimized: C | fixed: kernel=poly, epsilon=0.1, gamma=scale, degree=3, coef0=0, tol=0.1"),
        (SVMRegressor(), {"kernel": "linear", "C": (1, 2), "gamma": (1, 2)},
         "optimized: C | fixed: kernel=linear, epsilon=0.1 | without effect: gamma"),
        (RFRegressor(bootstrap=False), None,
         "optimized: max_depth, min_samples_leaf, max_features | fixed: n_estimators=100, bootstrap=False"),
        (RFRegressor(n_jobs=4, ccp_alpha=0.5), {"max_samples": (0.5, 1)},
         "optimized: max_samples | fixed: n_estimators=100, max_depth=None, min_samples_leaf=1, "
         "max_features=1.0, ccp_alpha=0.5"),
        (PLSRegressor(), None, "optimized: n_components"),
        (PLSRegressor(), {"n_components": (1, 5), "scale": True}, "optimized: n_components | fixed: scale=True"),
        (MLRRegressor(fit_intercept=False), {"positive": [True, False]},
         "optimized: positive | fixed: fit_intercept=False"),
    ],
)
def test_description_of_what_is_searched(model, space, expected):
    assert describe_use(model, resolve(space, model)) == expected


def test_values_that_depend_on_the_unit_of_the_target():
    svm = SVMRegressor()
    assert unit_dependent_values(svm, None) == {}
    assert unit_dependent_values(svm, {"gamma": (1, 2)}) == {"C": 1.0, "epsilon": 0.1}
    assert unit_dependent_values(SVMRegressor(C=7), {"gamma": (1, 2)}) == {"epsilon": 0.1}
    assert unit_dependent_values(svm, {"C": 1.0, "epsilon": (1, 2)}) == {}
    assert unit_dependent_values(RFRegressor(), {"max_depth": (1, 2)}) == {}


@pytest.mark.parametrize(
    ("dimension", "expected"),
    [
        (Real(1, 2), (1, 2)),
        (Real(1, 2, log=True, points=3), (1, 2, "log")),
        (Integer(1, 9, points=3), (1, 9)),
        (Choice((None, 4), grid=(None,)), [None, 4]),
        (External(loguniform(1, 10)), "loguniform(1, 10)"),
        (External(randint(low=2, high=5)), "randint(low=2, high=5)"),
        (External(genetic.Continuous(1, 3, distribution="log-uniform")), (1, 3, "log")),
        (External(genetic.Continuous(1, 3)), (1, 3)),
        (External(genetic.Integer(2, 4)), (2, 4)),
        (External(genetic.Categorical(["a", "b"])), ["a", "b"]),
    ],
)
def test_notation_stored_in_the_results(dimension, expected):
    assert to_notation(dimension) == expected


def test_notation_of_an_exhaustive_search_lists_the_points():
    assert to_notation(Real(1, 3, points=3), enumerated=True) == [1, 2, 3]
    assert to_notation(Choice((None, 4), grid=(None,)), enumerated=True) == [None]
    assert to_notation(Integer(1, 9), enumerated=True) == (1, 9)


# -------------------------------------------------------------------------------- defaults
def test_scaling_multiplies_only_the_default_limits():
    space = resolve({**SVMRegressor.default_space(), "epsilon": (0.01, 0.5, "log")}).dimensions
    assert (space["C"].low, space["C"].high) == (1, 1000)
    assert (space["gamma"].low, space["gamma"].high) == pytest.approx((1e-5, 1e-2))
    assert (space["epsilon"].low, space["epsilon"].high) == (0.01, 0.5)


def test_scaling_may_be_disabled():
    space = resolve(None, factors=None).dimensions
    assert (space["C"].low, space["C"].high) == (0.1, 100)
    assert (space["gamma"].low, space["gamma"].high) == (1e-5, 1)


def test_defaults_agreed_for_each_model():
    assert resolve(None, PLSRegressor()).dimensions == {"n_components": Integer(1, 10)}
    assert set(resolve(None).dimensions) == {"kernel", "C", "epsilon", "gamma"}
    forest = resolve(None, RFRegressor()).dimensions
    assert set(forest) == {"max_features", "min_samples_leaf", "max_depth"}


@pytest.mark.parametrize("model", [PLSRegressor(), SVMRegressor(), RFRegressor(), MLRRegressor()])
def test_every_declared_parameter_exists(model):
    hyperparameters = set(model.get_params()) - {"preprocessing", "random_state"}
    assert set(model.parameter_kinds) == hyperparameters
    assert set(model.parameter_kinds.values()) <= {"real", "integer", "number", "categorical"}
    for names in (model.default_space(), model.main_parameters, model.technical_parameters):
        assert set(names) <= hyperparameters
    assert not set(model.technical_parameters) & {*model.default_space(), *model.main_parameters}


# ------------------------------------------------------------------------ external objects
def test_external_objects_serve_the_corresponding_strategy():
    scipy_space = resolve({"C": loguniform(1, 10), "kernel": "rbf", "epsilon": 0.1, "gamma": 1.0})
    genetic_dimension = genetic.Continuous(1, 10)
    genetic_space = resolve({"C": genetic_dimension, "kernel": "rbf", "epsilon": 0.1, "gamma": 1.0})
    assert "C" in scipy_space.convert("to_scipy", "RandomSearch")
    assert genetic_space.convert("to_genetic", "GeneticSearch")["C"] is genetic_dimension
    with pytest.raises(ValueError, match="GeneticSearch cannot search 'C'.*RandomSearch"):
        scipy_space.convert("to_genetic", "GeneticSearch")
    with pytest.raises(ValueError, match="RandomSearch cannot search 'C'.*GeneticSearch"):
        genetic_space.convert("to_scipy", "RandomSearch")
    with pytest.raises(ValueError, match="list of values"):
        scipy_space.convert("to_list", "GridSearch")


def test_external_integers_can_be_enumerated():
    assert External(randint(2, 5)).to_list() == [2, 3, 4]
    assert External(genetic.Integer(2, 4)).to_list() == [2, 3, 4]
    with pytest.raises(ValueError, match="distribution"):
        External(uniform(0, 1)).to_list()


# -------------------------------------------------------------------- points of the grid
def grid(space, model=None, factors=FACTORS):
    """Values that an exhaustive search would try."""
    return resolve(space, model, factors).convert("to_list", "GridSearch")


def test_default_grid_agreed_for_each_model():
    """The expected values were written by hand; y_std is 10 and x_gamma is 0.001."""
    svm = grid(None)
    assert svm["kernel"] == ["rbf", "linear"]
    assert svm["C"] == pytest.approx([1, 10, 100, 1000])
    assert svm["epsilon"] == pytest.approx([0.1, 0.70711, 5], rel=1e-4)
    assert svm["gamma"] == pytest.approx([1e-5, 1e-4, 1e-3, 1e-2])
    forest = grid(None, RFRegressor())
    assert forest["max_features"] == pytest.approx([0.05, 0.10772, 0.23208, 0.5], rel=1e-4)
    assert forest["min_samples_leaf"] == [1, 2, 5, 10]
    assert forest["max_depth"] == [None]
    assert grid(None, PLSRegressor()) == {"n_components": list(range(1, 11))}


def test_default_grid_without_scaling():
    assert grid(None, factors=None)["C"] == pytest.approx([0.1, 1, 10, 100])
    unscaled = grid(None, factors=None)["gamma"]
    assert (unscaled[0], unscaled[-1], len(unscaled)) == (1e-5, 1.0, 4)


@pytest.mark.parametrize("model", [PLSRegressor(), SVMRegressor(), RFRegressor()])
def test_grid_lies_inside_the_default_intervals(model):
    space = resolve(None, model)
    for name, values in space.convert("to_list", "GridSearch").items():
        dimension = space.dimensions[name]
        if isinstance(dimension, Choice):
            assert set(values) <= set(dimension.options)
        else:  # Both limits are included exactly.
            assert (min(values), max(values)) == (dimension.low, dimension.high)
            assert len(set(values)) == len(values)


def test_grid_of_the_values_given_by_the_user():
    assert grid({"C": [1, 7]})["C"] == [1, 7]
    assert grid({"C": (1, 1000, "log")})["C"] == pytest.approx([1, 10, 100, 1000])
    assert grid({"C": (1, 4)})["C"] == pytest.approx([1, 2, 3, 4])  # Not logarithmic.
    assert grid({"min_samples_leaf": (1, 6)}, RFRegressor())["min_samples_leaf"] == [1, 2, 3, 4, 5, 6]
    assert grid({"n_components": (1, 20)}, PLSRegressor())["n_components"] == list(range(1, 21))


def test_interval_without_a_default_number_of_points_cannot_be_enumerated():
    with pytest.raises(ValueError, match="GridSearch cannot search 'tol'.*list of values"):
        grid({"tol": (1e-4, 1e-2, "log")})


def test_name_of_the_model_is_not_used_outside_data_fusion():
    with pytest.raises(ValueError, match=r"space=\{'C': 1\}.*data fusion"):
        resolve({"SVMRegressor": {"C": 1}})


def test_probe_values_stay_inside_continuous_intervals():
    low, high = probe_values(Real(0, 100))
    assert 0 < low < 1e-3 and 99.9 < high < 100
    assert probe_values(External(randint(2, 5)))[0] in (2, 3, 4)
    assert probe_values(External(genetic.Integer(2, 4))) == [2, 4]
    assert probe_values(External(genetic.Categorical(["a", "b"]))) == ["a", "b"]
    low, high = probe_values(External(genetic.Continuous(1, 3)))
    assert 1 < low < high < 3
