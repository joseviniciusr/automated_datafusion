"""Models: agreement with scikit-learn, interpretation tools and use of preprocessing."""

import inspect

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning, NotFittedError
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.svm import SVR
from sklearn.utils.estimator_checks import parametrize_with_checks

from auto_datafusion import (
    MSC,
    SNV,
    AutoScaler,
    MeanCenter,
    MLRRegressor,
    PLSRegressor,
    PoissonScaler,
    RandomSearch,
    RFRegressor,
    SVMRegressor,
    Tuner,
    fit_report,
)
from auto_datafusion._logging import FRACTIONS
from auto_datafusion.models.base import describe_model

MODELS = [
    PLSRegressor(3),
    SVMRegressor(C=10),
    RFRegressor(n_estimators=10, random_state=0),
    MLRRegressor(),
]

ORIGINALS = {
    PLSRegressor: PLSRegression,
    SVMRegressor: SVR,
    RFRegressor: RandomForestRegressor,
    MLRRegressor: LinearRegression,
}

# The only default values that differ from those of scikit-learn, on purpose.
OTHER_DEFAULTS = {PLSRegressor: {"scale": False}, SVMRegressor: {"max_iter": 100_000}}

# Another value for every hyperparameter, preceded by the values of the others that it requires.
POLY = {"kernel": "poly", "degree": 2, "C": 1}
CHANGES = {
    PLSRegressor: {
        "n_components": ({}, 4), "scale": ({}, True), "max_iter": ({}, 50), "tol": ({}, 0.1), "copy": ({}, False),
    },
    SVMRegressor: {
        "kernel": ({}, "linear"), "C": ({}, 9.0), "epsilon": ({}, 1.5), "gamma": ({}, 0.5), "degree": (POLY, 3),
        "coef0": (POLY, 1.0), "tol": ({}, 1.0), "shrinking": ({}, False), "max_iter": ({}, 5),
        "cache_size": ({}, 1.0), "verbose": ({}, True),
    },
    RFRegressor: {
        "n_estimators": ({}, 3), "max_depth": ({}, 2), "min_samples_split": ({}, 0.5), "min_samples_leaf": ({}, 9),
        "max_features": ({}, 1), "bootstrap": ({}, False), "criterion": ({}, "absolute_error"),
        "min_weight_fraction_leaf": ({}, 0.3), "max_leaf_nodes": ({}, 3), "min_impurity_decrease": ({}, 1.0),
        "max_samples": ({}, 0.4), "ccp_alpha": ({}, 1.0), "monotonic_cst": ({}, [-1, 1, 0, 0, 0, 0]),
        "oob_score": ({}, True), "n_jobs": ({}, 2), "verbose": ({}, 1), "warm_start": ({}, True),
    },
    MLRRegressor: {
        "positive": ({}, True), "fit_intercept": ({}, False), "tol": ({}, 0.9), "copy_X": ({}, False),
        "n_jobs": ({}, 2),
    },
}  # fmt: skip


def _expected_failures(estimator):
    """Checks of scikit-learn that contradict deliberate choices, with the reasons."""
    failures = {
        "check_supervised_y_2d": "targets of shape (n, 1) are accepted silently on purpose",
    }
    if isinstance(estimator, Tuner):
        failures["check_fit2d_1feature"] = (
            "the target of this check is constant within a fold, which is an explained error"
        )
    return failures


@pytest.mark.filterwarnings("ignore:Solver terminated early")
@parametrize_with_checks(
    [
        PLSRegressor(1),
        SVMRegressor(),
        SVMRegressor(preprocessing=[AutoScaler()]),
        RFRegressor(n_estimators=5),
        MLRRegressor(),
        MLRRegressor(preprocessing=[AutoScaler()]),
        Tuner(PLSRegressor(), cv=2, verbose=0, random_state=0),
        Tuner(SVMRegressor(), search=RandomSearch(2), cv=2, verbose=0, random_state=0),
    ],
    expected_failed_checks=_expected_failures,
)
def test_scikit_learn_conventions(estimator, check):
    check(estimator)


# ------------------------------------------------------------------ agreement with sklearn
def test_svm_and_forest_equal_the_original_estimators(small):
    X, y = small
    svm = SVMRegressor(C=5, epsilon=0.2).fit(X, y).predict(X)
    np.testing.assert_allclose(svm, SVR(C=5, epsilon=0.2).fit(X, y).predict(X))
    forest = RFRegressor(n_estimators=8, max_depth=3, random_state=1).fit(X, y).predict(X)
    original = RandomForestRegressor(n_estimators=8, max_depth=3, random_state=1).fit(X, y)
    np.testing.assert_allclose(forest, original.predict(X))


@pytest.mark.parametrize("scale", [False, True])
@pytest.mark.parametrize("n_components", [1, 2, 5, 12])
def test_pls_equals_the_original_estimator(linear, n_components, scale):
    X, y = linear.X["source_2"].to_numpy(), linear.y.to_numpy()
    original = PLSRegression(n_components, scale=scale).fit(X[:80], y[:80])
    model = PLSRegressor(n_components, scale=scale).fit(X[:80], y[:80])
    np.testing.assert_allclose(model.predict(X[80:]), original.predict(X[80:]).ravel())
    np.testing.assert_allclose(model.transform(X[80:]), original.transform(X[80:]))
    assert model.n_iter_ == max(original.n_iter_) == 1


@pytest.mark.parametrize("kind", ORIGINALS, ids=lambda kind: kind.__name__)
def test_constructors_contain_every_parameter_of_scikit_learn(kind):
    """It fails when a version of scikit-learn adds, removes or changes a parameter.

    The steps to follow are found in ``docs/architecture.md``.
    """
    original = {
        name: parameter.default
        for name, parameter in inspect.signature(ORIGINALS[kind]).parameters.items()
    }
    ours = {name: parameter.default for name, parameter in inspect.signature(kind).parameters.items()}
    del ours["preprocessing"]
    assert ours == {**original, **OTHER_DEFAULTS.get(kind, {})}
    assert list(map(type, (ours[k] for k in original))) == list(map(type, original.values()))
    assert set(kind.parameter_kinds) == set(original) - {"random_state"}
    numbers = {name for name, type_ in kind.parameter_kinds.items() if type_ == "number"}
    assert numbers == (set(FRACTIONS) if kind is RFRegressor else set())


@pytest.mark.filterwarnings("ignore:Solver terminated early")
@pytest.mark.parametrize(
    ("kind", "name"), [(kind, name) for kind in ORIGINALS for name in kind.parameter_kinds]
)
def test_every_parameter_reaches_scikit_learn(kind, name, small, capfd):
    X, y = small
    others, value = CHANGES[kind][name]
    if kind is RFRegressor:
        others = {"n_estimators": 10, "random_state": 0, **others}
    model = kind(**{**others, name: value}).fit(X, y)
    original = ORIGINALS[kind](**{**OTHER_DEFAULTS.get(kind, {}), **others, name: value})
    original.fit(X.copy(), y.copy())
    assert model.estimator_.get_params() == original.get_params()
    np.testing.assert_allclose(model.predict(X), original.predict(X).ravel(), rtol=1e-9)
    difference = np.abs(kind(**others).fit(X, y).predict(X) - model.predict(X)).max()
    if name in kind.technical_parameters:
        assert difference < 1e-9
    elif name != "shrinking":  # A heuristic, which changes only the time of the solver.
        assert difference > 1e-3
    # The parameter is shown in the results, unless it does not change the predictions.
    described = describe_model(kind(**{**others, name: value}))
    assert (f"{name}=" in described) == (name not in kind.technical_parameters)
    assert kind(**{**others, name: value}).get_params(deep=False)[name] == value


@pytest.mark.parametrize(
    "model",
    [PLSRegressor(3, copy=False), PLSRegressor(3, scale=True, copy=False), MLRRegressor(copy_X=False)],
    ids=repr,
)
def test_data_of_the_user_are_never_modified(model, small):
    """scikit-learn overwrites the data when it is allowed not to copy them."""
    X, y = small[0].copy(), small[1].copy()
    report = fit_report(model, X, y, X, y, random_state=0)
    np.testing.assert_array_equal(X, small[0])
    np.testing.assert_array_equal(y, small[1])
    copied = clone(model).set_params(**{name: True for name in ("copy", "copy_X") if hasattr(model, name)})
    expected = fit_report(copied, X, y, X, y, random_state=0)
    pd.testing.assert_frame_equal(report.metrics, expected.metrics, rtol=1e-9, atol=1e-9)


def test_scale_equals_autoscaler(linear):
    """The option of the model and the step of preprocessing give the same results."""
    X = linear.X["source_2"].to_numpy().copy()
    X[:, 3] = 7.0  # Constant variables are not divided by their standard deviation.
    y = linear.y.to_numpy()
    scaled, step = PLSRegressor(5, scale=True), PLSRegressor(5, AutoScaler())
    for model in (scaled, step):
        model.fit(X[:80], y[:80])
    np.testing.assert_allclose(scaled.predict(X[80:]), step.predict(X[80:]))
    np.testing.assert_allclose(scaled.transform(X[80:]), step.transform(X[80:]), atol=1e-9)
    np.testing.assert_allclose(scaled.vip_scores(), step.vip_scores(), atol=1e-9)
    pd.testing.assert_frame_equal(scaled.explained_variance(), step.explained_variance())
    total = scaled.explained_variance()["y_cumulative"].iloc[-1]
    assert total == pytest.approx(100 * r2_score(y[:80], scaled.predict(X[:80])))


def test_functions_and_arrays_are_accepted(small):
    X, y = small

    def product(one, other):
        """Linear kernel."""
        return one @ other.T

    model = SVMRegressor(product, C=2, epsilon=0.2).fit(X, y)
    np.testing.assert_allclose(model.predict(X), SVMRegressor("linear", 2, 0.2).fit(X, y).predict(X), rtol=1e-3)
    assert "kernel=product" in describe_model(model)
    signs = np.array([1, -1, 0, 0, 0, 0])
    forest = RFRegressor(n_estimators=5, random_state=0, monotonic_cst=signs).fit(X, y)
    same = RFRegressor(n_estimators=5, random_state=0, monotonic_cst=signs.tolist()).fit(X, y)
    np.testing.assert_array_equal(forest.predict(X), same.predict(X))
    assert describe_model(forest) == describe_model(same)
    assert "monotonic_cst=[1, -1, 0, 0, 0, 0]" in describe_model(forest)
    steps = np.repeat(X[:1], 9, axis=0)
    steps[:, 0] = np.linspace(X[:, 0].min(), X[:, 0].max(), 9)
    assert (np.diff(forest.predict(steps)) >= 0).all()


def test_linear_regression_solves_the_normal_equations(small):
    X, y = small
    model = MLRRegressor().fit(X, y)
    design = np.c_[np.ones(40), X]
    expected = np.linalg.solve(design.T @ design, design.T @ y)
    np.testing.assert_allclose(model.estimator_.intercept_, expected[0])
    np.testing.assert_allclose(model.estimator_.coef_, expected[1:])
    np.testing.assert_allclose(model.predict(X), design @ expected)
    # Scaling changes the coefficients, not the predictions.
    scaled = MLRRegressor(AutoScaler()).fit(X, y)
    np.testing.assert_allclose(scaled.predict(X), model.predict(X))
    np.testing.assert_allclose(scaled.estimator_.coef_, expected[1:] * X.std(axis=0, ddof=1))


def test_linear_regression_requires_more_samples_than_variables(small, fits):
    X, y = small
    MLRRegressor().fit(X[:7], y[:7])
    with pytest.raises(ValueError, match="n_samples = 6 and n_features = 6.*PLSRegressor"):
        MLRRegressor().fit(X[:6], y[:6])
    assert len(fits) == 1
    # Seven samples are enough for the final model, but the smallest training fold has four.
    with pytest.raises(ValueError, match="n_samples = 4 and n_features = 6"):
        fit_report(MLRRegressor(), X[:7], y[:7], cv=3)
    assert len(fits) == 1


def test_coefficients_that_are_not_negative(small):
    """The minimum of the sum of squares among the coefficients that are zero or positive."""
    X, y = small  # The second coefficient is negative without the restriction.
    free, positive = MLRRegressor().fit(X, y), MLRRegressor(positive=True).fit(X, y)
    assert free.estimator_.coef_.min() < -1
    assert positive.estimator_.coef_.min() == 0
    residual, centered = y - positive.predict(X), X - X.mean(axis=0)
    gradient = centered.T @ residual
    active = positive.estimator_.coef_ > 0
    np.testing.assert_allclose(gradient[active], 0, atol=1e-8)
    assert (gradient[~active] <= 1e-8).all()


def test_linear_regression_is_tuned_only_with_a_space(small, fits):
    with pytest.raises(ValueError, match="optimizes no hyperparameter by default.*'positive'"):
        Tuner(MLRRegressor(), verbose=0).fit(*small)
    with pytest.raises(ValueError, match="Invalid parameter 'C' for estimator MLRRegressor"):
        Tuner(MLRRegressor(), space={"C": 1}, verbose=0).fit(*small)
    assert not fits
    tuner = Tuner(MLRRegressor(), space={"positive": [True, False]}, random_state=0, verbose=0).fit(*small)
    assert tuner.best_params_ == {"positive": False}
    for _, positive, error, _ in tuner.search_history_.itertuples(index=False):
        report = fit_report(MLRRegressor(positive=positive), *small, random_state=0)
        assert report.metrics.loc["cv", "RMSE"] == pytest.approx(error)


def test_autoscaling_does_not_change_a_forest(linear):
    """Each split compares one variable with a limit, which follows the scale of the variable."""
    y = linear.y.to_numpy()

    def predict(model, X, step=None):
        """Predict the last samples with a model fitted to the first ones."""
        return clone(model).set_params(preprocessing=step).fit(X[:80], y[:80]).predict(X[80:])

    forest = RFRegressor(n_estimators=20, max_features=0.2, random_state=0)
    spectra = linear.X["source_2"].to_numpy()
    np.testing.assert_allclose(predict(forest, spectra, AutoScaler()), predict(forest, spectra))
    # Counts are integers and may coincide with the limit of a split, in which case rounding decides
    # the side. A factor that causes no rounding shows that the scale itself is irrelevant.
    counts = linear.X["source_1"].to_numpy()
    np.testing.assert_allclose(predict(forest, counts / 8), predict(forest, counts))

    difference = predict(SVMRegressor(), spectra, AutoScaler()) - predict(SVMRegressor(), spectra)
    assert np.abs(difference).max() > 0.1 * y.std()


# --------------------------------------------------------------------------- interpretation
def test_explained_variance_of_y_equals_r2(linear):
    X, y = linear.X["source_1"], linear.y
    model = PLSRegressor(4, PoissonScaler()).fit(X, y)
    table = model.explained_variance()
    assert table["y_cumulative"].iloc[-1] == pytest.approx(100 * r2_score(y, model.predict(X)))
    np.testing.assert_allclose(table["y"].cumsum(), table["y_cumulative"])


def test_explained_variance_of_x_equals_reconstruction(linear):
    X, y = linear.X["source_2"].to_numpy(), linear.y.to_numpy()
    model = PLSRegressor(5).fit(X, y)
    inner, centered = model.estimator_, X - X.mean(axis=0)
    residual = centered - inner.x_scores_ @ inner.x_loadings_.T
    expected = 100 * (1 - np.sum(residual**2) / np.sum(centered**2))
    assert model.explained_variance()["X_cumulative"].iloc[-1] == pytest.approx(expected)


def test_explained_variance_ignores_the_mean_of_y(linear):
    X, y = linear.X["source_2"], linear.y
    near, far = (PLSRegressor(3).fit(X, y + shift).explained_variance() for shift in (0, 1e4))
    pd.testing.assert_frame_equal(near, far, rtol=1e-6)


def test_all_variables_explain_everything(small):
    X, y = small
    table = PLSRegressor(6).fit(X, y).explained_variance()
    assert table["X_cumulative"].iloc[-1] == pytest.approx(100)


def test_vip_scores_match_the_definition(small):
    X, y = small
    model = PLSRegressor(3, AutoScaler()).fit(X, y)
    inner, target = model.estimator_, y - y.mean()
    # The variance explained by each component is obtained from the regression on its scores.
    explained = [(target @ t) ** 2 / (t @ t) for t in inner.x_scores_.T]
    expected = [
        np.sqrt(6 * sum(w**2 * ss for w, ss in zip(row, explained)) / sum(explained))
        for row in inner.x_weights_
    ]
    np.testing.assert_allclose(model.vip_scores(), expected)
    assert np.mean(model.vip_scores() ** 2) == pytest.approx(1)


def test_vip_scores_rank_the_influential_variables():
    rng = np.random.RandomState(0)
    X = rng.normal(size=(2000, 6))
    y = 3 * X[:, 0] - 2 * X[:, 1] + X[:, 2] + rng.normal(size=2000)
    vip = PLSRegressor(3).fit(X, y).vip_scores()
    assert vip[0] > vip[1] > vip[2] > vip[3:].max()


def test_scores_of_pls(linear):
    X, y = linear.X["source_2"], linear.y
    model = PLSRegressor(4, AutoScaler()).fit(X, y)
    np.testing.assert_allclose(model.transform(X), model.estimator_.x_scores_, atol=1e-9)


# --------------------------------------------------------------------- shared behavior
@pytest.mark.parametrize("model", MODELS, ids=lambda m: type(m).__name__)
def test_containers_give_identical_predictions(model, small):
    X, y = small
    frame = pd.DataFrame(X, columns=list("abcdef"), index=[f"s{i}" for i in range(40)])
    expected = clone(model).fit(X, y).predict(X)
    assert expected.shape == (40,)
    np.testing.assert_array_equal(
        clone(model).fit(frame, pd.Series(y, index=frame.index)).predict(frame), expected
    )
    np.testing.assert_array_equal(clone(model).fit(X.tolist(), y[:, None]).predict(X), expected)


@pytest.mark.parametrize("model", MODELS, ids=lambda m: type(m).__name__)
def test_target_is_never_standardized(model, small):
    X, y = small
    fitted = clone(model).fit(X, y)
    if not isinstance(model, RFRegressor):  # Forests do not use the magnitudes of the residuals.
        inner = fitted.estimator_.predict(X)
        np.testing.assert_allclose(np.ravel(inner), fitted.predict(X))
    assert fitted.predict(X).mean() == pytest.approx(y.mean(), rel=0.05)


@pytest.mark.parametrize("model", MODELS, ids=lambda m: type(m).__name__)
def test_preprocessing_equals_manual_preprocessing(model, linear):
    X, y = linear.X["source_2"].to_numpy(), linear.y.to_numpy()
    model = clone(model).set_params(preprocessing=[SNV(), AutoScaler()])
    automatic = model.fit(X[:80], y[:80]).predict(X[80:])
    snv, scaler = SNV(), AutoScaler()
    calibration = scaler.fit_transform(snv.fit_transform(X[:80]))
    plain = clone(model).set_params(preprocessing=None).fit(calibration, y[:80])
    manual = plain.predict(scaler.transform(snv.transform(X[80:])))
    np.testing.assert_allclose(automatic, manual)
    assert model.preprocessing_steps_ == ["SNV", "AutoScaler"]


def test_reversed_order_changes_the_model(linear):
    X, y = linear.X["source_1"], linear.y
    one = SVMRegressor(preprocessing=[SNV(), AutoScaler()]).fit(X, y).predict(X)
    other = SVMRegressor(preprocessing=[AutoScaler(), SNV()]).fit(X, y).predict(X)
    assert np.abs(one - other).max() > 1e-3


@pytest.mark.parametrize("preprocessing", [AutoScaler(), PoissonScaler(), MSC()])
def test_prediction_of_a_sample_is_independent_of_the_others(preprocessing, linear):
    X, y = linear.X["source_1"].to_numpy(), linear.y.to_numpy()
    model = PLSRegressor(3, preprocessing).fit(X[:80], y[:80])
    together = model.predict(X[80:])
    alone = [model.predict(row[None, :])[0] for row in X[80:]]
    np.testing.assert_allclose(together, alone)


def test_transformers_given_by_the_user_are_not_modified(small):
    X, y = small
    scaler = AutoScaler()
    PLSRegressor(2, [scaler]).fit(X, y)
    assert not hasattr(scaler, "scale_")
    assert hasattr(AutoScaler().fit(X), "scale_")  # The name verified above is the right one.


def test_evaluate(small):
    X, y = small
    model = PLSRegressor(3).fit(X, y)
    metrics = model.evaluate(X, y)
    assert metrics.R2 == pytest.approx(r2_score(y, model.predict(X)))
    ratio = model.evaluate(X, y, ddof=0).RPD / metrics.RPD
    assert ratio == pytest.approx(np.sqrt(39 / 40))


# ---------------------------------------------------------------------------------- errors
@pytest.mark.parametrize("model", MODELS, ids=lambda m: type(m).__name__)
def test_mistakes_are_explained(model, small):
    X, y = small
    with pytest.raises(NotFittedError):
        clone(model).predict(X)
    with pytest.raises(NotFittedError):
        clone(model).evaluate(X, y)
    frame, target = pd.DataFrame(X), pd.Series(y)
    with pytest.raises(ValueError, match="index"):
        clone(model).fit(frame, target.iloc[::-1])
    fitted = clone(model).fit(frame, target)
    with pytest.raises(ValueError, match="index"):
        fitted.evaluate(frame, target.iloc[::-1])
    with pytest.raises(ValueError, match="(?i)feature names"):
        fitted.predict(frame[frame.columns[::-1]])


def test_invalid_order_is_reported_by_the_model(small):
    with pytest.raises(ValueError, match=r"PoissonScaler \(step 2 of 2\)"):
        PLSRegressor(2, [MeanCenter(), PoissonScaler()]).fit(*small)


def test_data_without_variation(small):
    """PLS has no direction to follow; the other models return a constant prediction."""
    X, y = small
    constant = np.full_like(X, 3.0)
    for model in (PLSRegressor(1), Tuner(PLSRegressor(), verbose=0)):
        with pytest.raises(ValueError, match="PLSRegressor cannot be fitted, because X is constant"):
            model.fit(constant, y)
    for model in (SVMRegressor(), RFRegressor(n_estimators=5), MLRRegressor()):
        assert np.ptp(model.fit(constant, y).predict(X)) == 0


def test_limit_of_iterations_prevents_endless_fits(small):
    X, y = small
    with pytest.warns(ConvergenceWarning):
        SVMRegressor(kernel="linear", C=1e6, max_iter=50).fit(X, y)


@pytest.mark.parametrize(
    "model, expected",
    [
        (PLSRegressor(4), "PLSRegressor(n_components=4)"),
        (MLRRegressor(), "MLRRegressor()"),
        (SVMRegressor(kernel="linear", C=5), "SVMRegressor(kernel=linear, C=5, epsilon=0.1)"),
        (SVMRegressor(preprocessing=SNV()), "SVMRegressor(kernel=rbf, C=1, epsilon=0.1, gamma=scale)"),
        (SVR(C=3), "SVR(C=3)"),
        (RandomForestRegressor(random_state=0), "RandomForestRegressor()"),
    ],
    ids=str,
)
def test_description_of_a_model(model, expected):
    assert describe_model(model) == expected


def test_a_number_and_a_fraction_are_described_differently():
    """``max_features=1`` is one variable per split, whereas ``1.0``, the default, is all of them."""
    assert describe_model(RFRegressor(max_features=1)).endswith("max_features=1)")
    assert describe_model(RFRegressor(max_features=1.0)).endswith("max_features=1.0)")
    assert describe_model(RFRegressor(min_samples_split=2)) == describe_model(RFRegressor())
