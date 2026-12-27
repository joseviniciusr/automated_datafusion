"""Models: agreement with scikit-learn, interpretation tools and use of preprocessing."""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning, NotFittedError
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
from auto_datafusion.models.base import describe_model

MODELS = [
    PLSRegressor(3),
    SVMRegressor(C=10),
    RFRegressor(n_estimators=10, random_state=0),
    MLRRegressor(),
]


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


@pytest.mark.parametrize("preprocessing", [None, AutoScaler(), [SNV(), MeanCenter()]])
def test_pls_components_equal_separate_models(linear, preprocessing):
    X, y = linear.X["source_2"].to_numpy(), linear.y.to_numpy()
    path = PLSRegressor(12, preprocessing).fit(X[:80], y[:80]).predict_components(X[80:])
    for a in range(1, 13):
        single = PLSRegressor(a, preprocessing).fit(X[:80], y[:80]).predict(X[80:])
        np.testing.assert_allclose(path[:, a - 1], single, rtol=1e-9)
    if preprocessing is None:
        original = PLSRegression(12, scale=False).fit(X[:80], y[:80]).predict(X[80:]).ravel()
        np.testing.assert_allclose(path[:, -1], original)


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


def test_linear_regression_cannot_be_tuned(small):
    for space in (None, {"C": 1}):
        with pytest.raises(ValueError, match="no hyperparameters.*fit_report"):
            Tuner(MLRRegressor(), space=space, verbose=0).fit(*small)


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
