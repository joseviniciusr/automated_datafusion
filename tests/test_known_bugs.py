"""Defects that must never occur, each covered by one test.

The comment of each test describes the defect.
"""

import numpy as np
import pandas as pd
import pytest

from auto_datafusion import (
    MSC,
    AutoScaler,
    PLSRegressor,
    PoissonScaler,
    SVMRegressor,
    Tuner,
    fit_report,
)


def test_autoscaling_subtracts_the_mean_of_the_scaled_data():
    # Dividing by the deviation and then subtracting the original mean gives wrong values.
    X = np.array([[10.0, 200.0], [12.0, 240.0], [14.0, 280.0]])
    np.testing.assert_allclose(AutoScaler().fit_transform(X), [[-1, -1], [0, 0], [1, 1]])


def test_samples_are_not_silently_misaligned(small):
    # Joining predictions and references by index may leave missing or exchanged values.
    X, y = small
    labels = np.random.RandomState(0).permutation(40)
    frame = pd.DataFrame(X, index=labels)
    result = fit_report(PLSRegressor(3), frame, pd.Series(y, index=labels), random_state=0)
    calibration = result.predictions.query("set == 'cal'")
    assert not result.predictions.drop(columns="fold").isna().any().any()
    assert (result.predictions["fold"].isna() == (result.predictions["set"] != "cv")).all()
    np.testing.assert_allclose(calibration["y_true"], y)
    np.testing.assert_allclose(calibration["y_pred"], result.model.predict(frame), rtol=1e-12)


def test_same_ddof_in_all_sets(small):
    # With different degrees of freedom, the RPD of the sets would not be comparable.
    X, y = small
    for ddof in (0, 1):
        table = fit_report(PLSRegressor(3), X, y, X, y, random_state=0, ddof=ddof).metrics
        assert table.loc["cal", "RPD"] == pytest.approx(table.loc["pred", "RPD"])
        assert table.loc["cal", "RPD"] == pytest.approx(y.std(ddof=ddof) / table.loc["cal", "RMSE"])


@pytest.mark.filterwarnings("ignore:Solver terminated early")
@pytest.mark.parametrize("model", [PLSRegressor(), SVMRegressor()])
def test_test_set_is_optional(model, small):
    # A tuned model must also be reported when there is no test set.
    result = fit_report(Tuner(model, random_state=0, verbose=0), *small)
    assert list(result.metrics.index) == ["cal", "cv"]


def test_explained_variance_of_y_is_centered(small):
    # Including the mean of y in the total severely underestimates the explained variance.
    X, y = small
    model = PLSRegressor(2).fit(X, y)
    r2 = 100 * model.evaluate(X, y).R2
    assert model.explained_variance()["y_cumulative"].iloc[-1] == pytest.approx(r2)


def test_msc_uses_the_reference_of_calibration(linear):
    # The reference must not be the mean of whichever set is being transformed.
    X = linear.X["source_1"].to_numpy()
    msc = MSC().fit(X[:80])
    np.testing.assert_allclose(msc.transform(X[80:81]), msc.transform(X[80:])[:1])
    np.testing.assert_allclose(msc.reference_, X[:80].mean(axis=0))


def test_poisson_scaling_tolerates_empty_channels():
    # Channels without counts must not generate infinities or missing values.
    calibration = np.array([[0.0, 4.0], [0.0, 6.0]])
    new = np.array([[3.0, 5.0]])
    scaler = PoissonScaler().fit(calibration)
    assert np.isfinite(scaler.transform(calibration)).all()
    np.testing.assert_allclose(scaler.transform(new), [[0.0, 0.0]])


def test_preprocessing_is_refitted_within_cross_validation():
    # Preprocessing all samples before cross-validation would leak information.
    X = np.random.RandomState(0).normal(size=(20, 3)) + 5
    X[0] = 500  # This sample alone changes the mean and the deviation.
    y = X[:, 1] + np.random.RandomState(1).normal(size=20)
    tuner = Tuner(PLSRegressor(preprocessing=AutoScaler()), random_state=0, verbose=0).fit(X, y)
    train, test = next(fold for fold in tuner.folds_ if 0 in fold[1])
    scaler = AutoScaler().fit(X[train])
    model = PLSRegressor(**tuner.best_params_).fit(scaler.transform(X[train]), y[train])
    expected = model.predict(scaler.transform(X[test]))
    np.testing.assert_allclose(tuner.cv_predictions_[test], expected)
