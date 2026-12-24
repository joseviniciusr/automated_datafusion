"""Standardized results: consistency, persistence and conversion."""

import json
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd
import pytest
from scipy.signal import savgol_filter
from sklearn.model_selection import PredefinedSplit
from sklearn.preprocessing import FunctionTransformer

from auto_datafusion import (
    SNV,
    AutoScaler,
    HighLevelFusion,
    MLRRegressor,
    PLSRegressor,
    RandomSearch,
    RFRegressor,
    SVMRegressor,
    Tuner,
    compute_regression_metrics,
    fit_report,
    load_result,
)
from auto_datafusion.results import target_name


@pytest.fixture(scope="module")
def sets(linear):
    """Calibration and test sets as pandas objects."""
    X, y = linear.X["source_2"], linear.y
    return X[:80], y[:80], X[80:], y[80:]


@pytest.fixture(scope="module")
def tuned(sets):
    """Result of a tuned model."""
    model = SVMRegressor(preprocessing=[SNV(), AutoScaler()])
    space = {**SVMRegressor.default_space(), "kernel": "rbf"}
    tuner = Tuner(model, RandomSearch(6), space, random_state=0, verbose=0)
    return fit_report(tuner, *sets)


@pytest.mark.parametrize("ddof", [0, 1])
def test_metrics_agree_with_the_table_of_predictions(sets, ddof):
    result = fit_report(PLSRegressor(3), *sets, random_state=0, ddof=ddof)
    for name, group in result.predictions.groupby("set"):
        expected = compute_regression_metrics(group["y_true"], group["y_pred"], ddof).to_dict()
        assert result.metrics.loc[name].to_dict() == pytest.approx(expected)


def test_samples_are_identified(sets, tuned):
    X_cal, y_cal, X_test, y_test = sets
    table = tuned.predictions
    assert table["set"].value_counts().to_dict() == {"cal": 80, "cv": 80, "pred": 40}
    for name, X, y in (("cal", X_cal, y_cal), ("cv", X_cal, y_cal), ("pred", X_test, y_test)):
        rows = table[table["set"] == name]
        assert rows["sample"].tolist() == X.index.tolist()
        np.testing.assert_array_equal(rows["y_true"], y)
    predicted = table.loc[table["set"] == "pred", "y_pred"]
    np.testing.assert_array_equal(predicted, tuned.model.predict(X_test))


def test_result_of_the_tuner(tuned):
    assert tuned.metrics.loc["cv", "RMSE"] == pytest.approx(tuned.metadata["best_score"])
    assert list(tuned.best_params) == ["C", "epsilon", "gamma"]
    assert tuned.metadata["parameters"] == tuned.metadata["parameters"] | tuned.best_params
    assert tuned.metadata["parameters"]["kernel"] == "rbf"
    assert len(tuned.search_history) == 6
    assert tuned.metadata["preprocessing"] == ["SNV()", "AutoScaler()"]
    assert tuned.metadata["search"] == "RandomSearch(n_iter=6)"


def test_tuned_and_plain_models_agree_for_the_same_hyperparameters(sets, tuned):
    model = SVMRegressor(preprocessing=[SNV(), AutoScaler()], **tuned.metadata["parameters"])
    plain = fit_report(model, *sets, random_state=0)
    pd.testing.assert_frame_equal(plain.predictions, tuned.predictions)
    assert plain.best_params == {} and plain.search_history is None


def test_test_set_does_not_influence_the_model(sets):
    X_cal, y_cal, X_test, y_test = sets
    tuner = Tuner(PLSRegressor(preprocessing=AutoScaler()), random_state=0, verbose=0)
    with_test = fit_report(tuner, X_cal, y_cal, X_test * 10, y_test + 50)
    without = fit_report(tuner, X_cal, y_cal)
    assert without.metrics.index.tolist() == ["cal", "cv"]
    pd.testing.assert_frame_equal(with_test.metrics.loc[["cal", "cv"]], without.metrics)


def test_unknown_samples_receive_predictions_without_metrics(sets):
    X_cal, y_cal, X_test, _ = sets
    result = fit_report(PLSRegressor(2), X_cal, y_cal, X_test, random_state=0)
    assert result.metrics.index.tolist() == ["cal", "cv"]
    rows = result.predictions[result.predictions["set"] == "pred"]
    assert rows["y_true"].isna().all() and rows["y_pred"].notna().all()


def test_object_received_is_not_fitted(sets):
    model, tuner = PLSRegressor(2), Tuner(PLSRegressor(), verbose=0)
    fit_report(model, *sets), fit_report(tuner, *sets)
    assert not hasattr(model, "estimator_") and not hasattr(tuner, "best_model_")


def test_seed_makes_a_forest_reproducible(sets):
    first = fit_report(RFRegressor(n_estimators=5), *sets)
    seed = first.metadata["random_state"]
    again = fit_report(RFRegressor(n_estimators=5), *sets, random_state=seed)
    pd.testing.assert_frame_equal(first.predictions, again.predictions)


def test_arrays_are_identified_by_position(small):
    result = fit_report(PLSRegressor(2), *small, cv=4, random_state=0)
    assert result.predictions["sample"].tolist() == list(range(40)) * 2
    assert result.metadata["n_folds"] == 4


# -------------------------------------------------------------------------- identification
def test_columns_of_the_predictions(sets):
    X_cal, y_cal, *_ = sets
    numbers = np.arange(80) * 7 % 4
    result = fit_report(PLSRegressor(2), *sets, cv=PredefinedSplit(numbers), random_state=0)
    table = result.predictions
    names = ["sample", "position", "set", "fold", "y_true", "y_pred", "residual"]
    assert table.columns.tolist() == names
    held = table[table["set"] == "cv"]
    assert held["fold"].tolist() == (numbers + 1).tolist()
    assert table.loc[table["set"] != "cv", "fold"].isna().all()
    for name, rows in table.groupby("set"):
        assert rows["position"].tolist() == list(range(len(rows)))
        assert rows["residual"].mean() == pytest.approx(result.metrics.at[name, "Bias"], abs=1e-12)
    # The predictions of a fold are those of a model trained without it.
    inside = numbers != 2
    model = PLSRegressor(2).fit(X_cal[inside], y_cal[inside])
    np.testing.assert_allclose(held.loc[held["fold"] == 3, "y_pred"], model.predict(X_cal[~inside]))


def test_name_of_the_target(small):
    values = small[1]
    assert target_name(pd.Series(values, name="clay")) == "clay"
    assert target_name(pd.DataFrame({"pH": values})) == "pH"
    assert target_name(pd.Series(values, name=7)) == "7"
    unnamed = (values, values.tolist(), pd.Series(values), pd.Series(values, name=" "))
    assert [target_name(y) for y in unnamed] == [None] * 4
    result = fit_report(PLSRegressor(2), small[0], pd.DataFrame({"pH": values}), random_state=0)
    assert result.metadata["target"] == "pH" and "target: pH" in repr(result)
    assert "target" not in repr(fit_report(PLSRegressor(2), *small, random_state=0))


def test_name_of_the_source(small, fits):
    result = fit_report(PLSRegressor(2), *small, random_state=0, source="xrf")
    assert result.metadata["combination"] == ["xrf"] and "source: xrf" in repr(result)
    fits.clear()
    for name in ("xrf+nir", "a:b", "", 3):
        with pytest.raises(ValueError, match="without '\\+' or ':'"):
            fit_report(PLSRegressor(2), *small, source=name)
    assert not fits


def test_metadata_always_have_the_same_keys(tuned, sets, sources):
    fusion = HighLevelFusion(random_state=0, verbose=0).run(*sources)
    plain = fit_report(MLRRegressor(), sets[0].iloc[:, :3], sets[1], random_state=0)
    others = [plain, fusion["a"], fusion.best]
    assert all(list(other.metadata) == list(tuned.metadata) for other in others)
    assert plain.metadata["space"] is None and plain.metadata["search"] is None
    assert (plain.metadata["kind"], plain.metadata["n_variables"]) == ("source", 3)


def test_space_in_the_metadata_is_the_one_searched(tuned, sets):
    space = tuned.metadata["space"]
    assert list(space["searched"]) == ["C", "epsilon", "gamma"] and space["fixed"] == {"kernel": "rbf"}
    deviation = sets[1].std(ddof=1)
    np.testing.assert_allclose(space["searched"]["C"][:2], [0.1 * deviation, 100 * deviation])
    for name, (low, high, scale) in space["searched"].items():
        tried = tuned.search_history[name].astype(float)
        assert scale == "log" and low <= tried.min() < tried.max() <= high
    again = Tuner(
        SVMRegressor(preprocessing=[SNV(), AutoScaler()]),
        RandomSearch(6),
        {**space["fixed"], **space["searched"]},
        random_state=0,
        verbose=0,
    )
    repeated = fit_report(again, *sets)
    assert repeated.best_params == pytest.approx(tuned.best_params)


def test_steps_with_different_arguments_are_distinguished(sets):
    texts = []
    for window in (5, 11):
        smooth = FunctionTransformer(savgol_filter, kw_args={"window_length": window, "polyorder": 2})
        result = fit_report(PLSRegressor(2, preprocessing=smooth), *sets, random_state=0)
        texts += result.metadata["preprocessing"]
    assert texts == [f"savgol_filter(window_length={w}, polyorder=2)" for w in (5, 11)]


# ----------------------------------------------------------------------------- persistence
def test_saved_result_predicts_the_same_in_another_process(tuned, sets, tmp_path):
    path = tuned.save(tmp_path / "result.joblib")
    np.save(tmp_path / "X.npy", sets[2].to_numpy())
    code = (
        "import sys, numpy as np; from auto_datafusion import load_result;"
        "r = load_result(sys.argv[1]); X = np.load(sys.argv[2]);"
        "import warnings; warnings.simplefilter('ignore');"
        "np.save(sys.argv[3], r.model.predict(X))"
    )
    arguments = [str(path), str(tmp_path / "X.npy"), str(tmp_path / "out.npy")]
    subprocess.run([sys.executable, "-c", code, *arguments], check=True, cwd=tmp_path)
    np.testing.assert_array_equal(np.load(tmp_path / "out.npy"), tuned.model.predict(sets[2]))


def test_change_of_versions_generates_a_warning(sets, tmp_path):
    result = fit_report(PLSRegressor(2), *sets, random_state=0)
    result.metadata["versions"]["scikit-learn"] = "0.1"
    with pytest.warns(UserWarning, match="scikit-learn 0.1 ->"):
        load_result(result.save(tmp_path / "old.joblib"))


def test_other_files_are_refused(tmp_path):
    joblib.dump({"a": 1}, tmp_path / "other.joblib")
    with pytest.raises(TypeError, match="dict, not a ModelResult"):
        load_result(tmp_path / "other.joblib")


def test_files_of_another_format_are_explained(sets, tmp_path):
    result = fit_report(PLSRegressor(2), *sets, random_state=0)
    del result.metadata["target"]
    with pytest.raises(ValueError, match="previous version.*Execute the analysis again"):
        load_result(result.save(tmp_path / "old.joblib"))


def test_conversion_to_json(tuned, sets):
    content = json.loads(json.dumps(tuned.to_dict(), allow_nan=False))
    assert content["metrics"]["pred"]["RMSE"] == tuned.metrics.loc["pred", "RMSE"]
    assert len(content["predictions"]) == 200
    without_reference = fit_report(PLSRegressor(2), *sets[:3], random_state=0).to_dict()
    json.dumps(without_reference, allow_nan=False)
    assert without_reference["predictions"][-1]["y_true"] is None


def test_representation_summarizes_the_result(tuned):
    text = repr(tuned)
    for piece in ("SVMRegressor", "SNV() -> AutoScaler()", "80 samples", "kernel=rbf", "pred"):
        assert piece in text


# ---------------------------------------------------------------------------------- errors
def test_mistakes_are_explained(sets):
    X_cal, y_cal, X_test, y_test = sets
    tuner = Tuner(PLSRegressor(), verbose=0)
    with pytest.raises(ValueError, match="without X_test"):
        fit_report(PLSRegressor(), X_cal, y_cal, y_test=y_test)
    for option in ({"cv": 3}, {"random_state": 0}):
        with pytest.raises(ValueError, match="Set them in the Tuner"):
            fit_report(tuner, X_cal, y_cal, **option)
    with pytest.raises(ValueError, match="index"):
        fit_report(PLSRegressor(), X_cal, y_cal, X_test, y_test[::-1])
    with pytest.raises(ValueError, match="ddof"):
        fit_report(PLSRegressor(), X_cal, y_cal, ddof=2)
