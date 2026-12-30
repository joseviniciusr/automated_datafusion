"""Fusion: tables, access to the models, new data, failures, files and comparison of levels."""

import itertools
import json
import re
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd
import pytest
from scipy.signal import savgol_filter
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import FunctionTransformer

from auto_datafusion import (
    MSC, SNV, AutoScaler, FrobeniusScaler, HighLevelFusion, LowLevelFusion, MidLevelFusion, PoissonScaler,
    RandomSearch, Tuner, compare_levels, compute_regression_metrics, load_result,
    make_multisource_regression,
)
from auto_datafusion.models.base import name_of
from factories import mlr_model, pls_model, rf_model, svr_model

pytestmark = pytest.mark.filterwarnings("ignore:Solver terminated early")

LEVELS = {"low": LowLevelFusion, "mid": MidLevelFusion, "high": HighLevelFusion}
QUIET = {"random_state": 0, "verbose": 0}
FIGURES = ["RMSE", "MAE", "R2", "r2_pearson", "Bias", "SEP", "tBias", "RPD", "RPIQ"]


@pytest.fixture(scope="module")
def results(sources):
    """Results of the three levels with the default settings."""
    return {level: fusion(**QUIET).run(*sources) for level, fusion in LEVELS.items()}


@pytest.fixture(params=LEVELS)
def result(request, results):
    """Result of each level."""
    return results[request.param]


# ------------------------------------------------------------------------------------- tables
def test_metrics_agree_with_the_predictions(result):
    metrics = result.metrics.set_index(["combination", "set"])
    groups = result.predictions.groupby(["combination", "set"])
    assert len(metrics) == 7 * 3 and set(groups.groups) == set(metrics.index)
    for key, group in groups:
        expected = compute_regression_metrics(group["y_true"], group["y_pred"]).to_dict()
        for figure in ["n", *FIGURES]:
            assert metrics.at[key, figure] == pytest.approx(expected[figure])


def test_ranking_has_all_metrics_in_the_right_order(result):
    table, metrics = result.ranking, result.metrics.set_index(["combination", "set"])
    assert table.index.tolist() == list(range(1, 8)) and table["RMSE_cv"].is_monotonic_increasing
    for name in ("cal", "cv", "pred"):
        for figure in FIGURES:
            expected = [metrics.at[(c, name), figure] for c in table["combination"]]
            np.testing.assert_allclose(table[f"{figure}_{name}"], expected)
    assert (table["n_sources"] == table["combination"].str.count(r"\+") + 1).all()
    assert ((table["kind"] == "source") == (table["n_sources"] == 1)).all()
    best_source = table.loc[table["kind"] == "source", "RMSE_cv"].min()
    np.testing.assert_allclose(table["improvement_pct"], 100 * (1 - table["RMSE_cv"] / best_source))
    assert set(table["reference_source"]) == {
        table.loc[(table["kind"] == "source") & (table["RMSE_cv"] == best_source), "combination"].item()
    }
    fused = table[table["kind"] == "fusion"]["combination"].iloc[0]
    assert "+".join(result.best_combination) == fused and result.best is result[fused]


def test_without_test_data(sources):
    X, y, new, _ = sources
    without = LowLevelFusion(**QUIET).run(X, y)
    figures = [f"{figure}_pred" for figure in FIGURES]
    assert not set(figures) & set(without.ranking) and (without.ranking["n_pred"] == 0).all()
    unknown = LowLevelFusion(**QUIET).run(X, y, new)
    assert not set(figures) & set(unknown.ranking) and (unknown.ranking["n_pred"] == 20).all()
    table = unknown.predictions.query("set == 'pred'")
    assert len(table) == 7 * 20 and table["y_true"].isna().all() and table["y_pred"].notna().all()


def test_samples_keep_their_labels(sources, result):
    X, y, new, y_new = sources
    for _, table in result.predictions.groupby(["combination", "set"]):
        reference = y if table["set"].iloc[0] != "pred" else y_new
        assert table["sample"].tolist() == reference.index.tolist()
        np.testing.assert_array_equal(table["y_true"], reference)


def test_ddof_affects_only_the_rpd(sources):
    X, y, *_ = sources
    one, zero = (LowLevelFusion(**QUIET).run(X, y, ddof=ddof).ranking for ddof in (1, 0))
    np.testing.assert_allclose(zero["RPD_cv"], one["RPD_cv"] * np.sqrt(49 / 50))
    np.testing.assert_allclose(zero["RMSE_cv"], one["RMSE_cv"])


# --------------------------------------------------------------------------- access to the models
def test_items(result):
    assert result["b", "a"] is result["a", "b"] is result["a+b"] is result.fusions["a", "b"]
    assert result["a"] is result.sources["a"] is result[("a",)]
    with pytest.raises(KeyError, match="Unknown source 'x'"):
        result["a", "x"]


def test_combination_that_was_not_requested(sources):
    X, y, *_ = sources
    result = LowLevelFusion(combinations=[("c", "a")], **QUIET).run(X, y)
    assert list(result.fusions) == [("a", "c")] and len(result.sources) == 3
    with pytest.raises(KeyError, match=r"a\+b was not evaluated. Available: a, b, c, a\+c"):
        result["a", "b"]


@pytest.mark.parametrize("level", LEVELS)
def test_all_combinations_written_by_hand(level, tmp_path):
    """A long list with pairs, trios and more sources gives what "all" gives, and is registered."""
    rng = np.random.RandomState(0)
    X = {name: rng.normal(size=(40, 4)) for name in "abcd"}
    y = sum(table[:, 0] for table in X.values()) + 0.1 * rng.normal(size=40)
    written = [chosen for size in (2, 3, 4) for chosen in itertools.combinations("abcd", size)]
    model = {"low": "model", "mid": "extractor", "high": "source_models"}[level]
    every, listed = (
        LEVELS[level](**{model: pls_model(3)}, tuner=None, combinations=value, **QUIET).run(X, y)
        for value in ("all", written)
    )
    assert len(written) == 11 and list(listed.fusions) == written
    pd.testing.assert_frame_equal(listed.ranking, every.ranking)
    assert listed.metadata["arguments"]["combinations"] == str(written)
    restored = load_result(listed.save(tmp_path / "fusion.joblib"))
    pd.testing.assert_frame_equal(restored.ranking, listed.ranking)


def test_features_describe_the_columns_of_the_estimator(sources, results):
    """The column of each channel is identified by its own values, not only by its position."""
    X, *_ = sources
    low = results["low"]["a", "b", "c"].model
    assert low.estimator_.x_loadings_.shape[0] == len(low.features) == 19
    raw, matrix = low.join(X), low.fused_matrix(X)
    for column, source, variable in low.features.itertuples(index=False):
        original = X[source][variable]
        np.testing.assert_array_equal(raw[column], original)
        assert np.corrcoef(matrix[column], original)[0, 1] == pytest.approx(1)
    assert low.features["variable"].dtype == float

    mid = results["mid"]["a", "b"].model
    counts = results["mid"].n_scores
    assert mid.features["column"].tolist() == [
        f"{name}:LV{k}" for name in ("a", "b") for k in range(1, counts[name] + 1)
    ]
    for source, group in mid.features.groupby("source"):
        scores = mid.source_models_[source].transform(X[source])
        assert scores.shape[1] == len(group)
        for position, column in enumerate(group["column"]):
            assert np.corrcoef(mid.fused_matrix(X)[column], scores[:, position])[0, 1] > 1 - 1e-9

    high = results["high"]["b", "c"].model
    assert high.features["column"].tolist() == ["b:prediction", "c:prediction"]
    assert high.estimator_.coef_.shape == (2,)


def test_features_after_a_step_that_changes_the_columns(sources):
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import FunctionTransformer

    X, y, *_ = sources
    trimmed = FunctionTransformer(np.diff)
    model = LowLevelFusion(preprocessing={"a": trimmed}, **QUIET).run(X, y)["a", "b"].model
    assert model.features["source"].value_counts().to_dict() == {"a": 7, "b": 6}
    assert model.features["variable"].tolist()[:7] == list(range(1, 8))
    whole = LowLevelFusion(fused_preprocessing=PCA(3), fused_per_source=False, **QUIET)
    model = whole.run(X, y)["a", "b"].model
    assert model.features["column"].tolist() == ["fused:1", "fused:2", "fused:3"]
    model = LowLevelFusion(fused_preprocessing=PCA(3), **QUIET).run(X, y)["a", "b"].model
    assert model.features["column"].tolist() == ["a:1", "a:2", "a:3", "b:1", "b:2", "b:3"]
    assert model.features["source"].tolist() == ["a"] * 3 + ["b"] * 3
    assert model.features["variable"].tolist() == [1, 2, 3] * 2
    assert model.fused_matrix(X).columns.tolist() == model.features["column"].tolist()


def test_fused_matrix_is_what_the_estimator_receives(sources, result):
    X, _, new, _ = sources
    for names in (("a", "b"), ("a", "b", "c")):
        model = result[names].model
        direct = np.ravel(model.estimator_.predict(model.fused_matrix(new).to_numpy()))
        np.testing.assert_allclose(direct, model.predict(new))


def test_models_of_the_sources_accept_the_data_of_the_user(sources, results):
    X, _, new, _ = sources
    for level, result in results.items():
        for name in X:
            expected = result.predictions.query(
                "combination == @name and set == 'pred'", local_dict={"name": name}
            )["y_pred"]
            np.testing.assert_allclose(result[name].model.predict(new[name]), expected)
            np.testing.assert_allclose(result.predict(new, name), expected)
        models = result["a", "b"].model.source_models_
        assert models == {} if level == "low" else set(models) == {"a", "b"}


@pytest.mark.parametrize("scaler", [AutoScaler(), FrobeniusScaler(), None])
@pytest.mark.parametrize("oof", [True, False])
def test_weights_reproduce_the_predictions(sources, scaler, oof):
    X, y, new, _ = sources
    fusion = HighLevelFusion(fused_preprocessing=scaler, oof=oof, **QUIET)
    result = fusion.run(X, y)
    for names in result.fusions:
        row = result.weights.loc["+".join(names)]
        columns = np.column_stack([result.predict(new, name) for name in names])
        expected = row["intercept"] + columns @ row[list(names)].to_numpy(float)
        np.testing.assert_allclose(expected, result.predict(new, names))
        assert row.drop(["intercept", *names]).isna().all()


def test_weights_exist_only_for_linear_combinations(sources, results):
    X, y, *_ = sources
    assert results["low"].weights is None and results["mid"].weights is None
    forest = HighLevelFusion(rf_model(n_estimators=5), tuner=None, **QUIET).run(X, y)
    assert forest.weights is None
    mixed = HighLevelFusion(
        fused_preprocessing=SNV(), fused_per_source=False, combinations=[("a", "b", "c")], **QUIET
    )
    assert mixed.run(X, y).weights.isna().all(axis=None)


def test_attributes_of_each_level(results):
    assert results["mid"].n_scores and results["low"].n_scores is None
    assert results["high"].n_scores is None and results["mid"].source_selection is None
    assert len(results["high"].source_selection) == 3
    assert set(results["high"].source_selection.columns) >= {
        "target", "source", "candidate", "model", "hyperparameters", "preprocessing", "selected",
        "best_params", "RMSE_cv", "R2_pred",
    }  # fmt: skip


# --------------------------------------------------------------------------------------- new data
FUSIONS = {
    "low": LowLevelFusion(preprocessing={"a": PoissonScaler(), "b": MSC()}, fused_preprocessing=FrobeniusScaler()),
    "mid": MidLevelFusion(svr_model(), preprocessing=AutoScaler(), tuner=None),
    "high": HighLevelFusion(preprocessing={"a": SNV()}),
    "high-refit": HighLevelFusion(svr_model(), rf_model(n_estimators=5), oof=False, tuner=None),
}


@pytest.mark.filterwarnings("ignore:.*had no column names")
@pytest.mark.parametrize("case", FUSIONS)
def test_new_data(sources, case):
    X, y, new, y_new = sources
    result = FUSIONS[case].set_params(**QUIET).run(X, y, new, y_new)
    model = result["a", "b"].model
    batch = model.predict(new)
    stored = result["a", "b"].predictions.query("set == 'pred'")["y_pred"]
    np.testing.assert_allclose(batch, stored)
    alone = [model.predict({n: t.iloc[[k]] for n, t in new.items()})[0] for k in range(20)]
    np.testing.assert_allclose(alone, batch)
    reverse = {name: new[name] for name in reversed(new)}
    np.testing.assert_array_equal(model.predict(reverse), batch)
    joined = model.join(new)
    assert joined.index.equals(new["a"].index) and joined.columns[0] == "a:1.0"
    np.testing.assert_allclose(model.predict(joined), batch)
    np.testing.assert_allclose(model.predict(joined.to_numpy()), batch)
    with pytest.warns(UserWarning, match=r"X\['a'\] had no column names.*calibration data") as caught:
        unnamed = model.predict({n: t.to_numpy() for n, t in new.items()})
    np.testing.assert_allclose(unnamed, batch)
    assert len(caught) == 2 and {each.filename for each in caught} == {__file__}
    np.testing.assert_allclose(result.predict(new), result.best.model.predict(new))
    figures = result["a", "b"].metrics.loc["pred"]
    assert model.evaluate(new, y_new).RMSE == pytest.approx(figures["RMSE"])
    assert model.evaluate(joined, y_new, ddof=0).RPD < figures["RPD"]


def test_wrong_new_data(sources, result):
    _, _, new, y_new = sources
    model = result["a", "b"].model
    wrong = {
        "needs the sources a, b.*no 'b'": {"a": new["a"], "c": new["c"]},
        "Unknown source 'B'.*Did you mean 'b'": {"a": new["a"], "b": new["b"], "B": new["b"]},
        r"X\['b'\].*feature names": {**new, "b": new["b"].iloc[:, ::-1]},
        r"X\['b'\].*NaN": {**new, "b": new["b"] * np.nan},
        "different numbers of samples: a has 20, b has 19": {**new, "b": new["b"][1:]},
        r"X\['a'\] and X\['b'\].*different order": {**new, "b": new["b"][::-1]},
        "dictionary with one matrix per source.*14 columns": model.join(new).iloc[:, 1:],
        "matrix with the 14 columns": np.zeros((3, 5)),
        "matrix with the 14 columns of a, b": [1, 2],
        "NaN": np.full((3, 14), np.nan),
        r"^2 problems were found\.\n  1\. X\['a'\]: .*\n  2\. X\['b'\]: .*np.reshape\(X, \(1, -1\)\)": {
            name: table.to_numpy()[0] for name, table in new.items()
        },
    }
    for message, data in wrong.items():
        with pytest.raises(ValueError, match=f"(?s){message}"):
            model.predict(data)
    with pytest.raises(TypeError, match="join requires a dictionary"):
        model.join(new["a"])
    with pytest.raises(TypeError, match="must be a dictionary"):
        result.predict(new["a"])
    with pytest.raises(ValueError, match="needs the source 'a'"):
        result.predict({"b": new["b"]}, "a")
    with pytest.raises(ValueError, match="different order"):
        model.evaluate(new, y_new[::-1])


def test_sources_outside_the_combination_are_ignored(sources, result):
    _, _, new, _ = sources
    model = result["a", "b"].model
    np.testing.assert_array_equal(
        model.predict({"a": new["a"], "b": new["b"]}), model.predict({**new, "c": None})
    )


# --------------------------------------------------------------------------------------- failures
class Fragile(RandomForestRegressor):
    """Forest that fails when a value above 900 is present, as occurs only in source ``a``."""

    def fit(self, X, y):
        if np.max(X) > 900:
            raise RuntimeError("simulated defect")
        return super().fit(X, y)


def test_failure_of_a_source_prevents_only_its_combinations(sources, monkeypatch):
    X, y, *_ = sources
    fusion = HighLevelFusion(source_models=Fragile(n_estimators=5), tuner=None, **QUIET)
    notice = (
        r"^4 models could not be trained and are absent .*\(a, a\+b, a\+c, a\+b\+c\)\. "
        r"First reason: simulated defect\."
    )
    with pytest.warns(UserWarning, match=notice) as caught:
        result = fusion.run(X, y)
    assert len(caught) == 1  # Although verbose=0: an absent model may change the conclusions.
    assert set(result.sources) == {"b", "c"} and list(result.fusions) == [("b", "c")]
    table = result.failures.set_index("combination")
    assert table["stage"].to_dict() == {
        "a": "source", "a+b": "combination", "a+c": "combination", "a+b+c": "combination",
    }  # fmt: skip
    assert table.at["a", "error"] == "RuntimeError"
    assert table["message"].str.contains("simulated defect").all()
    assert "4 model(s) failed" in repr(result)
    with pytest.raises(KeyError, match=r"a\+b could not be fitted; see failures"):
        result["a", "b"]


def test_failure_of_one_candidate_does_not_eliminate_the_source(sources):
    X, y, *_ = sources
    models = [Fragile(n_estimators=5), pls_model()]
    notice = r"^1 model could not be trained and is absent .*\(a\)\. First reason: Fragile: sim"
    with pytest.warns(UserWarning, match=notice):
        result = HighLevelFusion(source_models=models, tuner=None, **QUIET).run(X, y)
    assert len(result.fusions) == 4 and result["a"].metadata["model"] == "PLSRegression"
    assert result.failures["message"].tolist() == ["Fragile: simulated defect"]


def test_error_if_nothing_can_be_fitted(sources):
    X, y, *_ = sources
    big = {name: table * 0 + 1000 + np.arange(50)[:, None] for name, table in X.items()}
    with pytest.raises(ValueError, match="No combination could be fitted.*simulated defect"):
        HighLevelFusion(source_models=Fragile(n_estimators=5), tuner=None, **QUIET).run(big, y)


def test_too_many_scores_for_linear_regression_is_a_failure():
    """Without noise, each source needs its 4 latent variables. Training folds have 10 samples."""
    rng = np.random.RandomState(0)
    latent = rng.normal(size=(15, 4)) * [4, 3, 2, 1]
    X = {name: latent @ np.linalg.qr(rng.normal(size=(4, 4)))[0] for name in "abc"}
    with pytest.warns(UserWarning, match=r"\(a\+b\+c\)\. First reason: LinearRegression requires fewer"):
        result = MidLevelFusion(cv=3, **QUIET).run(X, latent @ [1, -1, 2, 3])
    assert result.n_scores == {"a": 4, "b": 4, "c": 4}
    assert len(result.fusions) == 3 and result.failures["combination"].tolist() == ["a+b+c"]
    assert "n_samples = 10 and n_features = 12" in result.failures["message"].item()


def test_interruption_is_never_treated_as_a_failure(sources, monkeypatch):
    X, y, *_ = sources

    def interrupted(*args, **options):
        raise KeyboardInterrupt

    monkeypatch.setattr(PLSRegression, "fit", interrupted)
    for fusion in LEVELS.values():
        with pytest.raises(KeyboardInterrupt):
            fusion(**QUIET).run(X, y)


# ------------------------------------------------------------------------------------------ files
@pytest.mark.slow
def test_saved_result_in_another_process(sources, tmp_path):
    X, y, new, y_new = sources
    joblib.dump(new, tmp_path / "new.joblib")
    expected = {}
    for case, fusion in FUSIONS.items():
        result = fusion.set_params(**QUIET).run(X, y, new, y_new)
        result.save(tmp_path / f"{case}.joblib")
        expected[case] = result.predict(new).tolist()
    code = f"""
import json, joblib, warnings
warnings.simplefilter("error")
from auto_datafusion import load_result
new = joblib.load("new.joblib")
found = {{}}
for case in {list(FUSIONS)}:
    result = load_result(case + ".joblib")
    found[case] = result.predict(new).tolist()
    assert result["b", "a"].model.features.shape[1] == 3 and len(result.ranking) == 7
print(json.dumps(found))
"""
    output = subprocess.run(
        [sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True, check=True
    )
    for case, values in json.loads(output.stdout).items():
        np.testing.assert_allclose(values, expected[case])


def test_temporary_calculations_are_released(sources, tmp_path):
    X, y, new, _ = sources
    result = MidLevelFusion(svr_model(), tuner=None, **QUIET).run(X, y)
    memory = result["a", "b"].model._stage.memory
    result.predict(new)
    assert not memory._values and not memory._open
    assert load_result(result.save(tmp_path / "r.joblib"))["a+b"].model._stage.memory._open is False


@pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning")
def test_an_interruption_preserves_the_previous_fusion(sources, results, tmp_path, failing_writes, monkeypatch):
    path = results["low"].save(tmp_path / "fusion.joblib")
    failing_writes(KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        results["high"].save(path)
    monkeypatch.undo()
    assert [file.name for file in tmp_path.iterdir()] == ["fusion.joblib"]
    np.testing.assert_array_equal(load_result(path).predict(sources[2]), results["low"].predict(sources[2]))
    with pytest.warns(UserWarning, match="fusion.joblib already existed and was replaced"):
        results["high"].save(path)
    pd.testing.assert_frame_equal(load_result(path).ranking, results["high"].ranking)


def test_content_can_be_written_as_json(result):
    content = json.loads(json.dumps(result.to_dict(), allow_nan=False))
    assert content["best_combination"] == list(result.best_combination)
    assert len(content["ranking"]) == 7 and set(content["models"]) == set(result.ranking["combination"])
    assert content["metadata"]["arguments"]["fused_preprocessing"] == "AutoScaler()"


def test_metadata_allow_the_result_to_be_reproduced(sources):
    X, y, *_ = sources
    first = HighLevelFusion(verbose=0).run(X, y)
    seed = first.metadata["random_state"]
    again = HighLevelFusion(verbose=0, random_state=seed).run(X, y)
    pd.testing.assert_frame_equal(first.ranking, again.ranking)
    data = first["a", "c"].metadata
    assert (data["level"], data["combination"], data["random_state"]) == ("high", ["a", "c"], seed)
    assert (data["n_variables"], data["n_fused_variables"]) == (13, 2)


# --------------------------------------------------------------------------------------- summary
def test_summary(sources, results):
    text = repr(results["low"])
    assert "Best fusion: a+b" in text and "below the best single source" in text
    X, y, *_ = sources
    useless = LowLevelFusion(combinations=[("a", "c")], **QUIET).run({**X, "a": X["c"] * 2, "b": X["b"]}, y)
    assert "NO FUSION WAS BETTER than the source b alone" in repr(useless)
    assert useless.ranking["improvement_pct"].iloc[-1] < 0


def test_messages(sources, caplog):
    X, y, new, y_new = sources
    HighLevelFusion(random_state=0).run(X, y, new, y_new)
    lines = [record.getMessage() for record in caplog.records]
    assert lines[0].endswith("3 sources | 50 calibration and 20 test samples | 5 folds | seed 0")
    assert lines[1].endswith("All checks passed")
    assert lines[2].endswith("4 combinations | optimizations: 3 (sources) + 0 (combinations) = 3")
    assert [line.removeprefix("[HighLevelFusion] ") for line in lines[3:8]] == [
        "Preprocessing, in order of execution",
        "  1. Each source, before its base model",
        "     a, b, c: none -> PLSRegression",
        "  2. Fused matrix, before the final model",
        "     AutoScaler() [fused_preprocessing] -> LinearRegression",
    ]
    assert lines[8].endswith("PLSRegression: optimized: n_components | fixed: scale=False")
    assert lines[9].endswith("n_components is limited by the size of the data to 8 for a; 6 for b; 5 for c")
    assert len(lines) == 10 + 3 + 4 + 1 and all(line.startswith("[HighLevelFusion]") for line in lines)
    assert re.search(r"Source 1/3 a: PLSRegression\(n_components=\d, scale=False\) \| RMSECV .* RMSEP", lines[10])
    caplog.clear()
    HighLevelFusion(verbose=0, random_state=0).run(X, y)
    assert not caplog.records
    tuner = Tuner(search=RandomSearch(2))
    LowLevelFusion(svr_model(), tuner=tuner, verbose=2, random_state=0).run(X, y)
    assert sum("[Tuner]" in record.getMessage() for record in caplog.records) >= 7 * 2
    caplog.clear()
    LowLevelFusion(svr_model(C=3), tuner=None, random_state=0).run(X, y)
    assert re.search(r"Not optimized \(tuner turned off\): SVR\(.*C=3", caplog.text)


def test_scaling_that_the_autoscaler_undoes(sources, recwarn):
    X, y, *_ = sources
    raw = PoissonScaler(center=False)
    steps = {"a": PoissonScaler(), "b": [raw, SNV()], "c": [raw, raw, AutoScaler()]}
    with pytest.warns(UserWarning, match=r"scaling of PoissonScaler \(a, c\) has no effect") as caught:
        with_poisson = LowLevelFusion(preprocessing=steps, **QUIET).run(X, y)
    assert len(caught) == 1 and caught[0].filename == __file__
    without = LowLevelFusion(preprocessing={**steps, "a": None}, **QUIET).run(X, y)
    np.testing.assert_allclose(with_poisson.ranking["RMSE_cv"], without.ranking["RMSE_cv"])
    recwarn.clear()
    LowLevelFusion(preprocessing=steps, fused_preprocessing=FrobeniusScaler(), **QUIET).run(X, y)
    MidLevelFusion(preprocessing=steps, **QUIET).run(X, y)
    assert not recwarn.list


def test_many_combinations_cause_a_warning(monkeypatch, sources):
    from auto_datafusion.fusion import base

    X, y, *_ = sources
    monkeypatch.setattr(base, "_MANY_COMBINATIONS", 3)
    with pytest.warns(UserWarning, match="4 combinations are going to be evaluated"):
        LowLevelFusion(**QUIET).run(X, y)


# --------------------------------------------------------------------------------- compare_levels
def test_compare_levels(results, sources):
    X, y, new, y_new = sources
    table = compare_levels(*results.values())
    assert len(table) == 21 and table["RMSE_cv"].is_monotonic_increasing
    for level, result in results.items():
        part = table[table["run"] == level].reset_index(drop=True)
        expected = result.ranking.drop(columns=["improvement_pct", "reference_source"]).reset_index(drop=True)
        pd.testing.assert_frame_equal(part[expected.columns], expected)
    with pytest.raises(ValueError, match="at least 2 results"):
        compare_levels(results["low"])
    with pytest.raises(TypeError, match="without a list"):
        compare_levels(list(results.values()), results["low"])
    shorter = LowLevelFusion(**QUIET).run({n: t[:40] for n, t in X.items()}, y[:40], new, y_new)
    with pytest.raises(ValueError, match=r"different samples.*pd\.Series\(y_cal, name='clay'\)"):
        compare_levels(results["mid"], shorter)
    with pytest.raises(ValueError, match="different samples"):
        compare_levels(results["mid"], LowLevelFusion(**QUIET).run(X, y))
    other = LowLevelFusion(verbose=0, random_state=1).run(X, y, new, y_new)
    with pytest.warns(UserWarning, match="different folds"):
        compare_levels(results["mid"], other)
    absolute = LowLevelFusion(tuner=Tuner(criterion="maecv"), **QUIET).run(X, y, new, y_new)
    with pytest.raises(ValueError, match="different criteria"):
        compare_levels(results["mid"], absolute)


def test_compare_levels_requires_the_same_target(sources):
    X, y, *_ = sources
    fusion = LowLevelFusion(mlr_model(), combinations=[("b", "c")], **QUIET)
    clay = fusion.run(X, y.rename("clay"))
    shorter = fusion.run({name: table[:40] for name, table in X.items()}, y[:40].rename("clay"))
    with pytest.raises(ValueError, match=r"different targets \(clay, pH\)"):
        compare_levels({"a": clay, "b": fusion.run(X, (y / 10).rename("pH"))})
    with pytest.warns(UserWarning, match="different samples") as caught:
        table = compare_levels({"all": clay, "part": shorter})
    assert len(caught) == 1 and caught[0].filename == __file__
    assert set(table["run"]) == {"all", "part"}
    with pytest.raises(ValueError, match="has no name"):
        compare_levels({"a": clay, "b": fusion.run(X, y / 10)})
    assert len(compare_levels({"a": clay, "b": fusion.run(X, y)})) == 2 * 4  # Equal values.


def test_compare_levels_requires_distinct_names(results, recwarn):
    low = results["low"]
    with pytest.raises(ValueError, match=r"2 results named 'low'.*dictionary"):
        compare_levels(low, results["mid"], low)
    assert set(compare_levels({"first": low, "second": low})["run"]) == {"first", "second"}
    with pytest.raises(TypeError, match="names of the results"):
        compare_levels({1: low, 2: low})
    with pytest.raises(TypeError, match="ModelResult"):
        compare_levels(low, low.best)
    assert not recwarn.list


# --------------------------------------------------------------------------------- identification
SAVGOL = {
    window: FunctionTransformer(savgol_filter, kw_args={"window_length": window, "polyorder": 1})
    for window in (3, 5)
}


@pytest.fixture(scope="module")
def configured(sources):
    """Fusions with a different model and different steps in each source."""
    X, y, *test = sources
    y = y.rename("clay")
    models = {
        "a": pls_model(2, preprocessing=SAVGOL[3]),
        "b": svr_model(kernel="linear", C=5, epsilon=0.2),
        "c": pls_model(1, preprocessing=[SAVGOL[5], SNV()]),
    }
    options = {"preprocessing": {"b": AutoScaler(ddof=0)}, "tuner": None, **QUIET}
    final = rf_model(n_estimators=5, max_depth=3)
    return {
        "low": LowLevelFusion(final, **options).run(X, y, *test),
        "mid": MidLevelFusion(final, **options).run(X, y, *test),
        "high": HighLevelFusion(final, models, **options).run(X, y, *test),
    }


@pytest.mark.parametrize("level", LEVELS)
def test_each_row_states_the_model_that_produced_it(configured, level, sources):
    result, new = configured[level], sources[2]
    predictions = result.predictions.query("set == 'pred'").groupby("combination")
    for _, row in result.ranking.iterrows():
        single = row["kind"] == "source"
        entry = result[row["combination"]]
        # The class stated is that of the object whose predictions are in the table.
        final = entry.model if single else entry.model.final_model_
        assert row["model"] == name_of(final)
        data = new[row["combination"]] if single else new
        rows = predictions.get_group(row["combination"])
        np.testing.assert_allclose(rows["y_pred"], entry.model.predict(data))
        assert set(rows["model"]) == {row["model"]} and set(rows["kind"]) == {row["kind"]}
        assert row["target"] == "clay" and row["level"] == ("" if single else level)
        assert (row["n_cal"], row["n_pred"], row["n_folds"], row["random_state"]) == (50, 20, 5, 0)
        names = row["combination"].split("+")
        assert row["n_variables"] == sum(new[name].shape[1] for name in names)
        if not single:
            assert row["hyperparameters"].startswith("n_estimators=5, max_depth=3")
            assert row["n_fused_variables"] == final.estimator_.n_features_in_
        assert row["optimized"] == ""


def test_configuration_of_each_source_is_stated(configured):
    ranking = configured["high"].ranking.set_index("combination")
    smooth = "savgol_filter(window_length={}, polyorder=1)"
    a, b, c = smooth.format(3), "AutoScaler(ddof=0)", f"{smooth.format(5)} -> SNV()"
    assert ranking.at["a", "source_preprocessing"] == f"a: {a}"
    assert ranking.at["a+b+c", "source_preprocessing"] == f"a: {a}; b: {b}; c: {c}"
    assert ranking.at["b+c", "source_models"] == (
        "b: SVR(kernel=linear, C=5, epsilon=0.2); c: PLSRegression(n_components=1, scale=False)"
    )
    assert ranking.at["b", "hyperparameters"] == "kernel=linear, C=5, epsilon=0.2"
    assert ranking.at["a+b", "fused_preprocessing"] == "AutoScaler()"
    assert (ranking.loc[["a", "b", "c"], ["source_models", "fused_preprocessing"]] == "").all(axis=None)
    assert ranking["oof"].dropna().all() and ranking["oof"].isna().sum() == 3
    data = configured["high"].metadata
    assert data["source_preprocessing"] == {"a": [a], "b": [b], "c": c.split(" -> ")}
    assert data["source_models"]["a"] == "PLSRegression(n_components=2, scale=False)" and data["target"] == "clay"
    assert "0x" not in str(data["arguments"]) and "savgol_filter" in str(data["arguments"])
    assert "0x" not in repr(configured["high"].best)
    text = repr(configured["high"]["a+b"])
    assert "High-level fusion: a+b | target: clay" in text
    assert f"a: PLSRegression(n_components=2, scale=False) | preprocessing: {a}" in text


def test_level_does_not_change_the_columns(configured):
    columns = [list(result.ranking) for result in configured.values()]
    assert columns[0] == columns[1] == columns[2] and len(columns[0]) == 48
    for table in ("metrics", "predictions"):
        names = ["target", "kind", "level", "combination", "model"]
        assert all(list(getattr(r, table))[:5] == names for r in configured.values())


def test_failures_are_identified(sources):
    X, y, *_ = sources
    X = {**X, "a": X["a"] * 0 + 1000 + np.arange(50)[:, None]}
    fusion = HighLevelFusion(source_models=Fragile(n_estimators=5), tuner=None, **QUIET)
    with pytest.warns(UserWarning, match="4 models could not be trained"):
        table = fusion.run(X, y.rename("clay")).failures
    names = ["target", "level", "combination", "model", "stage", "error", "message"]
    assert table.columns.tolist() == names
    assert set(table["target"]) == {"clay"} and set(table["level"]) == {"high"}
    assert table["model"].tolist() == ["Fragile", *["LinearRegression"] * 3]


# ------------------------------------------------------------------------- the idea of the fusion
@pytest.mark.parametrize("fusion", LEVELS.values())
def test_complementary_sources_are_better_together(fusion):
    gains = []
    for seed in range(5):
        data = make_multisource_regression(
            n_samples=200, sources=2, n_features=40, roles="complementary", random_state=seed
        )
        cal = {name: table[:100] for name, table in data.X.items()}
        new = {name: table[100:] for name, table in data.X.items()}
        table = fusion(**QUIET).run(cal, data.y[:100], new, data.y[100:]).ranking
        table = table.set_index("kind")["RMSE_pred"]
        gains.append(1 - table["fusion"] / table["source"].min())
    assert np.min(gains) > 0 and np.mean(gains) > 0.1


def test_noise_receives_the_smallest_weight(sources, results):
    weights = results["high"].weights.loc["a+b+c", ["a", "b", "c"]].abs()
    assert weights["c"] < 0.3 * weights[["a", "b"]].min()


def test_held_out_predictions_are_better_with_models_that_memorize():
    errors = {True: [], False: []}
    for seed in range(6):
        rng = np.random.RandomState(seed)
        latent = rng.normal(size=(200, 2))
        good = latent @ rng.normal(size=(2, 6)) + 0.3 * rng.normal(size=(200, 6))
        X = {"good": good, "noise": rng.normal(size=(200, 6))}
        y = latent.sum(axis=1) + 0.3 * rng.normal(size=200)
        models = {"good": pls_model(), "noise": svr_model(C=1000, gamma=1.0, epsilon=0.001)}
        parts = [{name: table[rows] for name, table in X.items()} for rows in (slice(60), slice(60, None))]
        for oof in errors:
            fusion = HighLevelFusion(mlr_model(), models, oof=oof, tuner=None, **QUIET)
            table = fusion.run(parts[0], y[:60], parts[1], y[60:])
            errors[oof].append(table.best.metrics.at["pred", "RMSE"])
    assert np.mean(errors[True]) < 0.7 * np.mean(errors[False])
