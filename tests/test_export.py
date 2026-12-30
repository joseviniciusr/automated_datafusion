"""Joined tables: identification of the rows, comparable samples and files."""

import os
import warnings

import numpy as np
import pandas as pd
import pytest

from auto_datafusion import (
    HighLevelFusion, LowLevelFusion, MidLevelFusion, fit_report, gather_results, load_result,
)
from factories import pls_model, rf_model

QUIET = {"random_state": 0, "verbose": 0}
KEY = ["run", "target", "kind", "level", "combination", "model"]


@pytest.fixture(scope="module")
def named(sources):
    """Data with a named target, which contains an accent."""
    X, y, new, y_new = sources
    return X, y.rename("argila (não)"), new, y_new


@pytest.fixture(scope="module")
def runs(named):
    """Three levels, a second target, high level without held-out predictions and single models."""
    X, y, new, y_new = named
    other = (y**2).rename("pH")
    single = {"random_state": 0, "source": "a"}
    return {
        "low": LowLevelFusion(**QUIET).run(*named),
        "mid": MidLevelFusion(**QUIET).run(*named),
        "high": HighLevelFusion(**QUIET).run(*named),
        "high, no oof": HighLevelFusion(oof=False, **QUIET).run(*named),
        "low, pH": LowLevelFusion(**QUIET).run(X, other),
        "pls": fit_report(pls_model(2), X["a"], y, new["a"], y_new, **single),
        "forest": fit_report(rf_model(n_estimators=5), X["a"][:40], y[:40], **single),
    }


@pytest.fixture(scope="module")
def tables(runs):
    """All results joined."""
    return gather_results(runs)


# ----------------------------------------------------------------------------------- content
def test_tables_contain_exactly_the_results(runs, tables):
    assert len(tables.ranking) == 5 * 7 + 2
    for run, result in runs.items():
        rows = tables.ranking[tables.ranking["run"] == run]
        predictions = tables.predictions[tables.predictions["run"] == run]
        expected = result.predictions.reset_index(drop=True)
        found = predictions[expected.columns].reset_index(drop=True)
        pd.testing.assert_frame_equal(found, expected, check_dtype=False)
        if run in ("pls", "forest"):
            assert rows["rank"].isna().all() and rows["reference_source"].item() == ""
            assert rows["RMSE_cv"].item() == result.metrics.at["cv", "RMSE"]
            assert rows["combination"].item() == "a" and rows["kind"].item() == "source"
        else:
            expected = result.ranking.reset_index()
            found = rows[expected.columns].reset_index(drop=True)
            pd.testing.assert_frame_equal(found, expected, check_dtype=False)


def test_every_row_is_identified(tables):
    assert not tables.ranking.duplicated(KEY).any()
    assert not tables.predictions.duplicated([*KEY, "set", "sample"]).any()
    models = set(tables.ranking[KEY].itertuples(index=False, name=None))
    assert set(tables.predictions[KEY].itertuples(index=False, name=None)) == models
    assert tables.ranking[KEY].notna().all(axis=None)


def test_order_of_the_columns(tables):
    names = tables.ranking.columns.tolist()
    assert names[:7] == ["run", "rank", *KEY[1:5], "n_sources"] and len(names) == 51
    assert names[-27] == "RMSE_cv" and names[-18] == "RMSE_pred" and names[-9] == "RMSE_cal"
    first = ["run", *KEY[1:], "sample", "position", "set", "fold", "y_true", "y_pred", "residual"]
    assert tables.predictions.columns.tolist() == first


def test_order_does_not_depend_on_the_first_result(runs, tables):
    reversed_tables = gather_results(dict(reversed(runs.items())))
    assert reversed_tables.ranking.columns.tolist() == tables.ranking.columns.tolist()


def test_figures_can_be_recalculated_from_the_predictions(tables):
    ranking = tables.ranking.set_index(KEY)
    for (*key, name), rows in tables.predictions.groupby([*KEY, "set"]):
        error = np.sqrt((rows["residual"] ** 2).mean())
        assert ranking.at[tuple(key), f"RMSE_{name}"] == pytest.approx(error)


def test_held_out_predictions_are_stated(tables):
    fused = tables.ranking.query("kind == 'fusion'").groupby("run")["oof"]
    assert fused.first()["high"] and not fused.first()["high, no oof"]
    assert fused.apply(lambda column: column.isna().all())["low"]


# ------------------------------------------------------------------------------- sample_set
def test_number_of_the_samples(named, tables):
    numbers = tables.ranking.groupby("run")["sample_set"].unique().map(list).to_dict()
    assert numbers == {
        "low": [1], "mid": [1], "high": [1], "high, no oof": [1], "low, pH": [1], "pls": [1],
        "forest": [2],
    }  # fmt: skip
    X, y, *_ = named
    order = np.random.RandomState(0).permutation(50)
    model = pls_model(2)
    parts = {
        "all": fit_report(model, X["a"], y, random_state=0),
        "shuffled": fit_report(model, X["a"].iloc[order], y.iloc[order], random_state=0),
        "other values": fit_report(model, X["a"], y + 1, random_state=0),
        "fewer": fit_report(model, X["a"][1:], y[1:], random_state=0),
        "all again": fit_report(model, X["b"], y, random_state=1),
    }
    assert gather_results(parts).ranking["sample_set"].tolist() == [1, 1, 2, 3, 1]


# ---------------------------------------------------------------------------------- names
def test_default_names(runs, tables):
    joined = gather_results(runs["low"], runs["high"], runs["low, pH"], runs["pls"], runs["forest"])
    assert joined.ranking["run"].unique().tolist() == ["low", "high", "individual"]
    assert len(joined.ranking) == 23


def test_indistinguishable_results_are_refused(runs, named, readable):
    X, y, *_ = named
    three = fit_report(pls_model(3), X["a"], y, random_state=0, source="a")
    for pair in ((runs["high"], runs["high, no oof"]), (runs["pls"], three)):
        with pytest.raises(ValueError, match=r"could not be distinguished.*dictionary") as error:
            gather_results(*pair)
        readable(error.value)
        assert len(gather_results({"first": pair[0], "second": pair[1]}).ranking) in (14, 2)
    unnamed = [LowLevelFusion(**QUIET).run(X, y.rename(None) * factor) for factor in (1, 2)]
    with pytest.raises(ValueError, match="target without a name.*name='clay'"):
        gather_results(*unnamed)


def test_mistakes_are_explained(runs, readable):
    cases = [
        ((), ValueError, "at least 1 result"),
        (([runs["low"]],), TypeError, "got list.*without a list"),
        ((runs["low"].ranking,), TypeError, "got DataFrame"),
        (({"": runs["low"]},), TypeError, "non-empty texts"),
        (({1: runs["low"]},), TypeError, "non-empty texts"),
    ]
    for arguments, error, message in cases:
        with pytest.raises(error, match=message) as caught:
            gather_results(*arguments)
        readable(caught.value)


def test_results_are_not_modified(runs):
    before = runs["low"].ranking.copy(), runs["pls"].predictions.copy()
    tables = gather_results(runs["low"], runs["pls"])
    tables.ranking.loc[:, "model"] = "x"
    tables.predictions.loc[:, "y_pred"] = 0.0
    pd.testing.assert_frame_equal(runs["low"].ranking, before[0])
    pd.testing.assert_frame_equal(runs["pls"].predictions, before[1])


def test_no_warnings(runs, recwarn, tmp_path):
    gather_results(runs).to_csv(tmp_path)
    assert not recwarn.list


# ---------------------------------------------------------------------------------- files
@pytest.mark.parametrize("sep, decimal", [(",", "."), (";", ",")])
def test_files_contain_the_same_values(tables, tmp_path, sep, decimal):
    folder = tables.to_csv(tmp_path / "new" / "folder", sep=sep, decimal=decimal)
    assert sorted(path.name for path in folder.iterdir()) == ["predictions.csv", "ranking.csv"]
    for name, table in (("ranking", tables.ranking), ("predictions", tables.predictions)):
        content = (folder / f"{name}.csv").read_bytes()
        assert content.startswith(b"\xef\xbb\xbf") and "argila (não)".encode() in content
        read = pd.read_csv(
            folder / f"{name}.csv", sep=sep, decimal=decimal, encoding="utf-8-sig",
            float_precision="round_trip",
        )  # fmt: skip
        assert read.columns.tolist() == table.columns.tolist() and len(read) == len(table)
        for column in table:
            expected = table[column]
            if pd.api.types.is_float_dtype(expected):
                np.testing.assert_array_equal(read[column], expected.astype(float), err_msg=column)
            else:
                found = read[column].astype(object).where(read[column].notna(), "")
                expected = expected.astype(object).where(expected.notna(), "")
                assert [_text(v) for v in found] == [_text(v) for v in expected], column


def _text(value):
    """Return the text of a value; columns with empty cells are read as real numbers."""
    return str(int(value)) if isinstance(value, float) and value.is_integer() else str(value)


def test_existing_files_are_protected(tables, tmp_path):
    (tmp_path / "predictions.csv").write_text("mine")
    with pytest.raises(FileExistsError, match="predictions.csv.*overwrite=True"):
        tables.to_csv(tmp_path)
    assert [path.name for path in tmp_path.iterdir()] == ["predictions.csv"]
    assert (tmp_path / "predictions.csv").read_text() == "mine"
    tables.to_csv(tmp_path, overwrite=True)
    assert len(pd.read_csv(tmp_path / "predictions.csv")) == len(tables.predictions)


def test_nothing_changes_if_a_file_is_locked(tables, tmp_path, monkeypatch):
    tables.to_csv(tmp_path)
    for path in tmp_path.iterdir():
        path.write_text("mine")
    original = type(tmp_path).open

    def locked(self, *args, **options):
        if self.name == "predictions.csv":
            raise PermissionError("in use")
        return original(self, *args, **options)

    monkeypatch.setattr(type(tmp_path), "open", locked)
    with pytest.raises(PermissionError, match="Excel.*No file was changed"):
        tables.to_csv(tmp_path, overwrite=True)
    assert (tmp_path / "ranking.csv").read_bytes() == b"mine"


@pytest.fixture
def previous(tables, tmp_path):
    """Folder in which both files exist, with a content of the user."""
    tables.to_csv(tmp_path)
    for path in tmp_path.iterdir():
        path.write_text("mine")
    return tmp_path


def _contents(folder):
    """Return the beginning of each file."""
    return {path.name: path.read_text(encoding="utf-8-sig")[:4] for path in folder.iterdir()}


def test_a_failure_in_the_second_file_preserves_both(tables, previous, monkeypatch):
    original = pd.DataFrame.to_csv

    def failing(self, path, **options):
        original(self, path, **options)
        if "predictions" in str(path):
            raise OSError(28, "No space left on device")

    monkeypatch.setattr(pd.DataFrame, "to_csv", failing)
    with pytest.raises(OSError, match="No space left"):
        tables.to_csv(previous, overwrite=True)
    assert _contents(previous) == {"ranking.csv": "mine", "predictions.csv": "mine"}


def test_a_file_already_replaced_is_stated(tables, previous, monkeypatch, readable):
    original = os.replace

    def refused(source, destination):
        if "predictions" in str(destination):
            raise PermissionError(13, "Access is denied")
        original(source, destination)

    monkeypatch.setattr(os, "replace", refused)
    with pytest.raises(PermissionError, match="predictions.csv cannot.*ranking.csv had already been") as caught:
        tables.to_csv(previous, overwrite=True)
    assert "No file was changed" not in str(caught.value)
    readable(caught.value)
    assert _contents(previous) == {"ranking.csv": "run,", "predictions.csv": "mine"}


def test_requested_replacement_causes_no_warning(tables, previous):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        tables.to_csv(previous, overwrite=True)
    assert _contents(previous) == {"ranking.csv": "run,", "predictions.csv": "run,"}


def test_invalid_destinations_and_separators(tables, tmp_path):
    for options in ({"decimal": ","}, {"sep": ";;"}, {"sep": ";", "decimal": "x"}, {"sep": None}):
        with pytest.raises(ValueError, match="sep=';' and decimal=','"):
            tables.to_csv(tmp_path / "out", **options)
    with pytest.raises(ValueError, match="name of a folder"):
        tables.to_csv(tmp_path / "ranking.csv")
    assert not list(tmp_path.iterdir())


def test_reopened_results_give_the_same_tables(runs, tables, tmp_path):
    opened = {
        name: load_result(result.save(tmp_path / f"{number}.joblib"))
        for number, (name, result) in enumerate(runs.items())
    }
    again = gather_results(opened)
    pd.testing.assert_frame_equal(again.ranking, tables.ranking)
    pd.testing.assert_frame_equal(again.predictions, tables.predictions)


# -------------------------------------------------------------------------------- summary
def test_summary(runs, tables):
    text = repr(tables)
    assert "7 results | 37 models" in text and "Targets: argila (não), pH" in text
    line = next(line for line in text.splitlines() if line.lstrip().startswith("mid "))
    best = runs["mid"].best
    assert "+".join(runs["mid"].best_combination) in line and "LinearRegression" in line
    assert f"{best.metrics.at['cv', 'RMSE']:.4g}" in line


def test_failed_models_are_counted():
    """Without noise, each source needs 4 latent variables: 12 scores for folds of 10 samples."""
    rng = np.random.RandomState(0)
    latent = rng.normal(size=(15, 4)) * [4, 3, 2, 1]
    X = {name: latent @ np.linalg.qr(rng.normal(size=(4, 4)))[0] for name in "abc"}
    with pytest.warns(UserWarning, match="could not be trained"):
        result = MidLevelFusion(cv=3, **QUIET).run(X, latent @ [1, -1, 2, 3])
    row = repr(gather_results(result)).splitlines()[-1].split()
    assert int(row[-1]) == len(result.failures) == 1
    assert "(y without a name)" in repr(gather_results(result))
