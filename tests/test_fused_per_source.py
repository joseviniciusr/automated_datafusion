"""``fused_per_source``: the steps of the fused matrix in each source, or in all columns together."""

import copy
import inspect
import re

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.base import clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import SVR

from auto_datafusion import (
    MSC, SNV, AutoScaler, FrobeniusScaler, HighLevelFusion, LowLevelFusion, MeanCenter, MidLevelFusion,
    MinMaxScaler, ParetoScaler, PLSExtractor, PoissonScaler, Regressor, SavitzkyGolay, Tuner, fit_report,
    gather_results, load_result,
)
from auto_datafusion.fusion._stages import PerSource, apply_per_source

QUIET = {"random_state": 0, "verbose": 0}
FIXED = {**QUIET, "tuner": None}
LEVELS = [LowLevelFusion, MidLevelFusion, HighLevelFusion]
NAMES = ("a", "b", "c")
PLS = PLSRegression(3, scale=False)
TWO = PLSRegression(2, scale=False)
SVM = SVR(C=10, epsilon=0.2)


def running_sum(X):
    """Function given by the user, which combines the columns."""
    return np.cumsum(np.asarray(X), axis=1)


# ------------------------------------------------------------------- calculations without the package
def frobenius(train, y, other):
    """Give a total variance of 1 to a matrix."""
    scale = np.sqrt(train.var(axis=0, ddof=1).sum())
    return [part / scale - (train / scale).mean(axis=0) for part in (train, other)]


def snv(train, y, other):
    """Standardize each row."""
    return [(part - part.mean(1, keepdims=True)) / part.std(1, ddof=1, keepdims=True) for part in (train, other)]


def components(train, y, other):
    """Project the data onto two principal components."""
    model = PCA(2).fit(train)
    return [model.transform(train), model.transform(other)]


def best_column(train, y, other):
    """Keep the column with the largest correlation with the target."""
    chosen = np.argmax([abs(np.corrcoef(column, y)[0, 1]) for column in train.T])
    return [train[:, [chosen]], other[:, [chosen]]]


def both(train, y, other):
    """Calculate two components and then equalize them."""
    train, other = components(train, y, other)
    return frobenius(train, y, other)


def summed(train, y, other):
    """Add the columns."""
    return [np.cumsum(part, axis=1) for part in (train, other)]


STEPS = {
    "frobenius": (FrobeniusScaler(), frobenius),
    "snv": (SNV(), snv),
    "pca": (PCA(2), components),
    "selection": (SelectKBest(f_regression, k=1), best_column),
    "pca-frobenius": ([PCA(2), FrobeniusScaler()], both),
    "function": (FunctionTransformer(running_sum), summed),
}


def fuse(blocks, y, others, calculate, per_source):
    """Prepare the fused matrix of the training samples and of the others."""
    groups = list(zip(blocks, others)) if per_source else [(np.hstack(blocks), np.hstack(others))]
    pairs = [calculate(train, y, other) for train, other in groups]
    return [np.hstack([pair[k] for pair in pairs]) for k in (0, 1)]


def delivered(level, X, y, others):
    """Return what each source delivers, learned from ``X`` and applied to ``others``."""
    if level == "low":
        return X, others
    models = [PLSRegression(3, scale=False).fit(block, y) for block in X]
    if level == "mid":
        return [m.transform(b) for m, b in zip(models, X)], [m.transform(b) for m, b in zip(models, others)]
    return tuple([m.predict(b).reshape(-1, 1) for m, b in zip(models, part)] for part in (X, others))


FINAL = {"low": PLSRegression(2, scale=False), "mid": LinearRegression(), "high": SVM}


@pytest.mark.parametrize("per_source", [True, False])
@pytest.mark.parametrize("step", STEPS)
@pytest.mark.parametrize("level", ["low", "mid", "high"])
def test_equals_the_manual_calculation(sources, level, step, per_source):
    X, y, new, _ = sources
    if level == "high" and per_source and step != "frobenius":
        pytest.skip("each source has a single column")
    given, calculate = STEPS[step]
    final = FINAL[level]
    if (level, step) == ("low", "selection"):  # One column is not enough for the PLS.
        final = LinearRegression()
    options = {"fused_preprocessing": given, "fused_per_source": per_source, **FIXED}
    fusion = {
        "low": lambda: LowLevelFusion(final, **options),
        "mid": lambda: MidLevelFusion(final, PLSExtractor(3), **options),
        "high": lambda: HighLevelFusion(final, PLS, oof=False, **options),
    }[level]()
    result = fusion.run(X, y, new)[NAMES]
    blocks, others = ([part[name].to_numpy() for name in NAMES] for part in (X, new))
    target = y.to_numpy()

    def predict(train, train_y, other):
        """Repeat the whole fusion with some samples."""
        matrices = fuse(*(lambda d: (d[0], train_y, d[1]))(delivered(level, train, train_y, other)),
                        calculate, per_source)
        return clone(final).fit(matrices[0], train_y).predict(matrices[1]).ravel()

    held_out = np.empty(len(target))
    for train, test in KFold(5, shuffle=True, random_state=0).split(target):
        held_out[test] = predict([b[train] for b in blocks], target[train], [b[test] for b in blocks])
    table = result.predictions
    assert_allclose(table.loc[table["set"] == "cv", "y_pred"], held_out, rtol=1e-6)
    assert_allclose(table.loc[table["set"] == "pred", "y_pred"], predict(blocks, target, others), rtol=1e-6)


@pytest.mark.parametrize("per_source", [True, False])
def test_held_out_predictions_are_fused_in_the_same_way(sources, per_source):
    """At the high level with ``oof=True``, the steps receive held-out predictions."""
    X, y, new, _ = sources
    step = FrobeniusScaler() if per_source else SNV()
    calculate = frobenius if per_source else snv
    options = {"fused_preprocessing": step, "fused_per_source": per_source, "combinations": [NAMES], **FIXED}
    result = HighLevelFusion(SVM, PLS, **options).run(X, y, new)
    columns, others = (
        [result[name].predictions.query("set == @kind")["y_pred"].to_numpy()[:, None] for name in NAMES]
        for kind in ("cv", "pred")
    )
    matrices = fuse(columns, y.to_numpy(), others, calculate, per_source)
    expected = clone(SVM).fit(matrices[0], y).predict(matrices[1])
    assert_allclose(result[NAMES].predictions.query("set == 'pred'")["y_pred"], expected)


# -------------------------------------------------------------------------------- relations between the modes
SAME = [AutoScaler(), ParetoScaler(), MeanCenter(), PoissonScaler(), [MinMaxScaler(), MeanCenter()], None]


@pytest.mark.parametrize("fusion", LEVELS)
@pytest.mark.parametrize("steps", SAME, ids=str)
def test_steps_that_treat_each_column_give_the_same_result(sources, fusion, steps):
    X, y, new, _ = sources
    if fusion is MidLevelFusion and isinstance(steps, PoissonScaler):
        pytest.skip("scores have negative values")
    results = [
        fusion(fused_preprocessing=steps, fused_per_source=mode, **QUIET).run(X, y, new) for mode in (True, False)
    ]
    for one, other in zip(results[0].fusions.values(), results[1].fusions.values(), strict=True):
        assert_array_equal(one.predictions["y_pred"], other.predictions["y_pred"])
        assert not any(isinstance(s, PerSource) for s in one.model.fused_preprocessing_.steps_) if steps else True


def test_only_the_exact_steps_of_the_package_are_joined():
    """A class derived from a step of the package may do anything with the columns."""

    class Unusual(MeanCenter):
        """Step of the user."""

    for step in (Unusual(), FrobeniusScaler(), SNV(), PCA(1)):
        (prepared,) = apply_per_source([AutoScaler(), step], ("a", "b"), (2, 3), True)
        assert isinstance(prepared, PerSource) and len(prepared.written_steps) == 2
        assert apply_per_source([step], ("a", "b"), (2, 3), False) == [step]
    assert apply_per_source(None, ("a", "b"), (2, 3), True) == []


@pytest.mark.parametrize(
    "steps",
    [SNV(), MSC(), FrobeniusScaler(), PCA(3), [SavitzkyGolay(5, 2, 1), AutoScaler()], FunctionTransformer(running_sum)],
    ids=str,
)
def test_low_level_equals_the_same_steps_in_preprocessing(sources, steps):
    X, y, new, _ = sources
    fused = LowLevelFusion(fused_preprocessing=steps, **QUIET).run(X, y, new)
    before = LowLevelFusion(preprocessing=steps, fused_preprocessing=None, **QUIET).run(X, y, new)
    assert_allclose(fused.predictions["y_pred"], before.predictions["y_pred"])


def test_no_window_contains_channels_of_two_sources(sources):
    """The value of one source never appears in the columns of another."""
    X, y, *_ = sources
    changed = {**X, "b": X["b"] * 7 + 3}
    affected = {}
    for mode in (True, False):
        fusion = LowLevelFusion(PLS, fused_preprocessing=SavitzkyGolay(5, 2), fused_per_source=mode, **FIXED)
        matrices = [fusion.run(data, y)["a", "b"].model.fused_matrix(data) for data in (X, changed)]
        before, after = ([matrix[name] for name in matrix if name.startswith("a:")] for matrix in matrices)
        affected[mode] = [k for k, pair in enumerate(zip(before, after, strict=True)) if not np.allclose(*pair)]
    assert affected[True] == [] and len(affected[False]) == 2  # Half of the window.


def test_steps_for_each_source_followed_by_steps_for_all_columns(sources):
    """Both ways of joining the two are described in the documentation."""
    X, y, new, _ = sources
    options = {"combinations": [NAMES], **FIXED}
    low = LowLevelFusion(
        LinearRegression(), FrobeniusScaler(), PCA(4), fused_per_source=False, **options
    ).run(X, y, new)[NAMES]
    pipeline = LowLevelFusion(
        make_pipeline(PCA(4), LinearRegression()), fused_preprocessing=FrobeniusScaler(), **options
    ).run(X, y, new)[NAMES]
    assert_allclose(low.predictions["y_pred"], pipeline.predictions["y_pred"])
    matrices = fuse([X[n].to_numpy() for n in NAMES], None, [new[n].to_numpy() for n in NAMES], frobenius, True)
    model = PCA(4).fit(matrices[0])
    expected = LinearRegression().fit(model.transform(matrices[0]), y).predict(model.transform(matrices[1]))
    assert_allclose(low.predictions.query("set == 'pred'")["y_pred"], expected)


@pytest.mark.parametrize("per_source", [True, False])
@pytest.mark.parametrize("fusion", LEVELS)
def test_prediction_of_a_sample_does_not_depend_on_the_others(sources, fusion, per_source):
    X, y, new, _ = sources
    step = MSC() if fusion is not HighLevelFusion or not per_source else FrobeniusScaler()
    extractor = {"extractor": PLSExtractor(3)} if fusion is MidLevelFusion else {}
    options = {"fused_preprocessing": step, "fused_per_source": per_source, "combinations": [NAMES]}
    if fusion is MidLevelFusion:
        options["fused_preprocessing"] = SNV()
    model = fusion(**extractor, **options, **QUIET).run(X, y)[NAMES].model
    together = model.predict(new)
    alone = [model.predict({name: table.iloc[[k]] for name, table in new.items()})[0] for k in range(5)]
    assert_allclose(alone, together[:5])


# ------------------------------------------------------------------------------------------- signature
BEFORE = {
    LowLevelFusion: "model preprocessing fused_preprocessing tuner combinations cv random_state n_jobs verbose",
    MidLevelFusion: "model extractor preprocessing fused_preprocessing tuner combinations cv random_state n_jobs "
    "verbose",
    HighLevelFusion: "model source_models preprocessing fused_preprocessing oof tuner combinations cv random_state "
    "n_jobs verbose",
}


@pytest.mark.parametrize("fusion", LEVELS)
def test_no_argument_changed_its_position(fusion):
    """Calls without the names of the arguments, written before this one existed, keep their meaning."""
    parameters = list(inspect.signature(fusion).parameters.values())
    positional = [p.name for p in parameters if p.kind is p.POSITIONAL_OR_KEYWORD]
    assert positional == BEFORE[fusion].split()
    assert [(p.name, p.default) for p in parameters if p.kind is p.KEYWORD_ONLY] == [("fused_per_source", True)]
    with pytest.raises(TypeError, match="positional arguments"):
        fusion(*[None] * len(positional), False)


@pytest.mark.parametrize("fusion", LEVELS)
def test_methods_of_scikit_learn_know_the_argument(fusion):
    changed = fusion(fused_per_source=False)
    assert fusion().fused_per_source is True and changed.get_params()["fused_per_source"] is False
    assert clone(changed).fused_per_source is False and "fused_per_source=False" in repr(changed)
    assert changed.set_params(fused_per_source=True).fused_per_source is True


# -------------------------------------------------------------------------------------- mistakes and warnings
@pytest.mark.parametrize("fusion", LEVELS)
@pytest.mark.parametrize("value", [None, "yes", 1, [True], np.array([True, False]), {"a": True}], ids=str)
def test_values_that_are_not_boolean_are_refused(sources, fusion, value, fits):
    X, y, *_ = sources
    with pytest.raises(TypeError, match=r"fused_per_source must be True .* or False .*, got "):
        fusion(fused_per_source=value, **QUIET).run(X, y)
    with pytest.raises(ValueError, match="(?s)2 problems.*cv.*fused_per_source|2 problems.*fused_per_source.*cv"):
        fusion(fused_per_source=value, cv=1, **QUIET).run(X, y)
    assert not fits


def test_boolean_of_numpy_is_accepted(sources):
    X, y, *_ = sources
    result = LowLevelFusion(PLS, fused_per_source=np.bool_(False), **FIXED).run(X, y)
    assert result.metadata["fused_per_source"] is False and result.best.metadata["fused_per_source"] is False


HINT = "To apply the steps to all columns together, use fused_per_source=False."


def failure(action, readable):
    """Return the message of an error, which must be understandable to the user."""
    with pytest.raises((ValueError, TypeError)) as error:
        action()
    readable(str(error.value))
    return str(error.value)


def test_steps_that_do_not_fit_in_one_source_are_refused(sources, readable, fits):
    X, y, *_ = sources
    text = failure(lambda: HighLevelFusion(fused_preprocessing=SNV(), **QUIET).run(X, y), readable)
    assert text.startswith("combination a+b (and 3 more): source 'a', with 1 of the 2 columns: Preprocessing failed")
    assert "SNV (step 1 of 1)" in text and text.endswith(f"got n_features = 1. {HINT}")
    steps = [AutoScaler(), PCA(2)]
    text = failure(lambda: HighLevelFusion(fused_preprocessing=steps, **QUIET).run(X, y), readable)
    assert "PCA (step 2 of 2)" in text and text.endswith(f". {HINT}") and ".." not in text
    fusion = MidLevelFusion(extractor=PLSExtractor(2), fused_preprocessing=SavitzkyGolay(3, 1), **QUIET)
    assert "source 'a', with 2 of the 4 columns" in (text := failure(lambda: fusion.run(X, y), readable))
    assert text.endswith(HINT)
    assert not fits


def test_the_other_mode_is_suggested_only_if_it_works(sources, readable):
    X, y, *_ = sources
    calls = [
        HighLevelFusion(fused_preprocessing=SavitzkyGolay(5, 2), **QUIET),
        MidLevelFusion(fused_preprocessing=[SNV(), MeanCenter(), PoissonScaler()], **QUIET),
        HighLevelFusion(fused_preprocessing=PCA(7), **QUIET),
    ]
    for fusion in calls:
        text = failure(lambda fusion=fusion: fusion.run(X, y), readable)
        assert "source 'a'" in text and "fused_per_source" not in text


def test_the_steps_that_work_with_all_columns_are_accepted(sources):
    X, y, *_ = sources
    for step in (SNV(), PCA(2), SavitzkyGolay(3, 1)):
        fusion = HighLevelFusion(fused_preprocessing=step, fused_per_source=False, combinations=[NAMES], **QUIET)
        assert len(fusion.run(X, y).failures) == 0


def test_a_problem_in_new_data_is_located(sources):
    X, y, new, _ = sources
    model = LowLevelFusion(PLS, fused_preprocessing=SNV(), **FIXED).run(X, y)[NAMES].model
    flat = {**new, "b": new["b"] * 0 + 1}
    with pytest.raises(ValueError, match=r"source 'b': Preprocessing failed at SNV .*positions 0, 1") as error:
        model.predict(flat)
    assert "source 'a'" not in str(error.value) and "fused_per_source" not in str(error.value)


SCALE = "FrobeniusScaler with fused_per_source=False divides all sources by the same number"


@pytest.mark.parametrize("fusion", LEVELS)
def test_a_scale_shared_by_all_sources_is_explained(sources, fusion, recwarn):
    X, y, *_ = sources

    def warned(**options):
        """Tell whether the warning is issued."""
        recwarn.clear()
        fusion(**{**QUIET, **options}).run(X, y)
        texts = [str(item.message) for item in recwarn if SCALE in str(item.message)]
        assert len(texts) <= 1 and all("use fused_per_source=True" in text for text in texts)
        return bool(texts)

    whole = {"fused_per_source": False}
    assert warned(fused_preprocessing=FrobeniusScaler(), **whole)
    assert warned(fused_preprocessing=[AutoScaler(), FrobeniusScaler(), MeanCenter()], **whole)
    assert not warned(fused_preprocessing=FrobeniusScaler())
    assert not warned(fused_preprocessing=AutoScaler(), **whole)
    # The columns are autoscaled afterwards, so that no scale matters.
    assert not warned(fused_preprocessing=[FrobeniusScaler(), AutoScaler()], **whole)
    assert not warned(fused_preprocessing=FrobeniusScaler(), model=PLSRegression(1), tuner=None, **whole)


# ------------------------------------------------------------------------------------------------ messages
def printed(caplog, fusion, X, y):
    """Return the line about the steps of the fused matrix and the notes that follow it."""
    caplog.clear()
    fusion.run(X, y)
    lines = [re.sub(r"^\[\w+\] ", "", record.getMessage()) for record in caplog.records]
    start = next(k for k, line in enumerate(lines) if line.startswith("  2. Fused matrix"))
    notes = []
    if lines[start + 2] == "  Notes":
        for line in lines[start + 3 :]:
            if not line.startswith("     "):
                break
            notes.append(line.strip())
    return lines[start + 1].strip(), notes


def test_the_mode_is_stated_only_where_it_matters(sources, caplog):
    X, y, *_ = sources
    where = "[fused_preprocessing]"
    expected = {
        (AutoScaler(), True): f"AutoScaler() {where}",
        (AutoScaler(), False): f"AutoScaler() {where}",
        (FrobeniusScaler(), True): f"FrobeniusScaler() (each source separately) {where}",
        (FrobeniusScaler(), False): f"FrobeniusScaler() (all columns together) {where}",
        (PCA(2), True): f"PCA(n_components=2) (each source separately) {where}",
        (PCA(2), False): f"PCA(n_components=2) (all columns together) {where}",
        (None, False): "none",
    }
    for (step, mode), text in expected.items():
        fusion = LowLevelFusion(TWO, fused_preprocessing=step, fused_per_source=mode, tuner=None, random_state=0)
        assert printed(caplog, fusion, X, y) == (f"{text} -> PLSRegression", [])


def test_an_individual_model_has_no_mode(small, caplog):
    fit_report(Tuner(Regressor(PLS, [SNV(), FrobeniusScaler()]), random_state=0), *small)
    text = "\n".join(record.getMessage() for record in caplog.records)
    assert "SNV() -> FrobeniusScaler() -> PLSRegression" in text and "separately" not in text


@pytest.mark.parametrize("fusion", [LowLevelFusion, MidLevelFusion])
def test_notes_describe_the_steps_as_they_are_executed(sources, caplog, fusion):
    """A step that changes the columns does not confuse the sources of those that follow it."""
    X, y, *_ = sources
    options = {"tuner": None, "random_state": 0}
    options |= {"extractor": PLSExtractor(3)} if fusion is MidLevelFusion else {"model": TWO}
    useless = "fused matrix: FrobeniusScaler() has no effect, because of the steps that follow it"
    for mode in (True, False):
        steps = [PCA(2), FrobeniusScaler(), AutoScaler()]
        call = fusion(fused_preprocessing=steps, fused_per_source=mode, **options)
        assert printed(caplog, call, X, y)[1] == [useless]
    steps = [PCA(2), FrobeniusScaler()]
    assert printed(caplog, fusion(fused_preprocessing=steps, **options), X, y)[1] == []
    steps = [SNV(), SNV()]
    (note,) = printed(caplog, fusion(fused_preprocessing=steps, **options), X, y)[1]
    assert note == "fused matrix: SNV() is executed twice, and only the first time changes the data"


# -------------------------------------------------------------------------------------- results and files
@pytest.mark.parametrize("fusion", LEVELS)
@pytest.mark.parametrize("mode", [True, False])
def test_results_register_the_mode(sources, fusion, mode, tmp_path):
    X, y, *_ = sources
    result = fusion(fused_preprocessing=FrobeniusScaler(), fused_per_source=mode, **QUIET).run(X, y)
    assert result.metadata["fused_per_source"] is mode
    assert result.metadata["arguments"]["fused_per_source"] == str(mode)
    table = result.ranking
    assert table.columns[table.columns.get_loc("fused_preprocessing") + 1] == "fused_per_source"
    assert (table.loc[table["kind"] == "fusion", "fused_per_source"] == mode).all()
    assert table.loc[table["kind"] == "source", "fused_per_source"].isna().all()
    assert (table.loc[table["kind"] == "fusion", "fused_preprocessing"] == "FrobeniusScaler()").all()
    text = "FrobeniusScaler()" + " (all columns together)" * (not mode)
    assert re.search(re.escape(f"fused preprocessing: {text}") + "$", repr(result), re.MULTILINE)
    assert re.search(re.escape(f"preprocessing: {text}") + "$", repr(result.best), re.MULTILINE)
    result.save(tmp_path / "fusion.joblib")
    loaded = load_result(tmp_path / "fusion.joblib")
    assert_array_equal(loaded.predict(X), result.predict(X))
    assert loaded.metadata["fused_per_source"] is mode


def test_modes_are_distinguished_in_the_joined_tables(sources, tmp_path):
    X, y, *_ = sources
    runs = {
        name: LowLevelFusion(PLS, fused_preprocessing=SNV(), fused_per_source=mode, **FIXED).run(X, y)
        for name, mode in (("each", True), ("all", False))
    }
    runs["single"] = fit_report(PLS, X["a"], y, random_state=0)
    gather_results(runs).to_csv(tmp_path)
    (path,) = [path for path in tmp_path.rglob("*.csv") if "fused_per_source" in path.read_text(encoding="utf-8-sig")]
    table = pd.read_csv(path)
    modes = table[table["kind"] == "fusion"].groupby("run")["fused_per_source"].unique()
    assert [str(value) for value in modes["each"]] == ["True"] and [str(value) for value in modes["all"]] == ["False"]
    assert table.loc[table["kind"] == "source", "fused_per_source"].isna().all()


@pytest.mark.parametrize("fusion", LEVELS)
def test_files_of_older_versions_remain_valid(sources, fusion, tmp_path):
    """They do not contain the argument, and FrobeniusScaler was stored in another form."""
    X, y, new, _ = sources
    result = fusion(fused_preprocessing=FrobeniusScaler(), **QUIET).run(X, y)
    expected = result.predict(new)
    old = copy.deepcopy(result)
    old.ranking.drop(columns="fused_per_source", inplace=True)
    del old.metadata["fused_per_source"], old.metadata["arguments"]["fused_per_source"]
    for entry in old.fusions.values():
        del entry.metadata["fused_per_source"], entry.model._stage.__dict__["per_source"]
        (step,) = entry.model.fused_preprocessing_.steps_
        step.step = FrobeniusScaler()
        step.steps_ = {name: chain.steps_[0] for name, chain in step.steps_.items()}
    old.save(tmp_path / "old.joblib")
    loaded = load_result(tmp_path / "old.joblib")
    assert_array_equal(loaded.predict(new), expected)
    model, reference = loaded.best.model, result.best.model
    pd.testing.assert_frame_equal(model.features, reference.features)
    pd.testing.assert_frame_equal(model.fused_matrix(new), reference.fused_matrix(new))
    assert model.fused_preprocessing_.descriptions == ["FrobeniusScaler()"]
    assert "SourceStage" in repr(model._stage) and clone(model._stage).per_source is True
    assert "fused preprocessing: FrobeniusScaler()\n" in repr(loaded) and repr(loaded.best) == repr(result.best)
    assert loaded.to_dict()["best_combination"] == result.to_dict()["best_combination"]
    for runs in ({"old": loaded, "new": result}, {"new": result, "old": loaded}):
        joined = gather_results(runs).ranking
        assert joined.columns.tolist() == gather_results({"new": result}).ranking.columns.tolist()
        assert joined.loc[joined["run"] == "old", "fused_per_source"].isna().all()
        assert joined.loc[(joined["run"] == "new") & (joined["kind"] == "fusion"), "fused_per_source"].all()
