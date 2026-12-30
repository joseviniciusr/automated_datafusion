"""Fusion: held-out samples never influence the models that predict them."""

import numpy as np
import pandas as pd
import pytest
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.model_selection import KFold, PredefinedSplit

from auto_datafusion import (
    MSC, AutoScaler, FrobeniusScaler, HighLevelFusion, LowLevelFusion, MidLevelFusion, MinMaxScaler,
    PoissonScaler,
)
from factories import mlr_model, pls_model, rf_model, svr_model

QUIET = {"random_state": 0, "verbose": 0, "tuner": None}
FIXED_SVM = svr_model(C=10, epsilon=0.1)
SELECTION = {"fused_preprocessing": [AutoScaler(), SelectKBest(f_regression, k=1)]}  # It learns from the target.
CASES = {
    "low-pls": LowLevelFusion(**QUIET),
    "low-svm": LowLevelFusion(FIXED_SVM, {"a": PoissonScaler(), "b": MSC()}, FrobeniusScaler(), **QUIET),
    "low-minmax": LowLevelFusion(FIXED_SVM, fused_preprocessing=MinMaxScaler(), **QUIET),
    "mid-mlr": MidLevelFusion(**QUIET),
    "mid-svm": MidLevelFusion(FIXED_SVM, preprocessing=AutoScaler(), **QUIET),
    "mid-forest": MidLevelFusion(rf_model(n_estimators=10), **QUIET),
    "high-refit": HighLevelFusion(oof=False, **QUIET),
    "high-refit-svm": HighLevelFusion(
        FIXED_SVM, svr_model(C=5, preprocessing=AutoScaler()), oof=False, **QUIET
    ),
    "low-selection": LowLevelFusion(mlr_model(), **SELECTION, **QUIET),
    "low-selection-whole": LowLevelFusion(mlr_model(), **SELECTION, fused_per_source=False, **QUIET),
    "mid-selection": MidLevelFusion(**SELECTION, **QUIET),
    "mid-selection-whole": MidLevelFusion(**SELECTION, fused_per_source=False, **QUIET),
    "high-refit-selection-whole": HighLevelFusion(**SELECTION, fused_per_source=False, oof=False, **QUIET),
    "high-oof": HighLevelFusion(**QUIET),
    "high-oof-svm": HighLevelFusion(FIXED_SVM, preprocessing=AutoScaler(), **QUIET),
}
ONLY_REFITTED = [name for name in CASES if "oof" not in name]


def held_out(result, kind="fusion"):
    """Held-out predictions of all fusions, or of all sources, in separate columns."""
    table = result.predictions.query("set == 'cv' and kind == @kind")
    return table.pivot(index="sample", columns="combination", values="y_pred")


def selected(result):
    """Numbers of latent variables selected, which use all calibration samples by definition."""
    return [entry.best_params for entry in [*result.sources.values(), *result.fusions.values()]]


@pytest.mark.parametrize("case", ONLY_REFITTED)
def test_target_of_a_sample_does_not_influence_its_own_prediction(sources, case):
    X, y, *_ = sources
    before = CASES[case].run(X, y)
    sample = y.index[4]
    changed = y.copy()
    changed[sample] += 0.3 * y.std()
    after = CASES[case].run(X, changed)
    assert selected(before) == selected(after)  # Otherwise the comparison would be meaningless.
    difference = (held_out(after) - held_out(before)).abs()
    assert (difference.loc[sample] < 1e-9).all()
    assert (difference.drop(index=sample).max() > 1e-4).all()  # The others have seen the change.


@pytest.mark.parametrize("case", CASES)
def test_variables_of_a_sample_do_not_influence_the_rest_of_its_fold(sources, case):
    """Means, scales, scores and weights come only from the training samples of each fold.

    With ``oof=True``, the columns of the final model come from different folds. The change of one
    sample is hence restricted to the values that define its own prediction and those of the
    samples predicted with its help.
    """
    X, y, *_ = sources
    position = 4
    folds = list(KFold(5, shuffle=True, random_state=0).split(np.zeros(len(y))))
    (fold,) = [test for _, test in folds if position in test]
    mates = y.index[[k for k in fold if k != position]]
    changed = {name: table.copy() for name, table in X.items()}
    for table in changed.values():
        table.iloc[position] = table.iloc[position] * 1.002 + 0.2 * table.std()
    before, after = CASES[case].run(X, y), CASES[case].run(changed, y)
    if selected(before) != selected(after):
        pytest.fail("The change must be small enough to preserve the number of latent variables.")
    difference = (held_out(after) - held_out(before)).abs()
    assert (difference.loc[y.index[position]] > 1e-6).any()
    if case in ONLY_REFITTED:
        assert (difference.loc[mates] < 1e-9).all(axis=None)
    else:
        # The individual models that predict this fold have not seen the sample either.
        sources_cv = [
            result.predictions.query("kind == 'source' and set == 'cv'") for result in (before, after)
        ]
        same = sources_cv[0]["sample"].isin(mates)
        np.testing.assert_allclose(sources_cv[0].loc[same, "y_pred"], sources_cv[1].loc[same, "y_pred"])


@pytest.mark.parametrize("fusion", [LowLevelFusion, MidLevelFusion, HighLevelFusion])
def test_replicates_kept_together_do_not_influence_each_other(sources, fusion):
    """All models use the folds given by the user."""
    X, y, *_ = sources
    numbers = np.arange(50) // 2 % 5  # Rows 0 and 1 are the same sample, rows 2 and 3 are another one.
    pair = y.index[[8, 9]]
    changed = y.copy()
    changed[pair] += 0.3 * y.std()
    settings = {"cv": PredefinedSplit(numbers), "random_state": 0, "verbose": 0}
    before, after = (fusion(**settings).run(X, target) for target in (y, changed))
    held = before.best.predictions.query("set == 'cv'")["fold"]
    assert held.tolist() == (numbers + 1).tolist()
    assert selected(before) == selected(after)
    for kind in ("source",) if fusion is HighLevelFusion else ("source", "fusion"):
        difference = (held_out(after, kind) - held_out(before, kind)).abs()
        assert (difference.loc[pair] < 1e-9).all(axis=None)
        assert (difference.drop(index=pair).max() > 1e-4).all()


@pytest.mark.parametrize("fusion", [LowLevelFusion, MidLevelFusion, HighLevelFusion])
def test_random_target_cannot_be_predicted(fusion):
    determination = []
    for seed in range(6):
        rng = np.random.RandomState(seed)
        X = {name: rng.normal(size=(60, 40)) for name in ("a", "b")}
        result = fusion(random_state=seed, verbose=0).run(X, rng.normal(size=60))
        determination.append(result.best.metrics.at["cv", "R2"])
    assert np.mean(determination) < 0.05


@pytest.mark.parametrize("fusion", [LowLevelFusion, MidLevelFusion, HighLevelFusion])
def test_test_set_never_influences_the_models(sources, fusion):
    X, y, new, y_new = sources
    other = {name: 3 * table + 1 for name, table in new.items()}
    results = [
        fusion(random_state=0, verbose=0).run(X, y, *test)
        for test in ((), (new, y_new), (other, -y_new))
    ]
    columns = ["combination", "improvement_pct", "RMSE_cv", "RMSE_cal", "R2_cv"]
    for result in results[1:]:
        pd.testing.assert_frame_equal(result.ranking[columns], results[0].ranking[columns])


def test_ranking_follows_cross_validation_and_not_the_test_set(sources):
    X, y, new, y_new = sources
    result = LowLevelFusion(random_state=0, verbose=0).run(X, y, new, y_new.iloc[::-1].set_axis(y_new.index))
    assert result.ranking["RMSE_cv"].is_monotonic_increasing
    assert not result.ranking["RMSE_pred"].is_monotonic_increasing


def test_forests_that_memorize_are_only_trusted_without_held_out_predictions(sources):
    """The reason for ``oof``: a source of pure noise seems perfect to a model that has seen it."""
    X, y, *_ = sources
    models = {"a": pls_model(), "b": pls_model(), "c": rf_model(n_estimators=30)}
    weight = {}
    for oof in (True, False):
        fusion = HighLevelFusion(mlr_model(), models, oof=oof, **QUIET)
        weight[oof] = fusion.run(X, y).weights.loc["a+b+c", "c"]
    assert abs(weight[True]) < 0.4
    assert weight[False] > 0.6
