"""Fusion: comparison with calculations written directly with scikit-learn, and invariances."""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from auto_datafusion import (
    SNV, AutoScaler, FrobeniusScaler, HighLevelFusion, LowLevelFusion, MeanCenter, MidLevelFusion,
    MinMaxScaler, PoissonScaler, RandomSearch, Tuner, fit_report,
)
from auto_datafusion.fusion._checks import SourceLayout
from auto_datafusion.fusion._stages import FitMemory, SourceStage
from factories import mlr_model, pls_model, rf_model, svr_model

QUIET = {"random_state": 0, "verbose": 0}
LEVELS = [LowLevelFusion, MidLevelFusion, HighLevelFusion]
PAIR = ("a", "b")


def folds(y):
    """Folds that the package creates for the seed 0."""
    return list(KFold(5, shuffle=True, random_state=0).split(np.zeros(len(y))))


def arrays(sources):
    """Data as arrays, in the order X_cal, y_cal, X_test, y_test."""
    X, y, new, y_new = sources
    as_arrays = [{name: table.to_numpy() for name, table in part.items()} for part in (X, new)]
    return as_arrays[0], y.to_numpy(), as_arrays[1], y_new.to_numpy()


def pls(k, scale=False):
    """PLS of scikit-learn, by default without internal scaling."""
    return PLSRegression(k, scale=scale)


def best_pls(X, y, scaled=False, smallest=1, largest=10, scale=False):
    """Exhaustive selection of the number of latent variables, one independent fit at a time."""
    errors = {}
    for k in range(smallest, min(largest, X.shape[1]) + 1):
        held_out = np.empty(len(y))
        for train, test in folds(y):
            scaler = StandardScaler(with_mean=scaled, with_std=scaled).fit(X[train])
            model = pls(k, scale).fit(scaler.transform(X[train]), y[train])
            held_out[test] = model.predict(scaler.transform(X[test])).ravel()
        errors[k] = np.sqrt(np.mean((y - held_out) ** 2))
    return min(errors, key=errors.get), min(errors.values())


def limits(name, searched):
    """Interval of latent variables of a source: the default one, or the number in ``FIXED``."""
    return {} if searched else {"smallest": FIXED[name], "largest": FIXED[name]}


def cv_and_new(result, combination):
    """Held-out and test predictions of a model; the latter are empty without a test set."""
    table = result[combination].predictions
    return [table.loc[table["set"] == name, "y_pred"].to_numpy() for name in ("cv", "pred")]


# --------------------------------------------------------------------------------------- levels
@pytest.mark.parametrize("fixed", [None, 3])
def test_low_level(sources, fixed):
    """The number of latent variables is selected by the tuner, or given with the tuner off."""
    X, y, new, y_new = arrays(sources)
    given = {} if fixed is None else {"model": pls_model(fixed), "tuner": None}
    result = LowLevelFusion(**given, **QUIET).run(X, y, new, y_new)
    for names in (("a",), PAIR, ("a", "b", "c")):
        joined, joined_new = (np.hstack([part[name] for name in names]) for part in (X, new))
        k, error = best_pls(joined, y, scaled=True, smallest=fixed or 1, largest=fixed or 10)
        fused = result[names]
        assert fused.best_params == ({"n_components": k} if fixed is None else {})
        parameters = {"n_components": k, "scale": False, "max_iter": 500, "tol": 1e-6, "copy": True}
        assert fused.metadata["parameters"] == parameters
        assert fused.metrics.at["cv", "RMSE"] == pytest.approx(error)
        scaler = StandardScaler().fit(joined)
        model = pls(k).fit(scaler.transform(joined), y)
        expected = model.predict(scaler.transform(joined_new)).ravel()
        np.testing.assert_allclose(cv_and_new(result, names)[1], expected)


FIXED = {"a": 4, "b": 3, "c": 2}


@pytest.mark.parametrize("tuner", [Tuner(), None, Tuner(space={"PLSRegression": {}})], ids=["on", "off", "empty"])
@pytest.mark.parametrize("scale", [False, True])
def test_mid_level(sources, tuner, scale):
    """Without optimization, all sources use the number of latent variables of the extractor."""
    X, y, new, y_new = arrays(sources)
    searched = tuner is not None and tuner.space is None
    extractor = pls_model(scale=scale) if searched else pls_model(4, scale=scale)
    result = MidLevelFusion(extractor=extractor, tuner=tuner, **QUIET).run(X, y, new, y_new)
    interval = {} if searched else {"smallest": 4, "largest": 4}
    best = {name: best_pls(X[name], y, **interval, scale=scale) for name in X}
    chosen = {name: k for name, (k, _) in best.items()}
    assert result.n_scores == chosen
    for name in X:
        assert result[name].metrics.at["cv", "RMSE"] == pytest.approx(best[name][1])
        assert (result[name].search_history is not None) == searched

    def fuse(train_X, train_y, other_X):
        """Learn scores, scaling and regression from one set and predict another."""
        models = {name: pls(chosen[name], scale).fit(train_X[name], train_y) for name in PAIR}
        scores, other = (
            np.hstack([models[name].transform(part[name]) for name in PAIR])
            for part in (train_X, other_X)
        )
        scaler = StandardScaler().fit(scores)
        final = LinearRegression().fit(scaler.transform(scores), train_y)
        return final.predict(scaler.transform(other))

    held_out = np.empty(len(y))
    for train, test in folds(y):
        parts = ({name: X[name][rows] for name in PAIR} for rows in (train, test))
        held_out[test] = fuse(next(parts), y[train], next(parts))
    cv, predicted = cv_and_new(result, PAIR)
    np.testing.assert_allclose(cv, held_out)
    np.testing.assert_allclose(predicted, fuse(X, y, new))


@pytest.mark.parametrize("oof", [True, False])
@pytest.mark.parametrize("searched", [True, False])
def test_high_level(sources, oof, searched):
    X, y, new, y_new = arrays(sources)
    given = {name: pls_model(k) for name, k in FIXED.items()}
    given = {} if searched else {"source_models": given, "tuner": None}
    result = HighLevelFusion(oof=oof, **given, **QUIET).run(X, y, new, y_new)
    models = {name: pls(best_pls(X[name], y, **limits(name, searched))[0]) for name in PAIR}

    def predict(train_X, train_y, other_X):
        """Predict one column per source."""
        return np.column_stack(
            [clone(models[n]).fit(train_X[n], train_y).predict(other_X[n]).ravel() for n in PAIR]
        )

    def rows(part, positions):
        """Select samples of all sources."""
        return {name: part[name][positions] for name in PAIR}

    separate = np.empty((len(y), 2))
    for train, test in folds(y):
        separate[test] = predict(rows(X, train), y[train], rows(X, test))
    held_out = np.empty(len(y))
    for train, test in folds(y):
        if oof:
            columns, other = separate[train], separate[test]
        else:
            columns = predict(rows(X, train), y[train], rows(X, train))
            other = predict(rows(X, train), y[train], rows(X, test))
        held_out[test] = LinearRegression().fit(columns, y[train]).predict(other)
    final = LinearRegression().fit(separate if oof else predict(X, y, X), y)

    cv, predicted = cv_and_new(result, PAIR)
    np.testing.assert_allclose(cv, held_out)
    np.testing.assert_allclose(predicted, final.predict(predict(X, y, new)))
    weights = result.weights.loc["a+b"]
    np.testing.assert_allclose(weights[["a", "b"]], final.coef_)
    np.testing.assert_allclose(weights["intercept"], final.intercept_)
    assert np.isnan(weights["c"])
    # The set "cal" is always the prediction of the complete model.
    table = result[PAIR].predictions.query("set == 'cal'")
    np.testing.assert_allclose(table["y_pred"], final.predict(predict(X, y, X)))


@pytest.mark.parametrize("written", ["constructor", "space", "optimized"])
def test_high_level_with_weights_that_are_not_negative(sources, written):
    """The restriction may be given in the model, or fixed or compared by the tuner."""
    X, y, new, _ = arrays(sources)
    y = y - 0.02 * X["a"][:, 0]  # The second source, in turn, has a negative weight without the restriction.
    models = {"a": pls_model(1), "b": pls_model(3), "c": pls_model(4)}
    final = mlr_model(positive=written == "constructor")
    value = {"constructor": None, "space": True, "optimized": [True, False]}[written]
    space = {"PLSRegression": {}} | ({} if value is None else {"LinearRegression": {"positive": value}})
    result = HighLevelFusion(final, models, tuner=Tuner(space=space), **QUIET).run(X, y, new)
    names, errors = ("a", "b", "c"), {}
    separate = np.column_stack([cv_and_new(result, name)[0] for name in names])
    for positive in (True, False):
        held_out = np.empty(len(y))
        for train, test in folds(y):
            inner = LinearRegression(positive=positive).fit(separate[train], y[train])
            held_out[test] = inner.predict(separate[test])
        errors[positive] = np.sqrt(np.mean((y - held_out) ** 2))
    chosen = min(errors, key=errors.get) if written == "optimized" else True
    expected = LinearRegression(positive=chosen).fit(separate, y)
    assert LinearRegression().fit(separate, y).coef_.min() < 0
    weights = result.weights.loc["a+b+c", list(names)].astype(float)
    np.testing.assert_allclose(weights, expected.coef_)
    assert (weights >= 0).all() and (weights == 0).any()
    fused = result[names]
    assert fused.metrics.at["cv", "RMSE"] == pytest.approx(errors[chosen])
    assert fused.metadata["parameters"]["positive"] is chosen
    assert fused.best_params == ({"positive": chosen} if written == "optimized" else {})
    others = np.column_stack([cv_and_new(result, name)[1] for name in names])
    np.testing.assert_allclose(cv_and_new(result, names)[1], expected.predict(others))


def test_untuned_svm_as_final_model(sources):
    X, y, new, _ = arrays(sources)
    model = svr_model(C=20, epsilon=0.2, gamma=0.05)
    result = LowLevelFusion(model=model, tuner=None, **QUIET).run(X, y, new)
    joined, joined_new = (np.hstack([part[name] for name in PAIR]) for part in (X, new))
    mean, deviation = joined.mean(axis=0), joined.std(axis=0, ddof=1)
    svr = SVR(C=20, epsilon=0.2, gamma=0.05).fit((joined - mean) / deviation, y)
    expected = svr.predict((joined_new - mean) / deviation)
    np.testing.assert_allclose(cv_and_new(result, PAIR)[1], expected)


def test_held_out_column_is_the_cv_prediction_of_the_individual_model(sources):
    X, y, *_ = sources
    result = HighLevelFusion(fused_preprocessing=None, **QUIET).run(X, y)
    final = result[PAIR].model.final_model_
    columns = np.column_stack([cv_and_new(result, name)[0] for name in PAIR])
    expected = LinearRegression().fit(columns, y)
    np.testing.assert_allclose(final.estimator_.coef_, expected.coef_)


@pytest.mark.parametrize("k", [1, 3])
def test_regression_on_the_scores_of_one_source_is_its_pls(sources, k):
    """The scores hold everything PLS uses to predict, during cross-validation as well."""
    X, y, *_ = arrays(sources)
    layout = SourceLayout(["b"])
    layout.learn("b", X["b"])
    stage = SourceStage(layout, ("b",), [pls_model(k)])
    scores = fit_report(mlr_model(preprocessing=stage), X["b"], y, random_state=0)
    direct = fit_report(pls_model(k), X["b"], y, random_state=0)
    np.testing.assert_allclose(scores.predictions["y_pred"], direct.predictions["y_pred"])


# --------------------------------------------------------------------------------- preprocessing
def test_each_source_receives_its_own_steps(sources):
    X, y, new, _ = arrays(sources)
    steps = {"a": [SNV(), MeanCenter()], "b": MinMaxScaler()}
    result = LowLevelFusion(preprocessing=steps, fused_preprocessing=None, **QUIET).run(X, y, new)
    fused = result["a", "b", "c"].model
    snv = (new["a"] - new["a"].mean(1, keepdims=True)) / new["a"].std(1, ddof=1, keepdims=True)
    cal = (X["a"] - X["a"].mean(1, keepdims=True)) / X["a"].std(1, ddof=1, keepdims=True)
    low, high = X["b"].min(axis=0), X["b"].max(axis=0)
    expected = np.hstack([snv - cal.mean(axis=0), (new["b"] - low) / (high - low), new["c"]])
    np.testing.assert_allclose(fused.fused_matrix(new), expected)
    assert fused.source_preprocessing_["a"].names == ["SNV", "MeanCenter"]
    assert fused.source_preprocessing_["c"] is None and fused.fused_preprocessing_ is None


@pytest.mark.parametrize("fusion", LEVELS)
def test_frobenius_acts_on_each_source(sources, fusion):
    X, y, *_ = sources
    result = fusion(fused_preprocessing=FrobeniusScaler(), **QUIET).run(X, y)
    model = result["a", "b", "c"].model
    if fusion is not HighLevelFusion:  # The final model of the latter learns from other columns.
        matrix = model.fused_matrix(X)
        variances = matrix.var(axis=0, ddof=1).groupby(model.features["source"].to_numpy()).sum()
        np.testing.assert_allclose(variances, 1)
    assert result.metadata["fused_preprocessing"] == ["FrobeniusScaler()"]
    assert result.best.metadata["fused_preprocessing"] == ["FrobeniusScaler()"]


def test_frobenius_after_a_step_that_changes_the_columns(sources):
    """Each source goes through all steps, so that it is still known which columns belong to it."""
    from sklearn.decomposition import PCA

    X, y, *_ = sources
    result = LowLevelFusion(fused_preprocessing=[PCA(3), FrobeniusScaler()], **QUIET).run(X, y)
    for names in result.fusions:
        matrix = result[names].model.fused_matrix(X)
        for position, name in enumerate(names):
            block = matrix.iloc[:, 3 * position : 3 * position + 3]
            assert block.columns.tolist() == [f"{name}:{number}" for number in (1, 2, 3)]
            assert block.var(ddof=1).sum() == pytest.approx(1)
            scores = PCA(3).fit_transform(X[name])
            expected = scores / np.sqrt(scores.var(axis=0, ddof=1).sum())
            np.testing.assert_allclose(np.abs(block), np.abs(expected), atol=1e-9)
        assert matrix.shape[1] == 3 * len(names)


# ------------------------------------------------------------------------------------ invariances
@pytest.mark.parametrize("fusion", LEVELS)
def test_order_of_the_sources_is_irrelevant(sources, fusion):
    X, y, new, y_new = sources
    direct = fusion(**QUIET).run(X, y, new, y_new)
    reverse = {name: X[name] for name in reversed(X)}
    other = fusion(**QUIET).run(reverse, y, {name: new[name] for name in reverse}, y_new)
    for combination in direct.fusions:
        for a, b in zip(cv_and_new(direct, combination), cv_and_new(other, combination)):
            np.testing.assert_allclose(a, b)
    assert set(direct.best_combination) == set(other.best_combination)


@pytest.mark.parametrize("scaler", [AutoScaler(), FrobeniusScaler()])
@pytest.mark.parametrize(("model", "tuner"), [(pls_model(), Tuner()), (svr_model(C=10), None)])
def test_unit_of_a_source_is_irrelevant_in_the_low_level(sources, scaler, model, tuner):
    X, y, new, y_new = sources
    settings = {"model": model, "fused_preprocessing": scaler, "tuner": tuner, **QUIET}
    direct = LowLevelFusion(**settings).run(X, y, new, y_new)
    changed = [{**part, "b": 1000 * part["b"]} for part in (X, new)]
    other = LowLevelFusion(**settings).run(changed[0], y, changed[1], y_new)
    for a, b in zip(cv_and_new(direct, PAIR), cv_and_new(other, PAIR)):
        np.testing.assert_allclose(a, b, rtol=1e-6)


def test_without_scaling_the_larger_source_dominates(sources):
    """Reason for the default of fused_preprocessing: the numbers of ``a`` are 30 000 times larger."""
    X, y, *_ = sources
    model = pls_model()
    space = {"PLSRegression": {"n_components": (1, 3)}}  # Few enough not to reach the small numbers.
    raw = LowLevelFusion(model, None, None, Tuner(space=space), **QUIET).run(X, y)
    np.testing.assert_allclose(cv_and_new(raw, PAIR)[0], cv_and_new(raw, "a")[0], rtol=1e-4)
    scaled = LowLevelFusion(tuner=Tuner(space=space), **QUIET).run(X, y)
    error = [result[PAIR].metrics.at["cv", "RMSE"] for result in (raw, scaled)]
    assert error[1] < error[0]


def test_scaling_does_not_change_a_high_level_fusion_by_linear_regression(sources):
    X, y, *_ = sources
    tables = [
        HighLevelFusion(fused_preprocessing=steps, **QUIET).run(X, y).ranking
        for steps in (AutoScaler(), None, MinMaxScaler())
    ]
    for table in tables[1:]:
        np.testing.assert_allclose(table["RMSE_cv"], tables[0]["RMSE_cv"])


@pytest.mark.parametrize("fusion", LEVELS)
def test_containers_are_equivalent(sources, fusion):
    X, y, new, y_new = sources
    tables = fusion(**QUIET).run(X, y, new, y_new).ranking
    matrices = fusion(**QUIET).run(*arrays(sources)).ranking
    np.testing.assert_allclose(tables["RMSE_pred"], matrices["RMSE_pred"])
    assert tables["combination"].tolist() == matrices["combination"].tolist()


@pytest.mark.filterwarnings("ignore:Solver terminated early")
def test_reused_calculations_do_not_change_the_result(sources, fits, monkeypatch):
    X, y, new, y_new = sources
    fusion = MidLevelFusion(svr_model(), tuner=Tuner(search=RandomSearch(3)), **QUIET)
    with_memory = fusion.run(X, y, new, y_new)
    number = fits.count("PLSRegression")
    fits.clear()
    monkeypatch.setattr(FitMemory, "get", lambda self, key, compute: compute())
    without = fusion.run(X, y, new, y_new)
    pd.testing.assert_frame_equal(with_memory.ranking, without.ranking)
    pd.testing.assert_frame_equal(with_memory.predictions, without.predictions)
    # Beyond the individual models, each source is fitted once per fold and once with all samples.
    individual = fits_of_the_sources(fusion, X, y, fits)
    assert number - individual == 3 * (5 + 1)
    assert fits.count("PLSRegression") - individual > 5 * (number - individual)


def fits_of_the_sources(fusion, X, y, fits):
    """Number of PLS models fitted by the individual optimizations alone."""
    before = fits.count("PLSRegression")
    for table in X.values():
        fit_report(Tuner(pls_model(), **QUIET), table, y)
    number = fits.count("PLSRegression") - before
    del fits[-number:]
    return number


def test_forest_in_every_role(sources):
    """The seed of the fusion reaches all forests."""
    X, y, new, _ = sources
    forest = rf_model(n_estimators=10)
    settings = {"model": forest, "source_models": forest, "tuner": None}
    one, other = (HighLevelFusion(**settings, **QUIET).run(X, y, new) for _ in range(2))
    for a, b in zip(cv_and_new(one, PAIR), cv_and_new(other, PAIR)):
        np.testing.assert_array_equal(a, b)
    assert one[PAIR].model.final_model_.random_state == 0
    assert one[PAIR].model.source_models_["a"] is one["a"].model
    # Counting data may be scaled by Poisson before a forest.
    LowLevelFusion(forest, PoissonScaler(), None, tuner=None, **QUIET).run(X, y)
