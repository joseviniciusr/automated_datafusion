"""Complete workflows on synthetic data and comparison with recorded results."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from auto_datafusion import (
    MSC, SNV, AutoScaler, FrobeniusScaler, GeneticSearch, HighLevelFusion, LowLevelFusion, MidLevelFusion,
    PLSExtractor, PoissonScaler, RandomSearch, Tuner, fit_report, load_recipe, make_multisource_regression,
)
from factories import pls_model, rf_model, svr_model

GOLDEN = Path(__file__).parent / "golden" / "reference_metrics.json"
pytestmark = pytest.mark.filterwarnings("ignore:Solver terminated early")


def cross_validated_r2(model, X, y, search=None, space=None):
    """R2 of cross-validation of a tuned model."""
    tuner = Tuner(model, search, space, random_state=0, n_jobs=4, verbose=0).fit(X, y)
    return 1 - np.mean((y - tuner.cv_predictions_) ** 2) / np.var(y)


# The default intervals of all hyperparameters, except for the kernel.
RBF = {**svr_model.default_space(), "kernel": "rbf"}

CASES = {
    "pls": ("reference_linear", "source_1", pls_model(preprocessing=PoissonScaler()), None, None),
    "svm": (
        "reference_linear",
        "source_2",
        svr_model(preprocessing=[SNV(), AutoScaler()]),
        RandomSearch(8),
        RBF,
    ),
    "forest": (
        "reference_nonlinear",
        "source_1",
        rf_model(n_estimators=10),
        RandomSearch(2),
        None,
    ),
    "genetic": (
        "small_sample",
        "source_1",
        svr_model(preprocessing=AutoScaler()),
        GeneticSearch(population_size=6, generations=2),
        RBF,
    ),
}


@pytest.mark.parametrize("case", CASES)
def test_results_remain_equal_to_the_recorded_ones(case, request):
    """Detect unintended changes. After a deliberate one, run pytest --update-golden."""
    recipe, source, model, search, space = CASES[case]
    data = load_recipe(recipe)
    X, y = data.X[source], data.y
    n = int(0.75 * len(y))
    tuner = Tuner(model, search, space, random_state=0, verbose=0)
    result = fit_report(tuner, X[:n], y[:n], X[n:], y[n:]).to_dict()
    current = {"metrics": result["metrics"], "best_params": result["metadata"]["parameters"]}
    recorded = json.loads(GOLDEN.read_text(encoding="utf-8")) if GOLDEN.exists() else {}
    if request.config.getoption("--update-golden"):
        recorded[case] = current
        GOLDEN.write_text(json.dumps(recorded, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for name, values in recorded[case]["metrics"].items():
        assert current["metrics"][name] == pytest.approx(values, rel=1e-4, abs=1e-6)
    for name, value in recorded[case]["best_params"].items():
        expected = pytest.approx(value, rel=1e-6) if isinstance(value, float) else value
        assert current["best_params"][name] == expected


FUSIONS = {
    "low": LowLevelFusion(preprocessing={"source_1": SNV()}, fused_preprocessing=FrobeniusScaler()),
    "mid": MidLevelFusion(preprocessing=AutoScaler()),
    "mid-svm": MidLevelFusion(
        svr_model(), tuner=Tuner(search=RandomSearch(3), space={"SVR": RBF})
    ),
    "mid-extractor": MidLevelFusion(
        pls_model(),
        extractor={
            "source_1": PLSExtractor((1, 12)),
            "source_2": PLSExtractor(4, preprocessing=SNV()),
            "source_3": PLSExtractor((2, 6), criterion="maecv", cv=8, scale=True),
        },
        tuner=Tuner(space={"PLSRegression": {"n_components": (1, 5)}}),
    ),
    "high": HighLevelFusion(
        source_models=[pls_model(), rf_model(n_estimators=10)],
        tuner=Tuner(space={"RandomForestRegressor": {}}),
    ),
    "high-refit": HighLevelFusion(oof=False),
}


@pytest.mark.parametrize("case", FUSIONS)
def test_fusions_remain_equal_to_the_recorded_ones(case, linear, request):
    """The same protection for the three levels of fusion."""
    X = {name: table.iloc[:, ::5] for name, table in linear.X.items()}
    cal, new = ({name: table[rows] for name, table in X.items()} for rows in (slice(90), slice(90, None)))
    fusion = FUSIONS[case].set_params(random_state=0, verbose=0)
    result = fusion.run(cal, linear.y[:90], new, linear.y[90:])
    table = result.ranking.set_index("combination")[["RMSE_cal", "RMSE_cv", "RMSE_pred"]]
    current = table.sort_index().to_dict(orient="index")
    path = GOLDEN.with_name("reference_fusions.json")
    recorded = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if request.config.getoption("--update-golden"):
        recorded[case] = current
        path.write_text(json.dumps(recorded, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    assert set(current) == set(recorded[case]) and len(current) == 7
    for combination, values in recorded[case].items():
        assert current[combination] == pytest.approx(values, rel=1e-4)


def test_informative_and_noise_sources_are_distinguished(linear):
    y = linear.y.to_numpy()
    r2 = {
        name: cross_validated_r2(pls_model(preprocessing=AutoScaler()), X.to_numpy(), y)
        for name, X in linear.X.items()
    }
    assert r2["source_1"] > 0.4 and r2["source_2"] > 0.4
    assert r2["source_3"] < 0.1


@pytest.mark.parametrize("seed", range(3))
def test_complementary_sources_improve_the_model_together(seed):
    data = make_multisource_regression(150, sources=2, n_shared=0, noise=0.05, random_state=seed)
    y, model = data.y.to_numpy(), pls_model(preprocessing=AutoScaler())
    alone = [cross_validated_r2(model, X.to_numpy(), y) for X in data.X.values()]
    together = cross_validated_r2(model, pd.concat(list(data.X.values()), axis=1).to_numpy(), y)
    assert together > max(alone) + 0.1


@pytest.mark.slow
@pytest.mark.parametrize("seed", range(3))
def test_nonlinear_response_requires_a_nonlinear_model(seed):
    data = make_multisource_regression(
        200, sources=1, n_features=60, response="nonlinear", noise=0.02, random_state=seed
    )
    X, y = data.X["source_1"].to_numpy(), data.y.to_numpy()
    pls = cross_validated_r2(pls_model(preprocessing=AutoScaler()), X, y)
    svm = cross_validated_r2(
        svr_model(preprocessing=AutoScaler()), X, y, RandomSearch(40), RBF
    )
    assert svm > pls + 0.15


@pytest.mark.parametrize("correction", [SNV(), MSC()], ids=["SNV", "MSC"])
def test_scatter_correction_reduces_complexity_or_error(correction):
    data = make_multisource_regression(
        150, sources=1, noise=0.01, scatter=0.5, n_unique=1, n_shared=0, random_state=0
    )
    X, y = data.X["source_1"].to_numpy(), data.y.to_numpy()
    space = {"n_components": (1, 5)}
    raw = cross_validated_r2(pls_model(), X, y, space=space)
    corrected = cross_validated_r2(pls_model(preprocessing=correction), X, y, space=space)
    assert corrected > raw + 0.02


@pytest.mark.slow
def test_all_models_with_the_default_search(linear):
    X, y = linear.X["source_2"], linear.y
    for model in (pls_model(), svr_model(), rf_model(n_estimators=30)):
        tuner = Tuner(
            model.set_params(preprocessing=AutoScaler()), random_state=0, n_jobs=4, verbose=0
        )
        result = fit_report(tuner, X[:90], y[:90], X[90:], y[90:])
        assert result.metrics.loc["pred", "R2"] > 0.3
        assert result.metrics.loc["cal", "RMSE"] <= result.metrics.loc["cv", "RMSE"]
