"""Generate the tables of numerical results shown in the documentation.

Purpose
-------
The figures quoted in ``docs/`` about the behavior of the data fusion, of the cross-validation and of the
synthetic data come from this script, so that they can be reproduced and updated. Only synthetic data are used.

Usage
-----
::

    python tools/build_fusion_tables.py                  # show the tables
    python tools/build_fusion_tables.py forms scaling    # show some of them
    python tools/build_fusion_tables.py --write          # also update the pages
    python tools/build_fusion_tables.py times --write    # elapsed times, only on request

The elapsed times are measured only when requested, because they take several minutes and depend on
the computer. Nothing else should be running meanwhile.

Position of the tables
----------------------
In the pages, each table lies between two comments, which are not visible in the rendered text::

    <!-- table: forms -->
    <!-- end of table -->

``messages``, ``summary``, ``mistakes`` and ``steps`` are not calculated here: they are what the examples
of ``docs/fusion.md`` and ``docs/preprocessing.md`` print.

Adding a table
--------------
Write a function that returns the text, include it in ``TABLES`` and place the two comments in one
of the pages.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import logging
import re
import sys
import textwrap
import time
import warnings
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import savgol_filter
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, PredefinedSplit
from sklearn.svm import SVR

import auto_datafusion
from auto_datafusion import (
    MSC,
    SNV,
    AutoScaler,
    FrobeniusScaler,
    FusionResult,
    GridSearch,
    HighLevelFusion,
    LowLevelFusion,
    MeanCenter,
    MidLevelFusion,
    MinMaxScaler,
    ParetoScaler,
    PCRExtractor,
    PLSExtractor,
    PoissonScaler,
    RandomSearch,
    Regressor,
    SavitzkyGolay,
    SourceSpec,
    Tuner,
    compare_levels,
    fit_report,
    list_recipes,
    load_recipe,
    make_multisource_regression,
)
from auto_datafusion.search import held_out_predictions
from auto_datafusion.tasks import REGRESSION, make_folds

DOCS = Path(__file__).resolve().parents[1] / "docs"
QUIET = {"random_state": 0, "verbose": 0}
PLS = PLSRegression(scale=False)
SCALED_SVM = Regressor(SVR(), AutoScaler())


def markdown(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    """Write a table in the Markdown format; real numbers receive three decimals."""
    lines = [header, ["---"] * len(header)]
    lines += [[f"{v:.3f}" if isinstance(v, float) else str(v) for v in row] for row in rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def split(data: Any, n: int) -> tuple[dict, np.ndarray, dict, np.ndarray]:
    """Separate the first samples for calibration and the others for testing."""
    cal = {name: table[:n] for name, table in data.X.items()}
    new = {name: table[n:] for name, table in data.X.items()}
    y = np.asarray(data.y)
    return cal, y[:n], new, y[n:]


def error_of(result: FusionResult, kind: str = "pred") -> float:
    """Return the RMSE of the best combination in one set."""
    return float(result.best.metrics.at[kind, "RMSE"])


# ---------------------------------------------------------------- what the first example prints
class _Collector(logging.Handler):
    """Keep the messages in a list."""

    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        """Store one message."""
        self.messages.append(record.getMessage())


def _execute(*excerpts: str, page: str = "fusion") -> tuple[list[str], list[str]]:
    """Execute some of the examples of a page, each identified by an excerpt.

    Returns
    -------
    messages, printed : list of str
        Lines of the messages of the fusion and lines printed by the examples themselves.
    """
    text = (DOCS / f"{page}.md").read_text(encoding="utf-8")
    examples = re.findall(r"```python\n(.*?)```", text, flags=re.DOTALL)
    logger, collector, screen = logging.getLogger("auto_datafusion"), _Collector(), io.StringIO()
    names = dict(vars(auto_datafusion))
    logger.addHandler(collector)
    try:
        with contextlib.redirect_stdout(screen):
            for excerpt in excerpts:
                exec(next(example for example in examples if excerpt in example), names)
    finally:
        logger.removeHandler(collector)
    lines = [line.rstrip() for line in screen.getvalue().splitlines()]
    return collector.messages, [line for line in lines if line not in collector.messages]


def _as_text(lines: Sequence[str]) -> str:
    """Write what is printed as a block of text."""
    return "\n".join(["```text", *lines, "```"])


_FIRST = "result = LowLevelFusion(random_state=0).run("


def messages() -> str:
    """Messages issued while the fusion is executed."""
    return _as_text(_execute(_FIRST)[0])


def summary() -> str:
    """Summary of the result, which ends before the best combination, printed as a tuple."""
    lines = _execute(_FIRST)[1]
    return _as_text(lines[: next(i for i, line in enumerate(lines) if line.startswith("("))])


def mistakes() -> str:
    """Error with three independent mistakes, whose long lines are divided."""
    lines = _execute(_FIRST, "import PLSRegression", "wrong.run(")[1]
    lines = lines[next(i for i, line in enumerate(lines) if "problems were found" in line) :]
    return _as_text([part for line in lines for part in textwrap.wrap(line, 116, subsequent_indent=" " * 5)])


def steps() -> str:
    """List of the preprocessing steps of a fusion, with its notes."""
    previous = ("import SVR", "data = load_recipe(", "import PLSRegression")
    lines = _execute(*previous, "crossed = HighLevelFusion(", page="preprocessing")[0]
    first = next(i for i, line in enumerate(lines) if "Preprocessing, in order of execution" in line)
    last = next(i for i, line in enumerate(lines) if "] Not optimized" in line)
    return _as_text(lines[first:last])


def repeated_steps() -> str:
    """RMSECV of a PLS when each step is executed once and twice."""
    data = load_recipe("redundant_sources")
    X, y = data.X["source_3"], data.y
    rows = []
    for name, step in {
        "`SNV()`": SNV(),
        "`MeanCenter()`": MeanCenter(),
        "`AutoScaler()`": AutoScaler(),
        "`MinMaxScaler()`": MinMaxScaler(),
        "`FrobeniusScaler()`": FrobeniusScaler(),
        "`MSC()`": MSC(),
        "`SavitzkyGolay(11, 2)`": SavitzkyGolay(11, 2),
        "`ParetoScaler()`": ParetoScaler(),
        "`PoissonScaler()`": PoissonScaler(),
    }.items():
        models = [Regressor(PLSRegression(4, scale=False), chain) for chain in ([step], [step, step])]
        once = float(fit_report(models[0], X, y, **QUIET).metrics.at["cv", "RMSE"])
        try:
            twice = float(fit_report(models[1], X, y, **QUIET).metrics.at["cv", "RMSE"])
        except ValueError:
            rows.append([name, f"{once:.4f}", "error", "refused, because the means are already zero"])
            continue
        effect = "none" if np.isclose(once, twice, rtol=1e-6) else "changes the model"
        rows.append([name, f"{once:.4f}", f"{twice:.4f}", effect])
    return markdown(["Step", "RMSECV, once", "RMSECV, twice", "Effect of the second time"], rows)


def fold_values() -> str:
    """Mean and deviation of one channel, learned in each fold and in the final model."""
    X = load_recipe("reference_linear").X["source_1"].to_numpy()[:100]
    folds = KFold(5, shuffle=True, random_state=0).split(X)
    learned = [
        AutoScaler().fit(SNV().fit_transform(X[rows])) for rows in (*(train for train, _ in folds), np.arange(100))
    ]
    rows = [
        ["mean", *(f"{step.center_[10] * step.scale_[10]:.4f}" for step in learned)],
        ["standard deviation", *(f"{step.scale_[10]:.4f}" for step in learned)],
    ]
    return markdown(["After `SNV()`", *(f"Fold {k}" for k in range(1, 6)), "Final model"], rows)


def filter_window() -> str:
    """Noise that remains and height of two bands after smoothing, for several windows and orders."""
    channels = np.arange(-150, 151)
    bands = [np.exp(-4 * np.log(2) * (channels / width) ** 2) for width in (7, 35)]
    rows = []
    for window, order in ((5, 2), (11, 2), (21, 2), (41, 2), (21, 4)):
        step = SavitzkyGolay(window, order).fit([bands[0]])
        noise = np.sqrt(np.sum(step.weights_[window // 2] ** 2))
        heights = [f"{smoothed[150]:.2f}" for smoothed in step.transform(bands)]
        rows.append([window, order, f"{100 * noise:.0f} %", *heights])
    return markdown(["Window", "Order", "Noise that remains", "Height, narrow band", "Height, broad band"], rows)


def filter_ends() -> str:
    """Ends of a straight line after smoothing, with three ways of treating the channels without a complete window."""
    line = np.arange(10.0, 22.0)[None]
    options = {
        "polynomial of the end window (`SavitzkyGolay`)": SavitzkyGolay(5, 2).fit_transform(line),
        "zeros beyond the ends": savgol_filter(line, 5, 2, mode="constant"),
        "last value repeated": savgol_filter(line, 5, 2, mode="nearest"),
        "correct values": line,
    }
    rows = [[name, *(f"{values[0, i]:.2f}" for i in (0, 1, -2, -1))] for name, values in options.items()]
    return markdown(["Ends", "Channel 1", "Channel 2", "Channel 11", "Channel 12"], rows)


# --------------------------------------------------------------------------- held-out predictions
def _example(oof: bool) -> tuple[FusionResult, Any]:
    """Run the example of the page about the high level: 10 samples, one useful source."""
    sources = [SourceSpec("good", n_features=20), SourceSpec("noise", n_features=20, role="noise")]
    data = make_multisource_regression(n_samples=210, sources=sources, random_state=2)
    memorizing = Regressor(SVR(C=1000, gamma=0.01, epsilon=0.01), AutoScaler())
    models = {"good": PLS, "noise": memorizing}
    tuner = Tuner(space={"SVR": {}})  # Only the PLS is optimized.
    fusion = HighLevelFusion(source_models=models, oof=oof, tuner=tuner, **QUIET)
    return fusion.run(*split(data, 10)), data


def oof_table() -> str:
    """Predictions of the ten samples, already seen and held out."""
    result, data = _example(oof=True)
    columns = [
        result[name].predictions.query("set == @kind", local_dict={"kind": kind})["y_pred"].to_numpy()
        for kind in ("cal", "cv")
        for name in result.sources
    ]
    rows = [
        [k + 1, *(f"{value:.1f}" for value in (data.y.iloc[k], *(column[k] for column in columns)))]
        for k in range(10)
    ]
    header = ["Sample", "y", "`good`, seen", "`noise`, seen", "`good`, held out", "`noise`, held out"]
    return markdown(header, rows)


def _simple_error(result: FusionResult, X: dict[str, Any], y: np.ndarray) -> float:
    """Cross-validate only the final model, which receives predictions of samples already seen."""
    seen = np.column_stack([result[name].model.predict(X[name]) for name in result.best_combination])
    folds = make_folds(5, seen, y, REGRESSION, 0)
    held_out = held_out_predictions(LinearRegression(), seen, y, folds)
    return float(np.sqrt(np.mean((y - held_out) ** 2)))


def oof_weights() -> str:
    """Weights of the sources and errors in the example of ten samples."""
    rows = []
    for oof in (False, True):
        result, data = _example(oof)
        X, y = {name: table[:10] for name, table in data.X.items()}, data.y.to_numpy()[:10]
        simple = error_of(result, "cv") if oof else _simple_error(result, X, y)
        figures = [*result.weights.iloc[0], simple, error_of(result)]
        rows.append([f"`oof={oof}`", *(f"{value:.2f}" for value in figures)])
    alone = result["good"].metrics["RMSE"]
    rows.append(["`good` alone", "", "", "", f"{alone['cv']:.2f}", f"{alone['pred']:.2f}"])
    header = [
        "",
        "Intercept",
        "Weight of `good`",
        "Weight of `noise`",
        "RMSECV, final model only",
        "RMSEP, 200 samples",
    ]
    return markdown(header, rows)


def oof_new_sample() -> str:
    """Prediction of the first test sample of the example, step by step."""
    result, data = _example(oof=True)
    intercept, *weights = result.weights.iloc[0]
    new = {name: table[10:11] for name, table in data.X.items()}
    parts = [float(result[name].model.predict(new[name])[0]) for name in result.sources]
    total = float(result.predict(new)[0])
    if not np.isclose(total, intercept + np.dot(weights, parts)):
        raise RuntimeError("The weights do not reproduce the prediction.")
    signs = ["+" if weight >= 0 else "-" for weight in weights]
    terms = [f"{s} {abs(w):.3f} × {p:.3f}" for s, w, p in zip(signs, weights, parts, strict=True)]
    return (
        "```text\n"
        f"good predicts  {parts[0]:.3f}\n"
        f"noise predicts {parts[1]:.3f}\n"
        f"final model:   {intercept:.3f} {terms[0]} {terms[1]} = {total:.2f}\n"
        f"actual value:  {data.y.iloc[10]:.2f}\n"
        "```"
    )


def oof_error() -> str:
    """Error announced by three validations and error with new samples, average of six datasets."""
    models = {
        "PLS": PLS,
        "SVM": Regressor(SVR(C=10), AutoScaler()),
        "RF": RandomForestRegressor(n_estimators=50),
    }
    tuner = Tuner(space={"SVR": {}, "RandomForestRegressor": {}})  # Only the PLS is optimized.
    rows = []
    for name, model in models.items():
        errors = []
        for seed in range(6):
            data = make_multisource_regression(280, sources=3, n_features=60, random_state=seed)
            cal, y, new, y_new = split(data, 80)
            results = {}
            for oof in (False, True):
                fusion = HighLevelFusion(
                    source_models=model, oof=oof, tuner=tuner, combinations=[tuple(cal)], **QUIET
                )
                results[oof] = fusion.run(cal, y, new, y_new)
            line = [_simple_error(results[False], cal, y)]
            line += [error_of(results[oof], kind) for oof in (False, True) for kind in ("cv", "pred")]
            errors.append(np.array(line) / y_new.std())
        rows.append([name, *(float(value) for value in np.mean(errors, axis=0))])
    header = [
        "Source models",
        "`False`: simple RMSECV",
        "`False`: RMSECV",
        "`False`: RMSEP",
        "`True`: RMSECV",
        "`True`: RMSEP",
    ]
    return markdown(header, rows)


# ------------------------------------------------------------------------------------ mid level
def mid_random() -> str:
    """Target without any relation to the data: scores learned once or within each fold."""
    once, inside = [], []
    for seed in range(8):
        X = make_multisource_regression(80, sources=2, n_features=300, random_state=seed).X
        y = np.random.RandomState(100 + seed).normal(10, 2, 80)
        result = MidLevelFusion(**QUIET).run(X, y)
        inside.append(result.best.metrics.at["cv", "R2"])
        scores = np.hstack([result[name].model.transform(X[name]) for name in X])
        folds = make_folds(5, scores, y, REGRESSION, 0)
        errors = y - held_out_predictions(LinearRegression(), scores, y, folds)
        once.append(1 - np.sum(errors**2) / np.sum((y - y.mean()) ** 2))
    labels = {
        "once, with all samples (incorrect)": once,
        "again within each fold (this library)": inside,
    }
    rows = [
        [label, *(f"{value:.2f}" for value in (np.mean(values), min(values), max(values)))]
        for label, values in labels.items()
    ]
    return markdown(["The scores are learned", "Mean R2", "Smallest", "Largest"], rows)


def mid_axes() -> str:
    """Correlation between the scores of all samples and those of held-out samples."""
    n_scores = 6
    correlations = []
    for seed in range(8):
        data = make_multisource_regression(80, sources=1, n_features=100, random_state=seed)
        X, y = data.X["source_1"].to_numpy(), data.y.to_numpy()
        extractor = Regressor(PLSRegression(n_scores, scale=False))
        complete = extractor.fit(X, y).transform(X)
        held_out = np.zeros_like(complete)
        for train, test in make_folds(5, X, y, REGRESSION, 0):
            held_out[test] = extractor.fit(X[train], y[train]).transform(X[test])
        pairs = zip(complete.T, held_out.T, strict=True)
        correlations.append([abs(np.corrcoef(first, second)[0, 1]) for first, second in pairs])
    row = [f"{value:.2f}" for value in np.median(correlations, axis=0)]
    return markdown([f"LV{k + 1}" for k in range(n_scores)], [row])


EXTRACTOR_DATA = {
    "little noise": {"noise": 0.1, "n_interferents": 3, "n_shared": 1, "n_unique": 2},
    "much noise": {"noise": 1.0, "n_interferents": 8, "n_shared": 2, "n_unique": 3},
}


def _extractor_data(kind: str, seed: int) -> tuple[dict, np.ndarray, dict, np.ndarray]:
    """Three sources of 60 variables, with 100 calibration samples and 400 test samples."""
    options = dict(EXTRACTOR_DATA[kind])
    source = {name: options.pop(name) for name in ("noise", "n_interferents")}
    sources = [SourceSpec(name, 60, **source) for name in ("xrf", "nir", "vis")]
    return split(make_multisource_regression(500, sources=sources, random_state=seed, **options), 100)


def _extractor_errors(extractor: Any, kind: str) -> dict[str, float]:
    """Average of 20 datasets: number of scores, errors divided by the deviation of ``y``, and gain."""
    rows = []
    for seed in range(20):
        cal, y, new, y_new = _extractor_data(kind, seed)
        fusion = MidLevelFusion(extractor=extractor, combinations=[tuple(cal)], **QUIET)
        result = fusion.run(cal, y, new, y_new)
        fused = result.ranking.query("kind == 'fusion'").iloc[0]
        rows.append(
            {
                "scores": np.mean(list(result.n_scores.values())),
                "source": min(result[name].metrics.at["cv", "RMSE"] for name in cal) / y_new.std(),
                "cv": error_of(result, "cv") / y_new.std(),
                "pred": error_of(result, "pred") / y_new.std(),
                "gain": fused["improvement_pct"],
            }
        )
    return {name: float(np.mean([row[name] for row in rows])) for name in rows[0]}


def _extractor_choice(kind: str) -> str:
    """Errors of the fusion with latent variables and with principal components, for several numbers."""
    numbers = {
        "**1 to 10**, the default": None,
        "1 to 15": (1, 15),
        "5 to 15": (5, 15),
        "3, fixed": 3,
        "6, fixed": 6,
        "10, fixed": 10,
    }
    rows = []
    for label, number in numbers.items():
        row: list[Any] = [label]
        for kind_of_extractor in (PLSExtractor, PCRExtractor):
            errors = _extractor_errors(kind_of_extractor(number), kind)
            row += [f"{errors['scores']:.1f}", errors["cv"], errors["pred"]]
        rows.append(row)
    names = [("PLS", "LVs per source"), ("PCR", "PCs per source")]
    columns = [f"{name}: {column}" for name, counted in names for column in (counted, "RMSECV", "RMSEP")]
    return markdown(["Numbers tried", *columns], rows)


def extractor_little_noise() -> str:
    """Choice of the extractor and of its numbers in sources with little noise."""
    return _extractor_choice("little noise")


def extractor_much_noise() -> str:
    """Choice of the extractor and of its numbers in sources with much noise."""
    return _extractor_choice("much noise")


def extractor_gain() -> str:
    """The gain over the best source does not tell which extractor is better."""
    rows = []
    for label, extractor in {
        "`PLSExtractor()`, 1 to 10": PLSExtractor(),
        "`PLSExtractor(6)`": PLSExtractor(6),
        "`PLSExtractor(8)`": PLSExtractor(8),
    }.items():
        errors = _extractor_errors(extractor, "much noise")
        rows.append([label, errors["source"], errors["cv"], f"{errors['gain']:+.1f} %", errors["pred"]])
    header = ["Extractor", "Best source: RMSECV", "Fusion: RMSECV", "`improvement_pct`", "Fusion: RMSEP"]
    return markdown(header, rows)


# ------------------------------------------------------------------------- choice of the models
def forms() -> str:
    """The three forms of ``source_models`` with the same data."""
    data = make_multisource_regression(
        n_samples=400, sources=2, n_features=[200, 100], random_state=3
    )
    given = {
        "one model: PLS": PLS,
        "one model: autoscaled SVM": SCALED_SVM,
        "dictionary: SVM and PLS": {"source_1": SCALED_SVM, "source_2": PLS},
        "dictionary: PLS and SVM": {"source_1": PLS, "source_2": SCALED_SVM},
        "list: `[PLS, SVM]`": [PLS, SCALED_SVM],
    }
    abbreviations = {"PLSRegression": "PLS", "SVR": "SVM"}
    rows, single = [], []
    for label, models in given.items():
        result = HighLevelFusion(source_models=models, **QUIET).run(*split(data, 100))
        used = [abbreviations[entry.metadata["model"]] for entry in result.sources.values()]
        rows.append([label, " and ".join(used), error_of(result, "cv"), error_of(result)])
        single += [
            tuple(float(entry.metrics.at[kind, "RMSE"]) for kind in ("cv", "pred"))
            for entry in result.sources.values()
        ]
    rows.append(["best source alone", "", *min(single)])
    return markdown(["`source_models`", "Model of each source", "RMSECV", "RMSEP"], rows)


def scaling() -> str:
    """Effect of autoscaling when the channels have very different scales, average of four datasets."""
    rows = []
    for name in ("SVM", "PLS", "RF"):
        errors: dict[bool, list[float]] = {False: [], True: []}
        for seed in range(4):
            data = make_multisource_regression(
                n_samples=300, sources=1, n_features=40, noise=0.3, random_state=seed
            )
            factors = 10 ** np.random.RandomState(seed).uniform(-2, 2, 40)  # From 0.01 to 100.
            X, y = data.X["source_1"].to_numpy() * factors, data.y.to_numpy()
            for scaled in errors:
                steps = AutoScaler() if scaled else None
                if name == "RF":
                    forest = Regressor(RandomForestRegressor(n_estimators=50, max_features=0.3), steps)
                    result = fit_report(forest, X[:100], y[:100], X[100:], y[100:], **QUIET)
                else:
                    model, search = (SVR(), RandomSearch(25)) if name == "SVM" else (PLS, None)
                    tuner = Tuner(Regressor(model, steps), search=search, **QUIET)
                    result = fit_report(tuner, X[:100], y[:100], X[100:], y[100:])
                errors[scaled].append(result.metrics.at["pred", "RMSE"] / y[100:].std())
        rows.append([name, float(np.mean(errors[False])), float(np.mean(errors[True]))])
    return markdown(["Model", "Without autoscaling", "With autoscaling"], rows)


def unit() -> str:
    """Sensitivity of models that are not optimized to the unit of the target."""
    data = make_multisource_regression(n_samples=300, sources=2, n_features=60, random_state=5)
    cal, y, new, y_new = split(data, 100)
    configurations = (
        (SVR(), None),
        (SVR(), Tuner(search=RandomSearch(30))),
        (RandomForestRegressor(n_estimators=50), None),
    )
    rows = []
    for factor in (0.01, 1, 100):
        row: list[Any] = [f"multiplied by {factor}"]
        for model, tuner in configurations:
            fusion = LowLevelFusion(model, tuner=tuner, **QUIET)
            result = fusion.run(cal, factor * y, new, factor * y_new)
            row.append(error_of(result) / float(factor * y_new.std()))
        rows.append(row)
    return markdown(["Unit of y", "SVM, `tuner=None`", "SVM, optimized", "RF, `tuner=None`"], rows)


def blocks() -> str:
    """Scaling of a source of counts with 400 channels and another with 20, average of six datasets."""
    options = {
        "`AutoScaler()` (default)": AutoScaler(),
        "`FrobeniusScaler()`": FrobeniusScaler(),
        "`None`": None,
    }
    rows = []
    for label, step in options.items():
        shares, errors = [], []
        for seed in range(6):
            data = make_multisource_regression(
                n_samples=300,
                sources=2,
                n_features=[400, 20],
                kinds=["counts", "spectral"],
                random_state=seed,
            )
            cal, y, new, y_new = split(data, 100)
            result = LowLevelFusion(fused_preprocessing=step, **QUIET).run(cal, y, new, y_new)
            model = result.best.model
            variances = np.asarray(model.fused_matrix(cal)).var(axis=0)
            second = (model.features["source"] == "source_2").to_numpy()
            shares.append(100 * variances[second].sum() / variances.sum())
            errors.append(error_of(result) / y_new.std())
        share = float(np.mean(shares))
        rows.append([label, f"{share:.0f} %" if share > 0.5 else "almost 0 %", float(np.mean(errors))])
    return markdown(["`fused_preprocessing`", "Variance of the source with 20 channels", "RMSEP"], rows)


def balancing() -> str:
    """Balance of three sources in a low-level fusion, with steps in each source and in all columns."""
    sources = [
        SourceSpec("xrf", n_features=300, kind="counts", intensity=1000),
        SourceSpec("nir", n_features=200, noise=0.1, scatter=0.05),
        SourceSpec("vis", n_features=50, noise=0.2),
    ]
    options = {
        ("`AutoScaler()` (default)", "`True` or `False`"): (AutoScaler(), True),
        ("`FrobeniusScaler()`", "`True`"): (FrobeniusScaler(), True),
        ("`FrobeniusScaler()`", "`False`"): (FrobeniusScaler(), False),
        ("`None`", "`True` or `False`"): (None, True),
    }
    rows = []
    for (label, mode), (step, per_source) in options.items():
        shares, errors = [], []
        for seed in range(6):
            data = make_multisource_regression(300, sources, n_shared=1, n_unique=2, random_state=seed)
            cal, y, new, y_new = split(data, 100)
            fusion = LowLevelFusion(
                fused_preprocessing=step, fused_per_source=per_source, combinations=[tuple(cal)], **QUIET
            )
            model = (result := fusion.run(cal, y, new, y_new)).best.model
            variances = np.asarray(model.fused_matrix(cal)).var(axis=0)
            origin = model.features["source"].to_numpy()
            shares.append([100 * variances[origin == name].sum() / variances.sum() for name in cal])
            errors.append(error_of(result) / y_new.std())
        weights = " / ".join(f"{share:.0f}" for share in np.mean(shares, axis=0))
        rows.append([label, mode, f"{weights} %", float(np.mean(errors))])
    header = ["`fused_preprocessing`", "`fused_per_source`", "Variance of XRF / NIR / VIS", "RMSEP"]
    return markdown(header, rows)


def _selection_error(useless: bool, per_source: bool, k: int) -> float:
    """Average error of 24 low-level fusions in which some variables are selected."""
    errors = []
    for seed in range(24):
        roles = ["complementary", "complementary", "noise" if useless else "complementary"]
        data = make_multisource_regression(280, n_features=[150] * 3, roles=roles, noise=0.2, random_state=seed)
        cal, y, new, y_new = split(data, 80)
        steps = [AutoScaler(), SelectKBest(f_regression, k=k)]
        fusion = LowLevelFusion(
            fused_preprocessing=steps, fused_per_source=per_source, combinations=[tuple(cal)], **QUIET
        )
        errors.append(error_of(fusion.run(cal, y, new, y_new)) / np.asarray(data.y).std())
    return float(np.mean(errors))


def selection() -> str:
    """Selection of variables in each source or among all columns, with the same total number."""
    rows = [
        [label, _selection_error(useless, True, 20), _selection_error(useless, False, 60)]
        for label, useless in {"the three sources are useful": False, "one source has only noise": True}.items()
    ]
    return markdown(["RMSEP", "20 of each source (`True`)", "60 among all (`False`)"], rows)


def replicates() -> str:
    """Errors when the replicates of a sample are in different folds and when they are together."""
    outcomes: dict[tuple[str, str], list[list[float]]] = {}
    sample = np.repeat(np.arange(40), 3)
    options = {
        "replicates in different folds": 5,
        "replicates together": PredefinedSplit(sample % 5),
    }
    for seed in range(6):
        data = make_multisource_regression(240, 1, 100, r2_max=0.8, noise=0.3, random_state=seed)
        X, y = data.X["source_1"].to_numpy(), np.asarray(data.y)
        rng = np.random.RandomState(seed)
        repeated = np.repeat(X, 3, axis=0)
        repeated += 0.1 * X.std(axis=0) * rng.normal(size=repeated.shape)
        cal = repeated[: sample.size], np.repeat(y[:40], 3)
        new = repeated[sample.size :], np.repeat(y[40:], 3)
        for division, cv in options.items():
            reports = {
                "PLS": fit_report(Tuner(PLS, cv=cv, **QUIET), *cal, *new),
                "RF": fit_report(RandomForestRegressor(n_estimators=30), *cal, *new, cv=cv, **QUIET),
            }
            for name, report in reports.items():
                error = report.metrics["RMSE"] / y.std()
                selected = report.best_params.get("n_components", 0)
                outcomes.setdefault((name, division), []).append([selected, error["cv"], error["pred"]])
    rows = []
    for key in sorted(outcomes):
        selected, *errors = map(float, np.mean(outcomes[key], axis=0))
        rows.append([*key, f"{selected:.1f}" if selected else "", *errors])
    return markdown(["Model", "Folds", "Latent variables", "RMSECV", "RMSEP"], rows)


# ------------------------------------------------------------------- rule of one standard error
def _latent_variables(X: Any, y: Any, seed: int, one: bool) -> Tuner:
    """Select the number of latent variables of PLS, with or without the rule."""
    search = GridSearch(one_standard_error=one)
    return Tuner(PLS, search=search, random_state=seed, verbose=0).fit(X, y)


def one_se_example() -> str:
    """RMSECV of each number of latent variables and limit of the rule, for one dataset."""
    data = load_recipe("reference_linear")
    X, y = data.X["source_2"][:80], data.y[:80]
    history = _latent_variables(X, y, 1, one=False).search_history_[:6]
    best = history.loc[history["rmsecv"].idxmin()]
    limit = best["rmsecv"] + best["fold_sd"] / np.sqrt(5)
    chosen = _latent_variables(X, y, 1, one=True).best_params_["n_components"]
    rows = []
    for number, error, deviation in history[["n_components", "rmsecv", "fold_sd"]].itertuples(index=False):
        marks = {"smallest RMSECV": best["n_components"], "selected by the rule": chosen}
        note = ", ".join(text for text, marked in marks.items() if number == marked)
        within = "yes" if error <= limit else "no"
        rows.append([int(number), float(error), float(deviation), within, note])
    return markdown(
        ["Latent variables", "RMSECV", "`fold_sd`", f"RMSECV up to {limit:.3f}", ""], rows
    )


def one_se_comparison() -> str:
    """Both selections in all sources of the recipes, each divided at random six times."""
    found: dict[bool, list[tuple[int, float]]] = {False: [], True: []}
    for recipe in list_recipes():
        data = load_recipe(recipe)
        y = np.asarray(data.y)
        for table in data.X.values():
            X = np.asarray(table)
            for seed in range(6):
                order = np.random.default_rng(seed).permutation(len(y))
                cal, new = np.split(order, [int(0.7 * len(y))])
                for one, values in found.items():
                    tuner = _latent_variables(X[cal], y[cal], seed, one)
                    error = np.sqrt(np.mean((tuner.predict(X[new]) - y[new]) ** 2)) / y[cal].std(ddof=1)
                    values.append((tuner.best_params_["n_components"], error))
    rows = []
    for one, name in ((False, "smallest RMSECV, the default"), (True, "one standard error")):
        numbers, errors = np.array(found[one]).T
        rows.append([name, f"{numbers.mean():.1f}", float(errors.mean())])
    difference = np.subtract(*(np.array(found[one])[:, 1] for one in (True, False)))
    error = difference.std(ddof=1) / np.sqrt(difference.size)
    rows.append(["difference", "", f"{difference.mean():.3f} ± {error:.3f}"])
    return markdown(["Selection", "Latent variables, mean", "RMSEP / std(y), mean"], rows)


def levels() -> str:
    """The three levels with the default settings, for one dataset."""
    data = make_multisource_regression(n_samples=300, sources=3, n_features=100, random_state=0)
    parts = split(data, 100)
    fusions = (LowLevelFusion, MidLevelFusion, HighLevelFusion)
    table = compare_levels(*(fusion(**QUIET).run(*parts) for fusion in fusions))
    rows = [
        [rank, row.run, row.combination, float(row.RMSE_cv), float(row.RMSE_pred)]
        for rank, row in zip(table.index, table.itertuples(), strict=True)
    ]
    return markdown(["Rank", "Level", "Combination", "RMSECV", "RMSEP"], rows)


# ------------------------------------------------------------------------------ synthetic data
def _guiding_example() -> Any:
    """Return the small dataset that the page about synthetic data follows."""
    return make_multisource_regression(
        n_samples=5, sources=2, n_features=[200, 300], kinds=["spectral", "counts"], random_state=0
    )


def synthetic_samples() -> str:
    """Hidden concentrations of the guiding example."""
    table = _guiding_example().truth.concentrations
    rows = [[name, *map(float, values)] for name, values in zip(table.index, table.to_numpy(), strict=True)]
    return markdown(["Sample", *(f"`{name}`" for name in table)], rows)


def synthetic_target() -> str:
    """Origin of the target of every sample of the guiding example."""
    data = _guiding_example()
    truth = data.truth
    parts = truth.concentrations * truth.coefficients
    groups = {
        "`shared_1`": ["shared_1"],
        "Analytes of source 1": ["source_1_1", "source_1_2"],
        "Analytes of source 2": ["source_2_1", "source_2_2"],
    }
    rows = []
    for sample, y in data.y.items():
        signal = float(truth.signal[sample])
        added = [f"{parts.loc[sample, analytes].sum():+.3f}" for analytes in groups.values()]
        rows.append([sample, "10", *added, signal, f"{y - signal:+.3f}", float(y)])
    return markdown(["Sample", "Constant", *groups, "Signal s", "Noise", "y"], rows)


def _explained(columns: Any, y: Any) -> float:
    """Return the R² of a linear regression with many more samples than variables."""
    return float(LinearRegression().fit(columns, y).score(columns, y))


def _at_the_peaks(data: Any, *names: str) -> np.ndarray:
    """Return the channels closest to the peaks of some sources, side by side."""
    return np.hstack([data.X[name][data.truth.peaks[name]["channel"]].to_numpy() for name in names])


def synthetic_overlap() -> str:
    """How well the channel of a peak reveals the concentration of its analyte, average of 30 datasets."""
    rows = []
    for number in (0, 3, 10):
        row: list[Any] = [str(number)]
        for width in (0.05, 0.02):
            spec = SourceSpec("source", 200, n_interferents=number, peak_width=width)
            values = []
            for seed in range(30):
                data = make_multisource_regression(n_samples=500, sources=[spec], random_state=seed)
                peaks = data.truth.peaks["source"]
                for name, z in data.truth.concentrations.items():
                    values.append(np.corrcoef(data.X["source"][peaks.at[name, "channel"]], z)[0, 1] ** 2)
            row.append(float(np.mean(values)))
        rows.append(row)
    return markdown(["Interferents", "Broad peaks (0.05, the default)", "Narrow peaks (0.02)"], rows)


def synthetic_roles() -> str:
    """Part of the target explained by sources of different roles, average of ten datasets."""
    sources = [
        SourceSpec("a", 200),
        SourceSpec("b", 200),
        SourceSpec("copy", 200, role="redundant", redundant_of="a"),
        SourceSpec("noise", 200, role="noise"),
    ]
    options = {
        "`a` (complementary)": ("a",),
        "`b` (complementary)": ("b",),
        "`noise` (noise)": ("noise",),
        "`a` + `b`": ("a", "b"),
        "`a` + `copy` (redundant)": ("a", "copy"),
        "`a` + `noise`": ("a", "noise"),
    }
    found: dict[str, list[list[float]]] = {label: [] for label in options}
    for seed in range(10):
        pair = [
            make_multisource_regression(n_samples=1000, sources=sources, response=response, random_state=seed)
            for response in ("linear", "nonlinear")
        ]
        for label, names in options.items():
            found[label].append([_explained(_at_the_peaks(data, *names), data.y) for data in pair])
    rows = [[label, *map(float, np.mean(values, axis=0))] for label, values in found.items()]
    return markdown(["Sources", "R², linear response", "R², nonlinear response"], rows)


def synthetic_nonlinear() -> str:
    """Limit of a linear model that knows the true concentrations, in 40 datasets."""
    rows = []
    for response in ("linear", "nonlinear"):
        values = []
        for seed in range(40):
            data = make_multisource_regression(5000, 2, 5, response=response, random_state=seed)
            values.append(_explained(data.truth.concentrations, data.y))
        rows.append([f'`"{response}"`', float(np.mean(values)), float(min(values)), float(max(values))])
    return markdown(["`response`", "Mean R²", "Smallest", "Largest"], rows)


def synthetic_scatter() -> str:
    """Test R² of PLS with and without a correction of scattering, average of eight datasets."""
    options = ([MeanCenter()], [SNV(), MeanCenter()], [MSC(), MeanCenter()])
    rows = []
    for scatter in (0.0, 0.05, 0.25):
        errors: list[list[float]] = [[] for _ in options]
        for seed in range(8):
            spec = SourceSpec("source", 200, scatter=scatter)
            data = make_multisource_regression(n_samples=500, sources=[spec], random_state=seed)
            X, y = data.X["source"].to_numpy(), data.y.to_numpy()
            for values, steps in zip(errors, options, strict=True):
                result = fit_report(Tuner(Regressor(PLS, steps), **QUIET), X[:100], y[:100], X[100:], y[100:])
                values.append(result.metrics.at["pred", "R2"])
        rows.append([str(scatter), *(float(np.mean(values)) for values in errors)])
    return markdown(["`scatter`", "Only `MeanCenter`", "`SNV`", "`MSC`"], rows)


# ------------------------------------------------------------------------------- elapsed times
def times() -> str:
    """Time of all fusions of 4 sources, with 100 samples and one thread."""
    data = make_multisource_regression(n_samples=100, sources=4, n_features=200, random_state=0)
    models = {"MLR": LinearRegression(), "PLS": PLS, "SVM": SVR(), "RF": RandomForestRegressor()}
    rows = []
    for name, model in models.items():
        row: list[Any] = [name]
        for fusion in (LowLevelFusion, MidLevelFusion, HighLevelFusion):
            if fusion is LowLevelFusion and name == "MLR":
                row.append("not possible")  # More variables than samples.
                continue
            start = time.perf_counter()
            fusion(model, **QUIET).run(data.X, data.y)
            seconds = time.perf_counter() - start
            row.append(f"{seconds:.0f} s" if seconds < 90 else f"{seconds / 60:.0f} min")
            print(f"{name}, {fusion.__name__}: {seconds:.1f} s", flush=True)
        rows.append(row)
    return markdown(["Final model", "Low", "Mid", "High"], rows)


TABLES: dict[str, Callable[[], str]] = {
    "messages": messages,
    "summary": summary,
    "mistakes": mistakes,
    "steps": steps,
    "repeated_steps": repeated_steps,
    "fold_values": fold_values,
    "filter_window": filter_window,
    "filter_ends": filter_ends,
    "oof_table": oof_table,
    "oof_weights": oof_weights,
    "oof_new_sample": oof_new_sample,
    "oof_error": oof_error,
    "mid_random": mid_random,
    "mid_axes": mid_axes,
    "extractor_gain": extractor_gain,
    "extractor_little_noise": extractor_little_noise,
    "extractor_much_noise": extractor_much_noise,
    "forms": forms,
    "scaling": scaling,
    "unit": unit,
    "blocks": blocks,
    "balancing": balancing,
    "selection": selection,
    "replicates": replicates,
    "one_se_example": one_se_example,
    "one_se_comparison": one_se_comparison,
    "levels": levels,
    "synthetic_samples": synthetic_samples,
    "synthetic_target": synthetic_target,
    "synthetic_overlap": synthetic_overlap,
    "synthetic_roles": synthetic_roles,
    "synthetic_nonlinear": synthetic_nonlinear,
    "synthetic_scatter": synthetic_scatter,
    "times": times,
}
ON_REQUEST = ("times",)


def build(name: str) -> tuple[str, str, float]:
    """Compute one table, without the warnings of the models."""
    start = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        text = TABLES[name]()
    return name, text, time.perf_counter() - start


def write(name: str, text: str) -> int:
    """Replace a table in the pages and return the number of places in which it was found."""
    pattern = re.compile(rf"(<!-- table: {name} -->\n).*?(<!-- end of table -->)", flags=re.DOTALL)
    found = 0
    for page in DOCS.glob("*.md"):
        content = page.read_text(encoding="utf-8")
        updated, count = pattern.subn(lambda match: f"{match[1]}\n{text}\n\n{match[2]}", content)
        if count:
            page.write_text(updated, encoding="utf-8", newline="\n")
            found += count
    return found


def main() -> int:
    """Run the script from the command line."""
    parser = argparse.ArgumentParser(description="Generate the tables of the documentation.")
    parser.add_argument("names", nargs="*", metavar="table", help=f"one or more of: {', '.join(TABLES)}")
    parser.add_argument("--write", action="store_true", help="update the pages")
    parser.add_argument("--jobs", type=int, default=4, help="simultaneous tables (default: 4)")
    options = parser.parse_args()
    unknown = sorted(set(options.names) - set(TABLES))
    if unknown:
        parser.error(f"unknown table: {', '.join(unknown)}. Available: {', '.join(TABLES)}")
    names = options.names or [name for name in TABLES if name not in ON_REQUEST]
    missing = []
    with ProcessPoolExecutor(1 if "times" in names else options.jobs) as pool:
        for name, text, seconds in pool.map(build, names):
            print(f"\n{name} ({seconds:.0f} s)\n\n{text}", flush=True)
            if options.write and not write(name, text):
                missing.append(name)
    if missing:
        print(f"\nThese tables have no place in the pages: {', '.join(missing)}.")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
