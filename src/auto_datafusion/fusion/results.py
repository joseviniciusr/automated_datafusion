"""Results of a fusion.

Purpose
-------
:class:`FusionResult` gathers the individual models of the sources and all fused models, with the
same figures of merit, and orders them. :func:`compare_levels` places results of different levels in
a single table.

Position in the architecture
----------------------------
The object is returned by ``run`` of the data fusion classes. Each model it contains is described
by a :class:`~auto_datafusion.results.ModelResult`, exactly as those of
:func:`~auto_datafusion.results.fit_report`::

    FusionResult
     |-- ranking, metrics, predictions, best_combination, failures, metadata
     |-- sources["xrf"]  --> ModelResult of the individual model
     |-- ["xrf", "nir"]  --> ModelResult of the fused model, whose .model is a FusedModel

How the best combination is chosen
----------------------------------
The combination with the smallest cross-validation error is selected (``criterion`` of the tuner,
RMSECV by default). The test set never takes part in the choice: its errors are reported only so
that the performance on new samples may be judged. Choosing by the test error would make it
optimistic.

Examples
--------
>>> from auto_datafusion import LowLevelFusion
>>> from auto_datafusion.datasets import load_recipe
>>> data = load_recipe("small_sample")
>>> result = LowLevelFusion(random_state=0, verbose=0).run(data.X, data.y)
>>> result.best_combination
('source_1', 'source_2')
>>> sorted(result.ranking["combination"])
['source_1', 'source_1+source_2', 'source_2']
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ..results import ModelResult, SavedResult, to_basic
from ._checks import label_of, suggestion

__all__ = ["FusionResult", "compare_levels"]

# Figure of merit that corresponds to each criterion.
_FIGURES = {"rmsecv": "RMSE", "maecv": "MAE"}


@dataclass(frozen=True, repr=False, eq=False)
class FusionResult(SavedResult):
    """Outcome of all sources and combinations of one fusion.

    Instances are created by the method ``run`` of the data fusion classes. Individual models are
    obtained with square brackets: ``result["xrf"]`` for a source and ``result["xrf", "nir"]`` for a
    combination. The order of the sources is irrelevant.

    Parameters
    ----------
    sources : dict of str to ModelResult
        Individual model of each source.
    fusions : dict of tuple to ModelResult
        Fused model of each combination.
    metadata : dict
        Settings needed to understand and reproduce the result: level, arguments, preprocessing,
        folds, seed, versions of the libraries and elapsed time.
    failures : pandas.DataFrame
        Models that could not be fitted: ``combination``, ``stage``, ``error`` and ``message``. Empty
        when everything succeeded.
    source_selection : pandas.DataFrame or None
        High level only. One row per source and candidate of ``source_models``, with figures of
        merit, hyperparameters and the column ``selected``.
    weights : pandas.DataFrame or None
        High level with ``MLRRegressor`` only. Intercept and weight of each source in each
        combination, in the original unit of the target:
        ``y = intercept + sum(weight * prediction of the source)``.
    n_components : dict of str to int or None
        Mid level only. Number of scores that each source provides.

    Attributes
    ----------
    metrics : pandas.DataFrame
        One row per model and set (``cal``, ``cv``, ``pred``) with all figures of merit.
    ranking : pandas.DataFrame
        One row per model, from the smallest to the largest cross-validation error, with the
        figures of merit of all sets (``RMSE_cv``, ``R2_pred``, ...). ``improvement`` is the
        percentage by which the cross-validation error is smaller than that of the best single
        source; a negative value means that the fusion was not advantageous.
    predictions : pandas.DataFrame
        One row per prediction: ``combination``, ``kind``, ``sample``, ``set``, ``y_true`` and
        ``y_pred``.
    best_combination : tuple of str
        Fusion with the smallest cross-validation error.
    best : ModelResult
        Result of that combination.

    Examples
    --------
    >>> from auto_datafusion import HighLevelFusion
    >>> from auto_datafusion.datasets import load_recipe
    >>> data = load_recipe("small_sample")
    >>> result = HighLevelFusion(random_state=0, verbose=0).run(data.X, data.y)
    >>> result["source_2", "source_1"] is result.best
    True
    >>> list(result.weights.columns)
    ['intercept', 'source_1', 'source_2']
    >>> len(result.predict(data.X))
    30
    """

    sources: dict[str, ModelResult]
    fusions: dict[tuple[str, ...], ModelResult]
    metadata: dict[str, Any]
    failures: pd.DataFrame
    source_selection: pd.DataFrame | None = None
    weights: pd.DataFrame | None = None
    n_components: dict[str, int] | None = None
    metrics: pd.DataFrame = field(init=False)
    ranking: pd.DataFrame = field(init=False)
    predictions: pd.DataFrame = field(init=False)

    def __post_init__(self) -> None:
        """Assemble the tables from the individual results."""
        entries = [((name,), "source", result) for name, result in self.sources.items()]
        entries += [(names, "fusion", result) for names, result in self.fusions.items()]
        object.__setattr__(self, "metrics", _gather(entries, "metrics"))
        object.__setattr__(self, "predictions", _gather(entries, "predictions"))
        figure = f"{_FIGURES[self.metadata['criterion']]}_cv"
        object.__setattr__(self, "ranking", _rank(entries, figure))

    @property
    def best_combination(self) -> tuple[str, ...]:
        """Fusion with the smallest cross-validation error."""
        fused = self.ranking[self.ranking["kind"] == "fusion"]
        return tuple(fused["combination"].iloc[0].split("+"))

    @property
    def best(self) -> ModelResult:
        """Result of the fusion with the smallest cross-validation error."""
        return self.fusions[self.best_combination]

    def __getitem__(self, key: Any) -> ModelResult:
        """Return the result of a source or of a combination, in any order of the sources."""
        names = key.split("+") if isinstance(key, str) else list(key)
        if len(names) == 1 and names[0] in self.sources:
            return self.sources[names[0]]
        for combination, result in self.fusions.items():
            if len(names) == len(combination) and set(names) == set(combination):
                return result
        known = self.metadata["sources"]
        for name in names:
            if name not in known:
                raise KeyError(
                    f"Unknown source {name!r}.{suggestion(name, known)} Sources: {', '.join(known)}."
                )
        label = label_of([name for name in known if name in names])
        failed = label in set(self.failures["combination"])
        reason = "could not be fitted; see failures" if failed else "was not evaluated"
        available = ", ".join(map(label_of, [*((name,) for name in self.sources), *self.fusions]))
        raise KeyError(f"The combination {label} {reason}. Available: {available}.")

    def predict(self, X: Mapping[str, Any], combination: Any = None) -> np.ndarray:
        """Predict new samples with the best fusion, or with another model.

        Parameters
        ----------
        X : dict of str to array-like
            One matrix per source, before preprocessing. Sources that the model does not use may be
            present and are ignored.
        combination : tuple of str or str, optional
            Model to be used, e.g. ``("xrf", "nir")`` or ``"xrf"``. By default, the best fusion.

        Returns
        -------
        numpy.ndarray of shape (n_samples,)
            Predicted values.
        """
        if not isinstance(X, Mapping):
            raise TypeError(
                f"X must be a dictionary with one matrix per source, got {type(X).__name__}."
            )
        if combination is None:
            return self.best.model.predict(X)
        result = self[combination]
        for name, individual in self.sources.items():
            if result is individual:
                if name not in X:
                    raise ValueError(f"This model needs the source {name!r}, absent from the data.")
                return result.model.predict(X[name])
        return result.model.predict(X)

    def to_dict(self) -> dict[str, Any]:
        """Convert everything except the models to basic Python types.

        Returns
        -------
        dict
            Content that can be written as JSON. Undefined values become ``None``.
        """
        models = {(name,): result for name, result in self.sources.items()} | self.fusions
        content = {
            "best_combination": self.best_combination,
            "ranking": self.ranking.reset_index().to_dict(orient="records"),
            "metrics": self.metrics.to_dict(orient="records"),
            "predictions": self.predictions.to_dict(orient="records"),
            "failures": self.failures.to_dict(orient="records"),
            "source_selection": _records(self.source_selection),
            "weights": _records(self.weights),
            "n_components": self.n_components,
            "models": {
                label_of(names): {
                    "best_params": result.best_params,
                    "search_history": _records(result.search_history),
                    "metadata": result.metadata,
                }
                for names, result in models.items()
            },
            "metadata": self.metadata,
        }
        return to_basic(content)

    def __repr__(self) -> str:
        """Return a readable summary."""
        data, table = self.metadata, self.ranking
        figure = f"{_FIGURES[data['criterion']]}_cv"
        steps = " -> ".join(data["fused_preprocessing"]) or "none"
        tested = f" and {data['n_samples_test']} test" if data["n_samples_test"] else ""
        lines = [
            f"{data['class']} | {len(data['sources'])} sources | {data['n_samples_cal']} "
            f"calibration{tested} samples",
            f"  Final model: {data['final_model']} | fused preprocessing: {steps}",
            f"  Cross-validation: {data['n_folds']} folds, seed {data['random_state']}",
            f"  Best fusion: {label_of(self.best_combination)} | {figure} "
            f"{table.loc[table['kind'] == 'fusion', figure].iloc[0]:.4g}",
        ]
        singles = table[table["kind"] == "source"]
        if len(singles):
            name, gain = singles["combination"].iloc[0], self._improvement_of_the_best()
            if gain > 0:
                lines.append(f"  {gain:.1f} % below the best single source ({name})")
            else:
                lines.append(
                    f"  NO FUSION WAS BETTER than the source {name} alone, whose {figure} is "
                    f"{singles[figure].iloc[0]:.4g}"
                )
        if len(self.failures):
            lines.append(f"  {len(self.failures)} model(s) failed; see failures")
        shown = [
            column
            for column in ("RMSE_cal", "RMSE_cv", "MAE_cv", "R2_cv", "RMSE_pred", "R2_pred")
            if column in table and (column != "MAE_cv" or figure == "MAE_cv")
        ]
        columns = ["combination", "kind", "improvement", *shown]
        text = table[columns].head(12).to_string(float_format=lambda value: f"{value:.4g}")
        if len(table) > 12:
            text += f"\n... and {len(table) - 12} more; see ranking"
        return "\n".join(lines) + "\n\n" + text

    def _improvement_of_the_best(self) -> float:
        """Return the improvement of the best fusion."""
        return float(self.ranking.loc[self.ranking["kind"] == "fusion", "improvement"].iloc[0])


def compare_levels(*results: FusionResult) -> pd.DataFrame:
    """Join the rankings of several fusions, such as the three levels, in a single table.

    Parameters
    ----------
    *results : FusionResult
        Results obtained with the same calibration and test samples.

    Returns
    -------
    pandas.DataFrame
        Rankings joined and ordered by the cross-validation error, with the additional columns
        ``level`` and ``final_model``.

    Raises
    ------
    ValueError
        If the samples, their reference values or the criteria differ, in which case the errors
        cannot be compared.

    Warns
    -----
    UserWarning
        If the folds differ. Part of the difference between the errors is then due to the folds. Use
        the same ``cv`` and ``random_state`` in all fusions.

    Examples
    --------
    >>> from auto_datafusion import HighLevelFusion, LowLevelFusion, compare_levels
    >>> from auto_datafusion.datasets import load_recipe
    >>> data = load_recipe("small_sample")
    >>> settings = {"random_state": 0, "verbose": 0}
    >>> low = LowLevelFusion(**settings).run(data.X, data.y)
    >>> high = HighLevelFusion(**settings).run(data.X, data.y)
    >>> sorted(compare_levels(low, high)["level"].unique())
    ['high', 'low']
    """
    if len(results) < 2:
        raise ValueError(f"compare_levels requires at least 2 results, got {len(results)}.")
    for result in results:
        if not isinstance(result, FusionResult):
            raise TypeError(
                "compare_levels requires the objects returned by run, got "
                f"{type(result).__name__}. Write compare_levels(low, mid, high), without a list."
            )
    first = results[0]
    criterion = first.metadata["criterion"]
    for result in results[1:]:
        if not _samples(first).equals(_samples(result)):
            raise ValueError(
                "The results were obtained with different samples or reference values, so their "
                "errors cannot be compared. Use the same X_cal, y_cal, X_test and y_test."
            )
        if result.metadata["criterion"] != criterion:
            raise ValueError("The results were ordered by different criteria.")
    if any(result.metadata["fold_of_sample"] != first.metadata["fold_of_sample"] for result in results):
        warnings.warn(
            "The results were obtained with different folds, which accounts for part of the "
            "difference between their errors. Use the same cv and random_state in all fusions.",
            UserWarning,
            stacklevel=2,
        )
    tables = []
    for result in results:
        table = result.ranking.drop(columns="improvement")
        table.insert(0, "level", result.metadata["level"])
        table.insert(1, "final_model", result.metadata["final_model"])
        tables.append(table)
    joined = pd.concat(tables, ignore_index=True)
    return _ordered(joined, f"{_FIGURES[criterion]}_cv")


def _samples(result: FusionResult) -> pd.DataFrame:
    """Return the samples and reference values used by a fusion."""
    table = result.best.predictions
    return table.loc[table["set"] != "cv", ["sample", "set", "y_true"]].reset_index(drop=True)


def _gather(entries: list[tuple[tuple[str, ...], str, ModelResult]], name: str) -> pd.DataFrame:
    """Join one table of all models, stating to which model each row belongs."""
    tables = []
    for combination, kind, result in entries:
        table = getattr(result, name)
        table = table.reset_index() if name == "metrics" else table.copy()
        table.insert(0, "combination", label_of(combination))
        table.insert(1, "kind", kind)
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def flatten_metrics(result: ModelResult) -> dict[str, float]:
    """Return all figures of merit in one row: ``RMSE_cv``, ``RMSE_pred``, ``RMSE_cal``, ...

    Parameters
    ----------
    result : ModelResult
        Result of one model.

    Returns
    -------
    dict
        Figures of cross-validation, of the test set, if any, and of calibration.

    Examples
    --------
    >>> from auto_datafusion import PLSRegressor, fit_report
    >>> from auto_datafusion.datasets import load_recipe
    >>> from auto_datafusion.fusion.results import flatten_metrics
    >>> data = load_recipe("small_sample")
    >>> result = fit_report(PLSRegressor(2), data.X["source_1"], data.y, random_state=0)
    >>> list(flatten_metrics(result))[:3]
    ['RMSE_cv', 'MAE_cv', 'R2_cv']
    """
    figures = result.metrics.drop(columns="n")
    return {
        f"{figure}_{name}": figures.at[name, figure]
        for name in ("cv", "pred", "cal")
        if name in figures.index
        for figure in figures.columns
    }


def _rank(entries: list[tuple[tuple[str, ...], str, ModelResult]], figure: str) -> pd.DataFrame:
    """Order the models by the cross-validation error and compare them with the best source."""
    rows = [
        {
            "combination": label_of(combination),
            "kind": kind,
            "n_sources": len(combination),
            **flatten_metrics(result),
        }
        for combination, kind, result in entries
    ]
    table = pd.DataFrame(rows)
    reference = table.loc[table["kind"] == "source", figure].min()  # NaN without any source.
    table.insert(3, "improvement", 100 * (1 - table[figure] / reference))
    return _ordered(table, figure)


def _ordered(table: pd.DataFrame, figure: str) -> pd.DataFrame:
    """Sort by a figure of merit and number the rows from 1."""
    # A stable sort keeps the simplest combination first when errors are equal.
    table = table.sort_values(figure, kind="stable", ignore_index=True)
    table.index = pd.RangeIndex(1, len(table) + 1, name="rank")
    return table


def _records(table: pd.DataFrame | None) -> Any:
    """Convert a table to a list of dictionaries, keeping a named index."""
    if table is None:
        return None
    named = table.index.name is not None
    return (table.reset_index() if named else table).to_dict(orient="records")
