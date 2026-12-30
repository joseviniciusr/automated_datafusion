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

Every row of the tables states the target, the kind (``source`` or ``fusion``), the level, the
combination and the model that produced it, so that rows remain identified after tables are joined.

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

from ..results import ModelResult, SavedResult, chain_text, to_basic
from ._checks import label_of, suggestion

__all__ = ["FusionResult", "compare_levels"]

# Figure of merit that corresponds to each criterion.
_FIGURES = {"rmsecv": "RMSE", "maecv": "MAE"}

# Columns of the ranking that may be undefined in some rows, with types that accept it.
_COLUMN_TYPES = {
    "oof": "boolean",
    **dict.fromkeys(
        ["n_variables", "n_fused_variables", "n_cal", "n_pred", "n_folds", "random_state"], "Int64"
    ),
}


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
        Settings needed to understand and reproduce the result: target, level, arguments,
        preprocessing, folds, seed, versions of the libraries and elapsed time.
    failures : pandas.DataFrame
        Models that could not be fitted: ``target``, ``level``, ``combination``, ``model``, ``stage``,
        ``error`` and ``message``. Empty when everything succeeded.
    source_selection : pandas.DataFrame or None
        High level only. One row per source and candidate of ``source_models``, with figures of
        merit, hyperparameters and the column ``selected``.
    weights : pandas.DataFrame or None
        High level with ``LinearRegression`` only. Intercept and weight of each source in each
        combination, in the original unit of the target:
        ``y = intercept + sum(weight * prediction of the source)``.
    n_scores : dict of str to int or None
        Mid level only. Number of scores that each source provides.
    extractors : dict of str to ModelResult or None
        Mid level only. Extractor of each source: selected number of scores, candidates and trained model, whose
        method ``transform`` computes the scores. It is also the model of the source on its own (``sources``). The
        only difference is that, if the extractor has folds of its own, the figures of merit found here come from
        them, and those of ``sources`` always come from the folds of the fusion.

    Attributes
    ----------
    metrics : pandas.DataFrame
        One row per model and set (``cal``, ``cv``, ``pred``) with all figures of merit, preceded by
        ``target``, ``kind``, ``level``, ``combination`` and ``model``.
    ranking : pandas.DataFrame
        One row per model, from the smallest to the largest cross-validation error, with its
        identification, its settings and the figures of merit of all sets (``RMSE_cv``,
        ``R2_pred``, ...). ``model`` is the class that provides the predictions of the row,
        ``hyperparameters`` contains its values and ``optimized`` the names of those selected by the
        search. ``improvement_pct`` is the percentage by which the cross-validation error is smaller
        than that of the best single source, stated in ``reference_source``; a negative value means
        that the fusion was not advantageous.
    predictions : pandas.DataFrame
        One row per prediction: the same identification followed by the columns of
        :attr:`ModelResult.predictions <auto_datafusion.results.ModelResult>`.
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
    n_scores: dict[str, int] | None = None
    extractors: dict[str, ModelResult] | None = None
    metrics: pd.DataFrame = field(init=False)
    ranking: pd.DataFrame = field(init=False)
    predictions: pd.DataFrame = field(init=False)

    def __post_init__(self) -> None:
        """Assemble the tables from the individual results."""
        entries = [*self.sources.values(), *self.fusions.values()]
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

        def described(result: ModelResult) -> dict[str, Any]:
            """Return what describes one model."""
            return {
                "best_params": result.best_params,
                "search_history": _records(result.search_history),
                "metadata": result.metadata,
            }

        content = {
            "best_combination": self.best_combination,
            "ranking": self.ranking.reset_index().to_dict(orient="records"),
            "metrics": self.metrics.to_dict(orient="records"),
            "predictions": self.predictions.to_dict(orient="records"),
            "failures": self.failures.to_dict(orient="records"),
            "source_selection": _records(self.source_selection),
            "weights": _records(self.weights),
            "n_scores": self.n_scores,
            "extractors": self.extractors
            and {name: described(result) for name, result in self.extractors.items()},
            "models": {label_of(names): described(result) for names, result in models.items()},
            "metadata": self.metadata,
        }
        return to_basic(content)

    def __repr__(self) -> str:
        """Return a readable summary."""
        data, table = self.metadata, self.ranking
        figure = f"{_FIGURES[data['criterion']]}_cv"
        steps = chain_text(data["fused_preprocessing"])
        named = f" | target: {data['target']}" if data["target"] else ""
        tested = f" and {data['n_samples_test']} test" if data["n_samples_test"] else ""
        lines = [
            f"{data['class']} | {len(data['sources'])} sources | {data['n_samples_cal']} "
            f"calibration{tested} samples{named}",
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
        columns = ["combination", "kind", "model", "improvement_pct", *shown]
        text = table[columns].head(12).to_string(float_format=lambda value: f"{value:.4g}")
        if len(table) > 12:
            text += f"\n... and {len(table) - 12} more; see ranking"
        return "\n".join(lines) + "\n\n" + text

    def _improvement_of_the_best(self) -> float:
        """Return the improvement of the best fusion."""
        return float(self.ranking.loc[self.ranking["kind"] == "fusion", "improvement_pct"].iloc[0])


def compare_levels(*results: Any) -> pd.DataFrame:
    """Join the rankings of several fusions, such as the three levels, in a single table.

    Parameters
    ----------
    *results : FusionResult or dict of str to FusionResult
        Results obtained with the same target, calibration samples and test samples. Two fusions of
        the same level require names, given in a single dictionary:
        ``compare_levels({"high, oof": first, "high, no oof": second})``.

    Returns
    -------
    pandas.DataFrame
        Rankings joined and ordered by the cross-validation error. The additional column ``run``
        contains the name of each result, which by default is its level.

    Raises
    ------
    ValueError
        If the targets or the criteria differ, in which case the errors cannot be compared; if the
        samples differ and the target has no name; or if two results have the same name.
    TypeError
        If an argument is not the result of a fusion.

    Warns
    -----
    UserWarning
        If the samples or the folds differ. Part of the difference between the errors is then due to
        them. Use the same data, ``cv`` and ``random_state`` in all fusions.

    Examples
    --------
    >>> from auto_datafusion import HighLevelFusion, LowLevelFusion, compare_levels
    >>> from auto_datafusion.datasets import load_recipe
    >>> data = load_recipe("small_sample")
    >>> settings = {"random_state": 0, "verbose": 0}
    >>> low = LowLevelFusion(**settings).run(data.X, data.y)
    >>> high = HighLevelFusion(**settings).run(data.X, data.y)
    >>> sorted(compare_levels(low, high)["run"].unique())
    ['high', 'low']
    """
    runs = named_results(results, "compare_levels", (FusionResult,), "the objects returned by run")
    if len(runs) < 2:
        raise ValueError(f"compare_levels requires at least 2 results, got {len(runs)}.")
    names = [name for name, _ in runs]
    repeated = next((name for name in names if names.count(name) > 1), None)
    if repeated is not None:
        raise ValueError(
            f"There are {names.count(repeated)} results named {repeated!r}, whose rows could not be "
            "distinguished. Give a name to each one with a dictionary: compare_levels({'first': a, "
            "'second': b})."
        )
    first = runs[0][1]
    _check_comparable([result for _, result in runs])
    tables = []
    for name, result in runs:
        # The improvement refers to the sources of each result, not to those of the joined table.
        table = result.ranking.drop(columns=["improvement_pct", "reference_source"])
        table.insert(0, "run", name)
        tables.append(table)
    joined = pd.concat(tables, ignore_index=True)
    return _ordered(joined, f"{_FIGURES[first.metadata['criterion']]}_cv")


def named_results(
    results: tuple[Any, ...], function: str, accepted: tuple[type, ...], expected: str
) -> list[tuple[str, Any]]:
    """Return the results given to a function that joins them, each one with its name.

    Parameters
    ----------
    results : tuple
        Positional arguments of the function: results, or one dictionary ``{name: result}``.
    function : str
        Name of the function, for the messages.
    accepted : tuple of type
        Classes accepted.
    expected : str
        Description of these classes, for the messages.

    Returns
    -------
    list of tuple
        Pairs of name and result. Without a dictionary, the name is the level of the fusion, or
        ``"individual"`` for the result of a single source.

    Raises
    ------
    TypeError
        If an argument is not a result or if a name is not a text.

    Examples
    --------
    >>> from auto_datafusion.fusion.results import FusionResult, named_results
    >>> named_results(({},), "compare_levels", (FusionResult,), "the objects returned by run")
    []
    """
    if len(results) == 1 and isinstance(results[0], Mapping):
        runs = list(results[0].items())
        for name, _ in runs:
            if not isinstance(name, str) or not name.strip():
                raise TypeError(f"The names of the results must be non-empty texts, got {name!r}.")
    else:
        runs = [(None, result) for result in results]
    named = []
    for name, result in runs:
        if not isinstance(result, accepted):
            raise TypeError(
                f"{function} requires {expected}, got {type(result).__name__}. Write "
                f"{function}(low, mid, high), without a list, or give a dictionary with a name for "
                "each result."
            )
        named.append((name or result.metadata["level"] or "individual", result))
    return named


def _check_comparable(results: list[FusionResult]) -> None:
    """Refuse results whose errors have different meanings and warn about different conditions."""
    first = results[0]
    targets = list(dict.fromkeys(result.metadata["target"] for result in results))
    known = [name for name in targets if name is not None]
    if len(known) > 1:
        raise ValueError(
            f"The results predict different targets ({', '.join(known)}), so their errors cannot be "
            "compared. Compare the results of one target at a time."
        )
    if any(result.metadata["criterion"] != first.metadata["criterion"] for result in results):
        raise ValueError(
            "The results were ordered by different criteria. Use the same criterion in all fusions."
        )
    if not all(_samples(first).equals(_samples(result)) for result in results[1:]):
        if None in targets:
            raise ValueError(
                "The results were obtained with different samples or reference values, and y has no "
                "name that confirms that the target is the same. Give it a name before the fusion: "
                "y_cal = pd.Series(y_cal, name='clay')."
            )
        warnings.warn(
            "The results were obtained with different samples or reference values, which accounts for "
            "part of the difference between their errors. Use the same X_cal, y_cal, X_test and "
            "y_test in all fusions.",
            UserWarning,
            stacklevel=3,
        )
    elif not all(_folds(first).equals(_folds(result)) for result in results[1:]):
        warnings.warn(
            "The results were obtained with different folds, which accounts for part of the "
            "difference between their errors. Use the same cv and random_state in all fusions.",
            UserWarning,
            stacklevel=3,
        )


def _samples(result: FusionResult) -> pd.DataFrame:
    """Return the samples and reference values used by a fusion."""
    table = result.best.predictions
    return table.loc[table["set"] != "cv", ["sample", "set", "y_true"]].reset_index(drop=True)


def _folds(result: FusionResult) -> pd.Series:
    """Return the fold in which each calibration sample was held out."""
    table = result.best.predictions
    return table.loc[table["set"] == "cv", "fold"].reset_index(drop=True)


def _gather(entries: list[ModelResult], name: str) -> pd.DataFrame:
    """Join one table of all models, stating to which model each row belongs."""
    tables = []
    for result in entries:
        table = getattr(result, name)
        table = table.reset_index() if name == "metrics" else table.copy()
        for position, (column, value) in enumerate(result._identification().items()):
            table.insert(position, column, value)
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
    >>> from auto_datafusion import fit_report
    >>> from sklearn.cross_decomposition import PLSRegression
    >>> from auto_datafusion.datasets import load_recipe
    >>> from auto_datafusion.fusion.results import flatten_metrics
    >>> data = load_recipe("small_sample")
    >>> result = fit_report(PLSRegression(2, scale=False), data.X["source_1"], data.y, random_state=0)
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


def describe_results(results: list[ModelResult]) -> pd.DataFrame:
    """Return one row per model with its identification, its settings and its figures of merit.

    Parameters
    ----------
    results : list of ModelResult
        Results of individual or fused models.

    Returns
    -------
    pandas.DataFrame
        Rows in the order received. Texts that do not apply are empty.

    Examples
    --------
    >>> from auto_datafusion import fit_report
    >>> from sklearn.cross_decomposition import PLSRegression
    >>> from auto_datafusion.datasets import load_recipe
    >>> from auto_datafusion.fusion.results import describe_results
    >>> data = load_recipe("small_sample")
    >>> model, X = PLSRegression(2, scale=False), data.X["source_1"]
    >>> result = fit_report(model, X, data.y, random_state=0, source="nir")
    >>> describe_results([result])[["combination", "model", "hyperparameters"]].values.tolist()
    [['nir', 'PLSRegression', 'n_components=2, scale=False']]
    """
    rows = [{**result._description(), **flatten_metrics(result)} for result in results]
    return pd.DataFrame(rows).astype(_COLUMN_TYPES)


def _rank(entries: list[ModelResult], figure: str) -> pd.DataFrame:
    """Order the models by the cross-validation error and compare them with the best source."""
    table = describe_results(entries)
    singles = table.loc[table["kind"] == "source"].sort_values(figure, kind="stable")
    reference = singles[figure].iloc[0] if len(singles) else np.nan
    position = table.columns.get_loc("random_state") + 1
    table.insert(position, "improvement_pct", 100 * (1 - table[figure] / reference))
    table.insert(
        position + 1, "reference_source", singles["combination"].iloc[0] if len(singles) else ""
    )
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
