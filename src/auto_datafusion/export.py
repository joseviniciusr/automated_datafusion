"""Tables of several results, ready for papers.

Purpose
-------
:func:`gather_results` joins the results of any number of executions, with several targets if desired,
in two tables: the ranking of the models and the predictions of each sample. ``to_csv`` writes them to
two files, which can be opened in Excel, R or Origin.

Position in the architecture
----------------------------
This module is above all others: it only reads what :func:`~auto_datafusion.results.fit_report` and
the data fusion classes return, and it calculates nothing about the models::

    fit_report ----------------> ModelResult  --|
                                                |--> gather_results --> GatheredResults --> to_csv
    LowLevelFusion(...).run ---> FusionResult --|                                            |-- ranking.csv
                                                                                             |-- predictions.csv

Joining is not comparing
------------------------
Results obtained with different targets, samples or folds are joined without restrictions. The column
``sample_set`` shows which rows may be compared: errors are comparable when the target **and** the
number in this column are the same. To compare the levels of fusion, with verification of these
conditions, use :func:`~auto_datafusion.fusion.compare_levels`.

Everything else, such as fitted models, history of the searches and failures, remains in each result,
which is preserved with ``result.save("result.joblib")``.

Examples
--------
>>> import pandas as pd
>>> from auto_datafusion import LowLevelFusion, MidLevelFusion, gather_results
>>> from auto_datafusion.datasets import load_recipe
>>> data = load_recipe("small_sample")
>>> y = pd.Series(data.y, name="clay")
>>> settings = {"random_state": 0, "verbose": 0}
>>> low = LowLevelFusion(**settings).run(data.X, y)
>>> mid = MidLevelFusion(**settings).run(data.X, y)
>>> tables = gather_results(low, mid)
>>> tables.ranking[["run", "rank", "target", "combination"]].head(3).values.tolist()
[['low', 1, 'clay', 'source_1+source_2'], ['low', 2, 'clay', 'source_1'], ['low', 3, 'clay', 'source_2']]
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from .fusion.results import FusionResult, describe_results, named_results
from .results import ModelResult

__all__ = ["GatheredResults", "gather_results"]

# Columns that identify the model in both tables.
_IDENTIFICATION = ["run", "target", "kind", "level", "combination", "model"]


@dataclass(frozen=True, repr=False, eq=False)
class GatheredResults:
    """Tables of several results. Instances are created by :func:`gather_results`.

    Parameters
    ----------
    ranking : pandas.DataFrame
        One row per model: the columns of the rankings of the fusions, preceded by ``run`` (name of
        the result) and ``rank`` (position of the model in its own execution, undefined for the
        results of a single source). ``sample_set`` is the same number for the models of a target that
        were trained and tested with the same samples.
    predictions : pandas.DataFrame
        One row per sample, model and set: ``run``, the identification of the model, ``sample``,
        ``position``, ``set``, ``fold``, ``y_true``, ``y_pred`` and ``residual``.

    Examples
    --------
    >>> from auto_datafusion import fit_report, gather_results
    >>> from sklearn.cross_decomposition import PLSRegression
    >>> from auto_datafusion.datasets import load_recipe
    >>> data = load_recipe("small_sample")
    >>> model, X = PLSRegression(2, scale=False), data.X["source_1"]
    >>> result = fit_report(model, X, data.y, random_state=0, source="nir")
    >>> tables = gather_results({"nir, 2 LVs": result})
    >>> len(tables.ranking), len(tables.predictions)
    (1, 60)
    """

    ranking: pd.DataFrame
    predictions: pd.DataFrame
    _summary: pd.DataFrame = field(init=False, default_factory=pd.DataFrame)

    def to_csv(
        self,
        folder: str | Path,
        sep: str = ",",
        decimal: str = ".",
        overwrite: bool = False,
    ) -> Path:
        """Write ``ranking.csv`` and ``predictions.csv``, without rounding.

        Both destinations are verified before the first file is written.

        Parameters
        ----------
        folder : str or pathlib.Path
            Destination. It is created if it does not exist.
        sep : str, default=","
            Character that separates the columns. Use ``";"`` for Excel in Portuguese, German and other
            languages with a decimal comma.
        decimal : str, default="."
            Decimal separator: ``"."`` or ``","``.
        overwrite : bool, default=False
            Whether existing files with these names may be replaced.

        Returns
        -------
        pathlib.Path
            Folder that contains the files.

        Raises
        ------
        FileExistsError
            If a file exists and ``overwrite`` is false.
        PermissionError
            If an existing file cannot be replaced, for example because it is open in Excel.
        ValueError
            If the separators are invalid.
        """
        if not isinstance(sep, str) or len(sep) != 1 or decimal not in (".", ",") or sep == decimal:
            raise ValueError(
                "sep must be a single character, decimal must be '.' or ',', and they must differ, got "
                f"sep={sep!r} and decimal={decimal!r}. For Excel in Portuguese, use sep=';' and "
                "decimal=','."
            )
        folder = Path(folder)
        if folder.suffix.lower() == ".csv" or folder.is_file():
            raise ValueError(
                f"folder must be the name of a folder, in which two files are written, got {str(folder)!r}."
            )
        files = {folder / "ranking.csv": self.ranking, folder / "predictions.csv": self.predictions}
        existing = [path for path in files if path.exists()]
        if existing and not overwrite:
            names = " and ".join(path.name for path in existing)
            raise FileExistsError(
                f"{names} already exist(s) in {folder}. Use overwrite=True to replace, or another folder."
            )
        for path in existing:
            try:
                path.open("ab").close()  # Nothing is written; only the permission is verified.
            except PermissionError as error:
                raise PermissionError(
                    f"{path} cannot be replaced. Close it in other programs, such as Excel, and try "
                    "again. No file was changed."
                ) from error
        folder.mkdir(parents=True, exist_ok=True)
        for path, table in files.items():
            # The signature at the beginning of the file makes Excel recognize accents.
            table.to_csv(path, sep=sep, decimal=decimal, index=False, encoding="utf-8-sig")
        return folder

    def __repr__(self) -> str:
        """Return a readable summary, with the best model of each result."""
        targets = [name or "(y without a name)" for name in self.ranking["target"].unique()]
        lines = [
            f"GatheredResults | {len(self._summary)} results | {len(self.ranking)} models | "
            f"{len(self.predictions)} predictions",
            f"  Targets: {', '.join(targets)}",
        ]
        if len(self._summary):
            table = self._summary.dropna(axis="columns", how="all")
            text = table.to_string(index=False, na_rep="", float_format=lambda value: f"{value:.4g}")
            lines += ["  Best fusion, or model, of each result:", "", text]
        return "\n".join(lines)


def gather_results(*results: Any) -> GatheredResults:
    """Join results in a table of models and a table of predictions.

    Parameters
    ----------
    *results : FusionResult, ModelResult or dict
        Results of ``run`` or of :func:`~auto_datafusion.results.fit_report`, in any number and of any
        target. By default, each one is named after its level, or ``"individual"`` for a single source.
        To choose the names, give one dictionary: ``gather_results({"high, oof": a, "high, no oof": b})``.

    Returns
    -------
    GatheredResults
        Object with the attributes ``ranking`` and ``predictions`` and the method ``to_csv``.

    Raises
    ------
    TypeError
        If an argument is not a result.
    ValueError
        If there are no results or if the rows of two of them could not be distinguished.

    Examples
    --------
    >>> from auto_datafusion import fit_report, gather_results
    >>> from sklearn.cross_decomposition import PLSRegression
    >>> from sklearn.ensemble import RandomForestRegressor
    >>> from auto_datafusion.datasets import load_recipe
    >>> data = load_recipe("small_sample")
    >>> X, y = data.X["source_1"], data.y
    >>> pls = fit_report(PLSRegression(2, scale=False), X, y, random_state=0, source="nir")
    >>> forest = fit_report(RandomForestRegressor(n_estimators=5), X, y, random_state=0, source="nir")
    >>> gather_results(pls, forest).ranking[["run", "combination", "model"]].values.tolist()
    [['individual', 'nir', 'PLSRegression'], ['individual', 'nir', 'RandomForestRegressor']]
    """
    runs = named_results(
        results,
        "gather_results",
        (FusionResult, ModelResult),
        "the objects returned by run or by fit_report",
    )
    if not runs:
        raise ValueError("gather_results requires at least 1 result.")
    _check_identification(runs)
    rankings, predictions, summary = [], [], []
    samples: dict[str, list[pd.DataFrame]] = {}
    for run, result in runs:
        if isinstance(result, FusionResult):
            table, rows = result.ranking.reset_index(), result.predictions.copy()
            best = table[table["kind"] == "fusion"].iloc[0]
            failed = len(result.failures)
        else:
            table, rows = describe_results([result]), result.predictions.copy()
            table.insert(0, "rank", pd.array([pd.NA], dtype="Int64"))
            for position, (name, value) in enumerate(result._identification().items()):
                rows.insert(position, name, value)
            best, failed = table.iloc[0], 0
        table["rank"] = table["rank"].astype("Int64")
        table.insert(0, "run", run)
        rows.insert(0, "run", run)
        known = samples.setdefault(best["target"], [])
        table.insert(table.columns.get_loc("n_pred") + 1, "sample_set", _number_of(result, known))
        rankings.append(table)
        predictions.append(rows)
        figures = {name: best.get(name) for name in ("RMSE_cv", "R2_cv", "RMSE_pred", "R2_pred")}
        summary.append(
            {
                "run": run,
                "target": best["target"],
                "combination": best["combination"],
                "model": best["model"],
                **figures,
                "improvement_pct": best.get("improvement_pct"),
                "models": len(table),
                "failed": failed,
            }
        )
    # A file of an older version may have fewer columns, which must not decide the order of the others.
    complete = max(rankings, key=lambda table: table.shape[1]).columns
    ranking = pd.concat(rankings, ignore_index=True)
    ranking = _in_order(ranking[[*complete, *ranking.columns.difference(complete, sort=False)]])
    gathered = GatheredResults(ranking, pd.concat(predictions, ignore_index=True))
    object.__setattr__(gathered, "_summary", pd.DataFrame(summary))
    return gathered


def _check_identification(runs: list[tuple[str, Any]]) -> None:
    """Refuse results whose rows would be indistinguishable in the tables."""
    seen = set()
    for run, result in runs:
        fused = isinstance(result, FusionResult)
        target = result.metadata["target"]
        # All models of a fusion are ranked together, hence the name must be unique for its target.
        details = () if fused else tuple(result._identification().values())
        if (key := (run, target, *details)) in seen:
            what = f"named {run!r}" if fused else f"named {run!r} with the model {details[-1]}"
            data = f"the target {target}" if target else "a target without a name"
            source = f" and the source {details[-2]}" if details and details[-2] else ""
            raise ValueError(
                f"Two results {what} have {data}{source}, so their rows could not be distinguished. "
                "Give a name to each result with a dictionary: gather_results({'first': a, 'second': "
                "b}). If the targets are different, name them before the calculation: "
                "y_cal = pd.Series(y_cal, name='clay')."
            )
        seen.add(key)


def _number_of(result: FusionResult | ModelResult, known: list[pd.DataFrame]) -> int:
    """Return the number of the samples of a result among those already found for the same target."""
    table = result.best.predictions if isinstance(result, FusionResult) else result.predictions
    used = table.loc[table["set"] != "cv", ["set", "sample", "y_true"]]
    used = used.astype({"sample": str}).sort_values(["set", "sample", "y_true"], ignore_index=True)
    for number, other in enumerate(known, start=1):
        if used.equals(other):
            return number
    known.append(used)
    return len(known)


def _in_order(ranking: pd.DataFrame) -> pd.DataFrame:
    """Place the identification first and the figures of merit last, grouped by set."""
    first = ["run", "rank", *_IDENTIFICATION[1:4]]
    figures = [
        column for name in ("cv", "pred", "cal") for column in ranking if column.endswith(f"_{name}")
    ]
    figures = [column for column in figures if column not in ("n_pred", "n_cal")]
    others = [column for column in ranking if column not in {*first, *figures}]
    ranking = ranking[[*first, *others, *figures]]
    if "reference_source" in ranking:
        return ranking.assign(reference_source=ranking["reference_source"].fillna(""))
    position = ranking.columns.get_loc("random_state") + 1
    ranking.insert(position, "improvement_pct", float("nan"))
    ranking.insert(position + 1, "reference_source", "")
    return ranking
