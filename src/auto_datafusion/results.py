"""Standardized results.

Purpose
-------
:func:`fit_report` fits a model, predicts all available sets and gathers the outcome in a
:class:`ModelResult`, whose structure is the same for every model, tuned or not. Results may be
printed, converted to tables, saved and loaded.

Position in the architecture
----------------------------
It is the last layer of the individual models and the interface intended for data fusion:

* low-level fusion compares sources through ``metrics``;
* mid-level fusion obtains scores from ``model``;
* high-level fusion combines the rows of ``predictions``.

The three sets
--------------
========  ==========================================================  =======================
Set       Predictions                                                 Meaning
========  ==========================================================  =======================
``cal``   calibration samples, by the final model                     quality of the fit
``cv``    calibration samples, by models that have not seen them      expected performance
``pred``  test samples, by the final model                            external validation
========  ==========================================================  =======================

A ``cal`` error much smaller than the ``cv`` error indicates overfitting.

Examples
--------
>>> from auto_datafusion import PLSRegressor, fit_report
>>> from auto_datafusion.datasets import load_recipe
>>> data = load_recipe("reference_linear")
>>> X, y = data.X["source_2"], data.y
>>> result = fit_report(PLSRegressor(3), X[:90], y[:90], X[90:], y[90:], random_state=0)
>>> list(result.metrics.index)
['cal', 'cv', 'pred']
>>> result.predictions.columns.tolist()
['sample', 'set', 'y_true', 'y_pred']
"""

from __future__ import annotations

import importlib.metadata
import platform
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone

from ._validation import check_ddof, check_X_y
from .search import held_out_predictions
from .tasks import get_task_profile, make_folds, resolve_seed
from .tuning import Tuner

__all__ = ["ModelResult", "fit_report", "load_result"]

# Libraries whose versions may affect a saved model.
_LIBRARIES = (
    "auto-data-fusion",
    "numpy",
    "scipy",
    "pandas",
    "scikit-learn",
    "sklearn-genetic-opt",
)


@dataclass(frozen=True, repr=False, eq=False)
class ModelResult:
    """Outcome of one model.

    Instances are created by :func:`fit_report`.

    Parameters
    ----------
    metrics : pandas.DataFrame
        Figures of merit, one row per set (``cal``, ``cv``, ``pred``).
    predictions : pandas.DataFrame
        One row per prediction: ``sample`` (label of the index or position), ``set``, ``y_true`` and
        ``y_pred``.
    model : BaseModel
        Final model, fitted with all calibration samples.
    best_params : dict
        Selected hyperparameters; empty for models that were not tuned.
    search_history : pandas.DataFrame or None
        Candidates evaluated by the tuner.
    metadata : dict
        Settings needed to understand and reproduce the result: model, parameters, preprocessing in
        order of execution, folds, seed, search and versions of the libraries.

    Examples
    --------
    >>> from auto_datafusion import PLSRegressor, fit_report
    >>> from auto_datafusion.datasets import load_recipe
    >>> data = load_recipe("small_sample")
    >>> result = fit_report(PLSRegressor(2), data.X["source_1"], data.y, random_state=0)
    >>> result.metadata["model"], result.metadata["n_folds"]
    ('PLSRegressor', 5)
    """

    metrics: pd.DataFrame
    predictions: pd.DataFrame
    model: Any
    best_params: dict[str, Any]
    search_history: pd.DataFrame | None
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Convert everything except the model to basic Python types.

        Returns
        -------
        dict
            Content that can be written as JSON. Undefined values become ``None``.
        """
        history = self.search_history
        content = {
            "metrics": self.metrics.to_dict(orient="index"),
            "predictions": self.predictions.to_dict(orient="records"),
            "best_params": self.best_params,
            "search_history": None if history is None else history.to_dict(orient="records"),
            "metadata": self.metadata,
        }
        return _to_basic(content)

    def save(self, path: str | Path) -> Path:
        """Save the result, fitted model included.

        Parameters
        ----------
        path : str or pathlib.Path
            Destination, conventionally with the extension ``.joblib``. The folder must exist. An
            existing file is overwritten.

        Returns
        -------
        pathlib.Path
            Path of the file.
        """
        destination = Path(path)
        joblib.dump(self, destination, compress=3)
        return destination

    def __repr__(self) -> str:
        """Return a readable summary."""
        data = self.metadata
        steps = " -> ".join(data["preprocessing"]) or "none"
        lines = [
            f"{data['model']} ({data['task']})",
            f"  Preprocessing: {steps}",
            f"  Calibration: {data['n_samples_cal']} samples x {data['n_features']} features",
            f"  Cross-validation: {data['n_folds']} folds, seed {data['random_state']}",
        ]
        if self.best_params:
            chosen = ", ".join(
                f"{name}={value:.4g}" if isinstance(value, float) else f"{name}={value}"
                for name, value in self.best_params.items()
            )
            lines.append(f"  Best parameters ({data['search']}): {chosen}")
        table = self.metrics.to_string(float_format=lambda value: f"{value:.4g}")
        return "\n".join(lines) + "\n\n" + table


def fit_report(
    model: Any,
    X_cal: Any,
    y_cal: Any,
    X_test: Any = None,
    y_test: Any = None,
    cv: Any = None,
    random_state: int | None = None,
    ddof: int = 1,
) -> ModelResult:
    """Fit a model and gather predictions and figures of merit of all sets.

    Parameters
    ----------
    model : BaseModel or Tuner
        Model with fixed hyperparameters or tuner. The object received is not modified: a copy is
        fitted and delivered in the result.
    X_cal : array-like of shape (n_samples, n_features)
        Calibration data, before preprocessing.
    y_cal : array-like of shape (n_samples,)
        Calibration target.
    X_test : array-like of shape (n_test, n_features), optional
        Test data.
    y_test : array-like of shape (n_test,), optional
        Test target. Without it, predictions are provided but not the metrics of ``pred``.
    cv : int or splitter, optional
        Folds used for a model that is not tuned; 5 by default. A tuner uses its own folds.
    random_state : int or None, default=None
        Seed of the folds, and of the model if it needs one. A tuner uses its own seed.
    ddof : {1, 0}, default=1
        Delta degrees of freedom of the standard deviation used by the RPD.

    Returns
    -------
    ModelResult
        Standardized result.

    Raises
    ------
    ValueError
        If the data are invalid, if ``y_test`` is given without ``X_test``, or if ``cv`` or
        ``random_state`` is given together with a tuner.

    Notes
    -----
    The test set is used only after the model is ready and never influences it.

    Examples
    --------
    >>> from auto_datafusion import PLSRegressor, Tuner, fit_report
    >>> from auto_datafusion.datasets import load_recipe
    >>> data = load_recipe("small_sample")
    >>> tuner = Tuner(PLSRegressor(), random_state=0, verbose=0)
    >>> result = fit_report(tuner, data.X["source_1"], data.y)
    >>> list(result.best_params)
    ['n_components']
    """
    check_ddof(ddof)
    if X_test is None and y_test is not None:
        raise ValueError("y_test was given without X_test.")
    profile = get_task_profile(model)
    tuned = isinstance(model, Tuner)
    if tuned and not (cv is None and random_state is None):
        raise ValueError(
            "cv and random_state apply only to models that are not tuned. Set them in the Tuner."
        )
    fitted = clone(model)
    features, target = check_X_y(BaseEstimator(), X_cal, y_cal, reset=True)

    if tuned:
        fitted.fit(X_cal, y_cal)
        final, held_out = fitted.best_model_, fitted.cv_predictions_
        folds, seed = fitted.folds_, fitted.random_state_
        best_params, history = dict(fitted.best_params_), fitted.search_history_
        search = {
            "search": repr(fitted.search_used_),
            "criterion": fitted.criterion,
            "best_score": fitted.best_score_,
            "stop_reason": fitted.stop_reason_,
            "space_scale": dict(fitted.space_scale_),
        }
    else:
        seed = resolve_seed(random_state)
        if getattr(fitted, "random_state", 0) is None:
            fitted.set_params(random_state=seed)
        folds = make_folds(5 if cv is None else cv, features, target, profile, seed)
        final = fitted.fit(X_cal, y_cal)
        held_out = held_out_predictions(fitted, features, target, folds)
        best_params, history = {}, None
        search = {"search": None}

    labels = _sample_labels(X_cal, y_cal, target.size)
    sets = [
        ("cal", labels, target, final.predict(X_cal)),
        ("cv", labels, target, held_out),
    ]
    n_test = 0
    if X_test is not None:
        predicted = final.predict(X_test)
        n_test = predicted.size
        if y_test is None:
            reference = np.full(n_test, np.nan)
        else:
            _, reference = check_X_y(final, X_test, y_test, reset=False)
        sets.append(("pred", _sample_labels(X_test, y_test, n_test), reference, predicted))

    metrics = {
        name: profile.compute_metrics(reference, predicted, ddof=ddof).to_dict()
        for name, _, reference, predicted in sets
        if not (name == "pred" and y_test is None)
    }
    table = pd.DataFrame.from_dict(metrics, orient="index")
    table.index.name = "set"
    predictions = pd.concat(
        [
            pd.DataFrame({"sample": names, "set": name, "y_true": reference, "y_pred": predicted})
            for name, names, reference, predicted in sets
        ],
        ignore_index=True,
    )
    parameters = final.get_params(deep=False)
    parameters.pop("preprocessing", None)
    metadata = {
        "model": type(final).__name__,
        "task": profile.name,
        "parameters": parameters,
        "preprocessing": list(getattr(final, "preprocessing_steps_", [])),
        "n_samples_cal": int(target.size),
        "n_samples_test": int(n_test),
        "n_features": int(features.shape[1]),
        "n_folds": len(folds),
        "random_state": seed,
        "ddof": int(ddof),
        **search,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versions": _library_versions(),
    }
    return ModelResult(table, predictions, final, best_params, history, metadata)


def load_result(path: str | Path) -> ModelResult:
    """Load a result saved with :meth:`ModelResult.save`.

    Parameters
    ----------
    path : str or pathlib.Path
        Path of the file.

    Returns
    -------
    ModelResult
        Saved result. Its model is ready to predict.

    Raises
    ------
    TypeError
        If the file does not contain a :class:`ModelResult`.

    Warns
    -----
    UserWarning
        If the versions of the libraries have changed, since the model might then behave
        differently.

    Notes
    -----
    .. warning::
        The format is based on ``pickle``, which can execute arbitrary code. Load only files from
        sources that you trust.

    Examples
    --------
    >>> import tempfile
    >>> from pathlib import Path
    >>> from auto_datafusion import PLSRegressor, fit_report, load_result
    >>> from auto_datafusion.datasets import load_recipe
    >>> data = load_recipe("small_sample")
    >>> result = fit_report(PLSRegressor(2), data.X["source_1"], data.y, random_state=0)
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     loaded = load_result(result.save(Path(folder) / "pls.joblib"))
    >>> loaded.metrics.equals(result.metrics)
    True
    """
    result = joblib.load(path)
    if not isinstance(result, ModelResult):
        raise TypeError(f"{path} contains {type(result).__name__}, not a ModelResult.")
    current = _library_versions()
    saved = result.metadata["versions"]
    changed = [
        f"{name} {version} -> {current.get(name)}"
        for name, version in saved.items()
        if current.get(name) != version
    ]
    if changed:
        warnings.warn(
            f"The result was saved with other versions ({', '.join(changed)}). Check the "
            "predictions before relying on the model, or fit it again.",
            UserWarning,
            stacklevel=2,
        )
    return result


def _sample_labels(X: Any, y: Any, count: int) -> list[Any]:
    """Return the labels of the samples, or their positions when there are none."""
    for data in (X, y):
        if isinstance(data, (pd.DataFrame, pd.Series)):
            return list(data.index)
    return list(range(count))


def _library_versions() -> dict[str, str | None]:
    """Return the versions of Python and of the relevant libraries."""
    versions: dict[str, str | None] = {"python": platform.python_version()}
    for name in _LIBRARIES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _to_basic(value: Any) -> Any:
    """Convert nested content to types supported by JSON."""
    if isinstance(value, Mapping):
        return {str(key): _to_basic(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_basic(item) for item in value]
    if isinstance(value, np.ndarray):
        return _to_basic(value.tolist())
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    return str(value)
