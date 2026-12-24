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

Order of the verifications
--------------------------
Everything that can be verified is verified before the first model is fitted: the settings, the
calibration data, the test data, the preprocessing steps (which are fitted to the calibration data
and applied to the test data) and the search space. A test set with a missing column, for instance,
is refused at once and not after the optimization.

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
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone

from ._logging import Reporter
from ._validation import check_ddof, check_test_set, check_X_y, located
from .models.base import BaseModel
from .preprocessing import PreprocessingChain
from .search import held_out_predictions
from .tasks import Folds, TaskProfile, get_task_profile, make_folds, resolve_seed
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


class SavedResult:
    """Common base of the results that can be saved with ``save`` and opened with ``load_result``.

    Examples
    --------
    >>> from auto_datafusion import ModelResult
    >>> from auto_datafusion.results import SavedResult
    >>> issubclass(ModelResult, SavedResult)
    True
    """

    metadata: dict[str, Any]

    def save(self, path: str | Path) -> Path:
        """Save the result, fitted models included.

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


@dataclass(frozen=True, repr=False, eq=False)
class ModelResult(SavedResult):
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
        Hyperparameters selected by the tuner, without those that were fixed or have no effect; empty
        for models that were not tuned. All values are found in ``metadata["parameters"]``.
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
        return to_basic(content)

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
    The layout of the test set is verified before any fit, but its values never influence the model:
    they are used only after it is ready.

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
    get_task_profile(model)
    if isinstance(model, Tuner) and not (cv is None and random_state is None):
        raise ValueError(
            "cv and random_state apply only to models that are not tuned. Set them in the Tuner."
        )
    layout = clone(model)
    _, target = check_X_y(layout, X_cal, y_cal, reset=True)
    reference = None
    if X_test is not None:
        test, reference = check_test_set(layout, X_test, y_test)

    def verify(chain: PreprocessingChain) -> None:
        """Apply the preprocessing learned from calibration to the test set."""
        if X_test is not None:
            with located("X_test"):
                chain.transform(test)

    training = train(model, X_cal, y_cal, cv, random_state, verify)
    final = training.model
    labels = sample_labels(X_cal, y_cal, target.size)
    sets = [
        ("cal", labels, target, final.predict(X_cal)),
        ("cv", labels, target, training.held_out),
    ]
    if X_test is not None:
        predicted = final.predict(X_test)
        sets.append(("pred", sample_labels(X_test, y_test, predicted.size), reference, predicted))
    return summarize(training, sets, ddof)


@dataclass(frozen=True)
class Training:
    """Fitted model and everything that is needed to report it.

    Parameters
    ----------
    model : estimator
        Final model, fitted with all calibration samples.
    held_out : numpy.ndarray of shape (n_samples,)
        Prediction of each calibration sample by a model that has not seen it.
    folds : list of tuple of numpy.ndarray
        Training and held-out positions.
    random_state : int
        Seed used.
    profile : TaskProfile
        Rules of the task.
    n_features : int
        Number of variables before preprocessing.
    best_params : dict
        Selected hyperparameters; empty for models that were not tuned.
    search_history : pandas.DataFrame or None
        Candidates evaluated.
    search : dict
        Description of the search, for the metadata.

    Examples
    --------
    Instances are created by :func:`train`.
    """

    model: Any
    held_out: np.ndarray
    folds: Folds
    random_state: int
    profile: TaskProfile
    n_features: int
    best_params: dict[str, Any]
    search_history: pd.DataFrame | None
    search: dict[str, Any]


def train(
    model: Any,
    X: Any,
    y: Any,
    cv: Any = None,
    random_state: int | None = None,
    verify: Callable[[PreprocessingChain], None] | None = None,
    n_jobs: int | None = 1,
) -> Training:
    """Fit a model, tuned or not, and obtain its held-out predictions.

    It is the part of :func:`fit_report` that is shared with the data fusion classes.

    Parameters
    ----------
    model : BaseModel or Tuner
        Model with fixed hyperparameters or tuner. A copy is fitted.
    X : array-like of shape (n_samples, n_features)
        Calibration data, before preprocessing.
    y : array-like of shape (n_samples,)
        Calibration target.
    cv : int or splitter, optional
        Folds of a model that is not tuned; 5 by default.
    random_state : int or None, default=None
        Seed of a model that is not tuned.
    verify : callable, optional
        Function called before the first fit with the preprocessing steps already fitted to the
        calibration data.
    n_jobs : int or None, default=1
        Number of threads of the cross-validation of a model that is not tuned.

    Returns
    -------
    Training
        Fitted model and its description.

    Examples
    --------
    >>> from auto_datafusion import PLSRegressor
    >>> from auto_datafusion.datasets import load_recipe
    >>> from auto_datafusion.results import train
    >>> data = load_recipe("small_sample")
    >>> train(PLSRegressor(2), data.X["source_1"], data.y, random_state=0).held_out.shape
    (30,)
    """
    profile = get_task_profile(model)
    fitted = clone(model)
    if isinstance(fitted, Tuner):
        fitted._fit(X, y, verify)
        search = {
            "search": repr(fitted.search_used_),
            "criterion": fitted.criterion,
            "best_score": fitted.best_score_,
            "stop_reason": fitted.stop_reason_,
            "space_scale": dict(fitted.space_scale_),
        }
        return Training(
            model=fitted.best_model_,
            held_out=fitted.cv_predictions_,
            folds=fitted.folds_,
            random_state=fitted.random_state_,
            profile=profile,
            n_features=fitted.n_features_in_,
            best_params=dict(fitted.best_params_),
            search_history=fitted.search_history_,
            search=search,
        )

    features, target, seed, folds, chain = _prepare_fixed(fitted, X, y, cv, random_state)
    if verify is not None and chain is not None:
        verify(chain)
    final = fitted.fit(X, y)
    return Training(
        model=final,
        held_out=held_out_predictions(fitted, features, target, folds, n_jobs),
        folds=folds,
        random_state=seed,
        profile=profile,
        n_features=features.shape[1],
        best_params={},
        search_history=None,
        search={"search": None},
    )


def rehearse(
    model: Any, X: Any, y: Any, cv: Any = None, random_state: int | None = None
) -> PreprocessingChain | None:
    """Perform all the verifications of :func:`train` without fitting any model.

    Parameters
    ----------
    model : BaseModel or Tuner
        Model with fixed hyperparameters or tuner. It is not modified.
    X : array-like of shape (n_samples, n_features)
        Calibration data, before preprocessing.
    y : array-like of shape (n_samples,)
        Calibration target.
    cv : int or splitter, optional
        Folds of a model that is not tuned; 5 by default.
    random_state : int or None, default=None
        Seed of a model that is not tuned.

    Returns
    -------
    PreprocessingChain or None
        Preprocessing steps fitted to the calibration data; ``None`` for models of other libraries.

    Raises
    ------
    ValueError or TypeError
        The same error that :func:`train` would raise before its first fit.

    Examples
    --------
    >>> import numpy as np
    >>> from auto_datafusion import PLSRegressor
    >>> from auto_datafusion.results import rehearse
    >>> X = np.random.RandomState(0).normal(size=(20, 5))
    >>> try:
    ...     rehearse(PLSRegressor(6), X, X[:, 0])
    ... except ValueError as error:
    ...     print(error)
    PLSRegressor received n_components=6, but its maximum is 5 for n_samples = 16 and n_features = 5.
    """
    get_task_profile(model)
    copy = clone(model)
    if isinstance(copy, Tuner):
        return copy._prepare(X, y, Reporter(0, type(copy).__name__), copy.random_state).chain
    return _prepare_fixed(copy, X, y, cv, random_state)[-1]


def _prepare_fixed(
    model: Any, X: Any, y: Any, cv: Any, random_state: int | None
) -> tuple[np.ndarray, np.ndarray, int, Folds, PreprocessingChain | None]:
    """Validate data, folds, preprocessing and hyperparameters of a model that is not tuned."""
    features, target = check_X_y(clone(model), X, y, reset=True)
    seed = resolve_seed(random_state)
    if getattr(model, "random_state", 0) is None:
        model.set_params(random_state=seed)
    folds = make_folds(5 if cv is None else cv, features, target, get_task_profile(model), seed)
    if not isinstance(model, BaseModel):
        return features, target, seed, folds, None
    model._check_hyperparameters()
    chain = PreprocessingChain(model.preprocessing)
    processed = chain.fit_transform(features, target)
    model._check_size(min(train.size for train, _ in folds), processed.shape[1])
    return features, target, seed, folds, chain


def summarize(
    training: Training,
    sets: Sequence[tuple[str, list[Any], np.ndarray | None, np.ndarray]],
    ddof: int = 1,
) -> ModelResult:
    """Gather predictions, figures of merit and settings in a standardized result.

    Parameters
    ----------
    training : Training
        Fitted model and its description.
    sets : sequence of tuple
        For each set, its name, the labels of the samples, the reference values (``None`` when they
        are unknown) and the predictions.
    ddof : {1, 0}, default=1
        Delta degrees of freedom of the standard deviation used by the RPD.

    Returns
    -------
    ModelResult
        Standardized result.

    Examples
    --------
    This function is called by :func:`fit_report` and by the data fusion classes.
    """
    sizes = {name: predicted.size for name, _, _, predicted in sets}
    metrics = {
        name: training.profile.compute_metrics(reference, predicted, ddof=ddof).to_dict()
        for name, _, reference, predicted in sets
        if reference is not None
    }
    table = pd.DataFrame.from_dict(metrics, orient="index")
    table.index.name = "set"
    predictions = pd.concat(
        [
            pd.DataFrame(
                {
                    "sample": labels,
                    "set": name,
                    "y_true": np.full(predicted.size, np.nan) if reference is None else reference,
                    "y_pred": predicted,
                }
            )
            for name, labels, reference, predicted in sets
        ],
        ignore_index=True,
    )
    final = training.model
    parameters = final.get_params(deep=False)
    parameters.pop("preprocessing", None)
    metadata = {
        "model": type(final).__name__,
        "task": training.profile.name,
        "parameters": parameters,
        "preprocessing": list(getattr(final, "preprocessing_steps_", [])),
        "n_samples_cal": int(sizes["cal"]),
        "n_samples_test": int(sizes.get("pred", 0)),
        "n_features": int(training.n_features),
        "n_folds": len(training.folds),
        "random_state": training.random_state,
        "ddof": int(ddof),
        **training.search,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versions": library_versions(),
    }
    return ModelResult(
        table, predictions, final, training.best_params, training.search_history, metadata
    )


def load_result(path: str | Path) -> Any:
    """Load a result saved with its method ``save``.

    Parameters
    ----------
    path : str or pathlib.Path
        Path of the file.

    Returns
    -------
    ModelResult or FusionResult
        Saved result, of the same type that was saved. Its models are ready to predict.

    Raises
    ------
    TypeError
        If the file does not contain a result of this package.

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
    if not isinstance(result, SavedResult):
        raise TypeError(
            f"{path} contains {type(result).__name__}, not a ModelResult or a FusionResult."
        )
    current = library_versions()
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


def sample_labels(X: Any, y: Any, count: int) -> list[Any]:
    """Return the labels of the samples, or their positions when there are none.

    Parameters
    ----------
    X, y : object
        Features and target of the same samples. The first pandas object provides the labels.
    count : int
        Number of samples.

    Returns
    -------
    list
        One label per sample.

    Examples
    --------
    >>> import pandas as pd
    >>> from auto_datafusion.results import sample_labels
    >>> sample_labels([[1], [2]], pd.Series([5.0, 6.0], index=["a", "b"]), 2)
    ['a', 'b']
    """
    for data in (X, y):
        if isinstance(data, (pd.DataFrame, pd.Series)):
            return list(data.index)
    return list(range(count))


def library_versions() -> dict[str, str | None]:
    """Return the versions of Python and of the libraries that may affect a saved model.

    Returns
    -------
    dict
        Version of each library, or ``None`` if it is not installed.

    Examples
    --------
    >>> from auto_datafusion.results import library_versions
    >>> "scikit-learn" in library_versions()
    True
    """
    versions: dict[str, str | None] = {"python": platform.python_version()}
    for name in _LIBRARIES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def to_basic(value: Any) -> Any:
    """Convert nested content to types supported by JSON.

    Parameters
    ----------
    value : object
        Dictionaries, sequences, arrays and numbers, nested in any way.

    Returns
    -------
    object
        Equivalent content. Undefined numbers become ``None`` and unknown objects become text.

    Examples
    --------
    >>> import numpy as np
    >>> from auto_datafusion.results import to_basic
    >>> to_basic({"a": np.array([1.0, np.nan]), 2: (True, "text")})
    {'a': [1.0, None], '2': [True, 'text']}
    """
    if isinstance(value, Mapping):
        return {str(key): to_basic(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_basic(item) for item in value]
    if isinstance(value, np.ndarray):
        return to_basic(value.tolist())
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    return str(value)
