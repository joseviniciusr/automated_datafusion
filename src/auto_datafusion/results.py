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

Identification of each result
-----------------------------
``metadata`` states what was predicted, from which data and by which model, always with the same keys.
Those that do not apply are ``None``:

=========================  =========================================================================
Key                        Content
=========================  =========================================================================
``target``                 name of ``y``, if it is a named Series or a column of a DataFrame
``kind``                   ``"source"`` for one source alone, ``"fusion"`` for several
``level``, ``oof``         level of the fusion, and whether held-out predictions were fused (high)
``combination``            sources used
``model``                  class of the model that provides the predictions
``source_models``          model of each source, at the mid and high levels
``parameters``             **all** hyperparameters of the model, optimized or not
``space``                  what was ``searched``, with the intervals, and what was ``fixed``
``preprocessing``          steps of a single source, with their arguments
``source_preprocessing``   steps of each source of a fusion
``fused_preprocessing``    steps of the fused matrix
``fused_per_source``       whether these steps were executed in each source, or in all columns together
``n_variables``            variables before any preprocessing
``n_fused_variables``      columns that the final model of a fusion receives
=========================  =========================================================================

``best_params`` contains only the hyperparameters that were selected by a search.

Order of the verifications
--------------------------
Everything that can be verified is verified before the first model is fitted: the settings, the
calibration data, the test data, the preprocessing steps (which are fitted to the calibration data
and applied to the test data) and the search space. A test set with a missing column, for instance,
is refused at once and not after the optimization.

Examples
--------
>>> from auto_datafusion import fit_report
>>> from sklearn.cross_decomposition import PLSRegression
>>> from auto_datafusion.datasets import load_recipe
>>> data = load_recipe("reference_linear")
>>> X, y = data.X["source_2"], data.y
>>> result = fit_report(PLSRegression(3, scale=False), X[:90], y[:90], X[90:], y[90:], random_state=0)
>>> list(result.metrics.index)
['cal', 'cv', 'pred']
>>> result.predictions.columns.tolist()
['sample', 'position', 'set', 'fold', 'y_true', 'y_pred', 'residual']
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

from ._files import complete_files
from ._logging import PACKAGE_FOLDER, Reporter, format_params
from ._notices import WHERE, explain_fixed_model
from ._validation import check_ddof, check_test_set, check_X_y, located
from .models.base import Regressor, as_model, describe_model, name_of, reported_parameters
from .preprocessing import PreprocessingChain
from .search import GridSearch, held_out_predictions
from .spaces import kept_values, to_notation
from .tasks import Folds, TaskProfile, get_task_profile, make_folds, resolve_seed
from .tuning import Tuner, announce_steps

__all__ = ["ModelResult", "fit_report", "load_result"]

# Keys that identify a result, in the order of presentation, with the values of a single source.
_NOT_APPLICABLE = {
    "target": None,
    "kind": "source",
    "level": None,
    "combination": None,
    "oof": None,
    "model": None,
    "source_models": None,
    "parameters": None,
    "preprocessing": None,
    "source_preprocessing": None,
    "fused_preprocessing": None,
    "fused_per_source": None,
    "n_variables": None,
    "n_fused_variables": None,
    "seconds": None,
}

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

        An existing file with the same name is replaced, with a warning, but only when the new one is
        complete. If the result cannot be saved or the operation is interrupted, the previous file
        remains as it was.

        Parameters
        ----------
        path : str or pathlib.Path
            Destination, conventionally with the extension ``.joblib``. The folder must exist.

        Returns
        -------
        pathlib.Path
            Path of the file.

        Raises
        ------
        FileNotFoundError
            If the folder does not exist.
        IsADirectoryError
            If ``path`` is a folder.
        PermissionError
            If an existing file cannot be replaced: it is read-only or, on Windows, open in another
            program.

        Warns
        -----
        UserWarning
            If a file with this name existed and was replaced.
        """
        destination = Path(path)
        existed = destination.exists()
        with complete_files(destination) as (temporary,):
            joblib.dump(self, temporary, compress=3)
        if existed:
            warnings.warn(
                f"{destination} already existed and was replaced. To keep both results, save each one "
                "with its own name.",
                UserWarning,
                stacklevel=2,
            )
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
        One row per prediction: ``sample`` (label of the index or position), ``position`` (row of
        the sample in its set, from 0), ``set``, ``fold`` (from 1, only in the set ``cv``: the fold in
        which the sample was held out), ``y_true``, ``y_pred`` and ``residual``
        (``y_true - y_pred``, whose mean is the ``Bias``).
    model : Regressor
        Final model, fitted with all calibration samples.
    best_params : dict
        Hyperparameters selected by the tuner, without those that were fixed or have no effect; empty
        for models that were not tuned. All values are found in ``metadata["parameters"]``.
    search_history : pandas.DataFrame or None
        Candidates evaluated by the tuner.
    metadata : dict
        Settings needed to understand and reproduce the result: target, source, model, parameters,
        preprocessing in order of execution, folds, seed, search and versions of the libraries. The
        keys are described in :mod:`auto_datafusion.results`.

    Examples
    --------
    >>> from auto_datafusion import fit_report
    >>> from sklearn.cross_decomposition import PLSRegression
    >>> from auto_datafusion.datasets import load_recipe
    >>> data = load_recipe("small_sample")
    >>> result = fit_report(PLSRegression(2, scale=False), data.X["source_1"], data.y, random_state=0)
    >>> result.metadata["model"], result.metadata["n_folds"]
    ('PLSRegression', 5)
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
        """Return a readable summary, which states what was fused or which source was used."""
        data = self.metadata
        named = [f"target: {data['target']}"] if data["target"] else []
        test = f" | test: {data['n_samples_test']} samples" if data["n_samples_test"] else ""
        model = describe_model(self._final_model)
        if data["kind"] == "fusion":
            title = f"{data['level'].capitalize()}-level fusion: {'+'.join(data['combination'])}"
            lines = [" | ".join([title, *named])]
            for name, steps in data["source_preprocessing"].items():
                used = [data["source_models"][name]] if data["source_models"] else []
                lines.append(f"  {name}: " + " | ".join([*used, f"preprocessing: {chain_text(steps)}"]))
            lines += [
                f"  Fused matrix: {data['n_fused_variables']} columns | preprocessing: "
                f"{fused_steps_text(data)}",
                f"  Final model: {model}",
            ]
            size = f"{data['n_samples_cal']} samples"
        else:
            source = [f"source: {data['combination'][0]}"] if data["combination"] else []
            lines = [
                " | ".join([model, *source, *named]),
                f"  Preprocessing: {chain_text(data['preprocessing'])}",
            ]
            size = f"{data['n_samples_cal']} samples x {data['n_variables']} variables"
        lines += [
            f"  Calibration: {size}{test}",
            f"  Cross-validation: {data['n_folds']} folds, seed {data['random_state']}",
        ]
        if data["search"]:
            lines.append(f"  Optimized: {', '.join(self.best_params)} ({data['search']})")
        table = self.metrics.to_string(float_format=lambda value: f"{value:.4g}")
        return "\n".join(lines) + "\n\n" + table

    @property
    def _final_model(self) -> Any:
        """Model that provides the predictions, which in a fusion is the final one."""
        return getattr(self.model, "final_model_", self.model)

    def _identification(self) -> dict[str, Any]:
        """Return the columns that identify the result in the tables that join several of them."""
        data = self.metadata
        return {
            "target": data["target"] or "",
            "kind": data["kind"],
            "level": data["level"] or "",
            "combination": "+".join(data["combination"] or []),
            "model": data["model"],
        }

    def _description(self) -> dict[str, Any]:
        """Return the identification and the settings, one value per column of the rankings."""
        data = self.metadata
        single = data["kind"] == "source"
        name = "+".join(data["combination"] or [])
        steps = {name: data["preprocessing"]} if single else data["source_preprocessing"]
        identification = self._identification()
        model = identification.pop("model")
        return {
            **identification,
            "n_sources": len(data["combination"] or [""]),
            "model": model,
            "hyperparameters": format_params(reported_parameters(self._final_model)),
            "optimized": ", ".join(self.best_params),
            "source_models": _by_source(data["source_models"] or {}),
            "source_preprocessing": _by_source({k: chain_text(v) for k, v in steps.items()}),
            "fused_preprocessing": "" if single else chain_text(data["fused_preprocessing"]),
            "fused_per_source": data.get("fused_per_source"),  # Absent from files of older versions.
            "oof": data["oof"],
            "n_variables": data["n_variables"],
            "n_fused_variables": data["n_fused_variables"],
            "n_cal": data["n_samples_cal"],
            "n_pred": data["n_samples_test"],
            "n_folds": data["n_folds"],
            "random_state": data["random_state"],
        }


def chain_text(steps: Sequence[str]) -> str:
    """Write the steps of a preprocessing in the order of execution.

    Parameters
    ----------
    steps : sequence of str
        Descriptions of the steps.

    Returns
    -------
    str
        Steps separated by arrows, or ``"none"``.

    Examples
    --------
    >>> from auto_datafusion.results import chain_text
    >>> chain_text(["SNV()", "MeanCenter()"]), chain_text([])
    ('SNV() -> MeanCenter()', 'none')
    """
    return " -> ".join(steps) or "none"


def fused_steps_text(metadata: Mapping[str, Any]) -> str:
    """Write the steps of a fused matrix, stating when they were not executed in each source.

    Parameters
    ----------
    metadata : mapping
        Metadata of a fusion.

    Returns
    -------
    str
        Text such as ``"PCA(n_components=3) (all columns together)"``.

    Examples
    --------
    >>> from auto_datafusion.results import fused_steps_text
    >>> fused_steps_text({"fused_preprocessing": ["SNV()"], "fused_per_source": False})
    'SNV() (all columns together)'
    >>> fused_steps_text({"fused_preprocessing": ["SNV()"], "fused_per_source": True})
    'SNV()'
    """
    steps = metadata["fused_preprocessing"]
    together = bool(steps) and metadata.get("fused_per_source") is False
    return chain_text(steps) + " (all columns together)" * together


def _by_source(texts: Mapping[str, str]) -> str:
    """Join one text per source; the name is omitted when the source has none."""
    return "; ".join(f"{name}: {text}" if name else text for name, text in texts.items())


def fit_report(
    model: Any,
    X_cal: Any,
    y_cal: Any,
    X_test: Any = None,
    y_test: Any = None,
    cv: Any = None,
    random_state: int | None = None,
    ddof: int = 1,
    source: str | None = None,
    verbose: int | None = None,
) -> ModelResult:
    """Fit a model and gather predictions and figures of merit of all sets.

    Parameters
    ----------
    model : regressor, Regressor or Tuner
        Model with fixed hyperparameters, such as ``SVR(C=10)`` or ``Regressor(SVR(C=10), steps)``, or
        tuner. The object received is not modified: a copy is fitted and delivered in the result.
    X_cal : array-like of shape (n_samples, n_features)
        Calibration data, before preprocessing.
    y_cal : array-like of shape (n_samples,)
        Calibration target. The name of a Series, or of the only column of a DataFrame, identifies the
        target in the result.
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
    source : str, optional
        Name of the technique or of the data, e.g. ``"xrf"``, which identifies the result when it is
        joined to others. It must not contain ``+`` or ``:``.
    verbose : {0, 1, 2}, optional
        Whether to list the preprocessing steps, in the order of execution; 1 by default, and 0 is
        silent. A tuner uses its own ``verbose``.

    Returns
    -------
    ModelResult
        Standardized result.

    Raises
    ------
    ValueError
        If the data are invalid, if ``y_test`` is given without ``X_test``, or if ``cv``,
        ``random_state`` or ``verbose`` is given together with a tuner.

    Warns
    -----
    UserWarning
        For a model without a tuner, if a value was not chosen by anybody and matters (the number of
        latent variables of PLS, or ``C`` and ``epsilon`` of SVM), if a value has no effect, such as
        ``gamma`` with the linear kernel, or if the model undoes a scaling of ``preprocessing``.

    Notes
    -----
    The layout of the test set is verified before any fit, but its values never influence the model:
    they are used only after it is ready.

    Examples
    --------
    >>> from auto_datafusion import Tuner, fit_report
    >>> from sklearn.cross_decomposition import PLSRegression
    >>> from auto_datafusion.datasets import load_recipe
    >>> data = load_recipe("small_sample")
    >>> tuner = Tuner(PLSRegression(scale=False), random_state=0, verbose=0)
    >>> result = fit_report(tuner, data.X["source_1"], data.y, source="xrf")
    >>> list(result.best_params), result.metadata["combination"]
    (['n_components'], ['xrf'])
    """
    check_ddof(ddof)
    model = as_model(model)
    if source is not None:
        check_source_name(source)
    if X_test is None and y_test is not None:
        raise ValueError("y_test was given without X_test.")
    get_task_profile(model)
    if isinstance(model, Tuner) and not (cv is None and random_state is None and verbose is None):
        raise ValueError(
            "cv, random_state and verbose apply only to models that are not tuned. Set them in the Tuner."
        )
    reporter = Reporter(1 if verbose is None else verbose, "fit_report")
    layout = clone(model)
    features, target = check_X_y(layout, X_cal, y_cal, reset=True)
    reference = None
    if X_test is not None:
        test, reference = check_test_set(layout, X_test, y_test)

    def verify(chain: PreprocessingChain) -> None:
        """Apply the preprocessing learned from calibration to the test set, and explain the values."""
        if X_test is not None:
            with located("X_test"):
                chain.transform(test)
        if not isinstance(model, Tuner):  # The tuner gives its own explanations.
            if chain.steps_:
                announce_steps(model, features, target, reporter)
            for text in explain_fixed_model(model):
                message = text.replace(WHERE, "")
                warnings.warn(message, UserWarning, skip_file_prefixes=PACKAGE_FOLDER)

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
    identity = {
        "target": target_name(y_cal),
        "combination": None if source is None else [source],
        "preprocessing": list(getattr(final, "preprocessing_", PreprocessingChain()).descriptions),
    }
    return summarize(training, sets, ddof, identity)


def check_source_name(name: Any) -> None:
    """Refuse names of sources that would make the tables ambiguous.

    Parameters
    ----------
    name : object
        Name given by the user.

    Returns
    -------
    None
        Nothing is returned when the name is valid.

    Raises
    ------
    ValueError
        If the name is not a text, is empty or contains ``+`` or ``:``.

    Examples
    --------
    >>> from auto_datafusion.results import check_source_name
    >>> check_source_name("xrf")
    """
    if not isinstance(name, str) or not name.strip() or set("+:") & set(name):
        raise ValueError(
            "The names of the sources must be texts without '+' or ':', which are used to identify "
            f"combinations and columns, got {name!r}."
        )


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
    model : Regressor or Tuner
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
    >>> from sklearn.cross_decomposition import PLSRegression
    >>> from auto_datafusion.datasets import load_recipe
    >>> from auto_datafusion.results import train
    >>> data = load_recipe("small_sample")
    >>> train(PLSRegression(2, scale=False), data.X["source_1"], data.y, random_state=0).held_out.shape
    (30,)
    """
    model = as_model(model)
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
            "space": _describe_space(fitted),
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
        search=dict.fromkeys(
            ("search", "criterion", "best_score", "stop_reason", "space_scale", "space")
        ),
    )


def _describe_space(tuner: Tuner) -> dict[str, dict[str, Any]]:
    """Return the intervals actually searched and the values kept during the search."""
    exhaustive = isinstance(tuner.search_used_, GridSearch)
    space = tuner.space_
    return {
        "searched": {
            name: to_notation(dimension, exhaustive) for name, dimension in space.dimensions.items()
        },
        "fixed": kept_values(as_model(tuner.model), space),
    }


def rehearse(
    model: Any, X: Any, y: Any, cv: Any = None, random_state: int | None = None
) -> PreprocessingChain | None:
    """Perform all the verifications of :func:`train` without fitting any model.

    Parameters
    ----------
    model : Regressor or Tuner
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
    >>> from sklearn.cross_decomposition import PLSRegression
    >>> from auto_datafusion.results import rehearse
    >>> X = np.random.RandomState(0).normal(size=(20, 5))
    >>> try:
    ...     rehearse(PLSRegression(6, scale=False), X, X[:, 0])
    ... except ValueError as error:
    ...     print(error)
    PLSRegression received n_components=6, but its maximum is 5 for n_samples = 16 and n_features = 5.
    """
    model = as_model(model)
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
    if isinstance(model, Regressor):
        model._set_seed(seed)
    folds = make_folds(5 if cv is None else cv, features, target, get_task_profile(model), seed)
    if not isinstance(model, Regressor):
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
    identity: Mapping[str, Any] | None = None,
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
    identity : mapping, optional
        Values of the keys of ``metadata`` that identify the result. The others are ``None``.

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
    parts = []
    for name, labels, reference, predicted in sets:
        folds = np.zeros(predicted.size, dtype=int)
        if name == "cv":
            for number, (_, held_out) in enumerate(training.folds, start=1):
                folds[held_out] = number
        known = np.full(predicted.size, np.nan) if reference is None else reference
        part = pd.DataFrame(
            {
                "sample": labels,
                "position": np.arange(predicted.size),
                "set": name,
                "fold": pd.array(folds, dtype="Int64"),
                "y_true": known,
                "y_pred": predicted,
                "residual": known - predicted,
            }
        )
        part["fold"] = part["fold"].mask(part["fold"] == 0)
        parts.append(part)
    predictions = pd.concat(parts, ignore_index=True)
    final = training.model
    parameters = final.hyperparameters()
    metadata = {
        **_NOT_APPLICABLE,
        "model": name_of(final),
        "task": training.profile.name,
        "parameters": parameters,
        "n_samples_cal": int(sizes["cal"]),
        "n_samples_test": int(sizes.get("pred", 0)),
        "n_variables": int(training.n_features),
        "n_folds": len(training.folds),
        "random_state": training.random_state,
        "ddof": int(ddof),
        **training.search,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versions": library_versions(),
        **(identity or {}),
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
    ValueError
        If the result was saved by a version of this package that used another format.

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
    >>> from auto_datafusion import fit_report, load_result
    >>> from sklearn.cross_decomposition import PLSRegression
    >>> from auto_datafusion.datasets import load_recipe
    >>> data = load_recipe("small_sample")
    >>> result = fit_report(PLSRegression(2, scale=False), data.X["source_1"], data.y, random_state=0)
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
    if "target" not in result.metadata:
        raise ValueError(
            f"{path} was saved by a previous version of this package, whose results had another "
            "format. Execute the analysis again and save the new result."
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


def target_name(y: Any) -> str | None:
    """Return the name of the target, if the object that contains it has one.

    Parameters
    ----------
    y : object
        Target given by the user.

    Returns
    -------
    str or None
        Name of a Series or of the only column of a DataFrame; ``None`` for arrays and lists.

    Examples
    --------
    >>> import pandas as pd
    >>> from auto_datafusion.results import target_name
    >>> target_name(pd.Series([20.1, 35.4], name="clay")), target_name([20.1, 35.4])
    ('clay', None)
    """
    name = None
    if isinstance(y, pd.Series):
        name = y.name
    elif isinstance(y, pd.DataFrame) and y.shape[1] == 1:
        name = y.columns[0]
    return None if name is None or str(name).strip() == "" else str(name)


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
    if value is pd.NA:
        return None
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    return str(value)
