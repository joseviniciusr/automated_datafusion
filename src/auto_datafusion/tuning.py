"""Optimization of hyperparameters.

Purpose
-------
:class:`Tuner` receives a model, finds suitable hyperparameters by cross-validation and returns the
model fitted with them. It behaves like a model itself: ``fit``, ``predict`` and ``evaluate``.

Position in the architecture
----------------------------
The tuner coordinates components that do not know one another::

    model (models) ---------+
    default ranges (spaces) |
    folds, criterion (tasks)+--> Tuner --> strategy (search) --> best model, history,
    messages (_logging) ----+                                    held-out predictions

It identifies the task from the model. No class has to be replaced when classifiers are added.

What happens during ``fit``
---------------------------
1. The data are validated and the task is identified.
2. The folds are created once and used by all candidates.
3. The search space is assembled: the values given in ``space`` or, without them, the default
   intervals scaled to the data.
4. The settings are verified: fixed values, options and limits of the intervals must be accepted by
   the model, and the strategy must be able to explore the space. **No model has been fitted up to
   this point**, so that mistakes are reported at once.
5. The strategy evaluates the candidates. Preprocessing is learned again inside every fold.
6. The winner predicts each calibration sample with a model that has not seen it. These held-out
   predictions reproduce ``best_score_`` exactly.
7. The winner is fitted once more with all calibration samples.

The cross-validation is not nested: the same folds choose the hyperparameters and provide the
RMSECV of the winner, which is therefore slightly optimistic. The external test set provides the
unbiased estimate.

What is optimized
-----------------
Without ``space``, the default intervals of the model are searched. With it, **only what it contains**
is searched, if an interval or a list, or fixed, if a single value. Everything else keeps the value of
the model. The first messages of ``fit`` list the preprocessing steps in the order of execution and state
what is optimized and what is fixed, and :mod:`auto_datafusion.spaces` describes the notation.

Which strategy to use
---------------------
=========================  =============================  ===================================
Model                      ``search=None``                Alternatives
=========================  =============================  ===================================
``PLSRegression``          ``GridSearch()``, 1 to 10 LVs  none: other strategies are replaced
``SVR``                    ``RandomSearch(n_iter=60)``    ``GeneticSearch``, ``GridSearch``
``RandomForestRegressor``  ``RandomSearch(n_iter=30)``    ``GeneticSearch``, ``GridSearch``
any other                  ``RandomSearch(n_iter=60)``    ``GeneticSearch``, ``GridSearch``
=========================  =============================  ===================================

PLS optimizes only the number of latent variables, an integer with few values. Trying all of them is
fast and cannot miss the best one, hence ``RandomSearch`` and ``GeneticSearch`` are replaced by
``GridSearch`` with a warning. No error is raised, so that one strategy may be given to several models
at once.

The first three models have default intervals. Any other requires a ``space``, such as
``{"alpha": (0.01, 100, "log")}`` for ``Ridge``, because the package does not know which intervals are
suitable for it.

Examples
--------
>>> from auto_datafusion import AutoScaler, Regressor, Tuner
>>> from sklearn.cross_decomposition import PLSRegression
>>> from auto_datafusion.datasets import load_recipe
>>> data = load_recipe("reference_linear")
>>> X, y = data.X["source_2"], data.y
>>> tuner = Tuner(Regressor(PLSRegression(scale=False), AutoScaler()), random_state=0, verbose=0)
>>> tuner = tuner.fit(X[:90], y[:90])
>>> sorted(tuner.best_params_)
['n_components']
>>> tuner.evaluate(X[90:], y[90:]).n
30
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
from sklearn.base import BaseEstimator, MetaEstimatorMixin, clone
from sklearn.utils import get_tags
from sklearn.utils.metaestimators import available_if
from sklearn.utils.validation import check_is_fitted

from ._logging import Reporter, format_params
from ._notices import (
    WHERE,
    explain_equivalent_values,
    explain_reduced_search,
    explain_tuned_model,
    is_written,
    single_effects,
)
from ._steps import autoscales, describe_path, find_notes, scaling_undone_afterwards
from ._validation import check_X_y
from .models.base import Regressor, as_model, name_of
from .preprocessing import PreprocessingChain, as_steps
from .search import (
    GridSearch,
    RandomSearch,
    SearchProblem,
    SearchStrategy,
    held_out_predictions,
    preserved_random_state,
)
from .spaces import (
    Choice,
    Integer,
    Real,
    ResolvedSpace,
    describe_use,
    probe_values,
    resolve_space,
)
from .tasks import get_task_profile, make_folds, resolve_seed

__all__ = ["Tuner"]


@dataclass(frozen=True)
class _Preparation:
    """Everything that is decided before the first fit."""

    problem: SearchProblem
    strategy: SearchStrategy
    chain: PreprocessingChain
    factors: dict[str, float]


def announce_steps(model: Any, X: np.ndarray, y: np.ndarray, reporter: Reporter) -> None:
    """List the preprocessing steps in the order of execution, with the notes about them.

    Parameters
    ----------
    model : Regressor
        Model with its preprocessing steps.
    X, y : numpy.ndarray
        Validated calibration data. They are used only to verify what the steps do.
    reporter : Reporter
        Destination of the messages. Nothing is computed if it is silent.

    Returns
    -------
    None
        The messages are sent to ``reporter``.

    Examples
    --------
    >>> import numpy as np
    >>> from sklearn.svm import SVR
    >>> from auto_datafusion import AutoScaler, ParetoScaler, Regressor
    >>> from auto_datafusion._logging import Reporter
    >>> from auto_datafusion.tuning import announce_steps
    >>> X = np.random.RandomState(0).normal(size=(20, 3)) * [1, 5, 9]
    >>> model = Regressor(SVR(), [ParetoScaler(), AutoScaler()])
    >>> reporter = Reporter(1, "example")
    >>> reporter.info = print  # Only to show the messages here.
    >>> announce_steps(model, X, X[:, 0], reporter)
    Preprocessing: ParetoScaler() -> AutoScaler() -> SVR
      Note: ParetoScaler() has no effect, because of the steps that follow it
    """
    if not reporter.verbose:
        return
    steps = as_steps(model.preprocessing)
    reporter.info(f"Preprocessing: {describe_path(steps, model)}")
    undone = scaling_undone_afterwards(steps) if autoscales(model) else ()  # Explained by a warning.
    for note in find_notes(steps, X, y, model, explained=undone):
        reporter.info(f"  Note: {note}")


def _model_transforms(tuner: "Tuner") -> bool:
    """Tell whether the wrapped model provides scores."""
    return hasattr(tuner.model, "transform")


class Tuner(MetaEstimatorMixin, BaseEstimator):
    """Find the hyperparameters of a model by cross-validation.

    Parameters
    ----------
    model : regressor or Regressor, optional
        Model to be optimized, such as ``SVR()``, or ``Regressor(SVR(), steps)`` with its preprocessing
        steps. It is not modified. Models without default intervals, such as ``Ridge``, also require
        ``space``. The model is omitted only when the tuner is given to a data fusion class, which
        applies it to every model of the fusion.
    search : None, RandomSearch, GridSearch or GeneticSearch, default=None
        Search strategy. ``None`` selects the one recommended for the model.
    space : dict, optional
        Search space, e.g. ``{"C": (0.1, 100, "log"), "kernel": ["rbf", "linear"], "epsilon": 0.1}``.
        Tuples are intervals, lists are options and other values are fixed. Every hyperparameter of the
        model is accepted. **Only what it contains is optimized**: hyperparameters that are not
        mentioned keep the value of the model. Omitted, the default intervals are searched. To change
        one of them and keep the others, use ``{**Regressor(SVR()).default_space(), "kernel": "rbf"}``.
        See :mod:`auto_datafusion.spaces`.
    criterion : {"rmsecv", "maecv"}, default="rmsecv"
        Quantity to be minimized. ``"maecv"`` is less sensitive to samples with large errors.
    cv : int or splitter, default=5
        Number of folds, with shuffled samples, or a scikit-learn splitter that holds out each
        sample exactly once. If the samples have replicates, keep them in the same fold with
        ``PredefinedSplit(numbers)``, which receives the number of the fold of each row.
    scale_space_to_data : bool, default=True
        Whether the **default** intervals of ``C`` and ``epsilon`` follow the standard deviation of
        ``y`` and that of ``gamma`` follows the variance of the preprocessed ``X``. Intervals typed
        in ``space`` are never modified, and neither are the data.
    random_state : int or None, default=None
        Seed of the folds, of the search and of models that need one. With ``None``, each execution
        draws another seed and stores it in ``random_state_``, so that the result may be reproduced.
    n_jobs : int or None, default=1
        Number of threads; -1 uses all cores. It does not change the result.
    verbose : {0, 1, 2}, default=1
        0 is silent, 1 reports progress, 2 also reports each candidate.

    Attributes
    ----------
    best_model_ : Regressor
        Model with the best hyperparameters, fitted with all calibration samples. To use the same model
        elsewhere, prefer it to ``best_params_``, which does not contain the values that were fixed.
    best_params_ : dict
        Hyperparameters selected by the search. Those that were fixed, or that have no effect in the
        winner (``gamma`` with the linear kernel), are found in ``best_model_``.
    best_score_ : float
        Criterion of the winner. It equals the one computed from ``cv_predictions_``.
    cv_predictions_ : numpy.ndarray of shape (n_samples,)
        Prediction of each calibration sample by the model fitted without its fold.
    search_history_ : pandas.DataFrame
        One row per candidate.
    optimizer_ : sklearn_genetic.GASearchCV or None
        Original object of the genetic search.
    search_used_ : SearchStrategy
        Strategy actually executed.
    space_ : ResolvedSpace
        Search space actually used.
    space_scale_ : dict
        Factors that multiplied the default intervals; empty when there were none.
    stop_reason_ : str
        ``"completed"``, ``"plateau"``, ``"space_exhausted"`` or ``"callback"``.
    folds_ : list of tuple of numpy.ndarray
        Training and held-out positions.
    random_state_ : int
        Seed used.
    n_features_in_ : int
        Number of variables seen during ``fit``.

    Raises
    ------
    ValueError
        If data or settings are invalid or if all candidates fail.
    NotImplementedError
        If the model is a classifier.

    Notes
    -----
    Ctrl+C always interrupts the search. No partial result is kept.

    A warning is issued whenever something that was written is not used: a value of the model replaced by
    the space, a hyperparameter without effect, an interval reduced by the size of the data or an
    option of the search that does not apply. Another one is issued when ``C`` or ``epsilon`` keep the
    default value of the library, since suitable values depend on the unit of ``y``. All situations are
    listed at the end of ``docs/tuning.md``.

    Warnings repeated by many candidates, such as those about convergence, are merged into a single
    one with the number of occurrences.

    Examples
    --------
    >>> from auto_datafusion import RandomSearch, Regressor, SNV, Tuner
    >>> from sklearn.svm import SVR
    >>> from auto_datafusion.datasets import load_recipe
    >>> data = load_recipe("small_sample")
    >>> tuner = Tuner(
    ...     Regressor(SVR(), SNV()),
    ...     search=RandomSearch(n_iter=5),
    ...     space={**Regressor(SVR()).default_space(), "kernel": "rbf"},
    ...     random_state=0,
    ...     verbose=0,
    ... )
    >>> list(tuner.fit(data.X["source_1"], data.y).best_params_)
    ['C', 'epsilon', 'gamma']
    >>> tuner.best_model_.kernel
    'rbf'
    >>> len(tuner.search_history_)
    5
    """

    # Whether the tuner explains what it does with the values of the user. The data fusion classes give
    # the explanations themselves, once for all models.
    _explains: ClassVar[bool] = True

    def __init__(
        self,
        model: Any = None,
        search: SearchStrategy | None = None,
        space: dict[str, Any] | None = None,
        criterion: str = "rmsecv",
        cv: Any = 5,
        scale_space_to_data: bool = True,
        random_state: int | None = None,
        n_jobs: int | None = 1,
        verbose: int = 1,
    ):
        self.model = model
        self.search = search
        self.space = space
        self.criterion = criterion
        self.cv = cv
        self.scale_space_to_data = scale_space_to_data
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.verbose = verbose

    def fit(self, X: Any, y: Any) -> "Tuner":
        """Search for the best hyperparameters and fit the final model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Calibration data, before preprocessing.
        y : array-like of shape (n_samples,)
            Calibration target.

        Returns
        -------
        Tuner
            The fitted tuner.
        """
        return self._fit(X, y)

    def _fit(self, X: Any, y: Any, verify: Callable[[Any], None] | None = None) -> "Tuner":
        """Prepare, verify and execute the search.

        ``verify`` receives the preprocessing steps fitted to the calibration data. It allows the
        caller to examine other data, such as a test set, before the first fit.
        """
        reporter = Reporter(self.verbose, Tuner.__name__)
        # The context below restores the global generators. A seed drawn within it would be the same
        # in all executions.
        drawn = resolve_seed(None) if self.random_state is None else self.random_state
        with reporter.collected_warnings(), preserved_random_state():
            preparation = self._prepare(X, y, reporter, drawn)
            if verify is not None:
                verify(preparation.chain)
            reporter.info(preparation.strategy.describe(preparation.problem))
            self._execute(preparation, X, y)
        return self

    def _prepare(self, X: Any, y: Any, reporter: Reporter, random_state: Any) -> _Preparation:
        """Validate data and settings and assemble the search, without fitting any model.

        ``random_state`` is the seed given by the user or, in its absence, the one that was drawn.
        """
        profile = get_task_profile(self)
        given = as_model(self.model)
        if self.search is not None and not isinstance(self.search, SearchStrategy):
            raise TypeError(
                "search must be None, RandomSearch(...), GridSearch(...) or GeneticSearch(...), "
                f"got {self.search!r}."
            )
        criterion = profile.get_criterion(self.criterion)
        features, target = check_X_y(self, X, y, reset=True)
        seed = resolve_seed(random_state)
        model = clone(given)
        model._set_seed(seed)

        owner = name_of(model)
        reporter.info(
            f"{owner} | {profile.name} | {features.shape[0]} samples x {features.shape[1]} features"
        )
        folds = make_folds(self.cv, features, target, profile, seed)
        chain = PreprocessingChain(model.preprocessing)
        processed = chain.fit_transform(features, target)

        factors = self._scale_factors(model, processed, target)
        space = resolve_space(given, self.space, factors)  # Mistakes are shown without the seed.
        smallest = min(train.size for train, _ in folds)
        limits = model._space_limits(smallest, processed.shape[1])
        space = self._apply_limits(space, limits, reporter)
        use = describe_use(model, space)
        model.set_params(**space.fixed)  # A scaling done by the model itself may be fixed by the space.
        if self._explains:
            announce_steps(model, features, target, reporter)
        reporter.info(use[0].upper() + use[1:])
        problem = SearchProblem(
            model=model,
            X=features,
            y=target,
            folds=folds,
            criterion=criterion,
            space=space,
            random_state=seed,
            n_jobs=self.n_jobs,
            reporter=reporter,
        )
        strategy = self._choose_strategy(problem)
        strategy.validate(problem)
        _check_values(problem, strategy)
        if self._explains:
            self._explain(space, strategy, processed.shape[1], reporter)
        return _Preparation(problem, strategy, chain, self._factors_in_use(factors, problem))

    def _explain(
        self, space: ResolvedSpace, strategy: SearchStrategy, n_features: int, reporter: Reporter
    ) -> None:
        """Warn about everything that is not going to be used as the user wrote it."""
        model = as_model(self.model)
        for text in explain_tuned_model(model, self.space, space):
            reporter.warn(text.replace(WHERE, ""))
        for text in explain_reduced_search(self.search, model, space):
            reporter.warn(text)
        effects = single_effects(model, space, n_features, isinstance(strategy, GridSearch))
        for name, effect in effects.items():
            written = is_written(model, self.space, name)
            owner = name_of(model)
            text = explain_equivalent_values(owner, name, effect, {n_features: []}, written)
            (reporter.warn if written else reporter.info)(text)

    def _execute(self, preparation: _Preparation, X: Any, y: Any) -> None:
        """Run the search, fit the winner and store the outcome."""
        problem, strategy = preparation.problem, preparation.strategy
        space, folds, target = problem.space, problem.folds, problem.y
        criterion, reporter, factors = problem.criterion, problem.reporter, preparation.factors
        outcome = strategy.run(problem)
        winner = clone(problem.model).set_params(**outcome.best_params)
        predictions = held_out_predictions(winner, problem.X, target, folds, self.n_jobs)
        best_model = winner.fit(X, y)

        self.best_model_ = best_model
        inactive = best_model._inactive_parameters(best_model.hyperparameters())
        self.best_params_ = {
            name: outcome.best_params[name] for name in space.dimensions if name not in inactive
        }
        self.cv_predictions_ = predictions
        self.best_score_ = float(criterion.evaluate(target, predictions))
        self.search_history_ = outcome.history
        self.optimizer_ = outcome.optimizer
        self.search_used_ = strategy
        self.stop_reason_ = outcome.stop_reason
        self.space_ = space
        self.space_scale_ = factors
        self.folds_ = folds
        self.random_state_ = problem.random_state

        if self.stop_reason_ != "completed":
            reporter.info(f"Search ended early: {self.stop_reason_}")
        reporter.info(
            f"Best: {format_params(self.best_params_)} | {criterion.label} {self.best_score_:.4g}"
        )
        reporter.info(f"Refitted on all calibration samples. Done in {reporter.elapsed}")

    def predict(self, X: Any) -> np.ndarray:
        """Predict with the best model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            New data, before preprocessing.

        Returns
        -------
        numpy.ndarray of shape (n_samples,)
            Predicted values.
        """
        check_is_fitted(self, "best_model_")
        return self.best_model_.predict(X)

    def evaluate(self, X: Any, y: Any, ddof: int = 1) -> Any:
        """Compute the figures of merit of the best model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Data, before preprocessing.
        y : array-like of shape (n_samples,)
            Reference values.
        ddof : {1, 0}, default=1
            Delta degrees of freedom of the standard deviation used by the RPD.

        Returns
        -------
        RegressionMetrics
            Figures of merit of the set.
        """
        check_is_fitted(self, "best_model_")
        return self.best_model_.evaluate(X, y, ddof=ddof)

    def score(self, X: Any, y: Any) -> float:
        """Return the coefficient of determination, as expected by scikit-learn tools.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Data, before preprocessing.
        y : array-like of shape (n_samples,)
            Reference values.

        Returns
        -------
        float
            Score of the best model.
        """
        check_is_fitted(self, "best_model_")
        return self.best_model_.score(X, y)

    @available_if(_model_transforms)
    def fit_transform(self, X: Any, y: Any) -> np.ndarray:
        """Fit the tuner and return the scores of the calibration set; for PLS only.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Calibration data, before preprocessing.
        y : array-like of shape (n_samples,)
            Calibration target.

        Returns
        -------
        numpy.ndarray of shape (n_samples, n_components)
            Scores.
        """
        return self.fit(X, y).transform(X)

    @available_if(_model_transforms)
    def transform(self, X: Any) -> np.ndarray:
        """Compute the scores of the best model; available for PLS only.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Data, before preprocessing.

        Returns
        -------
        numpy.ndarray of shape (n_samples, n_components)
            Scores.
        """
        check_is_fitted(self, "best_model_")
        return self.best_model_.transform(X)

    def __sklearn_tags__(self) -> Any:
        """Present the tuner to scikit-learn as an estimator of the same type as the model."""
        tags = super().__sklearn_tags__()
        model = as_model(self.model)
        if hasattr(model, "__sklearn_tags__"):
            inner = get_tags(model)
            tags.estimator_type = inner.estimator_type
            tags.regressor_tags = inner.regressor_tags
            tags.classifier_tags = inner.classifier_tags
            tags.transformer_tags = inner.transformer_tags
            tags.target_tags = inner.target_tags
        return tags

    def _scale_factors(
        self, model: Any, processed: np.ndarray, target: np.ndarray
    ) -> dict[str, float] | None:
        """Compute the factors required by the default intervals in use."""
        if not self.scale_space_to_data:
            return None
        used = model.default_space() if self.space is None else self.space
        values = used.values() if isinstance(used, Mapping) else ()
        needed = {value.scale for value in values if isinstance(value, Real)}
        variance = float(processed.var())
        available = {
            "y_std": float(np.std(target, ddof=1)),
            "x_gamma": 1.0 / (processed.shape[1] * variance) if variance > 0 else 1.0,
        }
        return {name: value for name, value in available.items() if name in needed}

    def _factors_in_use(
        self, factors: dict[str, float] | None, problem: SearchProblem
    ) -> dict[str, float]:
        """Return the factors that multiplied the intervals actually searched."""
        given = problem.model.default_space() if self.space is None else self.space
        kinds = {getattr(given[name], "scale", None) for name in problem.space.dimensions}
        return {name: value for name, value in (factors or {}).items() if name in kinds}

    def _apply_limits(
        self, space: ResolvedSpace, limits: dict[str, int], reporter: Reporter
    ) -> ResolvedSpace:
        """Remove integer values that the size of the folds does not allow."""
        dimensions = dict(space.dimensions)
        for name, limit in limits.items():
            dimension = dimensions.get(name)
            if dimension is None:
                continue
            values = dimension.to_list()
            allowed = [value for value in values if value <= limit]
            if len(allowed) == len(values):
                continue
            message = (
                f"{name} was limited to {limit}, the maximum allowed by the size of the "
                "training folds and by the number of variables."
            )
            if not allowed:
                raise ValueError(f"No value of {name} is possible: its maximum is {limit} here.")
            if not self._explains:
                pass  # The fusion has already explained it.
            elif is_written(as_model(self.model), self.space, name):
                reporter.warn(message)
            else:
                reporter.info(message)
            if isinstance(dimension, Integer):
                dimensions[name] = Integer(dimension.low, limit)
            else:
                dimensions[name] = Choice(tuple(allowed))
        return ResolvedSpace(dimensions, space.fixed, space.unused)

    def _choose_strategy(self, problem: SearchProblem) -> SearchStrategy:
        """Select the strategy, replacing those unsuitable for a single integer."""
        model = problem.model
        if self.search is None:
            if model.exhaustive_search_only:
                return GridSearch()
            return RandomSearch(n_iter=model.default_n_iter)
        if not model.exhaustive_search_only or isinstance(self.search, GridSearch):
            return self.search

        (name, dimension), = problem.space.dimensions.items()
        values = dimension.to_list()
        requested = type(self.search).__name__
        standard = type(self.search)().get_params(deep=False)
        ignored = [
            option
            for option, value in self.search.get_params(deep=False).items()
            if value is not standard[option] and value != standard[option]
        ]
        message = (
            f"{name_of(model)} optimizes only {name}, an integer, so {requested} "
            f"was replaced by an exhaustive GridSearch over {len(values)} values "
            f"({min(values)} to {max(values)})."
        )
        if len(ignored) == 1:
            message += f" The option {ignored[0]} was ignored."
        elif ignored:
            message += f" The options {', '.join(ignored[:-1])} and {ignored[-1]} were ignored."
        message += " Use search=GridSearch() or search=None to silence this warning."
        problem.reporter.warn(message)
        return GridSearch()


def _check_values(problem: SearchProblem, strategy: SearchStrategy) -> None:
    """Verify, without fitting, that the model accepts the values that may be tried.

    One hyperparameter is examined at a time, while the others keep a value of the space. The rules
    are those of scikit-learn, which states the values accepted.
    """
    enumerated = isinstance(strategy, GridSearch)
    values = {
        name: dimension.to_list() if enumerated else probe_values(dimension)
        for name, dimension in problem.space.dimensions.items()
    }
    owner = name_of(problem.model)
    reference = {name: options[0] for name, options in values.items()}
    for name, options in values.items():
        for value in options:
            candidate = clone(problem.model).set_params(**{**reference, name: value})
            try:
                candidate._check_hyperparameters()
            except (ValueError, TypeError) as error:
                raise ValueError(
                    f"The search space of {owner} contains values that cannot be used, so no "
                    f"model was fitted. {error}"
                ) from error
