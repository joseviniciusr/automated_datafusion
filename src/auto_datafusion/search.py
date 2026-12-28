"""Search strategies for hyperparameters.

Purpose
-------
A strategy decides **which candidates are evaluated**. Three are available:

========================  =========================================  ==========================
Strategy                  Principle                                  Recommended for
========================  =========================================  ==========================
:class:`RandomSearch`     draws candidates independently             SVM and RF (default)
:class:`GridSearch`       evaluates every combination                PLS (default), chosen values
:class:`GeneticSearch`    evolves a population of candidates         large or rugged spaces
========================  =========================================  ==========================

Position in the architecture
----------------------------
The :class:`~auto_datafusion.tuning.Tuner` prepares a :class:`SearchProblem` (data, folds,
criterion and space), calls ``strategy.validate(problem)`` to verify the settings before any fit,
then ``strategy.run(problem)``, and receives a :class:`SearchOutcome`.
Strategies do not refit the winner and do not know the test set.

How candidates are compared
---------------------------
All strategies minimize the same quantity. The model is fitted on *K - 1* folds, the losses of the
held-out samples are summed, and the sums of all folds are divided by the total number of samples:

.. math::
    RMSECV = \\sqrt{\\frac{1}{n} \\sum_{k=1}^{K} \\sum_{i \\in fold_k} (y_i - \\hat{y}_i)^2}

This is exactly the RMSECV reported afterwards. The plain average of the error of each fold differs
from it whenever folds have different sizes, and might select another candidate.

A candidate is discarded, and counted, if its fit fails or its predictions are not finite in any
fold. An error is raised only when all candidates fail.

Adding another strategy
-----------------------
Create a subclass of :class:`SearchStrategy` and implement ``validate``, ``describe`` and ``run``.
The function ``evaluate_candidates`` performs the cross-validation of any list of candidates.

Examples
--------
>>> from auto_datafusion import GeneticSearch, RandomSearch, SVMRegressor, Tuner
>>> fast = Tuner(SVMRegressor(), search=RandomSearch(n_iter=20), verbose=0)
>>> thorough = Tuner(SVMRegressor(), search=GeneticSearch(population_size=20), verbose=0)
"""

from __future__ import annotations

import contextlib
import difflib
import inspect
import math
import random
import signal
import threading
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.model_selection import ParameterGrid, ParameterSampler
from sklearn_genetic import GASearchCV
from sklearn_genetic.callbacks.base import BaseCallback
from sklearn_genetic.schedules.base import BaseAdapter

from ._logging import Reporter, filter_genetic_output, format_params, format_value, same_value
from .spaces import ResolvedSpace
from .tasks import Criterion, Folds

__all__ = [
    "SearchProblem",
    "SearchOutcome",
    "SearchStrategy",
    "RandomSearch",
    "GridSearch",
    "GeneticSearch",
]

# Number of candidates between two progress messages.
_BATCH = 10

# Options of sklearn-genetic-opt that the package controls, with the way to set them.
_SET_IN_TUNER = {
    "estimator": "model",
    "param_grid": "space",
    "cv": "cv",
    "random_state": "random_state",
    "n_jobs": "n_jobs",
    "verbose": "verbose",
}
_SET_IN_STRATEGY = (
    "population_size",
    "generations",
    "crossover_probability",
    "mutation_probability",
    "tournament_size",
    "elitism",
)
_SELECTION_RULE = ("scoring", "criteria", "refit", "objective_metric")
_NOT_SUPPORTED = (
    "error_score",
    "return_train_score",
    "optimizer_backend",
    "evolution_config",
    "population_config",
    "runtime_config",
    "optimization_config",
)


@dataclass(frozen=True)
class SearchProblem:
    """Everything a strategy needs to evaluate candidates.

    Parameters
    ----------
    model : BaseModel
        Unfitted model with the fixed hyperparameters already set.
    X : numpy.ndarray of shape (n_samples, n_features)
        Calibration data, before preprocessing.
    y : numpy.ndarray of shape (n_samples,)
        Calibration target.
    folds : list of tuple of numpy.ndarray
        Training and held-out positions, shared by all candidates.
    criterion : Criterion
        Quantity to be minimized.
    space : ResolvedSpace
        Hyperparameters to be searched.
    random_state : int
        Seed of the strategy.
    n_jobs : int or None
        Number of threads.
    reporter : Reporter
        Destination of progress messages.

    Examples
    --------
    Instances are created by the :class:`~auto_datafusion.tuning.Tuner`.
    """

    model: Any
    X: np.ndarray
    y: np.ndarray
    folds: Folds
    criterion: Criterion
    space: ResolvedSpace
    random_state: int
    n_jobs: int | None
    reporter: Reporter


@dataclass(frozen=True)
class SearchOutcome:
    """Result of a strategy.

    Parameters
    ----------
    best_params : dict
        Winning values of the searched hyperparameters.
    history : pandas.DataFrame
        One row per candidate, in the order of evaluation: the hyperparameters, the criterion
        (``rmsecv`` or ``maecv``) and its standard deviation among folds (``fold_sd``).
        Discarded candidates have ``NaN``.
    stop_reason : str
        ``"completed"`` when all planned candidates were evaluated. The genetic search may also
        return ``"plateau"``, ``"space_exhausted"`` or ``"callback"``.
    optimizer : object or None
        Object of the external library, when there is one.

    Examples
    --------
    Instances are created by the strategies.
    """

    best_params: dict[str, Any]
    history: pd.DataFrame
    stop_reason: str = "completed"
    optimizer: Any = None


class SearchStrategy(BaseEstimator):
    """Base class of the strategies.

    It inherits from the base estimator of scikit-learn only to obtain a readable representation
    and support for ``clone``.

    Examples
    --------
    >>> from auto_datafusion import RandomSearch
    >>> from auto_datafusion.search import SearchStrategy
    >>> isinstance(RandomSearch(), SearchStrategy)
    True
    """

    def validate(self, problem: SearchProblem) -> None:
        """Verify the settings before any model is fitted.

        The tuner calls this method first, so that a mistake is reported immediately, not after a
        long search.

        Parameters
        ----------
        problem : SearchProblem
            Problem to be solved.

        Returns
        -------
        None
            Nothing is returned when the settings are valid.

        Raises
        ------
        ValueError
            If a setting is invalid or if the search space is not compatible with the strategy.
        """

    def describe(self, problem: SearchProblem) -> str:
        """Summarize the work to be done, for the progress messages.

        Parameters
        ----------
        problem : SearchProblem
            Problem to be solved.

        Returns
        -------
        str
            One line of text.
        """
        raise NotImplementedError

    def run(self, problem: SearchProblem) -> SearchOutcome:
        """Evaluate candidates and select the best one.

        Parameters
        ----------
        problem : SearchProblem
            Problem to be solved.

        Returns
        -------
        SearchOutcome
            Winner and history.
        """
        raise NotImplementedError

    def _run_list(
        self, problem: SearchProblem, candidates: Sequence[dict[str, Any]]
    ) -> SearchOutcome:
        """Evaluate a list known in advance and select the smallest criterion."""
        losses = evaluate_candidates(problem, candidates)
        history = _build_history(problem, candidates, losses)
        position = _best_position(problem, candidates, history)
        return SearchOutcome(dict(candidates[position]), history)


class RandomSearch(SearchStrategy):
    """Random search.

    Candidates are drawn independently from the search space. It explores continuous intervals
    better than a grid with the same number of candidates, because no value is repeated.

    Parameters
    ----------
    n_iter : int, default=60
        Number of candidates.

    Notes
    -----
    Candidates are generated by :class:`sklearn.model_selection.ParameterSampler`, therefore the
    result is identical to that of :class:`sklearn.model_selection.RandomizedSearchCV` with the
    same seed, folds and criterion.

    When ``space`` contains only lists with fewer combinations than ``n_iter``, all of them are evaluated
    once.

    With 60 independent candidates, the probability that at least one of them belongs to the best
    5 % of the space is ``1 - 0.95**60 = 95 %``.

    Examples
    --------
    >>> from auto_datafusion import RandomSearch
    >>> RandomSearch(n_iter=20)
    RandomSearch(n_iter=20)
    """

    def __init__(self, n_iter: int = 60):
        self.n_iter = n_iter

    def validate(self, problem: SearchProblem) -> None:
        """Verify the number of candidates and the search space.

        Parameters
        ----------
        problem : SearchProblem
            Problem to be solved.

        Returns
        -------
        None
            Nothing is returned when the settings are valid.
        """
        _check_count("n_iter", self.n_iter, 1)
        problem.space.convert("to_scipy", "RandomSearch")

    def describe(self, problem: SearchProblem) -> str:
        """Summarize the work to be done, for the progress messages.

        Parameters
        ----------
        problem : SearchProblem
            Problem to be solved.

        Returns
        -------
        str
            One line of text.
        """
        possible = possible_combinations(problem.space)
        text = _describe_list(self, min(self.n_iter, possible or self.n_iter), problem)
        if possible and possible < self.n_iter:
            text += f" | all {possible} combinations of the space, fewer than n_iter={self.n_iter}"
        return text

    def run(self, problem: SearchProblem) -> SearchOutcome:
        """Draw and evaluate the candidates.

        Parameters
        ----------
        problem : SearchProblem
            Problem to be solved.

        Returns
        -------
        SearchOutcome
            Winner and history.
        """
        distributions = problem.space.convert("to_scipy", "RandomSearch")
        count = min(self.n_iter, possible_combinations(problem.space) or self.n_iter)
        sampler = ParameterSampler(distributions, count, random_state=problem.random_state)
        return self._run_list(problem, [_to_python(params) for params in sampler])


class GridSearch(SearchStrategy):
    """Exhaustive search.

    Every combination of the values is evaluated. They come from ``space``, when given, or from the
    default grid of the model.

    Parameters
    ----------
    one_standard_error : bool, default=False
        Only for models with a single integer hyperparameter, such as PLS. Instead of the smallest
        criterion, select the **smallest number of latent variables** whose criterion lies within
        one standard error of the smallest one. It favors simpler models.

    Notes
    -----
    The default grid takes equally spaced points, on a logarithmic scale, from the default
    intervals, which are also those of the other strategies:

    ================  ====================================================  ==========
    Model             Values                                                Candidates
    ================  ====================================================  ==========
    PLSRegressor      1 to 10 latent variables                              10
    SVMRegressor      ``kernel`` rbf and linear; ``C`` 0.1, 1, 10 and 100   60
                      and ``epsilon`` 0.01, 0.07 and 0.5, times the
                      standard deviation of ``y``; ``gamma`` 0.01, 0.1, 1
                      and 10, times ``1 / (p Var(X))``
    RFRegressor       ``max_features`` 0.05, 0.11, 0.23 and 0.5;            16
                      ``min_samples_leaf`` 1, 2, 5 and 10; unlimited depth
    ================  ====================================================  ==========

    Values of your own are given as lists, e.g. ``space={"C": [1, 10, 100], "epsilon": 0.1}``. An
    interval such as ``"C": (1, 50, "log")`` is represented by as many points as the default
    interval of the same hyperparameter.

    Combinations that define the same model are evaluated once. The linear kernel, for instance,
    does not use ``gamma``, so that only the first value of ``gamma`` is combined with it.

    For PLS, one fit per fold with the largest number of latent variables provides the predictions
    of all the others. The result is the same as that of independent fits.

    The standard error is the standard deviation of the criterion among folds divided by the
    square root of the number of folds.

    Examples
    --------
    >>> from auto_datafusion import GridSearch, SVMRegressor, Tuner
    >>> from auto_datafusion.datasets import load_recipe
    >>> data = load_recipe("small_sample")
    >>> tuner = Tuner(
    ...     SVMRegressor(), search=GridSearch(), space={"C": (1, 100, "log"), "epsilon": [0.1, 1]},
    ...     random_state=0, verbose=0,
    ... )
    >>> len(tuner.fit(data.X["source_1"], data.y).search_history_)  # 4 of C x 2 of epsilon
    8
    """

    def __init__(self, one_standard_error: bool = False):
        self.one_standard_error = one_standard_error

    def validate(self, problem: SearchProblem) -> None:
        """Verify the search space and the option ``one_standard_error``.

        Parameters
        ----------
        problem : SearchProblem
            Problem to be solved.

        Returns
        -------
        None
            Nothing is returned when the settings are valid.
        """
        problem.space.convert("to_list", "GridSearch")
        if self.one_standard_error and not problem.model.exhaustive_search_only:
            raise ValueError(
                "one_standard_error requires a model with a single integer hyperparameter, such "
                f"as PLSRegressor. {type(problem.model).__name__} has no unique order of "
                "complexity."
            )

    def describe(self, problem: SearchProblem) -> str:
        """Summarize the work to be done, for the progress messages.

        Parameters
        ----------
        problem : SearchProblem
            Problem to be solved.

        Returns
        -------
        str
            One line of text.
        """
        values = _as_grid(problem.space.convert("to_list", "GridSearch"))
        if problem.model.exhaustive_search_only:
            (options,) = values.values()
            return (
                f"GridSearch: {len(options)} candidates, obtained from {len(problem.folds)} fits | "
                f"criterion: {problem.criterion.name}"
            )
        listed = "; ".join(
            f"{name}: {', '.join(format_value(option, name) for option in options)}"
            for name, options in values.items()
        )
        return f"{_describe_list(self, len(_grid_candidates(problem)), problem)} | {listed}"

    def run(self, problem: SearchProblem) -> SearchOutcome:
        """Evaluate all combinations.

        Parameters
        ----------
        problem : SearchProblem
            Problem to be solved.

        Returns
        -------
        SearchOutcome
            Winner and history.
        """
        if not problem.model.exhaustive_search_only:
            return self._run_list(problem, _grid_candidates(problem))

        (name, options), = problem.space.convert("to_list", "GridSearch").items()
        candidates = [{name: value} for value in sorted(set(options))]
        try:
            losses = _evaluate_nested(problem, name, candidates)
        except Exception:
            # The largest candidate failed; the smaller ones may still be valid.
            losses = evaluate_candidates(problem, candidates)
        history = _build_history(problem, candidates, losses)
        position = _best_position(problem, candidates, history)
        if self.one_standard_error:
            scores = history[problem.criterion.name]
            error = history["fold_sd"][position] / np.sqrt(len(problem.folds))
            position = int(np.flatnonzero(scores <= scores[position] + error)[0])
        return SearchOutcome(candidates[position], history)


class GeneticSearch(SearchStrategy):
    """Genetic algorithm, provided by sklearn-genetic-opt.

    A population of candidates evolves by selection, crossover and mutation. In comparison with the
    random search, candidates of one generation benefit from the results of the previous ones, at
    the cost of many more fits.

    Parameters
    ----------
    population_size : int, default=30
        Number of candidates in the population.
    generations : int, default=20
        Maximum number of generations.
    crossover_probability : float or schedule, default=0.8
        Probability of combining two candidates.
    mutation_probability : float or schedule, default=0.1
        Probability of changing a candidate at random.
    tournament_size : int, default=3
        Number of candidates compared in each selection. Larger values increase the pressure
        towards the current best.
    elitism : bool, default=True
        Whether the best candidates pass unchanged to the next generation.
    early_stopping : bool, default=True
        Whether to stop on a plateau. When ``False``, all generations are executed.
    patience : int, default=5
        Number of consecutive generations without relevant improvement that ends the search.
    min_delta : float, default=0.01
        Smallest relevant improvement of the criterion, as a fraction of the standard deviation of
        the calibration target.
    callbacks : callback or list of callbacks, optional
        Callbacks of ``sklearn_genetic.callbacks``.
    ga_options : dict, optional
        Any other option of :class:`sklearn_genetic.GASearchCV`, passed on unchanged, e.g.
        ``{"algorithm": "eaSimple", "local_search": True}``. Options that would conflict with the
        tuner are refused with an explanation.

    Notes
    -----
    Approximately ``population_size * (1 + 2 * generations)`` candidates are proposed when the
    search is not interrupted. Repeated candidates are not fitted again.

    The original object, with the logbook and the plotting functions of the library, remains
    available in ``tuner.optimizer_``. Its scores are negative mean losses, not the RMSECV itself.

    Examples
    --------
    >>> from auto_datafusion import GeneticSearch
    >>> GeneticSearch(population_size=20, ga_options={"local_search": True})
    GeneticSearch(ga_options={'local_search': True}, population_size=20)
    """

    def __init__(
        self,
        population_size: int = 30,
        generations: int = 20,
        crossover_probability: Any = 0.8,
        mutation_probability: Any = 0.1,
        tournament_size: int = 3,
        elitism: bool = True,
        early_stopping: bool = True,
        patience: int = 5,
        min_delta: float = 0.01,
        callbacks: Any = None,
        ga_options: dict[str, Any] | None = None,
    ):
        self.population_size = population_size
        self.generations = generations
        self.crossover_probability = crossover_probability
        self.mutation_probability = mutation_probability
        self.tournament_size = tournament_size
        self.elitism = elitism
        self.early_stopping = early_stopping
        self.patience = patience
        self.min_delta = min_delta
        self.callbacks = callbacks
        self.ga_options = ga_options

    def validate(self, problem: SearchProblem) -> None:
        """Verify the settings, the callbacks and the search space.

        Parameters
        ----------
        problem : SearchProblem
            Problem to be solved.

        Returns
        -------
        None
            Nothing is returned when the settings are valid.
        """
        self._library_options()
        self._callback_list()
        problem.space.convert("to_genetic", "GeneticSearch")

    def describe(self, problem: SearchProblem) -> str:
        """Summarize the work to be done, for the progress messages.

        Parameters
        ----------
        problem : SearchProblem
            Problem to be solved.

        Returns
        -------
        str
            One line of text.
        """
        return (
            f"GeneticSearch: population of {self.population_size}, up to {self.generations} "
            f"generations x {len(problem.folds)} folds | criterion: {problem.criterion.name}"
        )

    def run(self, problem: SearchProblem) -> SearchOutcome:
        """Evolve the population.

        Parameters
        ----------
        problem : SearchProblem
            Problem to be solved.

        Returns
        -------
        SearchOutcome
            Winner, history, reason for stopping and the original search object.
        """
        options = self._library_options()
        scorer = _FoldScorer(problem)
        monitor = _GenerationMonitor(problem, self)
        optimizer = GASearchCV(
            estimator=clone(problem.model),
            param_grid=problem.space.convert("to_genetic", "GeneticSearch"),
            cv=problem.folds,
            scoring=scorer,
            criteria="max",
            refit=False,
            error_score=np.nan,
            random_state=problem.random_state,
            n_jobs=problem.n_jobs,
            verbose=False,
            **options,
        )
        # The monitor comes first so that it sees every generation.
        callbacks = [monitor, *self._callback_list()]
        with _propagated_interruption():
            try:
                with filter_genetic_output(), joblib.parallel_config(backend="threading"):
                    optimizer.fit(problem.X, problem.y, callbacks=callbacks)
            except Exception as error:
                if scorer.completed:
                    raise
                # No candidate could be evaluated: reproduce one to discover the cause.
                example = {name: d.sample() for name, d in optimizer.param_grid.items()}
                cause = _failure_cause(problem, _to_python(example))
                if cause is None:
                    raise
                raise _all_failed(None, cause) from error

        results = optimizer.cv_results_
        candidates = [_to_python(params) for params in results["params"]]
        n_folds = len(problem.folds)
        scores = np.column_stack([results[f"split{k}_test_score"] for k in range(n_folds)])
        losses = -np.asarray(scores, dtype=float) * problem.y.size / n_folds
        history = _build_history(problem, candidates, losses)
        position = _best_position(problem, candidates, history)

        if monitor.plateau:
            reason = "plateau"
        elif getattr(optimizer, "search_space_exhausted_", False):
            reason = "space_exhausted"
        elif monitor.generation < self.generations:
            reason = "callback"
        else:
            reason = "completed"
        return SearchOutcome(candidates[position], history, reason, optimizer)

    def _callback_list(self) -> list[Any]:
        """Return the callbacks as a list, refusing objects of other types."""
        given = self.callbacks
        callbacks = list(given) if isinstance(given, (list, tuple)) else [given]
        if given is None:
            return []
        for callback in callbacks:
            if not isinstance(callback, BaseCallback):
                raise TypeError(
                    "callbacks must be objects of sklearn_genetic.callbacks, such as "
                    f"ConsecutiveStopping(...), got {callback!r}."
                )
        return callbacks

    def _library_options(self) -> dict[str, Any]:
        """Validate the settings and merge them with ``ga_options``."""
        _check_count("population_size", self.population_size, 2)
        _check_count("generations", self.generations, 1)
        _check_count("patience", self.patience, 1)
        _check_count("tournament_size", self.tournament_size, 1)
        if not (np.isfinite(self.min_delta) and self.min_delta >= 0):
            raise ValueError(f"min_delta must be a non-negative number, got {self.min_delta!r}.")
        options = {name: getattr(self, name) for name in _SET_IN_STRATEGY}
        extra = {} if self.ga_options is None else self.ga_options
        if not isinstance(extra, dict):
            raise TypeError(f"ga_options must be a dictionary, got {self.ga_options!r}.")
        accepted = list(inspect.signature(GASearchCV.__init__).parameters)[1:]
        for name, value in extra.items():
            schedule = name in ("crossover_probability", "mutation_probability") and isinstance(
                value, BaseAdapter
            )
            if not schedule:
                _refuse_reserved(name, accepted)
            options[name] = value
        _check_probabilities(options["crossover_probability"], options["mutation_probability"])
        return options


def _refuse_reserved(name: str, accepted: list[str]) -> None:
    """Raise an explanatory error for options that ``ga_options`` cannot contain."""
    if name in _SET_IN_TUNER:
        hint = f"set {_SET_IN_TUNER[name]!r} in the Tuner instead"
    elif name in _SET_IN_STRATEGY:
        hint = f"set {name!r} directly in GeneticSearch instead"
    elif name in _SELECTION_RULE or str(name).startswith("final_selection"):
        hint = "the selection rule is defined by 'criterion' in the Tuner"
    elif name in _NOT_SUPPORTED:
        hint = "this option is controlled by the package"
    elif name not in accepted:
        close = difflib.get_close_matches(str(name), accepted, n=1)
        hint = "sklearn-genetic-opt has no such option"
        hint += f". Did you mean {close[0]!r}?" if close else ""
    else:
        return
    raise ValueError(f"{name!r} cannot be used in ga_options: {hint}".rstrip(".") + ".")


def _check_probabilities(crossover: Any, mutation: Any) -> None:
    """Refuse impossible probabilities; schedules are verified by the library."""
    numbers = {"crossover_probability": crossover, "mutation_probability": mutation}
    numbers = {name: value for name, value in numbers.items() if not isinstance(value, BaseAdapter)}
    for name, value in numbers.items():
        valid = isinstance(value, (int, float, np.number)) and not isinstance(value, bool)
        if not (valid and 0 <= value <= 1):
            raise ValueError(f"{name} must be a number from 0 to 1 or a schedule, got {value!r}.")
    if len(numbers) == 2 and crossover + mutation > 1:
        raise ValueError(
            "The sum of crossover_probability and mutation_probability must be at most 1, got "
            f"{crossover} + {mutation}."
        )


def possible_combinations(space: ResolvedSpace) -> int | None:
    """Count the combinations of a space made of lists.

    Parameters
    ----------
    space : ResolvedSpace
        Search space, compatible with :class:`RandomSearch`.

    Returns
    -------
    int or None
        Number of combinations; ``None`` if the space contains intervals.

    Examples
    --------
    >>> from auto_datafusion.search import possible_combinations
    >>> from auto_datafusion.spaces import Choice, ResolvedSpace
    >>> possible_combinations(ResolvedSpace({"C": Choice((1, 5)), "gamma": Choice((0.1, 1, 2))}, {}))
    6
    """
    options = space.convert("to_scipy", "RandomSearch").values()
    if not all(isinstance(values, list) for values in options):
        return None
    return math.prod(map(len, options))


def _grid_candidates(problem: SearchProblem) -> list[dict[str, Any]]:
    """List the combinations of the grid, without those that define the same model."""
    fixed = problem.model.get_params(deep=False)
    candidates, known = [], set()
    for params in ParameterGrid(_as_grid(problem.space.convert("to_list", "GridSearch"))):
        inactive = problem.model._inactive_parameters({**fixed, **params})
        active = tuple((name, repr(params[name])) for name in params if name not in inactive)
        if active not in known:
            known.add(active)
            candidates.append(_to_python(params))
    return candidates


def evaluate_candidates(
    problem: SearchProblem, candidates: Sequence[dict[str, Any]]
) -> np.ndarray:
    """Cross-validate a list of candidates.

    Parameters
    ----------
    problem : SearchProblem
        Data, folds and criterion.
    candidates : sequence of dict
        Hyperparameters of each candidate.

    Returns
    -------
    numpy.ndarray of shape (n_candidates, n_folds)
        Sum of the losses of the held-out samples; ``NaN`` where the candidate failed.

    Notes
    -----
    Threads are used instead of processes, because the solvers of the models release the
    interpreter lock and the data need not be copied.

    Examples
    --------
    This function is called by the strategies, which build the list of candidates.
    """
    losses = np.empty((len(candidates), len(problem.folds)))
    parallel = joblib.Parallel(n_jobs=problem.n_jobs, backend="threading")
    for start in range(0, len(candidates), _BATCH):
        batch = candidates[start : start + _BATCH]
        flat = parallel(
            joblib.delayed(_fold_loss)(problem, params, train, test)
            for params in batch
            for train, test in problem.folds
        )
        stop = start + len(batch)
        losses[start:stop] = np.reshape(flat, (len(batch), -1))
        for position in range(start, stop):
            _report_candidate(problem, candidates[position], losses[position])
        totals = losses[:stop].sum(axis=1)
        best = np.nanmin(totals) if np.isfinite(totals).any() else np.nan
        problem.reporter.info(
            f"  {stop}/{len(candidates)}  best {_format_score(problem, best)}  "
            f"elapsed {problem.reporter.elapsed}"
        )
    return losses


def held_out_predictions(
    model: Any, X: np.ndarray, y: np.ndarray, folds: Folds, n_jobs: int | None = 1
) -> np.ndarray:
    """Predict each sample with the model fitted without its fold.

    Parameters
    ----------
    model : estimator
        Model with its hyperparameters set. It is cloned for each fold.
    X : numpy.ndarray of shape (n_samples, n_features)
        Features.
    y : numpy.ndarray of shape (n_samples,)
        Target.
    folds : list of tuple of numpy.ndarray
        Training and held-out positions.
    n_jobs : int or None, default=1
        Number of threads.

    Returns
    -------
    numpy.ndarray of shape (n_samples,)
        Held-out predictions in the original order of the samples.

    Examples
    --------
    >>> import numpy as np
    >>> from auto_datafusion import PLSRegressor
    >>> from auto_datafusion.search import held_out_predictions
    >>> X = np.arange(6.0)[:, None]
    >>> folds = [(np.array([0, 2, 3, 5]), np.array([1, 4])), (np.array([1, 4]), np.array([0, 2, 3, 5]))]
    >>> held_out_predictions(PLSRegressor(1), X, X.ravel(), folds).round(6).tolist()
    [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    """
    parallel = joblib.Parallel(n_jobs=n_jobs, backend="threading")
    parts = parallel(
        joblib.delayed(_predict_fold)(model, X, y, train, test) for train, test in folds
    )
    predictions = np.empty(y.size)
    for (_, test), part in zip(folds, parts, strict=True):
        predictions[test] = part
    return predictions


def _predict_fold(
    model: Any, X: np.ndarray, y: np.ndarray, train: np.ndarray, test: np.ndarray
) -> np.ndarray:
    """Fit on the training positions and predict the held-out ones."""
    return clone(model).fit(X[train], y[train]).predict(X[test])


def _fold_loss(
    problem: SearchProblem, params: dict[str, Any], train: np.ndarray, test: np.ndarray
) -> float:
    """Return the sum of the losses of one fold, or NaN when the candidate fails."""
    try:
        candidate = clone(problem.model).set_params(**params)
        predicted = _predict_fold(candidate, problem.X, problem.y, train, test)
    except Exception:
        return np.nan
    total = float(np.sum(problem.criterion.sample_loss(problem.y[test], predicted)))
    return total if np.isfinite(total) else np.nan


def _evaluate_nested(
    problem: SearchProblem, name: str, candidates: Sequence[dict[str, Any]]
) -> np.ndarray:
    """Evaluate nested candidates with a single fit per fold at the largest value."""
    values = [params[name] for params in candidates]
    columns = np.asarray(values) - 1
    losses = np.empty((len(candidates), len(problem.folds)))
    for k, (train, test) in enumerate(problem.folds):
        model = clone(problem.model).set_params(**{name: max(values)})
        model.fit(problem.X[train], problem.y[train])
        predicted = model.predict_components(problem.X[test])[:, columns]
        losses[:, k] = problem.criterion.sample_loss(problem.y[test][:, None], predicted).sum(axis=0)
    if not np.isfinite(losses).all():
        raise ValueError("Non-finite predictions.")
    for params, row in zip(candidates, losses, strict=True):
        _report_candidate(problem, params, row)
    return losses


def _build_history(
    problem: SearchProblem, candidates: Sequence[dict[str, Any]], losses: np.ndarray
) -> pd.DataFrame:
    """Create the table of candidates from the sums of losses."""
    finalize = problem.criterion.finalize
    sizes = np.array([test.size for _, test in problem.folds])
    names = list(problem.space.dimensions)  # In the order declared by the model.
    # Object columns keep values such as None and integers as they are.
    table = pd.DataFrame(
        {name: pd.Series([params[name] for params in candidates], dtype=object) for name in names}
    )
    for name in names:
        kinds = {type(value) for value in table[name]}
        if kinds <= {int} or kinds <= {float}:
            table[name] = table[name].astype(kinds.pop())
    table[problem.criterion.name] = finalize(losses.sum(axis=1) / problem.y.size)
    table["fold_sd"] = np.std(finalize(losses / sizes), axis=1, ddof=1)
    table.index = pd.RangeIndex(1, len(table) + 1, name="candidate")
    return table.reset_index(drop=False)


def _best_position(
    problem: SearchProblem, candidates: Sequence[dict[str, Any]], history: pd.DataFrame
) -> int:
    """Return the position of the smallest criterion, reporting discarded candidates."""
    scores = history[problem.criterion.name].to_numpy()
    failed = np.flatnonzero(np.isnan(scores))
    if failed.size:
        cause = _failure_cause(problem, candidates[failed[0]])
        if failed.size == scores.size:
            raise _all_failed(scores.size, cause) from cause
        detail = "unknown cause" if cause is None else f"{type(cause).__name__}: {cause}"
        problem.reporter.warn(
            f"{failed.size} of {scores.size} candidates failed and were discarded. First failure: "
            f"{format_params(candidates[failed[0]])} ({detail})"
        )
    return int(np.nanargmin(scores))


def _failure_cause(problem: SearchProblem, params: dict[str, Any]) -> Exception | None:
    """Fit a failed candidate again to obtain its error."""
    for train, test in problem.folds:
        try:
            candidate = clone(problem.model).set_params(**params)
            predicted = _predict_fold(candidate, problem.X, problem.y, train, test)
        except Exception as error:
            return error
        if not np.isfinite(predicted).all():
            return ValueError("the predictions are not finite")
    return None


def _all_failed(count: int | None, cause: Exception | None) -> ValueError:
    """Create the error raised when no candidate is valid."""
    detail = "" if cause is None else f" First failure: {type(cause).__name__}: {cause}"
    number = "" if count is None else f"{count} "
    return ValueError(f"All {number}candidates failed, so no model could be selected.{detail}")


class _FoldScorer:
    """Scorer whose average over folds is the negative mean loss of all samples.

    The library averages the score of the folds without weights. Multiplying the sum of losses of
    each fold by ``K / n`` makes this average equal to the pooled value.
    """

    def __init__(self, problem: SearchProblem):
        self.completed = 0
        self._problem = problem
        self._partial: dict[Any, list[float]] = {}
        self._lock = threading.Lock()

    def __call__(self, model: Any, X: np.ndarray, y: np.ndarray) -> float:
        """Score one fold."""
        problem = self._problem
        total = float(np.sum(problem.criterion.sample_loss(np.asarray(y), model.predict(X))))
        n_folds = len(problem.folds)
        params = {name: getattr(model, name) for name in problem.space.dimensions}
        with self._lock:
            parts = self._partial.setdefault(repr(params), [])
            parts.append(total)
            if len(parts) == n_folds:
                del self._partial[repr(params)]
                self.completed += 1
                _report_candidate(problem, params, np.asarray(parts))
        return -total * n_folds / problem.y.size if np.isfinite(total) else np.nan


class _GenerationMonitor(BaseCallback):
    """Report each generation and stop the search on a plateau."""

    def __init__(self, problem: SearchProblem, strategy: GeneticSearch):
        self.problem = problem
        self.strategy = strategy
        self.tolerance = strategy.min_delta * float(np.std(problem.y, ddof=1))
        self.generation = -1
        self.reference = np.inf
        self.stagnant = 0
        self.plateau = False

    def on_step(self, record: Any = None, logbook: Any = None, estimator: Any = None) -> bool:
        """Compare the best criterion with the last relevant improvement."""
        problem = self.problem
        self.generation += 1
        loss = -float(record["fitness_best"])
        current = float(problem.criterion.finalize(loss)) if np.isfinite(loss) else np.inf
        problem.reporter.info(
            f"  generation {self.generation}/{self.strategy.generations}  best "
            f"{_format_score(problem, loss * problem.y.size)}  elapsed {problem.reporter.elapsed}"
        )
        if not np.isfinite(current):
            return False
        # Small successive gains accumulate, since the reference only moves on relevant ones.
        if self.reference - current > self.tolerance:
            self.reference = current
            self.stagnant = 0
        else:
            self.stagnant += 1
        self.plateau = self.strategy.early_stopping and self.stagnant >= self.strategy.patience
        return self.plateau


@contextlib.contextmanager
def preserved_random_state() -> Iterator[None]:
    """Restore the global random generators at the end of the context.

    The genetic library reseeds them and some estimators of scikit-learn draw numbers from them.
    Without this protection, a search would silently affect the rest of the program of the user.
    """
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


@contextlib.contextmanager
def _propagated_interruption() -> Iterator[None]:
    """Make Ctrl+C end the program flow although the genetic library ignores it.

    The library catches ``KeyboardInterrupt`` and returns the best candidate found so far. The
    signal is therefore recorded, and the exception is raised again afterwards. Signals can only be
    handled by the main thread.
    """
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    interrupted = []
    previous = signal.getsignal(signal.SIGINT)

    def handler(number: int, frame: Any) -> None:
        interrupted.append(True)
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, handler)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, signal.SIG_DFL if previous is None else previous)
        if interrupted:
            raise KeyboardInterrupt


def _report_candidate(problem: SearchProblem, params: dict[str, Any], losses: np.ndarray) -> None:
    """Write one candidate at the highest verbosity."""
    if problem.reporter.verbose >= 2:
        score = _format_score(problem, float(np.sum(losses)))
        problem.reporter.info(f"    {format_params(params)} -> {score}", level=2)


def _format_score(problem: SearchProblem, total: float) -> str:
    """Write the criterion that corresponds to a sum of losses."""
    if not np.isfinite(total):
        return f"{problem.criterion.label} not available"
    return f"{problem.criterion.label} {problem.criterion.finalize(total / problem.y.size):.4g}"


def _describe_list(strategy: SearchStrategy, count: int, problem: SearchProblem) -> str:
    """Describe strategies whose number of candidates is known."""
    n_folds = len(problem.folds)
    return (
        f"{type(strategy).__name__}: {count} candidates x {n_folds} folds = {count * n_folds} "
        f"fits | criterion: {problem.criterion.name}"
    )


def _as_grid(values: dict[str, list[Any]]) -> dict[str, list[Any]]:
    """Remove repeated options, keeping the order. The number 1 and the fraction 1.0 are different."""
    grid = {}
    for name, options in values.items():
        unique: list[Any] = []
        for option in options:
            if not any(option is other or same_value(name, option, other) for other in unique):
                unique.append(option)
        grid[name] = unique
    return grid


def _to_python(params: dict[str, Any]) -> dict[str, Any]:
    """Convert NumPy scalars to Python objects, which are easier to read and to store."""
    return {
        name: value.item() if isinstance(value, np.generic) else value
        for name, value in params.items()
    }


def _check_count(name: str, value: Any, low: int) -> None:
    """Refuse values that are not integers from ``low`` on."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < low:
        raise ValueError(f"{name} must be an integer of at least {low}, got {value!r}.")
