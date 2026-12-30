"""Sequence of work shared by the three levels of fusion.

Purpose
-------
:class:`BaseFusion` implements once everything that low-, mid- and high-level fusion have in common:
verification of the arguments, folds, individual models, combinations, figures of merit and
messages. The levels differ only in **what each source delivers** to the fused matrix.

The four parts of a fusion
--------------------------
::

    X (dictionary) --> [1] preprocessing of each source        preprocessing
                   --> [2] what each source delivers           variables | scores | predictions
                   --> [3] preprocessing of the fused matrix   fused_preprocessing, fused_per_source
                   --> [4] final model                         model

Position in the architecture
----------------------------
Parts 1 to 3 are given to the final model as its preprocessing step. Whatever fits the model again,
such as cross-validation, also fits them again, only with the training samples. The optimization is
carried out by :class:`~auto_datafusion.tuning.Tuner` and the results are those of
:func:`~auto_datafusion.results.fit_report`.

What ``run`` does
-----------------
1. Verifies everything that can be verified. If there are mistakes, no model is trained.
2. Reports the amount of work.
3. Creates the folds once. All sources and combinations use the same ones.
4. Optimizes and trains the model of each source, once.
5. Trains each combination, reusing the outcome of the previous step.
6. Gathers everything in a :class:`~auto_datafusion.fusion.results.FusionResult`.

A combination that fails is registered in ``failures``, a warning is issued and the others continue.
Ctrl+C always interrupts the whole work.

Adding another way of fusing
----------------------------
Create a subclass that defines ``level``, the constructor and the methods ``_check_arguments``,
``_source_candidates``, ``_rehearse`` and ``_fit``. The simplest example is
:class:`~auto_datafusion.fusion.low.LowLevelFusion`.

Examples
--------
>>> from auto_datafusion import HighLevelFusion, LowLevelFusion, MidLevelFusion
>>> from auto_datafusion.fusion.base import BaseFusion
>>> all(issubclass(each, BaseFusion) for each in (LowLevelFusion, MidLevelFusion, HighLevelFusion))
True
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import inspect
import time
import warnings
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Any, ClassVar

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone

from .._logging import Reporter, format_params
from .._steps import (
    autoscales,
    describe_path,
    explain_crossed_steps,
    explain_undone_scaling,
    find_notes,
    group_by_text,
    scaling_undone_afterwards,
)
from .._validation import check_ddof, located
from ..models.base import Regressor, as_models, describe_model, name_of, reported_parameters
from ..preprocessing import AutoScaler, FrobeniusScaler, PreprocessingChain, as_steps, describe_value
from ..results import (
    ModelResult,
    Training,
    chain_text,
    library_versions,
    rehearse,
    sample_labels,
    summarize,
    target_name,
    train,
)
from ..search import preserved_random_state
from ..tasks import REGRESSION, get_task_profile, make_folds, resolve_seed
from ..tuning import Tuner
from ._checks import (
    Problems,
    check_calibration,
    check_combinations,
    check_model,
    check_steps,
    check_test,
    clean_message,
    distribute,
    label_of,
)
from ._optimization import Entry, FixedFolds, Settings, SharedTuner
from ._run import FAILURE_COLUMNS, Run
from ._stages import FitMemory, SourceStage, apply_per_source
from .extractors import label_of_model
from .model import FusedModel
from .results import FusionResult

__all__ = ["BaseFusion"]

_MANY_COMBINATIONS = 100
# Label of the matrix that the final model receives, in the messages about the steps.
_FUSED_MATRIX = "fused matrix"
# Errors that describe a mistake of the user; any other type reveals a defect of the package.
_MISTAKES = (ValueError, TypeError, NotImplementedError)


class BaseFusion(BaseEstimator):
    """Abstract base of the data fusion classes.

    Attributes
    ----------
    level : str
        Level of the fusion: ``"low"``, ``"mid"`` or ``"high"``.

    Examples
    --------
    >>> from auto_datafusion import MidLevelFusion
    >>> MidLevelFusion.level
    'mid'
    """

    level: ClassVar[str] = ""

    # Whether the size of the fused matrix is known only when the sources have been trained.
    _late_size: ClassVar[bool] = False
    # Arguments that receive models, and the one with those of the sources, if there is any.
    _model_arguments: ClassVar[tuple[str, ...]] = ("model",)
    _source_argument: ClassVar[str | None] = None
    # When the steps of each source, and those of the fused matrix, are executed.
    _source_moment: ClassVar[str] = ""
    _fused_moment: ClassVar[str] = "before the final model"

    def __getattr__(self, name: str) -> Any:
        """Explain how a fusion is executed to those who look for the methods of a model.

        Python calls this method only for names that do not exist.
        """
        text = f"{type(self).__name__!r} object has no attribute {name!r}"
        if name in ("fit", "fit_predict", "predict", "score"):
            text += (
                ". A fusion is executed by result = fusion.run(X_cal, y_cal), and new samples are "
                "predicted by result.predict(X_new)"
            )
        raise AttributeError(text)

    def _store(self, **arguments: Any) -> None:
        """Store the arguments, giving each object its own copies of the default ones.

        Without the copies, all fusions created with the default values would share the same tuner
        and the same models, and a change in one of them would affect the others.
        """
        parameters = inspect.signature(type(self).__init__).parameters
        for name, value in arguments.items():
            is_default = value is parameters[name].default and hasattr(value, "get_params")
            setattr(self, name, clone(value) if is_default else value)

    # ------------------------------------------------------------------- parts defined by a level
    def _converted(self, argument: str) -> Any:
        """Return an argument that receives models, with each one converted to a Regressor."""
        return as_models(getattr(self, argument))

    def _check_arguments(self, problems: Problems) -> None:
        """Verify the arguments that exist only in this level."""

    def _prepare_folds(self, target: np.ndarray, seed: int, problems: Problems) -> None:
        """Create the folds that belong only to some models of this level."""

    def _source_candidates(
        self, names: Sequence[str], steps: dict[str, list[Any]], fused: list[Any], problems: Problems
    ) -> dict[str, list[Regressor]]:
        """Return the candidate models of each source, with all their preprocessing steps."""
        raise NotImplementedError

    def _model_groups(self, candidates: dict[str, list[Regressor]]) -> dict[str, list[Regressor]]:
        """Return the models of the fusion by the text of the argument that contains them."""
        raise NotImplementedError

    def _check_groups(self, candidates: dict[str, list[Regressor]], shared: SharedTuner) -> None:
        """Verify rules that involve several models of the sources."""

    def _rehearse(self, combination: tuple[str, ...], run: Run) -> int:
        """Verify a combination without training any model.

        The number of columns that reach the estimator of the final model is returned.
        """
        raise NotImplementedError

    def _simulated_width(self, name: str, run: Run) -> int:
        """Return the number of columns of a source in the matrix used to examine the fused steps."""
        return 1

    def _fit(self, combination: tuple[str, ...], run: Run) -> tuple[Training, FusedModel]:
        """Train the final model of a combination."""
        raise NotImplementedError

    def _extras(self, run: Run, fusions: dict[tuple[str, ...], ModelResult]) -> dict[str, Any]:
        """Return the attributes of the result that exist only in this level."""
        return {}

    # ------------------------------------------------------------------------------- execution
    def run(
        self, X_cal: Any, y_cal: Any, X_test: Any = None, y_test: Any = None, ddof: int = 1
    ) -> FusionResult:
        """Evaluate every source and every combination.

        Parameters
        ----------
        X_cal : dict of str to array-like of shape (n_samples, n_features)
            Calibration data: one matrix per source, before preprocessing, e.g.
            ``{"xrf": X1, "nir": X2}``. At least 2 sources are required. Row *i* must be the same
            sample in all of them. Names must not contain ``+`` or ``:``.
        y_cal : array-like of shape (n_samples,)
            Calibration target. The name of a Series, or of the only column of a DataFrame, identifies
            the target in all tables of the result, e.g. ``pd.Series(values, name="clay")``.
        X_test : dict of str to array-like, optional
            Test data, with the same sources and variables. Without them, there are no figures of
            merit of the set ``pred``.
        y_test : array-like of shape (n_test,), optional
            Test target. Without it, the predictions of the test set are provided, but not their
            figures of merit.
        ddof : {1, 0}, default=1
            Delta degrees of freedom of the standard deviation used by the RPD.

        Returns
        -------
        FusionResult
            Figures of merit, predictions and models of all sources and combinations.

        Raises
        ------
        ValueError or TypeError
            If data or settings are invalid. **No model has been trained at this point**, and
            independent mistakes are listed together. Also if no combination could be fitted.

        Notes
        -----
        The data and the objects given by the user are never modified, and the same fusion object
        may be used with other data. The test set never influences any choice.
        """
        # The object keeps the models as the user gave them, which scikit-learn requires. The execution
        # uses a copy of the object, in which each one is a Regressor.
        ready = copy.copy(self)
        for name in self._model_arguments:
            setattr(ready, name, self._converted(name))
        arguments = {name: describe_value(value) for name, value in self.get_params(deep=False).items()}
        return ready._execute(X_cal, y_cal, X_test, y_test, ddof, arguments)

    def _execute(
        self, X_cal: Any, y_cal: Any, X_test: Any, y_test: Any, ddof: Any, arguments: dict[str, str]
    ) -> FusionResult:
        """Verify everything, train the sources and the combinations, and gather the results.

        ``arguments`` describes what the user gave to the constructor.
        """
        started = time.perf_counter()
        # The context below restores the global generators. A seed drawn within it would be the same
        # in all executions.
        drawn = resolve_seed(None) if self.random_state is None else self.random_state
        with Reporter(0, "").collected_warnings(), preserved_random_state():
            run = self._prepare(X_cal, y_cal, X_test, y_test, ddof, drawn)
            try:
                self._train_sources(run)
                if self._late_size:
                    self._announce_limits(self._final_entries(run), run)
                fusions = self._train_combinations(run)
                extras = self._extras(run, fusions)
            finally:
                run.memory.close()
            seconds = time.perf_counter() - started
            result = FusionResult(
                sources=run.sources,
                fusions=fusions,
                metadata=self._describe(run, seconds, arguments),
                failures=pd.DataFrame(run.failures, columns=FAILURE_COLUMNS),
                **extras,
            )
            if run.failures:
                run.reporter.warn(run.failure_notice())
            best = result.ranking[result.ranking["kind"] == "fusion"].iloc[0]
            run.reporter.info(
                f"Best fusion: {best['combination']} | {run.criterion.label} "
                f"{self._score(result.best, run):.4g} | done in {run.reporter.elapsed}"
            )
        return result

    def _prepare(
        self, X_cal: Any, y_cal: Any, X_test: Any, y_test: Any, ddof: Any, random_state: Any
    ) -> Run:
        """Verify arguments and data, in this order, without training any model.

        ``random_state`` is the seed given by the user or, in its absence, the one that was drawn.
        """
        problems = Problems("No model was trained.")
        owner = type(self).__name__
        reporter, seed, shared = Reporter(0, owner), 0, SharedTuner(self.tuner)
        fused: list[Any] = []
        per_source = True
        with problems.isolated(), problems.record():
            reporter = Reporter(self.verbose, owner)
        with problems.record():
            seed = resolve_seed(random_state)
        with problems.record():
            _check_n_jobs(self.n_jobs)
        with problems.isolated(), problems.record():
            check_ddof(ddof)
        with problems.record():
            default = inspect.signature(type(self).__init__).parameters["model"].default
            self._check_final_model(default)
        with problems.record():
            fused = check_steps(self.fused_preprocessing, "fused_preprocessing")
        with problems.isolated(), problems.record():
            per_source = _check_per_source(self.fused_per_source)
        shared.check(owner, problems)
        before = len(problems)
        with problems.isolated():
            self._check_arguments(problems)
        flawed = len(problems) > before

        data = None
        with problems.record():
            data = check_calibration(X_cal, y_cal, problems)
        if data is None:
            problems.stop()
        layout, blocks, target = data
        names = layout.names
        combinations: list[tuple[str, ...]] = []
        with problems.isolated(), problems.record():
            combinations = check_combinations(self.combinations, names)
        steps = self._source_steps(names, problems)
        test_blocks = reference = None
        if len(blocks) == len(names):
            before = len(problems)
            with problems.isolated(), problems.record():
                test_blocks, reference = check_test(layout, X_test, y_test, problems)
            if len(problems) > before:
                test_blocks = reference = None
        folds: Any = []
        if target is not None:
            with problems.record():
                folds = make_folds(self.cv, target[:, None], target, REGRESSION, seed)
            self._prepare_folds(target, seed, problems)
        before = len(problems)
        with problems.isolated():
            candidates = self._source_candidates(names, steps, fused, problems)
        flawed = flawed or len(problems) > before
        if problems.blocking:
            problems.stop()  # The following verifications need what has been refused.

        groups = self._model_groups(candidates)
        shared.check_space(groups, problems)
        if not flawed:  # Rules that involve all models of the sources.
            shared.check_strategy(groups, problems)
        if problems.blocking:
            problems.stop()
        if not flawed:
            with problems.record():
                self._check_groups(candidates, shared)

        profile = get_task_profile(self.model)
        run = Run(
            reporter=reporter,
            shared=shared,
            final=self.model,
            fused_steps=fused,
            layout=layout,
            blocks=blocks,
            target=target,
            labels=sample_labels(_first_table(X_cal), y_cal, target.size),
            test_blocks=test_blocks,
            test_labels=[] if test_blocks is None else sample_labels(
                _first_table(X_test), y_test, next(iter(test_blocks.values())).shape[0]
            ),
            reference=reference,
            combinations=combinations,
            source_steps=steps,
            settings=Settings(folds, seed, self.n_jobs, self.verbose),
            profile=profile,
            criterion=profile.get_criterion(shared.criterion),
            ddof=ddof,
            memory=FitMemory(),
            per_source=per_source,
            level=self.level,
            target_name=target_name(y_cal),
            candidates=candidates,
        )
        self._rehearse_all(run, problems)
        problems.stop()
        self._announce(run, groups)
        return run

    def _check_final_model(self, default: Any) -> None:
        """Verify the final model, which has no preprocessing of its own."""
        if isinstance(self.model, (list, tuple, Mapping)):
            raise TypeError(
                "model accepts a single model, used as the final model of all combinations, got "
                f"{name_of(self.model)}. To compare final models, run one fusion for each."
            )
        check_model(self.model, "model", default)
        if as_steps(self.model.preprocessing):
            name = name_of(self.model)
            raise ValueError(
                f"The final model cannot have preprocessing steps of its own ({name} received "
                f"{self.model.preprocessing!r}). Use {type(self).__name__}(model={name}(), "
                "fused_preprocessing=...), whose steps are applied to the fused matrix."
            )

    def _source_steps(self, names: Sequence[str], problems: Problems) -> dict[str, list[Any]]:
        """Return the preprocessing steps of each source."""
        given = distribute(self.preprocessing, names, "preprocessing", False, problems)
        separate = isinstance(self.preprocessing, Mapping)
        steps: dict[str, list[Any]] = {name: [] for name in names}
        for name, value in given.items():
            with problems.record():
                steps[name] = check_steps(
                    value, f"preprocessing[{name!r}]" if separate else "preprocessing"
                )
        return steps

    def _rehearse_all(self, run: Run, problems: Problems) -> None:
        """Verify each model that is going to be trained, discarding temporary warnings.

        The same warnings are issued later, when the models are actually trained. A mistake common to
        several sources or combinations is reported only once.
        """
        folds = FixedFolds(run.settings.folds)
        repeated: dict[tuple[str, str], list[tuple[str, Exception]]] = {}
        failed: list[tuple[tuple[str, ...], Exception]] = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for name, models in run.candidates.items():
                data = run.layout.as_given(name, run.blocks[name])
                for model in models:
                    try:
                        estimator = run.shared.assign(model, run.settings, run.layout.widths[name])
                        chain = rehearse(estimator, data, run.target, folds, run.settings.random_state)
                        if run.test_blocks is not None and chain is not None:
                            with located("X_test"):
                                chain.transform(run.test_blocks[name])
                        if chain is not None:
                            run.entries.append((name, model, chain.n_features_out_))
                    except _MISTAKES as error:
                        key = (label_of_model(model), clean_message(error))
                        repeated.setdefault(key, []).append((name, error))
            for (owner, _), cases in repeated.items():
                names = list(dict.fromkeys(name for name, _ in cases))
                text = f"source{'s' * (len(names) > 1)} {', '.join(map(repr, names))}, {owner}"
                problems.add(_rephrased(cases[0][1], text))
            if name_of(run.final) in {owner for owner, _ in repeated}:
                return  # The combinations would only repeat the mistakes of the same model.
            for combination in run.combinations:
                if not all(run.candidates.get(name) for name in combination):
                    continue  # The model of one of the sources has already been refused.
                try:
                    n_columns = self._rehearse(combination, run)
                    if not self._late_size:
                        run.entries.append((label_of(combination), run.final, n_columns))
                except _MISTAKES as error:
                    if clean_message(error) not in {message for _, message in repeated}:
                        failed.append((combination, error))
        if failed:
            combination, error = failed[0]
            others = f" (and {len(failed) - 1} more)" if len(failed) > 1 else ""
            problems.add(_rephrased(error, f"combination {label_of(combination)}{others}"))

    def _announce(self, run: Run, groups: dict[str, list[Regressor]]) -> None:
        """Report the amount of work and what is not going to be used."""
        tested = f" and {len(run.test_labels)} test" if run.test_labels else ""
        run.reporter.info(
            f"{len(run.blocks)} sources | {run.target.size} calibration{tested} samples | "
            f"{len(run.settings.folds)} folds | seed {run.settings.random_state}"
        )
        run.reporter.info("All checks passed")
        first, second = self._count_optimizations(run)
        run.reporter.info(
            f"{len(run.combinations)} combination{'s' * (len(run.combinations) > 1)} | "
            f"optimizations: {first} (sources) + {second} (combinations) = {first + second}"
        )
        about_steps = self._announce_steps(run)
        messages, notices = run.shared.notices(groups)
        for message in messages:
            run.reporter.info(message)
        self._announce_limits(run.entries, run)
        if len(run.combinations) > _MANY_COMBINATIONS:
            notices.append(
                f"{len(run.combinations)} combinations are going to be evaluated. To reduce the "
                "time, list only those of interest in the argument 'combinations'."
            )
        for notice in [*notices, *about_steps]:
            run.reporter.warn(notice)

    # ------------------------------------------------------------------------- preprocessing steps
    def _announce_steps(self, run: Run) -> list[str]:
        """List the steps of all moments, with notes about them, and return the warnings."""
        final = run.shared.effective(run.final).set_params(preprocessing=run.fused_steps or None)
        models = {
            name: [run.shared.effective(model) for model in group]
            for name, group in run.candidates.items()
        }
        warnings_, explained = self._explain_steps(run, models, final)
        warnings_ += _explain_shared_scale(run, final)
        if not run.reporter.verbose:
            return warnings_
        lines = ["Preprocessing, in order of execution", f"  1. Each source, {self._source_moment}"]
        lines += [f"     {line}" for line in group_by_text(self._source_paths(run, models))]
        lines.append(f"  2. {_FUSED_MATRIX.capitalize()}, {self._fused_moment}")
        origins = ["fused_preprocessing"] * len(run.fused_steps)
        lines.append(f"     {describe_path(run.fused_steps, final, origins, run.per_source)}")
        if notes := group_by_text(self._step_notes(run, models, final, explained)):
            lines += ["  Notes", *(f"     {note}" for note in notes)]
        for line in lines:
            run.reporter.info(line)
        return warnings_

    def _source_paths(
        self, run: Run, models: Mapping[str, Sequence[Regressor]]
    ) -> list[tuple[str, str]]:
        """Describe the steps of each source, with the argument in which each one was written."""
        found = []
        for name, group in models.items():
            shared = len(run.source_steps[name])
            for model in group:
                steps = as_steps(model.preprocessing)
                own = len(steps) - shared
                origins = ["preprocessing"] * shared + [str(self._source_argument)] * own
                found.append((name, describe_path(steps, model, origins)))
        return found

    def _explain_steps(
        self, run: Run, models: Mapping[str, Sequence[Regressor]], final: Regressor
    ) -> tuple[list[str], dict[tuple[str, int], set[int]]]:
        """Return the warnings about the steps, and which steps of each model they have explained."""
        found, explained = explain_crossed_steps(run.source_steps, models, str(self._source_argument))
        entries = [
            (name, number, model) for name, group in models.items() for number, model in enumerate(group)
        ]
        entries.append((_FUSED_MATRIX, 0, final))
        for name, number, model in entries:
            if autoscales(model):
                undone = scaling_undone_afterwards(as_steps(model.preprocessing))
                explained.setdefault((name, number), set()).update(undone)
        return found + explain_undone_scaling((name, model) for name, _, model in entries), explained

    def _step_notes(
        self,
        run: Run,
        models: Mapping[str, Sequence[Regressor]],
        final: Regressor,
        explained: Mapping[tuple[str, int], set[int]],
    ) -> list[tuple[str, str]]:
        """Describe the steps that have no effect, are undone or repeated, for each source and matrix.

        The matrix that the final model receives does not exist yet, because it requires trained models.
        It is replaced by random numbers whose columns have different means and deviations, so that no
        step seems useless by chance.
        """
        found = []
        for name, group in models.items():
            data = run.layout.as_given(name, run.blocks[name])
            for number, model in enumerate(group):
                steps = as_steps(model.preprocessing)
                done = explained.get((name, number), ())
                found += [(name, note) for note in find_notes(steps, data, run.target, model, explained=done)]
        names = list(models)
        sizes = [self._simulated_width(name, run) for name in names]
        columns = np.arange(1, sum(sizes) + 1)
        simulated = np.random.RandomState(0).normal(10 * columns, columns, (run.target.size, columns.size))
        notes = find_notes(
            run.fused_steps,
            simulated,
            run.target,
            final,
            explained=explained.get((_FUSED_MATRIX, 0), ()),
            arrange=lambda chosen: apply_per_source(chosen, names, sizes, run.per_source),
        )
        return found + [(_FUSED_MATRIX, note) for note in notes]

    # ------------------------------------------------------------------------------------- limits
    def _announce_limits(self, entries: list[Entry], run: Run) -> None:
        """Report the matrices that are too small for what is searched."""
        messages, notices = run.shared.limits(entries, run.settings)
        for message in messages:
            run.reporter.info(message)
        for notice in notices:
            run.reporter.warn(notice)

    def _final_entries(self, run: Run) -> list[Entry]:
        """Return the final model of each combination, once the sources have been trained."""
        found = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for combination in run.combinations:
                if not all(name in run.trainings for name in combination):
                    continue
                with contextlib.suppress(*_MISTAKES):  # The training explains the failure.
                    found.append((label_of(combination), run.final, self._rehearse(combination, run)))
        return found

    def _count_optimizations(self, run: Run) -> tuple[int, int]:
        """Count the searches for hyperparameters of the sources and of the combinations."""

        def is_tuned(model: Any) -> bool:
            """Tell whether the model is optimized."""
            return isinstance(run.shared.assign(model, run.settings), Tuner)

        sources = sum(is_tuned(model) for models in run.candidates.values() for model in models)
        return sources, len(run.combinations) * is_tuned(run.final)

    # ------------------------------------------------------------------------ individual models
    def _train_sources(self, run: Run) -> None:
        """Optimize and train the model of each source, selecting among several candidates."""
        for position, (name, models) in enumerate(run.candidates.items(), start=1):
            place = f"{position}/{len(run.candidates)} {name}"
            # The number of scores of an extractor may be selected in other folds than those of the fusion.
            own_folds = any(map(run.shared.uses_own_folds, models))
            outcomes: list[tuple[float, Training, ModelResult, dict[str, Any]]] = []
            for number, model in enumerate(models, start=1):
                try:
                    training, result = self._train_source(name, model, run)
                except Exception as error:
                    note = f"{name_of(model)}: " if len(models) > 1 else ""
                    run.fail((name,), "source", model, error, note)
                    run.causes[name] = error
                    continue
                row = {
                    "target": run.target_name or "",
                    "source": name,
                    "candidate": number,
                    "model": name_of(model),
                    "hyperparameters": format_params(reported_parameters(training.model)),
                    "preprocessing": chain_text(result.metadata["preprocessing"]),
                    "selected": False,
                    "best_params": result.best_params,
                    "result": result,
                }
                run.selection.append(row)
                outcomes.append((self._score(result, run), training, result, row))
                if own_folds:
                    run.reporter.info(f"Extractor {place}: {self._summary_of_extractor(training, result, run)}")
                else:
                    run.reporter.info(f"Source {place}: {self._summary(training, result, run)}")
            if outcomes:
                _, run.trainings[name], run.chosen[name], row = min(outcomes, key=lambda outcome: outcome[0])
                row["selected"] = True
                if len(models) > 1:
                    run.reporter.info(f"Selected for {name}: {row['model']}")
            if outcomes and own_folds:
                self._evaluate_again(name, place, run)
            elif outcomes:
                run.sources[name] = run.chosen[name]

    def _train_source(
        self, name: str, model: Regressor, run: Run, chosen: Training | None = None
    ) -> tuple[Training, ModelResult]:
        """Optimize, train and evaluate a model with the data of one source.

        ``chosen`` is a model that has already been optimized in other folds. It is only evaluated again, in
        those of the fusion.
        """
        started = time.perf_counter()
        data = run.layout.as_given(name, run.blocks[name])
        test = None
        if run.test_blocks is not None:
            test = run.layout.as_given(name, run.test_blocks[name])
        if chosen is None:
            training = self._train(run.shared.assign(model, run.settings, run.layout.widths[name]), data, run)
        else:
            again = self._train(clone(chosen.model), data, run)
            training = dataclasses.replace(chosen, held_out=again.held_out, folds=again.folds)
        return training, self._report(
            training,
            training.model,
            data,
            test,
            run,
            started,
            combination=[name],
            preprocessing=training.model.preprocessing_.descriptions,
        )

    def _evaluate_again(self, name: str, place: str, run: Run) -> None:
        """Measure the error of an extractor chosen in its own folds in those of the fusion.

        It is the same model. Without this, the source and the fusions would have been evaluated with different
        samples. A failure is registered, and does not prevent the fusions.
        """
        model, chosen = run.candidates[name][0], run.trainings[name]
        try:
            training, run.sources[name] = self._train_source(name, model, run, chosen)
        except Exception as error:
            run.fail((name,), "source", model, error, "in the folds of the fusion: ")
            return
        run.reporter.info(f"Source {place}: {self._summary(training, run.sources[name], run)}")

    # ----------------------------------------------------------------------------- combinations
    def _train_combinations(self, run: Run) -> dict[tuple[str, ...], ModelResult]:
        """Train all combinations; a failure does not prevent the others."""
        fusions: dict[tuple[str, ...], ModelResult] = {}
        last: Exception | None = None
        for position, combination in enumerate(run.combinations, start=1):
            started = time.perf_counter()
            try:
                training, fused = self._fit(combination, run)
                joined, test = run.joined(combination), run.joined_test(combination)
                result = self._report(
                    training, fused, joined, test, run, started, **self._identity(fused, joined)
                )
            except Exception as error:
                run.fail(combination, "combination", run.final, error)
                last = error
                continue
            fusions[combination] = result
            run.reporter.info(
                f"Combination {position}/{len(run.combinations)} {label_of(combination)}: "
                f"{self._summary(training, result, run)}"
            )
        if not fusions:
            raise ValueError(
                f"No combination could be fitted. The last error was: {clean_message(last)}"
            ) from last
        return fusions

    def _identity(self, fused: FusedModel, joined: pd.DataFrame) -> dict[str, Any]:
        """Return the keys of the metadata that exist only in a fusion."""
        models = {name: describe_model(model) for name, model in fused.source_models_.items()}
        steps = {name: _descriptions(chain) for name, chain in fused.source_preprocessing_.items()}
        return {
            "kind": "fusion",
            "level": self.level,
            "combination": list(fused.combination),
            "oof": bool(self.oof) if self.level == "high" else None,
            "source_models": models or None,
            "source_preprocessing": steps,
            "fused_preprocessing": _descriptions(fused.fused_preprocessing_),
            "fused_per_source": bool(self.fused_per_source),
            "n_variables": joined.shape[1],
            "n_fused_variables": int(fused.final_model_.preprocessing_.n_features_out_),
        }

    def _stage_model(self, combination: tuple[str, ...], encoders: list, method: str, run: Run) -> Any:
        """Return the final model whose preprocessing includes the calculations of the sources."""
        stage = SourceStage(
            run.layout, combination, encoders, method, run.fused_steps, run.memory, run.per_source
        )
        return clone(run.final).set_params(preprocessing=[stage])

    def _fit_staged(
        self,
        combination: tuple[str, ...],
        encoders: list[Any],
        method: str,
        run: Run,
        n_columns: int | None = None,
    ) -> tuple[Training, FusedModel]:
        """Train the final model together with the calculations of the sources."""
        model = self._stage_model(combination, encoders, method, run)
        estimator = run.shared.assign(model, run.settings, n_columns)
        training = self._train(estimator, run.joined(combination), run)
        stage = training.model.preprocessing_.steps_[0]
        return training, FusedModel(training.model, stage, run.layout, self.level)

    def _rehearse_surrogate(self, columns: np.ndarray, steps: list[Any], run: Run) -> int:
        """Verify the final model with simulated columns, since the real ones require training."""
        model = clone(run.final).set_params(preprocessing=steps)
        estimator = run.shared.assign(model, run.settings, columns.shape[1])
        folds = FixedFolds(run.settings.folds)
        chain = rehearse(estimator, columns, run.target, folds, run.settings.random_state)
        return chain.n_features_out_

    def _trained(self, name: str, run: Run) -> Training:
        """Return the individual model of a source, or explain why there is none."""
        if name not in run.trainings:
            cause = run.causes[name]
            raise ValueError(
                f"the model of the source {name!r} could not be trained: {clean_message(cause)}"
            ) from cause
        return run.trainings[name]

    # ----------------------------------------------------------------------------------- shared
    def _train(self, estimator: Any, data: Any, run: Run) -> Training:
        """Train a model with the folds and the seed of the fusion."""
        settings = run.settings
        folds = FixedFolds(settings.folds)
        return train(
            estimator, data, run.target, folds, settings.random_state, n_jobs=settings.n_jobs
        )

    def _report(
        self,
        training: Training,
        model: Any,
        data: Any,
        test: Any,
        run: Run,
        started: float,
        **identity: Any,
    ) -> ModelResult:
        """Predict all sets and gather the figures of merit of a model.

        ``identity`` contains the keys of the metadata that state what was fused and by which model.
        """
        sets = [
            ("cal", run.labels, run.target, model.predict(data)),
            ("cv", run.labels, run.target, training.held_out),
        ]
        if test is not None:
            sets.append(("pred", run.test_labels, run.reference, model.predict(test)))
        identity |= {"target": run.target_name, "seconds": time.perf_counter() - started}
        result = summarize(training, sets, run.ddof, identity)
        return dataclasses.replace(result, model=model)

    @staticmethod
    def _score(result: ModelResult, run: Run) -> float:
        """Return the cross-validation error that governs all choices."""
        table = result.predictions[result.predictions["set"] == "cv"]
        predicted = table["y_pred"].to_numpy()
        return float(run.criterion.evaluate(run.target, predicted))

    def _summary(self, training: Training, result: ModelResult, run: Run) -> str:
        """Describe a trained model in one line."""
        text = f"{describe_model(training.model)} | {run.criterion.label} {self._score(result, run):.4g}"
        if "pred" in result.metrics.index:
            text += f" | RMSEP {result.metrics.at['pred', 'RMSE']:.4g}"
        return f"{text} | {result.metadata['seconds']:.1f}s"

    def _summary_of_extractor(self, training: Training, result: ModelResult, run: Run) -> str:
        """Describe in one line an extractor that was chosen in its own way."""
        criterion = run.profile.get_criterion(training.search.get("criterion") or run.criterion.name)
        score = float(criterion.evaluate(run.target, training.held_out))
        return (
            f"{describe_model(training.model)} | {criterion.label} {score:.4g} in {len(training.folds)} folds | "
            f"{result.metadata['seconds']:.1f}s"
        )

    def _describe(self, run: Run, seconds: float, arguments: dict[str, str]) -> dict[str, Any]:
        """Gather what is needed to understand and reproduce the fusion."""
        sources, combinations = self._count_optimizations(run)
        # At the low level, the steps of the fused matrix are not part of those of the sources.
        separate = self.level != "low"
        steps = {
            name: run.chosen[name].metadata["preprocessing"]
            if separate and name in run.chosen
            else _descriptions(PreprocessingChain(given))
            for name, given in run.source_steps.items()
        }
        models = {name: describe_model(result.model) for name, result in run.chosen.items()}
        return {
            "target": run.target_name,
            "level": self.level,
            "class": type(self).__name__,
            "sources": list(run.layout.names),
            "combinations": [label_of(combination) for combination in run.combinations],
            "final_model": name_of(run.final),
            "source_models": models if separate else None,
            "arguments": arguments,
            "source_preprocessing": steps,
            "fused_preprocessing": _descriptions(PreprocessingChain(run.fused_steps)),
            "fused_per_source": run.per_source,
            "criterion": run.criterion.name,
            "n_samples_cal": int(run.target.size),
            "n_samples_test": len(run.test_labels),
            "n_folds": len(run.settings.folds),
            "random_state": run.settings.random_state,
            "ddof": int(run.ddof),
            "n_optimizations": {"sources": sources, "combinations": combinations},
            "seconds": seconds,
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "versions": library_versions(),
        }


def _descriptions(chain: PreprocessingChain | None) -> list[str]:
    """Return the steps of a chain with their arguments; empty if it was turned off."""
    return [] if chain is None else chain.descriptions


def _rephrased(error: Exception, context: str) -> Exception:
    """Return the same error, preceded by the place in which it occurred."""
    kind = next(kind for kind in _MISTAKES if isinstance(error, kind))
    new = kind(f"{context}: {clean_message(error)}")
    new.__cause__ = error
    return new


def _check_per_source(value: Any) -> bool:
    """Require ``fused_per_source`` to be true or false."""
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(
            "fused_per_source must be True (the steps of fused_preprocessing are executed in each source) or "
            f"False (in all columns together), got {value!r}."
        )
    return bool(value)


def _explain_shared_scale(run: Run, final: Regressor) -> list[str]:
    """Warn that a single scale for all columns does not balance the sources.

    If the columns are autoscaled afterwards, the scale has no effect in any case, which is explained elsewhere.
    """
    kinds = [type(step) for step in run.fused_steps]
    if run.per_source or autoscales(final) or FrobeniusScaler not in kinds:
        return []
    if AutoScaler in kinds[kinds.index(FrobeniusScaler) :]:
        return []
    return [
        "FrobeniusScaler with fused_per_source=False divides all sources by the same number, so that they are "
        "not balanced. To give each source the same total variance, use fused_per_source=True."
    ]


def _check_n_jobs(value: Any) -> None:
    """Require an integer other than zero, or ``None``."""
    valid = isinstance(value, (int, np.integer)) and not isinstance(value, bool) and value != 0
    if value is not None and not valid:
        raise ValueError(f"n_jobs must be an integer such as 1, or -1 for all cores, got {value!r}.")


def _first_table(X: Any) -> Any:
    """Return the first DataFrame of a dictionary, which provides the labels of the samples."""
    return next((data for data in X.values() if isinstance(data, pd.DataFrame)), None)
