"""Verify that the tests detect defects.

Purpose
-------
A suite that always passes proves little. This tool copies the project to a temporary folder,
introduces **one defect at a time** and runs the related tests, which must fail. A defect that
survives reveals a gap in the tests. The project itself is never modified.

Procedure
---------
1. The selected tests are run on an intact copy and must pass; otherwise the failures observed
   afterwards would prove nothing.
2. For each defect, one excerpt of the code is replaced and the tests are run again. Only a failing
   test counts: a copy that cannot even be imported is reported as invalid.

Usage
-----
::

    python tools/check_bug_detection.py            # all defects
    python tools/check_bug_detection.py --list     # names only
    python tools/check_bug_detection.py poisson    # names that contain a text
    python tools/check_bug_detection.py --jobs 2   # number of simultaneous copies

The exit code is 0 only if every defect is detected.

Adding a defect
---------------
Append a :class:`Defect` to ``DEFECTS`` with the excerpt of the code, its defective version and the
test files expected to notice it. A file may be followed by ``::`` and the name of a test, which
saves time. The excerpt must occur exactly once in the file.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Defect:
    """One deliberate defect: excerpt of a file, defective version and tests to be run."""

    name: str
    file: str
    original: str
    defective: str
    tests: tuple[str, ...]


PRE, MET, TUN = ("preprocessing",), ("metrics",), ("tuning",)

DEFECTS = [
    # Preprocessing
    Defect(
        "scaling methods subtract the mean of the original data",
        "preprocessing.py",
        "self.center_ = scaled.mean(axis=0) if",
        "self.center_ = X.mean(axis=0) if",
        PRE,
    ),
    Defect(
        "poisson divides by zero",
        "preprocessing.py",
        "return _divide(X, self.scale_) - self.center_",
        "return X / self.scale_ - self.center_",
        PRE,
    ),
    Defect(
        "poisson accepts centered data",
        "preprocessing.py",
        "invalid = (magnitude > 0) & (mean <= _CANCELLATION * magnitude)",
        "invalid = np.zeros(mean.size, dtype=bool)",
        PRE,
    ),
    Defect(
        "poisson tolerates means that are zero only up to rounding",
        "preprocessing.py",
        "(mean <= _CANCELLATION * magnitude)\n        if",
        "(mean <= 0)\n        if",
        PRE,
    ),
    Defect(
        "msc uses the mean of the set being corrected",
        "preprocessing.py",
        "centered_reference = self.reference_ - self.reference_.mean()",
        "self.reference_ = X.mean(axis=0)\n"
        "        centered_reference = self.reference_ - self.reference_.mean()",
        PRE,
    ),
    Defect(
        "steps are applied in the reverse order",
        "preprocessing.py",
        "fitted = [clone(step) for step in as_steps(self.steps)]",
        "fitted = [clone(step) for step in as_steps(self.steps)][::-1]",
        PRE,
    ),
    Defect(
        "prediction applies the steps in the reverse order",
        "preprocessing.py",
        "enumerate(self.steps_, start=1)",
        "enumerate(self.steps_[::-1], start=1)",
        PRE,
    ),
    Defect(
        "every step learns from the original data",
        "preprocessing.py",
        "lambda s, d: s.fit(d, y).transform(d), data",
        "lambda s, d: s.fit(check_X(self, X, reset=True), y).transform(d), data",
        PRE,
    ),
    Defect(
        "steps of the user are modified",
        "preprocessing.py",
        "fitted = [clone(step) for step in as_steps(self.steps)]",
        "fitted = list(as_steps(self.steps))",
        ("models", "preprocessing"),
    ),
    # Validation and metrics
    Defect(
        "different indexes are ignored",
        "_validation.py",
        "    if len(a) != len(b) or a.index.equals(b.index):",
        "    if True:",
        ("validation",),
    ),
    Defect(
        "exchanged columns are ignored",
        "_validation.py",
        "        X = X.set_axis([str(column) for column in X.columns], axis=1)",
        "        X = X.to_numpy()",
        ("validation",),
    ),
    Defect(
        "the RPD ignores ddof",
        "metrics.py",
        "reference.std(ddof=ddof)",
        "reference.std(ddof=0)",
        MET,
    ),
    Defect(
        "the sign of the bias is inverted",
        "metrics.py",
        "bias = float(residuals.mean())",
        "bias = -float(residuals.mean())",
        MET,
    ),
    # Models
    Defect(
        "variance of y is not centered",
        "models/pls.py",
        "np.sum((y - y.mean()) ** 2)",
        "np.sum(y**2)",
        ("models",),
    ),
    Defect(
        "PLS scales the data without a request",
        "models/pls.py",
        "        scale: bool = False,",
        "        scale: bool = True,",
        ("models",),
    ),
    # Tuning
    Defect(
        "preprocessing is learned from all samples",
        "tuning.py",
        "            X=features,\n",
        "            X=processed,\n",
        TUN,
    ),
    Defect(
        "held-out samples take part in the fit",
        "search.py",
        "clone(model).fit(X[train], y[train]).predict(X[test])",
        "clone(model).fit(X, y).predict(X[test])",
        TUN,
    ),
    Defect(
        "gamma does not follow the variance of X",
        "tuning.py",
        '"x_gamma": 1.0 / (processed.shape[1] * variance) if variance > 0 else 1.0',
        '"x_gamma": 1.0',
        TUN,
    ),
    Defect(
        "C and epsilon do not follow the unit of y",
        "tuning.py",
        '"y_std": float(np.std(target, ddof=1))',
        '"y_std": 1.0',
        TUN,
    ),
    Defect(
        "intervals given by the user are scaled",
        "spaces.py",
        "            dimensions[name] = parsed\n",
        "            dimensions[name] = (\n"
        "                Real(parsed.low * (factors or {}).get('y_std', 1),\n"
        "                     parsed.high * (factors or {}).get('y_std', 1), parsed.log)\n"
        "                if isinstance(parsed, Real) else parsed\n"
        "            )\n",
        ("spaces",),
    ),
    Defect(
        "PLS accepts the random search without a warning",
        "tuning.py",
        "        problem.reporter.warn(message)\n        return GridSearch()",
        "        return self.search",
        TUN,
    ),
    Defect(
        "a test set is required",
        "results.py",
        "    if X_test is None and y_test is not None:",
        "    if X_test is None:",
        ("known_bugs",),
    ),
    Defect(
        "the seed of the tuner does not reach the forest",
        "tuning.py",
        "            model.set_params(random_state=seed)",
        "            pass",
        ("search", "tuning"),
    ),
    # Search
    Defect(
        "the criterion is the plain average of the folds",
        "search.py",
        "finalize(losses.sum(axis=1) / problem.y.size)",
        "finalize((losses / sizes).mean(axis=1))",
        ("search",),
    ),
    Defect(
        "the genetic search averages folds without weights",
        "search.py",
        "return -total * n_folds / problem.y.size if np.isfinite(total) else np.nan",
        "return -total / len(y) if np.isfinite(total) else np.nan",
        ("search",),
    ),
    Defect(
        "the plateau is never recognized",
        "search.py",
        "        if self.reference - current > self.tolerance:",
        "        if True:",
        ("search",),
    ),
    Defect(
        "the plateau does not follow the unit of y",
        "search.py",
        "strategy.min_delta * float(np.std(problem.y, ddof=1))",
        "strategy.min_delta",
        ("search",),
    ),
    Defect(
        "the genetic search ignores Ctrl+C",
        "search.py",
        "        if interrupted:\n            raise KeyboardInterrupt",
        "        if False:\n            raise KeyboardInterrupt",
        ("search",),
    ),
    Defect(
        "global random generators are modified",
        "search.py",
        "        np.random.set_state(numpy_state)",
        "        pass",
        ("search",),
    ),
    Defect(
        "the worst candidate is selected",
        "search.py",
        "return int(np.nanargmin(scores))",
        "return int(np.nanargmax(scores))",
        ("search",),
    ),
    # Parameters of scikit-learn
    Defect(
        "a parameter of the constructor does not reach scikit-learn",
        "models/base.py",
        '        parameters.pop("preprocessing")\n'
        "        return parameters",
        '        parameters.pop("preprocessing")\n'
        '        parameters.pop("tol", None)\n'
        "        return parameters",
        ("models::test_every_parameter_reaches_scikit_learn",),
    ),
    Defect(
        "the option scale of PLS is ignored",
        "models/pls.py",
        "PLSRegression(**self._estimator_parameters())",
        'PLSRegression(**{**self._estimator_parameters(), "scale": False})',
        ("models::test_every_parameter_reaches_scikit_learn",),
    ),
    Defect(
        "the explained variance ignores the option scale",
        "models/pls.py",
        "        if self.scale:",
        "        if False:",
        ("models::test_scale_equals_autoscaler",),
    ),
    Defect(
        "the forest always uses one thread",
        "models/rf.py",
        "RandomForestRegressor(**self._estimator_parameters())",
        'RandomForestRegressor(**{**self._estimator_parameters(), "n_jobs": 1})',
        ("models::test_every_parameter_reaches_scikit_learn",),
    ),
    Defect(
        "scikit-learn overwrites the data of the user",
        "models/base.py",
        '        if False in (getattr(self, "copy", True), getattr(self, "copy_X", True)):',
        "        if False:",
        ("models::test_data_of_the_user_are_never_modified",),
    ),
    Defect(
        "technical parameters are shown in the results",
        "models/base.py",
        "hidden = {*useless, *self.technical_parameters}",
        "hidden = {*useless}",
        ("models", "notices::test_technical_parameters_are_stored_but_not_shown"),
    ),
    Defect(
        "an interval of integers becomes a fraction in the forest",
        "spaces.py",
        'kind = "integer" if whole and tuple(limits) != (0, 1) else "real"',
        'kind = "real"',
        ("spaces",),
    ),
    Defect(
        "the interval from 0 to 1 becomes two integers in the forest",
        "spaces.py",
        'kind = "integer" if whole and tuple(limits) != (0, 1) else "real"',
        'kind = "integer" if whole else "real"',
        ("spaces",),
    ),
    Defect(
        "GridSearch takes one variable for all variables",
        "search.py",
        "option is other or same_value(name, option, other)",
        "option is other or option == other",
        ("search::test_the_number_and_the_fraction_are_different_options",),
    ),
    Defect(
        "PLS compares options of other hyperparameters",
        "spaces.py",
        "        elif model.exhaustive_search_only and name not in defaults:",
        "        elif False:",
        ("spaces",),
    ),
    Defect(
        "the numbers of latent variables are not in ascending order",
        "search.py",
        "            candidates.sort(key=lambda params: params[name])",
        "            pass",
        ("search",),
    ),
    Defect(
        "steps of preprocessing are accepted in the space",
        "spaces.py",
        "    if outer in _NOT_SEARCHABLE:",
        "    if name in _NOT_SEARCHABLE:",
        ("spaces", "early_checks"),
    ),
    Defect(
        "comparing technical parameters causes no warning",
        "_notices.py",
        "    found += _technical(model, space)\n",
        "",
        ("notices::test_individual_models",),
    ),
    Defect(
        "another value of PLS hides the number that nobody chose",
        "_notices.py",
        "number.keys() & model._changed_parameters().keys()",
        "model._changed_parameters()",
        ("notices::test_individual_models",),
    ),
    Defect(
        "the entry of the linear regression in the space is ignored",
        "fusion/_optimization.py",
        "return bool(model.default_space() or self._space_of(model) or model._changed_parameters())",
        "return bool(model.default_space())",
        ("fusion_tuner::test_number_of_optimizations",),
    ),
    Defect(
        "a weight of zero becomes a rounding error",
        "fusion/high.py",
        "            weights = np.where(np.abs(weights) < 1e-12 * np.abs(weights).max(), 0.0, weights)\n",
        "",
        ("fusion_exact::test_high_level_with_weights_that_are_not_negative",),
    ),
    # Messages, results and data
    Defect(
        "verbose=0 still writes messages",
        "_logging.py",
        "        if self.verbose >= level:",
        "        if True:",
        ("messages",),
    ),
    Defect(
        "cross-validated predictions are those of calibration",
        "results.py",
        '("cv", labels, target, training.held_out)',
        '("cv", labels, target, final.predict(X_cal))',
        ("results",),
    ),
    Defect(
        "the noise source contains information",
        "datasets.py",
        '            seen[spec.name] = []',
        '            seen[spec.name] = seen[specs[0].name]',
        ("datasets",),
    ),
    # Default grids and verifications before the first fit
    Defect(
        "the default grid has another value",
        "models/svm.py",
        'epsilon": Real(0.01, 0.5, log=True, scale="y_std", points=3)',
        'epsilon": Real(0.01, 0.4, log=True, scale="y_std", points=3)',
        ("spaces", "search::test_default_grid_of_the_svm_equals_scikit_learn"),
    ),
    Defect(
        "the elimination of repetitions discards valid candidates",
        "models/svm.py",
        'return _UNUSED_BY_KERNEL.get(params["kernel"], ())',
        'return ("gamma",)',
        ("spaces", "search::test_default_grid_of_the_svm_equals_scikit_learn"),
    ),
    Defect(
        "the default limit of latent variables is 15",
        "models/pls.py",
        "Integer(1, 10)",
        "Integer(1, 15)",
        ("spaces",),
    ),
    Defect(
        "the test set is verified only after the training",
        "results.py",
        "    test, reference = check_test_set(layout, X_test, y_test)",
        "    test, reference = X_test, y_test",
        ("early_checks",),
    ),
    Defect(
        "invalid options of a list are not verified",
        "tuning.py",
        "        _check_values(problem, strategy)\n",
        "",
        ("early_checks",),
    ),
    # New components
    Defect(
        "the frobenius scale divides by n",
        "preprocessing.py",
        "deviation = _column_deviation(X, 1, type(self).__name__)",
        "deviation = _column_deviation(X, 0, type(self).__name__)",
        PRE,
    ),
    Defect(
        "linear regression accepts more variables than samples",
        "models/mlr.py",
        "        if n_features >= n_samples:",
        "        if False:",
        ("models::test_linear_regression_requires_more_samples_than_variables",),
    ),
    # Fusion: calculations
    Defect(
        "the sources are joined in another order",
        "fusion/_checks.py",
        "np.hstack([blocks[name] for name in combination])",
        "np.hstack([blocks[name] for name in reversed(combination)])",
        ("fusion_exact",),
    ),
    Defect(
        "calculations of one fold are reused in another",
        "fusion/_stages.py",
        "key = (name, joblib.hash(encoder), _digest(block), target)",
        "key = (name, joblib.hash(encoder))",
        ("fusion_exact::test_mid_level",),
    ),
    Defect(
        "the scores are learned from all samples",
        "fusion/mid.py",
        "encoders = [clone(self._trained(name, run).model) for name in combination]",
        "from sklearn.frozen import FrozenEstimator\n"
        "        encoders = [FrozenEstimator(self._trained(name, run).model) for name in combination]",
        ("fusion_leakage",),
    ),
    Defect(
        "with oof=False the models of the sources are not fitted again in each fold",
        "fusion/high.py",
        "encoders = [clone(training.model) for training in trainings.values()]",
        "from sklearn.frozen import FrozenEstimator\n"
        "            encoders = [FrozenEstimator(training.model) for training in trainings.values()]",
        ("fusion_leakage",),
    ),
    Defect(
        "the final model learns from predictions of samples already seen",
        "fusion/high.py",
        "{name: training.held_out for name, training in trainings.items()}",
        "{name: training.model.predict(run.layout.as_given(name, run.blocks[name]))"
        " for name, training in trainings.items()}",
        ("fusion_exact::test_high_level",),
    ),
    Defect(
        "oof=False is ignored",
        "fusion/high.py",
        "        if not self.oof:",
        "        if False:",
        ("fusion_exact::test_high_level",),
    ),
    Defect(
        "frobenius treats the fused matrix as a single source",
        "fusion/_stages.py",
        'if getattr(step, "per_source", False) else step',
        "if False else step",
        ("fusion_exact::test_frobenius_acts_on_each_source",),
    ),
    Defect(
        "sources alone do not receive the fused preprocessing",
        "fusion/low.py",
        "preprocessing=[*steps[name], *fused] or None",
        "preprocessing=[*steps[name]] or None",
        ("fusion_exact::test_low_level",),
    ),
    Defect(
        "the optimizations use folds of their own",
        "fusion/_optimization.py",
        "cv=FixedFolds(settings.folds)",
        "cv=len(settings.folds) + 1",
        ("fusion_exact::test_low_level",),
    ),
    Defect(
        "models that are not tuned use folds of their own",
        "fusion/base.py",
        "        folds = FixedFolds(settings.folds)\n        return train(",
        "        folds = len(settings.folds) + 1\n        return train(",
        ("fusion_exact::test_mid_level",),
    ),
    # Fusion: one tuner for all models
    Defect(
        "the tuner is ignored in the sources",
        "fusion/base.py",
        "run.layout.widths[name])\n                    training = self._train(estimator, data, run)",
        "run.layout.widths[name])\n                    training = self._train(clone(model), data, run)",
        ("fusion_tuner::test_number_of_optimizations",),
    ),
    Defect(
        "the tuner is ignored in the combinations",
        "fusion/base.py",
        "estimator = run.shared.assign(model, run.settings, n_columns)",
        "estimator = model",
        ("fusion_tuner::test_number_of_optimizations",),
    ),
    Defect(
        "the space reaches the wrong model",
        "fusion/_optimization.py",
        "entry = space.get(type(model).__name__) if isinstance(space, Mapping) else None",
        "entry = next(iter(space.values()), None) if isinstance(space, Mapping) else None",
        ("fusion_tuner::test_space_applies_only_to_the_model_it_names",),
    ),
    Defect(
        "tuner=None still optimizes",
        "fusion/_optimization.py",
        "        if not (self.active and self._concerned(model)):\n            return clone(model)",
        "        if not self._concerned(model):\n            return clone(model)",
        ("fusion_tuner::test_number_of_optimizations",),
    ),
    Defect(
        "tuner=None still optimizes the number of latent variables",
        "fusion/_optimization.py",
        "        if not (self.active and self._concerned(model)):\n            return clone(model)",
        "        if not (self._concerned(model) and (self.active or model.exhaustive_search_only)):\n"
        "            return clone(model)",
        ("fusion_tuner::test_number_of_optimizations",),
    ),
    Defect(
        "values of the constructor are ignored without a warning",
        "_notices.py",
        "        return [_replaced_by_the_default_space(model, searched, shared)]",
        "        return []",
        (
            "fusion_tuner::test_number_of_latent_variables_of_the_constructor_is_ignored_with_a_warning",
            "fusion_tuner::test_other_values_of_the_constructor",
        ),
    ),
    Defect(
        "default objects are shared",
        "fusion/base.py",
        "setattr(self, name, clone(value) if is_default else value)",
        "setattr(self, name, value)",
        ("fusion_tuner::test_default_objects_are_not_shared",),
    ),
    Defect(
        "the worst candidate of each source is selected",
        "fusion/base.py",
        "= min(outcomes, key=lambda outcome: outcome[0])",
        "= max(outcomes, key=lambda outcome: outcome[0])",
        ("fusion_tuner::test_list_selects_the_best_candidate_of_each_source",),
    ),
    Defect(
        "the models of the dictionary are exchanged",
        "fusion/high.py",
        "given = {name: [model] for name, model in single.items()}",
        "given = {n: [m] for n, m in zip(names, reversed(list(single.values())), strict=True)}",
        ("fusion_tuner::test_dictionary_assigns_each_model_to_its_source",),
    ),
    Defect(
        "the criterion does not govern the ranking",
        "fusion/results.py",
        '"maecv": "MAE"',
        '"maecv": "RMSE"',
        ("fusion_tuner::test_criterion_governs_every_choice",),
    ),
    # Fusion: verifications and outputs
    Defect(
        "the test set is not verified with the preprocessing steps",
        "fusion/base.py",
        "                                chain.transform(run.test_blocks[name])",
        "                                pass",
        ("fusion_checks::test_preprocessing_incompatible_with_the_test_set",),
    ),
    Defect(
        "the interval of the final model is not verified",
        "fusion/base.py",
        "                    n_columns = self._rehearse(combination, run)",
        "                    n_columns = 2",
        ("fusion_checks::test_wrong_arguments_of_one_level",),
    ),
    Defect(
        "only the first mistake is reported",
        "fusion/_checks.py",
        "        if len(messages) == 1:",
        "        if messages:",
        ("fusion_checks::test_independent_mistakes_are_listed_together",),
    ),
    Defect(
        "all executions of a tuner without a seed use the same one",
        "tuning.py",
        "drawn = resolve_seed(None) if self.random_state is None else self.random_state",
        "drawn = self.random_state",
        ("tuning::test_each_execution_without_a_seed_draws_another_one",),
    ),
    Defect(
        "all executions of a fusion without a seed use the same one",
        "fusion/base.py",
        "drawn = resolve_seed(None) if self.random_state is None else self.random_state",
        "drawn = self.random_state",
        ("fusion_tuner::test_each_execution_without_a_seed_draws_another_one",),
    ),
    Defect(
        "a mistake in new data mentions the training",
        "fusion/_checks.py",
        "    problems = Problems()\n",
        '    problems = Problems("No model was trained.")\n',
        ("fusion_results::test_wrong_new_data",),
    ),
    Defect(
        "the folds given by the user are ignored",
        "fusion/base.py",
        "folds = make_folds(self.cv, ",
        "folds = make_folds(5, ",
        ("fusion_leakage::test_replicates_kept_together_do_not_influence_each_other",),
    ),
    Defect(
        "models that could not be trained are not reported",
        "fusion/base.py",
        "            if run.failures:",
        "            if run.failures and self.verbose:",
        ("fusion_results::test_failure_of_a_source_prevents_only_its_combinations",),
    ),
    Defect(
        "a source without variation is accepted",
        "fusion/_checks.py",
        "if not np.ptp(blocks[name], axis=0).any():",
        "if False:",
        ("fusion_checks::test_wrong_data",),
    ),
    Defect(
        "a source with one constant variable is refused",
        "fusion/_checks.py",
        "if not np.ptp(blocks[name], axis=0).any():",
        "if not np.ptp(blocks[name], axis=0).all():",
        ("fusion_checks::test_unusual_but_valid_settings_are_accepted",),
    ),
    Defect(
        "a notice names the sources in the wrong order",
        "fusion/low.py",
        "{', '.join(dict.fromkeys(names))}",
        "{', '.join(reversed(names))}",
        ("fusion_results::test_scaling_that_the_autoscaler_undoes",),
    ),
    Defect(
        "the place of a missing value is wrong",
        "_validation.py",
        "np.argwhere(invalid)[0]",
        "np.argwhere(invalid)[-1]",
        ("validation::test_message_about_a_table_states_where_the_mistake_is",),
    ),
    Defect(
        "infinite values are accepted",
        "_validation.py",
        "invalid = ~np.isfinite(values)",
        "invalid = np.isnan(values)",
        ("validation::test_refused_features",),
    ),
    Defect(
        "a message contains an internal name",
        "fusion/_checks.py",
        'str(error).replace(_Record.__name__, "the fusion")',
        "str(error)",
        ("fusion_checks::test_wrong_data",),
    ),
    Defect(
        "a mistake in the models of the sources hides the others",
        "fusion/base.py",
        "        if problems.blocking:\n            problems.stop()  # The following",
        "        if len(problems):\n            problems.stop()  # The following",
        ("fusion_checks::test_mistake_in_one_part_does_not_hide_the_others",),
    ),
    Defect(
        "the same mistake is repeated for each source",
        "fusion/base.py",
        "key = (type(model).__name__, clean_message(error))",
        "key = (type(model).__name__, name + clean_message(error))",
        ("fusion_checks::test_same_mistake_in_all_sources_is_reported_once",),
    ),
    Defect(
        "the weights refer to the scaled predictions",
        "fusion/high.py",
        "            weights = solution[1:]",
        "            weights = model.estimator_.coef_",
        ("fusion_exact::test_high_level",),
    ),
    Defect(
        "the ranking follows the test set",
        "fusion/results.py",
        'object.__setattr__(self, "ranking", _rank(entries, figure))',
        'figure = "RMSE_pred" if "pred" in entries[0].metrics.index else figure\n'
        '        object.__setattr__(self, "ranking", _rank(entries, figure))',
        ("fusion_leakage::test_ranking_follows_cross_validation_and_not_the_test_set",),
    ),
    Defect(
        "the description of the columns is not aligned with the estimator",
        "fusion/model.py",
        "            for variable in self._variables(name, width)",
        "            for variable in reversed(self._variables(name, width))",
        ("fusion_results::test_features_describe_the_columns_of_the_estimator",),
    ),
    Defect(
        "a failure interrupts the other combinations",
        "fusion/base.py",
        '                run.fail(combination, "combination", run.final, error)',
        "                raise",
        ("fusion_results::test_failure_of_a_source_prevents_only_its_combinations",),
    ),
    Defect(
        "the scaling undone by the autoscaler is not reported",
        "fusion/low.py",
        "        if position is None or not _only_columns(run.fused_steps[:position]):",
        "        if True:",
        ("fusion_results::test_scaling_that_the_autoscaler_undoes",),
    ),
    # What is optimized
    Defect(
        "hyperparameters that are absent from the space are optimized",
        "spaces.py",
        "given = model.default_space() if space is None else space",
        "given = {**model.default_space(), **(space or {})}",
        ("spaces", "tuning"),
    ),
    Defect(
        "hyperparameters without effect are searched",
        "spaces.py",
        "    unused = tuple(name for name in dimensions if name in inactive)",
        "    unused = ()",
        ("spaces",),
    ),
    Defect(
        "copied default intervals lose their scale",
        "spaces.py",
        "        return value.resolve(factors)",
        "        return value.resolve(None)",
        ("spaces", "tuning"),
    ),
    Defect(
        "best_params contains fixed values",
        "tuning.py",
        "        self.best_params_ = {\n",
        "        self.best_params_ = dict(space.fixed) | {\n",
        ("tuning", "results"),
    ),
    Defect(
        "values of the constructor are lost in a fusion with a manual space",
        "fusion/_optimization.py",
        "replaced = model.default_space() if given is None else given",
        "replaced = model.default_space()",
        ("fusion_tuner",),
    ),
    Defect(
        "an empty entry of the space is treated as absent",
        "fusion/_optimization.py",
        "return None if entry is None else dict(entry)",
        "return dict(entry) if entry else None",
        ("fusion_tuner",),
    ),
    Defect(
        "a fixed number of latent variables that is impossible is not verified",
        "fusion/_optimization.py",
        "if isinstance(number, (int, np.integer)) and number > limit:",
        "if False:",
        ("fusion_checks", "fusion_tuner"),
    ),
    # Identification of the results
    Defect(
        "the final model is attributed to the sources",
        "fusion/results.py",
        "    table = describe_results(entries)\n",
        "    table = describe_results(entries)\n"
        '    table["model"] = entries[-1].metadata["model"]\n',
        ("fusion_results::test_each_row_states_the_model_that_produced_it",),
    ),
    Defect(
        "steps are described without their arguments",
        "preprocessing.py",
        'arguments = dict(getattr(step, "kw_args", None) or {})',
        "arguments = {}",
        ("preprocessing",),
    ),
    Defect(
        "steps defined within the models of the sources are omitted",
        "fusion/base.py",
        "steps = {name: _descriptions(chain) for name, chain in fused.source_preprocessing_.items()}",
        "steps = {name: [] for name in fused.source_preprocessing_}",
        ("fusion_results::test_configuration_of_each_source_is_stated",),
    ),
    Defect(
        "the number of the fold is shifted",
        "results.py",
        "in enumerate(training.folds, start=1):",
        "in enumerate(training.folds, start=2):",
        ("results",),
    ),
    Defect(
        "the residual has the opposite sign",
        "results.py",
        '"residual": known - predicted,',
        '"residual": predicted - known,',
        ("results",),
    ),
    Defect(
        "different targets are compared",
        "fusion/results.py",
        "    if len(known) > 1:",
        "    if False:",
        ("fusion_results::test_compare_levels_requires_the_same_target",),
    ),
    Defect(
        "different samples receive the same number",
        "export.py",
        "        if used.equals(other):",
        "        if True:",
        ("export::test_number_of_the_samples",),
    ),
    Defect(
        "indistinguishable rows are joined",
        "export.py",
        "in seen:",
        "in ():",
        ("export::test_indistinguishable_results_are_refused",),
    ),
    Defect(
        "files are replaced without permission",
        "export.py",
        "        if existing and not overwrite:",
        "        if False:",
        ("export::test_existing_files_are_protected",),
    ),
    Defect(
        "a value replaced by a fixed one is not reported",
        "_notices.py",
        "    if fixed:\n",
        "    if False:\n",
        ("notices::test_individual_models", "notices::test_fusion_explains_the_values_replaced"),
    ),
    Defect(
        "a value replaced by an interval is not reported",
        "_notices.py",
        "    if searched:\n",
        "    if False:\n",
        ("notices::test_individual_models",),
    ),
    Defect(
        "values that depend on the unit of y are not reported",
        "_notices.py",
        "values.items() if name not in useless}",
        "values.items() if False}",
        ("notices::test_individual_models",),
    ),
    Defect(
        "the advice contradicts another warning",
        "_notices.py",
        "values.items() if name not in useless}",
        "values.items()}",
        ("notices::test_advice_for_an_individual_model_solves_the_problem",),
    ),
    Defect(
        "a model without a tuner is not explained",
        "results.py",
        "        if not isinstance(model, Tuner):  # The tuner",
        "        if False:  # The tuner",
        ("notices::test_individual_models",),
    ),
    Defect(
        "a number of latent variables chosen by nobody is not reported",
        "_notices.py",
        "    if not model.exhaustive_search_only or number.keys()",
        "    if True or number.keys()",
        ("notices::test_fusion_explains_the_values_nobody_chose",),
    ),
    Defect(
        "a value without effect is not reported",
        "_notices.py",
        "    if values:\n"
        "        found.append(\n",
        "    if False:\n"
        "        found.append(\n",
        ("notices::test_individual_models",),
    ),
    Defect(
        "an item of the space without effect is not reported",
        "_notices.py",
        "    if entries := _useless_entries(model, given, space):",
        "    if entries := []:",
        ("notices::test_individual_models",),
    ),
    Defect(
        "a reduced interval is only a message",
        "fusion/_optimization.py",
        'is limited by the size of the data to {listed}"\n'
        "            (warnings if written else messages).append(text)",
        'is limited by the size of the data to {listed}"\n'
        "            messages.append(text)",
        ("notices::test_fusion_explains_each_situation",),
    ),
    Defect(
        "the limit of the final model is not reported",
        "fusion/base.py",
        "                        run.entries.append((label_of(combination), run.final, n_columns))",
        "                        pass",
        ("notices::test_fusion_explains_each_situation",),
    ),
    Defect(
        "the limit of the fused scores is not reported",
        "fusion/base.py",
        "                    self._announce_limits(self._final_entries(run), run)",
        "                    pass",
        ("notices::test_fusion_explains_each_situation",),
    ),
    Defect(
        "a strategy without effect is not reported",
        "fusion/_optimization.py",
        "        if self.active and search is not None and not tuned:",
        "        if False:",
        ("notices::test_fusion_explains_each_situation",),
    ),
    Defect(
        "a strategy that does not apply to PLS is described as reduced",
        "_notices.py",
        "    if model.exhaustive_search_only:\n"
        "        return []\n"
        "    possible",
        "    possible",
        ("notices::test_fusion_explains_each_situation",),
    ),
    Defect(
        "the reach of the standard error is not stated",
        "fusion/_optimization.py",
        "        if self._one_standard_error and searched:",
        "        if False:",
        ("notices::test_messages_of_a_fusion",),
    ),
    Defect(
        "a search with fewer candidates is not reported",
        "_notices.py",
        "    if possible is None or possible >= search.n_iter:",
        "    if True:",
        ("notices::test_individual_models",),
    ),
    Defect(
        "a model absent from the space is not described",
        "fusion/_optimization.py",
        "        if self.tuner.space and self._space_of(model) is None:",
        "        if False:",
        ("notices::test_messages_of_a_fusion",),
    ),
    Defect(
        "equivalent values are not reported",
        "_notices.py",
        "        if len(set(map(repr, options))) > 1 and len(set(map(repr, effects))) == 1:",
        "        if False:",
        ("notices::test_individual_models",),
    ),
    Defect(
        "the number of variables per split is rounded up",
        "models/rf.py",
        "            return max(1, int(value * n_features))\n",
        "            return int(np.ceil(value * n_features))\n",
        ("notices::test_equivalent_values_agree_with_scikit_learn",),
    ),
    Defect(
        "a warning does not name the argument",
        "fusion/_optimization.py",
        'text.replace(WHERE, f" ({\', \'.join(dict.fromkeys(arguments))})")',
        'text.replace(WHERE, "")',
        ("notices::test_fusion_explains_the_values_replaced",),
    ),
    Defect(
        "a warning is repeated for each source",
        "fusion/_optimization.py",
        "    _explains = False\n",
        "    _explains = True\n",
        ("notices::test_one_warning_per_execution",),
    ),
    Defect(
        "copied default intervals are treated as written",
        "_notices.py",
        "    return not copied\n",
        "    return True\n",
        ("notices::test_clear_requests_do_not_generate_warnings",),
    ),
    Defect(
        "all variables are written as one variable",
        "_logging.py",
        '    return "1.0" if name in FRACTIONS and value == 1 else f"{value:.4g}"\n',
        '    return f"{value:.4g}"\n',
        ("notices::test_one_variable_and_all_variables_are_written_differently",),
    ),
    Defect(
        "one variable is taken for the default",
        "_logging.py",
        "    if name in FRACTIONS and isinstance(one, float) != isinstance(other, float):\n",
        "    if False:\n",
        ("notices::test_individual_models",),
    ),
    Defect(
        "an empty space is accepted in a fusion",
        "fusion/_optimization.py",
        "        if not space:\n",
        "        if False:\n",
        ("notices::test_empty_space_of_a_fusion_is_an_error",),
    ),
]


def copy_project(folder: Path) -> None:
    """Copy only what the tests need."""
    for name in ("src", "tests"):
        ignored = shutil.ignore_patterns("__pycache__", "*.egg-info")
        shutil.copytree(ROOT / name, folder / name, ignore=ignored)
    shutil.copy(ROOT / "pyproject.toml", folder)


def run_tests(folder: Path, tests: tuple[str, ...]) -> tuple[int, str]:
    """Run test files with the copy of the package and return the exit code and the output."""
    environment = {
        **os.environ,
        "PYTHONPATH": str(folder / "src"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "1",
    }
    origin = "import auto_datafusion as a; print(a.__file__)"
    location = subprocess.run(
        [sys.executable, "-c", origin], env=environment, cwd=folder, capture_output=True, text=True
    )
    if location.returncode:
        return 2, location.stderr
    if not Path(location.stdout.strip()).is_relative_to(folder):
        raise RuntimeError("The tests would not use the modified copy of the package.")
    files = []
    for name in tests:
        file, _, test = name.partition("::")
        files.append(f"tests/test_{file}.py" + (f"::{test}" if test else ""))
    options = ["-x", "-q", "--tb=no", "-p", "no:cacheprovider", "-m", "not slow"]
    done = subprocess.run(
        [sys.executable, "-m", "pytest", *options, *files],
        env=environment,
        cwd=folder,
        capture_output=True,
        text=True,
    )
    return done.returncode, done.stdout + done.stderr


def check(defect: Defect) -> tuple[str, str]:
    """Introduce one defect and return the verdict and its details."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as name:
        folder = Path(name).resolve()
        copy_project(folder)
        path = folder / "src" / "auto_datafusion" / defect.file
        code = path.read_text(encoding="utf-8")
        if code.count(defect.original) != 1:
            return "INVALID", f"the excerpt occurs {code.count(defect.original)} times"
        path.write_text(code.replace(defect.original, defect.defective), encoding="utf-8")
        status, output = run_tests(folder, defect.tests)
    failed = [line for line in output.splitlines() if line.startswith("FAILED")]
    if status == 1 and failed:
        return "detected", failed[0].removeprefix("FAILED ").split(" - ")[0]
    if status == 0:
        return "SURVIVED", "no test failed"
    return "INVALID", output.strip().splitlines()[-1] if output.strip() else f"exit code {status}"


def check_intact(tests: list[str], jobs: int) -> bool:
    """Confirm that the selected tests pass without defects."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as name:
        folder = Path(name).resolve()
        copy_project(folder)
        with ThreadPoolExecutor(jobs) as pool:
            outcomes = list(pool.map(lambda test: run_tests(folder, (test,)), tests))
    for test, (status, output) in zip(tests, outcomes, strict=True):
        if status:
            print(f"The tests of {test} fail without any defect:\n{output}")
    return not any(status for status, _ in outcomes)


def main() -> int:
    """Run the verification from the command line."""
    parser = argparse.ArgumentParser(description="Verify that the tests detect defects.")
    parser.add_argument("text", nargs="?", default="", help="part of the name of the defects")
    parser.add_argument("--list", action="store_true", help="show the names and exit")
    parser.add_argument("--jobs", type=int, default=4, help="simultaneous copies (default: 4)")
    options = parser.parse_args()
    selected = [defect for defect in DEFECTS if options.text.lower() in defect.name.lower()]
    if options.list or not selected:
        print("\n".join(defect.name for defect in selected) or "No defect has this name.")
        return 0 if selected else 2

    start = time.perf_counter()
    needed = sorted({test for defect in selected for test in defect.tests})
    if not check_intact(needed, options.jobs):
        return 2
    print(f"Intact copy: tests pass ({', '.join(needed)}).", flush=True)
    missed = 0
    with ThreadPoolExecutor(options.jobs) as pool:
        for defect, (verdict, detail) in zip(selected, pool.map(check, selected), strict=True):
            missed += verdict != "detected"
            print(f"{verdict:9s} {defect.name}  [{detail}]", flush=True)
    detected = len(selected) - missed
    print(f"{detected} of {len(selected)} defects detected in {time.perf_counter() - start:.0f}s.")
    return 1 if missed else 0


if __name__ == "__main__":
    sys.exit(main())
