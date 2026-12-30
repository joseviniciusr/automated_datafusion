"""High-level fusion: the predictions of each source in a single matrix.

Purpose
-------
:class:`HighLevelFusion` fits one model to each source and combines their predictions with a final
model. It is also known as decision-level fusion or stacking.

Position in the architecture
----------------------------
It is a subclass of :class:`~auto_datafusion.fusion.base.BaseFusion` in which each source delivers
the output of ``predict`` of its model::

    xrf (100 x 700) --SVM--> 1 prediction --+
                                            +--> 100 x 2 --fused_preprocessing--> final model
    nir (100 x 300) --PLS--> 1 prediction --+

Held-out predictions (``oof=True``)
-----------------------------------
The final model must learn how much to trust each source. The predictions of the calibration samples
by models that **have already seen them** are misleading: a source that memorized the data seems
perfect and receives all the trust, although it fails with new samples.

With ``oof=True`` (*out-of-fold*), each calibration sample is predicted by a model fitted without
it, as happens with new samples:

1. the samples are divided into folds;
2. the model of each source is fitted without one fold and predicts that fold;
3. after all folds, each source has one honest prediction per sample;
4. **one** final model is fitted to these predictions;
5. the models of the sources are fitted once more with all samples, and are the ones used for new
   data.

These are the same predictions as those of the set ``cv`` of the individual models. With
``oof=False``, the final model is fitted to the predictions of samples already seen. Its RMSECV
remains honest, because everything is fitted again within each fold, but the final model may trust
the wrong source.

Examples
--------
>>> from auto_datafusion import HighLevelFusion
>>> from auto_datafusion.datasets import load_recipe
>>> data = load_recipe("small_sample")
>>> result = HighLevelFusion(random_state=0, verbose=0).run(data.X, data.y)
>>> result.weights.index.tolist()
['source_1+source_2']
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LinearRegression

from ..models.base import Regressor, name_of
from ..preprocessing import AutoScaler
from ..results import ModelResult, Training
from ..tuning import Tuner
from ._checks import Problems, check_model, distribute, is_valid_model, label_of
from ._run import Run
from ._stages import SourceStage, apply_per_source, content_key
from .base import BaseFusion
from .mid import with_steps
from .model import FusedModel
from .results import flatten_metrics

__all__ = ["HighLevelFusion"]


class HighLevelFusion(BaseFusion):
    """Fuse the predictions of individual models with a final model.

    Parameters
    ----------
    model : regressor, default=LinearRegression()
        **Final model**: the one fitted to the fused matrix, in every combination. One model only; a
        list is refused. With ``LinearRegression``, its coefficients are the weights of the sources
        (``result.weights``).
        Values that are not optimized, such as ``RandomForestRegressor(n_estimators=300)``, are
        respected. Those that the tuner optimizes, such as ``C``, are ignored with a warning; ``space``
        states what is optimized. It cannot have ``preprocessing`` of its own, since that is the role
        of ``fused_preprocessing``. ``None`` is an error.
    source_models : regressor, dict or list, default=PLSRegression(scale=False)
        **Which model predicts the target from each source**, in one of three forms:

        * one model, e.g. ``SVR()``: used for all sources, each with its own hyperparameters;
        * a dictionary, e.g. ``{"xrf": SVR(), "nir": PLSRegression(scale=False)}``: the model of each
          source. All sources must be present;
        * a list, e.g. ``[PLSRegression(scale=False), SVR()]``: **all** candidates are tried in
          **every** source, and the one with the smallest cross-validation error in each source is
          used. The comparison is found in ``result.source_selection``.

        The models may have ``preprocessing`` of their own, executed after that of the source, e.g.
        ``Regressor(SVR(), AutoScaler())``. A list within the dictionary is refused, and ``None`` is an
        error.
    preprocessing : None, transformer, list of transformers or dict, default=None
        Steps applied to **each source**, before anything else. **The order of the list is the order
        of execution.** The same steps are used for all sources, unless a dictionary is given, e.g.
        ``{"xrf": PoissonScaler(), "nir": [SNV(), MeanCenter()]}``; sources absent from it receive
        no steps. ``None`` or ``False``: no steps. The models receive unscaled variables unless a
        scaling step is given here or in ``source_models``; SVM usually needs one.
    fused_preprocessing : transformer, list of transformers or None, default=AutoScaler()
        Steps applied to the **fused matrix**, before the final model. Omitted: ``AutoScaler()``. With
        ``LinearRegression``, it does not change the predictions. ``None`` or ``False`` turns it off:
        the matrix is used as it is, for new data as well.
    oof : bool, default=True
        Whether the final model is fitted to held-out (*out-of-fold*) predictions of the
        calibration samples, which is recommended. ``False`` uses predictions of samples that the
        models have already seen.
    tuner : Tuner or None, default=Tuner()
        **How** to optimize: a :class:`~auto_datafusion.tuning.Tuner` **without a model**, whose
        settings apply to all models of the fusion. Each model has its own independent
        optimization, with its own result. See the table below. ``None`` or ``False`` turns the
        optimization off: every model uses the values of its constructor, e.g. ``PLSRegression(4)``.
        The options ``cv``, ``random_state``, ``n_jobs`` and ``verbose`` belong to this class and are
        refused in the tuner.
    combinations : "all" or list of tuple, default="all"
        Combinations to be evaluated. ``"all"``: every combination of 2 or more sources (11 for 4
        sources). A list such as ``[("xrf", "nir")]`` restricts the work. The order of the sources
        is irrelevant. Sources are always evaluated on their own as well.
    cv : int or splitter, default=5
        Number of folds, with shuffled samples, or a scikit-learn splitter that holds out each
        sample exactly once. The folds are the same for all sources and combinations. If the samples
        have replicates, keep them in the same fold with ``PredefinedSplit(numbers)``, which receives
        the number of the fold of each row.
    random_state : int or None, default=None
        Seed of the folds, of the searches and of models that need one. With ``None``, each
        execution draws another seed and stores it in ``result.metadata``, so that the result may
        be reproduced.
    n_jobs : int or None, default=1
        Number of threads used within each optimization; -1 uses all cores. It does not change the
        result.
    verbose : {0, 1, 2}, default=1
        0 is silent, 1 reports the progress, 2 also reports each candidate of the searches.
    fused_per_source : bool, default=True
        Whether the steps of ``fused_preprocessing`` are executed in **each source** separately, the same
        steps for all, or in all columns together (``False``). ``AutoScaler()`` and the other steps that
        use only the values of each column give the same result. It matters for those that combine
        columns, such as ``SNV()`` or a PCA. They require ``False`` at this level, in which each source has a
        single column. It must be given by its name.

    Notes
    -----
    **Which models are accepted.** Any regressor with the methods ``fit``, ``predict``, ``get_params``
    and ``set_params``. PLS, SVM and RF have default intervals of optimization and are the most tested
    ones. Others, such as ``Ridge``, are optimized when ``space`` has an entry for them.

    **What the tuner does with each model.** The models state *what* is used and the tuner states
    *how* it is optimized:

    ==================================  =================  ========================  =====================
    ``tuner``                           SVM and RF         PLS                       MLR and others
    ==================================  =================  ========================  =====================
    ``Tuner()`` (default)               random search      all numbers from 1 to 10  only if in ``space``
    ``Tuner(search=GeneticSearch())``   genetic algorithm  all numbers from 1 to 10  only if in ``space``
    ``Tuner(search=GridSearch())``      default grid       all numbers from 1 to 10  only if in ``space``
    ``None`` or ``False``               constructor        constructor               constructor
    ==================================  =================  ========================  =====================

    The search space is separated by model, whose name is that of its class, and applies wherever that
    model appears::

        Tuner(space={
            "SVR": {"C": (0.1, 100, "log"), "epsilon": (0.01, 1, "log")},
            "PLSRegression": {"n_components": (1, 20)},
        })

    **What the space decides.** A model that is absent from ``space`` uses its default intervals. For a
    model that is present, **only** what is written is optimized or fixed, and everything else keeps the
    value of the constructor: with ``{"SVR": {}}``, the SVM is not optimized. To change one item
    and keep the others, start from the default space:
    ``{**Regressor(SVR()).default_space(), "kernel": "rbf"}``.
    ``Tuner(space={})``, without any entry, is an error, because it does not state what to optimize.

    **Number of optimizations** with 4 sources and 11 combinations:

    ===============================================  =======  ============  =====
    Configuration                                    Sources  Combinations  Total
    ===============================================  =======  ============  =====
    one model or dictionary, ``LinearRegression()``  4        0             4
    one model or dictionary, ``SVR()``               4        11            15
    list of 3, ``LinearRegression()``                12       0             12
    list of 3, ``SVR()``                             12       11            23
    ===============================================  =======  ============  =====

    Each source is optimized once and its model is used in all combinations.

    **What remains at the end** of each combination: one fitted model per source and one final
    model. New samples are predicted by the former, and the latter combines the predictions.

    **A list does not guarantee the best fusion.** It selects the best model of each source on its
    own. Models that are slightly worse alone may complement one another better.

    **Why the SVM is autoscaled in the examples and the RF is not.** The SVM compares samples by
    adding all variables, so that those with larger numbers dominate. A forest asks one question at
    a time, such as "is channel 5 greater than 120?". If the channel is divided by 10, the question
    becomes "greater than 12?" and separates the same samples. Autoscaling a forest is allowed, but
    has practically no effect.

    Examples
    --------
    Everything omitted: one PLS per source, held-out predictions and a linear regression, whose
    coefficients are the weights of the sources.

    >>> from auto_datafusion import HighLevelFusion
    >>> from auto_datafusion.datasets import load_recipe
    >>> data = load_recipe("small_sample")
    >>> result = HighLevelFusion(random_state=0, verbose=0).run(data.X, data.y)
    >>> result.weights.shape
    (1, 3)

    A dictionary with one model per source, and an SVM as the final model:

    >>> from auto_datafusion import AutoScaler, RandomSearch, Regressor, Tuner
    >>> from sklearn.cross_decomposition import PLSRegression
    >>> from sklearn.svm import SVR
    >>> fusion = HighLevelFusion(
    ...     model=SVR(),
    ...     source_models={
    ...         "source_1": Regressor(SVR(), AutoScaler()),
    ...         "source_2": PLSRegression(scale=False),
    ...     },
    ...     tuner=Tuner(search=RandomSearch(5)),
    ...     random_state=0,
    ...     verbose=0,
    ... )
    >>> result = fusion.run(data.X, data.y)
    >>> [result.sources[name].metadata["model"] for name in ("source_1", "source_2")]
    ['SVR', 'PLSRegression']

    A list, whose candidates are compared in every source, without optimizing the SVM:

    >>> candidates = [PLSRegression(scale=False), Regressor(SVR(C=10), AutoScaler())]
    >>> tuner = Tuner(space={"SVR": {}})
    >>> fusion = HighLevelFusion(source_models=candidates, tuner=tuner, random_state=0, verbose=0)
    >>> result = fusion.run(data.X, data.y)
    >>> len(result.source_selection), int(result.source_selection["selected"].sum())
    (4, 2)
    """

    level: ClassVar[str] = "high"
    _model_arguments: ClassVar[tuple[str, ...]] = ("model", "source_models")
    _source_argument: ClassVar[str | None] = "source_models"
    _source_moment: ClassVar[str] = "before its base model"

    def __init__(
        self,
        model: Any = LinearRegression(),
        source_models: Any = PLSRegression(scale=False),
        preprocessing: Any = None,
        fused_preprocessing: Any = AutoScaler(),
        oof: bool = True,
        tuner: Any = Tuner(),
        combinations: Any = "all",
        cv: Any = 5,
        random_state: int | None = None,
        n_jobs: int | None = 1,
        verbose: int = 1,
        *,
        fused_per_source: bool = True,
    ):
        self._store(
            model=model,
            source_models=source_models,
            preprocessing=preprocessing,
            fused_preprocessing=fused_preprocessing,
            oof=oof,
            tuner=tuner,
            combinations=combinations,
            cv=cv,
            random_state=random_state,
            n_jobs=n_jobs,
            verbose=verbose,
            fused_per_source=fused_per_source,
        )

    # ---------------------------------------------------------------------------- verification
    def _check_arguments(self, problems: Problems) -> None:
        """Verify ``oof`` and the models of the sources, in any of the three forms."""
        if not isinstance(self.oof, (bool, np.bool_)):
            problems.add(
                TypeError(
                    "oof must be True (held-out predictions, recommended) or False (predictions of "
                    f"samples already seen), got {self.oof!r}."
                )
            )
        given = self.source_models
        if isinstance(given, (list, tuple)):
            if not given:
                problems.add("source_models received an empty list. Give at least one model.")
            models = {f"source_models[{k}]": model for k, model in enumerate(given)}
        elif isinstance(given, Mapping):
            models = {f"source_models[{name!r}]": model for name, model in given.items()}
        else:
            models = {"source_models": given}
        for name, model in models.items():
            if isinstance(model, (list, tuple)):
                problems.add(
                    TypeError(
                        f"{name} is a list, but each entry must be a single model. To compare "
                        "models, use a list instead of the dictionary, e.g. source_models="
                        "[PLSRegression(scale=False), SVR()], whose candidates are tried in all sources."
                    )
                )
                continue
            with problems.record():
                check_model(model, name, PLSRegression(scale=False))

    def _source_candidates(
        self, names: Sequence[str], steps: dict[str, list[Any]], fused: list[Any], problems: Problems
    ) -> dict[str, list[Regressor]]:
        """Return the candidates of each source, with all their preprocessing steps."""
        if isinstance(self.source_models, (list, tuple)):
            given: dict[str, Any] = dict.fromkeys(names, list(self.source_models))
        else:
            single = distribute(self.source_models, names, "source_models", True, problems)
            given = {name: [model] for name, model in single.items()}
        return {
            name: [with_steps(model, steps[name]) for model in models if is_valid_model(model)]
            for name, models in given.items()
        }

    def _model_groups(self, candidates: dict[str, list[Regressor]]) -> dict[str, list[Regressor]]:
        """Return the final model and those of the sources."""
        return {"model": [self.model], **_by_argument(self.source_models, candidates)}

    def _check_groups(self, candidates: dict[str, list[Regressor]], shared: Any) -> None:
        """Refuse candidates that would give the same model."""
        models = next(iter(candidates.values()))
        seen: dict[str, int] = {}
        for number, model in enumerate(models, start=1):
            key = content_key(shared.without_ignored_values(model))
            if key in seen:
                raise ValueError(
                    f"Candidates {seen[key]} and {number} of source_models are the same model "
                    f"({name_of(model)}) once the hyperparameters optimized by the tuner are "
                    "disregarded. Remove one of them."
                )
            seen[key] = number

    def _rehearse(self, combination: tuple[str, ...], run: Run) -> int:
        """Verify the final model with columns similar to predictions of the target."""
        noise = np.random.RandomState(0).normal(size=(run.target.size, len(combination)))
        simulated = run.target[:, None] + 0.3 * run.target.std() * noise
        steps = apply_per_source(run.fused_steps, combination, [1] * len(combination), run.per_source)
        return self._rehearse_surrogate(simulated, steps, run)

    # -------------------------------------------------------------------------------- training
    def _fit(self, combination: tuple[str, ...], run: Run) -> tuple[Training, FusedModel]:
        """Fit the final model to held-out predictions, or to those of samples already seen."""
        trainings = {name: self._trained(name, run) for name in combination}
        if not self.oof:
            encoders = [clone(training.model) for training in trainings.values()]
            return self._fit_staged(combination, encoders, "predict", run, len(combination))

        held_out = pd.DataFrame({name: training.held_out for name, training in trainings.items()})
        steps = apply_per_source(run.fused_steps, combination, [1] * len(combination), run.per_source)
        model = clone(run.final).set_params(preprocessing=steps or None)
        estimator = run.shared.assign(model, run.settings, len(combination))
        training = self._train(estimator, held_out, run)
        complete = {name: training.model for name, training in trainings.items()}
        stage = SourceStage(run.layout, combination, list(complete.values()), "predict")
        stage.adopt(complete, run.joined(combination))
        return training, FusedModel(training.model, stage, run.layout, self.level, separate=True)

    def _extras(self, run: Run, fusions: dict[tuple[str, ...], ModelResult]) -> dict[str, Any]:
        """Report the comparison of candidates and the weights of the sources."""
        rows = []
        for entry in run.selection:
            entry = dict(entry)
            figures = flatten_metrics(entry.pop("result"))
            rows.append({**entry, **figures})
        extras: dict[str, Any] = {"source_selection": pd.DataFrame(rows)}
        if isinstance(run.final.model, LinearRegression):
            extras["weights"] = _weights(fusions, run)
        return extras


def _weights(fusions: Mapping[tuple[str, ...], ModelResult], run: Run) -> pd.DataFrame:
    """Express the final linear models in the original unit of the predictions.

    The steps of the fused matrix change the coefficients of the estimator. The weights are recovered
    from the relation between the predictions of the sources and the output of the final model, which
    is exact as long as the steps treat each column separately.
    """
    rows = {}
    for combination, result in fusions.items():
        model = result.model
        joined = run.joined(combination)
        if model._separate:
            columns = np.column_stack([run.trainings[name].held_out for name in combination])
            output = model.final_model_.predict(pd.DataFrame(columns, columns=list(combination)))
        else:
            columns = np.hstack(model._stage.encode(joined))
            output = model.predict(joined)
        center = columns.mean(axis=0)
        design = np.column_stack([np.ones(len(columns)), columns - center])
        solution, *_ = np.linalg.lstsq(design, output, rcond=None)
        row = {"intercept": np.nan}
        # Steps that mix the columns, such as SNV, do not correspond to one weight per source.
        if np.abs(design @ solution - output).max() <= 1e-6 * run.target.std():
            weights = solution[1:]
            # A coefficient of zero, common with positive=True, must not become a rounding error.
            weights = np.where(np.abs(weights) < 1e-12 * np.abs(weights).max(), 0.0, weights)
            row = {"intercept": solution[0] - weights @ center}
            row.update(zip(combination, weights, strict=True))
        rows[label_of(combination)] = row
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = "combination"
    return table.reindex(columns=["intercept", *run.layout.names])


def _by_argument(
    value: Any, candidates: dict[str, list[Regressor]]
) -> dict[str, list[Regressor]]:
    """Associate the models of the sources with the text of ``source_models`` that contains them."""
    if isinstance(value, Mapping):
        return {f"source_models[{name!r}]": models for name, models in candidates.items()}
    models = next(iter(candidates.values()), [])
    if isinstance(value, (list, tuple)):  # The same candidates are tried in all sources.
        return {f"source_models[{position}]": [model] for position, model in enumerate(models)}
    return {"source_models": models}
