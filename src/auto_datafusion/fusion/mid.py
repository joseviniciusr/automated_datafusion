"""Mid-level fusion: the scores of each source in a single matrix.

Purpose
-------
:class:`MidLevelFusion` summarizes each source by the scores of a PLS model with the best number of
latent variables, and fits a final model to the scores of all sources.

Position in the architecture
----------------------------
It is a subclass of :class:`~auto_datafusion.fusion.base.BaseFusion` in which each source delivers
the output of ``transform`` of its model::

    xrf (100 x 700) --PLS, 5 LVs--> 5 scores --+
                                               +--> 100 x 8 --fused_preprocessing--> final model
    nir (100 x 300) --PLS, 3 LVs--> 3 scores --+

Validation
----------
The scores depend on the target, because PLS uses it to find the latent variables. Hence the PLS of
each source is **fitted again within each fold**, only with the training samples. The number of
latent variables, chosen once for each source, is kept.

There is no option ``oof`` at this level. The scores of different folds lie on different axes: the
second latent variable of one fold is not the second one of another, so that held-out scores cannot
form a single column.

Examples
--------
>>> from auto_datafusion import MidLevelFusion
>>> from auto_datafusion.datasets import load_recipe
>>> data = load_recipe("small_sample")
>>> result = MidLevelFusion(random_state=0, verbose=0).run(data.X, data.y)
>>> model = result["source_1", "source_2"].model
>>> len(model.features) == sum(result.n_scores.values())
True
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

import numpy as np
from sklearn.base import clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LinearRegression

from ..models.base import Regressor, name_of
from ..preprocessing import AutoScaler, as_steps
from ..results import ModelResult, Training
from ..tuning import Tuner
from ._checks import Problems, check_model, distribute, is_valid_model
from ._run import Run
from ._stages import apply_per_source
from .base import BaseFusion
from .model import FusedModel

__all__ = ["MidLevelFusion"]


class MidLevelFusion(BaseFusion):
    """Fuse the scores of the sources and fit one model to them.

    Parameters
    ----------
    model : regressor, default=LinearRegression()
        **Final model**: the one fitted to the fused matrix, in every combination. One model only; a
        list is refused. ``LinearRegression`` gives one coefficient to each score.
        Values that are not optimized, such as ``RandomForestRegressor(n_estimators=300)``, are
        respected. Those that the tuner optimizes, such as ``C``, are ignored with a warning; ``space``
        states what is optimized. It cannot have ``preprocessing`` of its own, since that is the role
        of ``fused_preprocessing``. ``None`` is an error.
    extractor : regressor or dict, default=PLSRegression(scale=False)
        Model that provides the **scores of each source**. The number of latent variables is selected
        by cross-validation, from 1 to 10, separately for each source. ``space`` changes the interval or
        fixes the number, and ``tuner=None`` uses that of each model, e.g. ``PLSRegression(4)``. A
        dictionary gives one model per source, and all sources must be present:
        ``{"xrf": Regressor(PLSRegression(scale=False), AutoScaler()), "nir": PLSRegression(scale=False)}``.
        The steps of the model are executed after those of ``preprocessing``. A list is refused, and
        ``None`` is an error. Any regressor with the method ``transform`` is accepted.
    preprocessing : None, transformer, list of transformers or dict, default=None
        Steps applied to **each source**, before anything else. **The order of the list is the order
        of execution.** The same steps are used for all sources, unless a dictionary is given, e.g.
        ``{"xrf": PoissonScaler(), "nir": [SNV(), MeanCenter()]}``; sources absent from it receive
        no steps. ``None`` or ``False``: no steps. The PLS models receive unscaled variables unless a
        scaling step is given here or in ``extractor``.
    fused_preprocessing : transformer, list of transformers or None, default=AutoScaler()
        Steps applied to the **fused matrix**, before the final model. Omitted: ``AutoScaler()``,
        which gives every score mean 0 and deviation 1. ``None`` or ``False`` turns it off: the matrix
        is used as it is, for new data as well.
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

    **Number of optimizations** with 4 sources and 11 combinations: 4 for the PLS models of the
    sources and, if the final model has hyperparameters, 11 for the combinations. The number of
    latent variables is not searched again in the combinations.

    **Individual models** of ``result.sources`` are the PLS models themselves, whose scores are
    fused.

    **Limit of the verifications.** ``LinearRegression`` requires fewer columns than samples, and the
    number of scores is known only after the optimization of the sources. If the limit is exceeded,
    the combination is registered in ``failures``.

    Examples
    --------
    Everything omitted: one PLS per source, autoscaled scores and a linear regression.

    >>> from auto_datafusion import MidLevelFusion
    >>> from auto_datafusion.datasets import load_recipe
    >>> data = load_recipe("reference_linear")
    >>> result = MidLevelFusion(random_state=0, verbose=0).run(data.X, data.y)
    >>> sorted(result.n_scores)
    ['source_1', 'source_2', 'source_3']

    A random forest as the final model. Only the number of latent variables is optimized, because the
    space has an empty entry for the forest:

    >>> from auto_datafusion import Tuner
    >>> from sklearn.ensemble import RandomForestRegressor
    >>> fusion = MidLevelFusion(
    ...     model=RandomForestRegressor(n_estimators=20),
    ...     tuner=Tuner(space={"RandomForestRegressor": {}}),
    ...     random_state=0,
    ...     verbose=0,
    ... )
    >>> result = fusion.run(data.X, data.y)
    >>> result.best.best_params, list(result.sources["source_1"].best_params)
    ({}, ['n_components'])
    """

    level: ClassVar[str] = "mid"
    _late_size: ClassVar[bool] = True
    _model_arguments: ClassVar[tuple[str, ...]] = ("model", "extractor")
    _source_argument: ClassVar[str | None] = "extractor"
    _source_moment: ClassVar[str] = "before its extractor"
    _simulated_columns: ClassVar[int] = 3

    def __init__(
        self,
        model: Any = LinearRegression(),
        extractor: Any = PLSRegression(scale=False),
        preprocessing: Any = None,
        fused_preprocessing: Any = AutoScaler(),
        tuner: Any = Tuner(),
        combinations: Any = "all",
        cv: Any = 5,
        random_state: int | None = None,
        n_jobs: int | None = 1,
        verbose: int = 1,
    ):
        self._store(
            model=model,
            extractor=extractor,
            preprocessing=preprocessing,
            fused_preprocessing=fused_preprocessing,
            tuner=tuner,
            combinations=combinations,
            cv=cv,
            random_state=random_state,
            n_jobs=n_jobs,
            verbose=verbose,
        )

    def _check_arguments(self, problems: Problems) -> None:
        """Verify the models that provide the scores."""
        if isinstance(self.extractor, (list, tuple)):
            problems.add(
                TypeError(
                    "extractor accepts one model for all sources, or a dictionary with one model "
                    f"per source, got {type(self.extractor).__name__}."
                )
            )
            return
        for name, model in _named(self.extractor, "extractor").items():
            with problems.record():
                check_model(model, name, PLSRegression(scale=False))
                if not hasattr(model, "transform"):
                    raise ValueError(
                        f"{name}={name_of(model)}() does not provide scores. Use "
                        "PLSRegression(scale=False), or HighLevelFusion to fuse the predictions of this "
                        "model."
                    )

    def _source_candidates(
        self, names: Sequence[str], steps: dict[str, list[Any]], fused: list[Any], problems: Problems
    ) -> dict[str, list[Regressor]]:
        """Return the extractor of each source, with all its preprocessing steps."""
        given = distribute(self.extractor, names, "extractor", True, problems)
        return {
            name: [with_steps(model, steps[name])]
            for name, model in given.items()
            if is_valid_model(model)
        }

    def _model_groups(self, candidates: dict[str, list[Regressor]]) -> dict[str, list[Regressor]]:
        """Return the final model and those of the sources."""
        return {"model": [self.model], **by_argument(self.extractor, "extractor", candidates)}

    def _rehearse(self, combination: tuple[str, ...], run: Run) -> int:
        """Verify the final model with simulated scores.

        Their number is the smallest one that may occur or, for sources already trained, the real one.
        """
        sizes = [
            self._width(name, run)
            if name in run.trainings
            else run.shared.smallest_value(run.candidates[name][0], run.settings, run.layout.widths[name])
            for name in combination
        ]
        simulated = np.random.RandomState(0).normal(size=(run.target.size, sum(sizes)))
        steps = apply_per_source(run.fused_steps, combination, sizes)
        return self._rehearse_surrogate(simulated - simulated.mean(axis=0), steps, run)

    def _fit(self, combination: tuple[str, ...], run: Run) -> tuple[Training, FusedModel]:
        """Fit the final model to the scores, which are computed again within each fold."""
        encoders = [clone(self._trained(name, run).model) for name in combination]
        width = sum(self._width(name, run) for name in combination)
        return self._fit_staged(combination, encoders, "transform", run, width)

    def _extras(self, run: Run, fusions: dict[tuple[str, ...], ModelResult]) -> dict[str, Any]:
        """Report the number of scores of each source."""
        return {"n_scores": {name: self._width(name, run) for name in run.trainings}}

    @staticmethod
    def _width(name: str, run: Run) -> int:
        """Return the number of scores that a source provides."""
        data = run.layout.as_given(name, run.blocks[name][:2])
        return int(run.trainings[name].model.transform(data).shape[1])


def with_steps(model: Regressor, steps: list[Any]) -> Regressor:
    """Return a copy of a model that executes ``steps`` before its own preprocessing steps.

    Parameters
    ----------
    model : Regressor
        Model given by the user, which is not modified.
    steps : list of transformers
        Steps of the argument ``preprocessing``.

    Returns
    -------
    Regressor
        Copy with all the steps.

    Examples
    --------
    >>> from auto_datafusion import AutoScaler, Regressor, SNV
    >>> from sklearn.cross_decomposition import PLSRegression
    >>> from auto_datafusion.fusion.mid import with_steps
    >>> with_steps(Regressor(PLSRegression(scale=False), AutoScaler()), [SNV()]).preprocessing
    [SNV(), AutoScaler()]
    """
    return clone(model).set_params(preprocessing=[*steps, *as_steps(model.preprocessing)] or None)


def by_argument(
    value: Any, argument: str, candidates: dict[str, list[Regressor]]
) -> dict[str, list[Regressor]]:
    """Associate the models of the sources with the text of the argument that contains them.

    Parameters
    ----------
    value : Regressor, dict or list
        Argument given by the user.
    argument : str
        Name of the argument.
    candidates : dict of str to list of Regressor
        Models of each source.

    Returns
    -------
    dict of str to list of Regressor
        One entry per item of a dictionary or of a list, or a single one.

    Examples
    --------
    >>> from sklearn.cross_decomposition import PLSRegression
    >>> from auto_datafusion import Regressor
    >>> from auto_datafusion.fusion.mid import by_argument
    >>> pls = Regressor(PLSRegression(scale=False))
    >>> list(by_argument({"xrf": pls}, "extractor", {"xrf": [pls]}))
    ["extractor['xrf']"]
    """
    if isinstance(value, Mapping):
        return {f"{argument}[{name!r}]": models for name, models in candidates.items()}
    models = next(iter(candidates.values()), [])
    if isinstance(value, (list, tuple)):  # The same candidates are tried in all sources.
        return {f"{argument}[{position}]": [model] for position, model in enumerate(models)}
    return {argument: models}


def _named(value: Any, argument: str) -> dict[str, Any]:
    """Associate each model with the text that identifies it in messages."""
    if isinstance(value, Mapping):
        return {f"{argument}[{name!r}]": model for name, model in value.items()}
    return {argument: value}
