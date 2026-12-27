"""Low-level fusion: the variables of all sources in a single matrix.

Purpose
-------
:class:`LowLevelFusion` places the preprocessed variables of the sources side by side and fits one
model to the resulting matrix. The model has access to the original information of all sources and
may explore relations between channels of different techniques.

Position in the architecture
----------------------------
It is the simplest subclass of :class:`~auto_datafusion.fusion.base.BaseFusion`: each source
delivers its own variables and there are no intermediate models::

    xrf (100 x 700) --preprocessing--> 700 columns --+
                                                     +--> 100 x 1000 --fused_preprocessing--> model
    nir (100 x 300) --preprocessing--> 300 columns --+

Scale of the sources
--------------------
Without scaling, the source with larger numbers dominates PLS and SVM, whatever its relevance. The
options of ``fused_preprocessing`` differ in what they equalize:

=======================  ======================================================================
Option                   Effect
=======================  ======================================================================
``AutoScaler()``         every **column** has variance 1; a source with 700 columns still has
                         more total variance than another with 300
``FrobeniusScaler()``    every **source** has total variance 1; differences between the channels
                         of a source are preserved
``None``                 nothing is equalized
=======================  ======================================================================

Scaling columns before fusion is undone by the default ``AutoScaler()``, which gives every column
the same variance. A warning is issued in this case, e.g. with ``PoissonScaler`` in
``preprocessing``.

Examples
--------
>>> from auto_datafusion import LowLevelFusion
>>> from auto_datafusion.datasets import load_recipe
>>> data = load_recipe("small_sample")
>>> result = LowLevelFusion(random_state=0, verbose=0).run(data.X, data.y)
>>> result["source_1", "source_2"].metadata["n_variables"] == sum(x.shape[1] for x in data.X.values())
True
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, ClassVar

from sklearn.base import clone

from .._validation import located
from ..models import PLSRegressor
from ..models.base import BaseModel
from ..preprocessing import (
    AutoScaler,
    FrobeniusScaler,
    MeanCenter,
    MinMaxScaler,
    ParetoScaler,
    PoissonScaler,
    PreprocessingChain,
)
from ..results import Training, rehearse
from ..tuning import Tuner
from ._checks import Problems
from ._optimization import FixedFolds
from ._run import Run
from .base import BaseFusion
from .model import FusedModel

__all__ = ["LowLevelFusion"]

# Steps that multiply or shift whole columns, whose scale is replaced by a later autoscaling.
_COLUMN_STEPS = (MeanCenter, AutoScaler, ParetoScaler, PoissonScaler, MinMaxScaler, FrobeniusScaler)


class LowLevelFusion(BaseFusion):
    """Fuse the variables of the sources and fit one model to them.

    Parameters
    ----------
    model : PLSRegressor, SVMRegressor, RFRegressor or MLRRegressor, default=PLSRegressor()
        **Final model**: the one fitted to the fused matrix, in every combination. One model only; a
        list is refused. ``MLRRegressor`` is possible only with fewer
        variables than samples.
        Values that are not optimized, such as ``RFRegressor(n_estimators=300)``, are respected.
        Those that the tuner optimizes, such as ``C``, are ignored with a warning; ``space`` states
        what is optimized. It cannot have ``preprocessing`` of its own, since that is the role of
        ``fused_preprocessing``. ``None`` is an error.
    preprocessing : None, transformer, list of transformers or dict, default=None
        Steps applied to **each source**, before anything else. **The order of the list is the order
        of execution.** The same steps are used for all sources, unless a dictionary is given, e.g.
        ``{"xrf": PoissonScaler(), "nir": [SNV(), MeanCenter()]}``; sources absent from it receive
        no steps. ``None`` or ``False``: no steps. Scaling steps are
        undone by the default ``fused_preprocessing``, with a warning.
    fused_preprocessing : transformer, list of transformers or None, default=AutoScaler()
        Steps applied to the **fused matrix**, before the final model. Omitted:
        ``AutoScaler()``, which gives every column mean 0 and deviation 1. ``FrobeniusScaler()``
        gives every **source** a total variance of 1 instead.
        ``None`` or ``False`` turns it off: the matrix is used as it is, for new data as well.
    tuner : Tuner or None, default=Tuner()
        **How** to optimize: a :class:`~auto_datafusion.tuning.Tuner` **without a model**, whose
        settings apply to all models of the fusion. Each model has its own independent
        optimization, with its own result. See the table below. ``None`` or ``False`` turns the
        optimization off: every model uses the values of its constructor, e.g. ``PLSRegressor(4)``.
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
    **What the tuner does with each model.** The models state *what* is used and the tuner states
    *how* it is optimized:

    ==================================  ======================  ==========================  ===========
    ``tuner``                           SVM and RF              PLS                         MLR
    ==================================  ======================  ==========================  ===========
    ``Tuner()`` (default)               random search           all numbers from 1 to 10    nothing
    ``Tuner(search=GeneticSearch())``   genetic algorithm       all numbers from 1 to 10    nothing
    ``Tuner(search=GridSearch())``      default grid            all numbers from 1 to 10    nothing
    ``None`` or ``False``               constructor values      constructor value           nothing
    ==================================  ======================  ==========================  ===========

    The search space is separated by model, and applies wherever that model appears::

        Tuner(space={
            "SVMRegressor": {"C": (0.1, 100, "log"), "epsilon": (0.01, 1, "log")},
            "PLSRegressor": {"n_components": (1, 20)},
        })

    **What the space decides.** A model that is absent from ``space`` uses its default intervals. For a
    model that is present, **only** what is written is optimized or fixed, and everything else keeps the
    value of the constructor: with ``{"SVMRegressor": {}}``, the SVM is not optimized. To change one item
    and keep the others, start from the default space:
    ``{**SVMRegressor.default_space(), "kernel": "rbf"}``.
    ``Tuner(space={})``, without any entry, is an error, because it does not state what to optimize.

    **Number of optimizations** with 4 sources and 11 combinations: 4 for the sources, which serve
    only as a reference, and 11 for the combinations. With ``MLRRegressor``, none.

    **Single sources** go through the same steps as the combinations, ``fused_preprocessing``
    included. Otherwise, a fusion might seem advantageous only because of the scaling.

    **Validation.** All preprocessing steps are learned again within each fold.

    Examples
    --------
    Everything omitted: autoscaled columns and a PLS with 1 to 10 latent variables tested.

    >>> from auto_datafusion import LowLevelFusion
    >>> from auto_datafusion.datasets import load_recipe
    >>> data = load_recipe("reference_linear")
    >>> cal = {name: X[:90] for name, X in data.X.items()}
    >>> new = {name: X[90:] for name, X in data.X.items()}
    >>> result = LowLevelFusion(random_state=0, verbose=0).run(cal, data.y[:90], new, data.y[90:])
    >>> len(result.sources), len(result.fusions)
    (3, 4)
    >>> result.predict(new).shape
    (30,)

    One preprocessing per source, blocks of equal variance and only one combination:

    >>> from auto_datafusion import FrobeniusScaler, PoissonScaler, SNV
    >>> fusion = LowLevelFusion(
    ...     preprocessing={"source_1": PoissonScaler(), "source_2": SNV()},
    ...     fused_preprocessing=FrobeniusScaler(),
    ...     combinations=[("source_1", "source_2")],
    ...     random_state=0,
    ...     verbose=0,
    ... )
    >>> list(fusion.run(cal, data.y[:90]).fusions)
    [('source_1', 'source_2')]
    """

    level: ClassVar[str] = "low"

    def __init__(
        self,
        model: Any = PLSRegressor(),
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
            preprocessing=preprocessing,
            fused_preprocessing=fused_preprocessing,
            tuner=tuner,
            combinations=combinations,
            cv=cv,
            random_state=random_state,
            n_jobs=n_jobs,
            verbose=verbose,
        )

    def _source_candidates(
        self, names: Sequence[str], steps: dict[str, list[Any]], fused: list[Any], problems: Problems
    ) -> dict[str, list[BaseModel]]:
        """Use the final model for the sources as well, with the same steps of the combinations."""
        if not isinstance(self.model, BaseModel):
            return {}
        return {
            name: [clone(self.model).set_params(preprocessing=[*steps[name], *fused] or None)]
            for name in names
        }

    def _model_groups(self, candidates: dict[str, list[BaseModel]]) -> dict[str, list[BaseModel]]:
        """Return the only model of this level."""
        return {"model": [self.model]}

    def _encoders(self, combination: tuple[str, ...], run: Run) -> list[Any]:
        """Return the preprocessing steps of each source."""
        return [PreprocessingChain(run.source_steps[name]) for name in combination]

    def _rehearse(self, combination: tuple[str, ...], run: Run) -> int:
        """Execute all steps, which do not include any model, and verify the final model."""
        model = self._stage_model(combination, self._encoders(combination, run), "transform", run)
        settings = run.settings
        chain = rehearse(
            run.shared.assign(model, settings, self._width(combination, run)),
            run.joined(combination),
            run.target,
            FixedFolds(settings.folds),
            settings.random_state,
        )
        test = run.joined_test(combination)
        if test is not None:
            with located("X_test"):
                chain.transform(test.to_numpy())
        return chain.n_features_out_

    def _fit(self, combination: tuple[str, ...], run: Run) -> tuple[Training, FusedModel]:
        """Fit the final model to the variables of the sources."""
        encoders, width = self._encoders(combination, run), self._width(combination, run)
        return self._fit_staged(combination, encoders, "transform", run, width)

    @staticmethod
    def _width(combination: tuple[str, ...], run: Run) -> int:
        """Return the number of columns of the joined table."""
        return sum(run.layout.widths[name] for name in combination)

    def _notices(self, run: Run) -> list[str]:
        """Warn about scaling steps of the sources that the autoscaling of the matrix undoes."""
        position = next(
            (k for k, step in enumerate(run.fused_steps) if type(step) is AutoScaler), None
        )
        if position is None or not _only_columns(run.fused_steps[:position]):
            return []
        undone: dict[str, list[str]] = {}
        for name, steps in run.source_steps.items():
            for step in reversed(steps):
                if not isinstance(step, _COLUMN_STEPS):
                    break  # The scale influenced the result of this step and is not entirely lost.
                if not isinstance(step, (MeanCenter, AutoScaler)):
                    undone.setdefault(type(step).__name__, []).append(name)
        return [
            f"The scaling of {scaler} ({', '.join(dict.fromkeys(names))}) has no effect: the AutoScaler "
            "of fused_preprocessing gives all columns the same variance afterwards. To preserve it, "
            "use fused_preprocessing=FrobeniusScaler() or fused_preprocessing=None."
            for scaler, names in undone.items()
        ]


def _only_columns(steps: Sequence[Any]) -> bool:
    """Tell whether all steps treat each column separately."""
    return all(isinstance(step, _COLUMN_STEPS) for step in steps)
