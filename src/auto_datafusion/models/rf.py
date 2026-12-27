"""Random forest regression.

Purpose
-------
A random forest averages many decision trees, each fitted to a bootstrap sample and restricted to
a random subset of variables at every split. It describes nonlinear relationships and
interactions and requires little adjustment.

Position in the architecture
----------------------------
:class:`RFRegressor` wraps :class:`sklearn.ensemble.RandomForestRegressor`.

Hyperparameters
---------------
The number of trees is not a hyperparameter in the usual sense: more trees never worsen the
expected error, they only take longer. It is therefore fixed at 100 and searched only when requested
explicitly, e.g. ``space={**RFRegressor.default_space(), "n_estimators": (50, 500)}``. The default
search covers ``max_features``, ``min_samples_leaf`` and ``max_depth``.

Forests are the slowest models of the package, hence their default random search tries 30
candidates instead of 60. Parallel execution is controlled by ``n_jobs`` of the
:class:`~auto_datafusion.tuning.Tuner`; the forest itself uses a single process, because
two levels of parallelism compete for the same cores.

Reproducibility
---------------
Set ``random_state`` in the model or in the tuner to obtain the same forest in every execution.

Examples
--------
>>> from auto_datafusion import RFRegressor
>>> from auto_datafusion.datasets import load_recipe
>>> data = load_recipe("reference_linear")
>>> X, y = data.X["source_2"], data.y
>>> model = RFRegressor(n_estimators=20, random_state=0).fit(X, y)
>>> model.predict(X).shape
(120,)
"""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
from sklearn.base import RegressorMixin
from sklearn.ensemble import RandomForestRegressor

from ..spaces import Choice, Integer, Real
from .base import BaseModel

__all__ = ["RFRegressor"]


class RFRegressor(RegressorMixin, BaseModel):
    """Random forest regression with preprocessing.

    Parameters
    ----------
    n_estimators : int, default=100
        Number of trees.
    max_depth : int or None, default=None
        Maximum depth of the trees; unlimited when ``None``.
    min_samples_split : int or float, default=2
        Minimum number (or fraction) of samples required to split a node.
    min_samples_leaf : int or float, default=1
        Minimum number (or fraction) of samples in a leaf.
    max_features : float, int, {"sqrt", "log2"} or None, default=1.0
        Fraction (or number) of variables examined at each split.
    bootstrap : bool, default=True
        Whether each tree is fitted to a bootstrap sample.
    random_state : int or None, default=None
        Seed of the forest.
    preprocessing : None, transformer or list of transformers, default=None
        Steps applied to ``X``. **The order of the list is the order of execution**: with
        ``[SNV(), MeanCenter()]``, SNV is applied first. The steps are learned from calibration
        and propagated to new data in the same order.

    Attributes
    ----------
    estimator_ : sklearn.ensemble.RandomForestRegressor
        Fitted estimator.
    preprocessing_ : PreprocessingChain
        Fitted preprocessing steps.
    preprocessing_steps_ : list of str
        Names of the steps in the order of execution.

    Examples
    --------
    >>> from auto_datafusion import RFRegressor
    >>> RFRegressor(max_depth=4).get_params()["n_estimators"]
    100
    """

    parameter_kinds: ClassVar[dict[str, str]] = {
        "n_estimators": "integer",
        "max_depth": "integer",
        "min_samples_split": "integer",
        "min_samples_leaf": "integer",
        "max_features": "real",
        "bootstrap": "categorical",
    }
    main_parameters: ClassVar[tuple[str, ...]] = (
        "n_estimators",
        "max_depth",
        "min_samples_leaf",
        "max_features",
    )
    default_n_iter: ClassVar[int] = 30

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int | None = None,
        min_samples_split: int | float = 2,
        min_samples_leaf: int | float = 1,
        max_features: float | int | str | None = 1.0,
        bootstrap: bool = True,
        random_state: int | None = None,
        preprocessing: Any = None,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.random_state = random_state
        self.preprocessing = preprocessing

    @classmethod
    def default_space(cls) -> dict[str, Any]:
        """Return the default search space.

        Returns
        -------
        dict
            ``max_features`` from 0.05 to 0.5 (logarithmic), ``min_samples_leaf`` from 1 to 10 and
            ``max_depth`` among unlimited, 4, 8 and 12. An exhaustive search tries 16 candidates:
            4 values of ``max_features`` (0.05, 0.11, 0.23 and 0.5) and 4 of ``min_samples_leaf``
            (1, 2, 5 and 10), with unlimited depth, because the size of the leaves already limits
            the trees.
        """
        return {
            "max_features": Real(0.05, 0.5, log=True, points=4),
            "min_samples_leaf": Integer(1, 10, points=4),
            "max_depth": Choice((None, 4, 8, 12), grid=(None,)),
        }

    @staticmethod
    def _effective_value(name: str, value: Any, n_features: int) -> Any:
        """Convert ``max_features`` to the number of variables, by the rules of scikit-learn."""
        if name != "max_features" or (isinstance(value, int) and not isinstance(value, bool)):
            return value
        if value is None:
            return n_features
        if isinstance(value, float):
            return max(1, int(value * n_features))
        functions = {"sqrt": np.sqrt, "log2": np.log2}
        return max(1, int(functions[value](n_features))) if value in functions else value

    def _make_estimator(self) -> RandomForestRegressor:
        """Create the estimator, restricted to one process."""
        parameters = self.get_params(deep=False)
        parameters.pop("preprocessing")
        return RandomForestRegressor(n_jobs=1, **parameters)
