"""Model produced by a fusion.

Purpose
-------
:class:`FusedModel` gathers everything needed to predict new samples from several sources: the
preprocessing of each source, the models that provide scores or predictions, the preprocessing of
the fused matrix and the final model. All of them keep the values learned from calibration.

Position in the architecture
----------------------------
Instances are created by the data fusion classes and are found in
``result["xrf", "nir"].model``. The class offers three views of the same data::

    dictionary --join--> joined table --------fused_matrix--------> matrix of the estimator --> y
    {"xrf": X1, ...}     "xrf:1.02", ...      (scores, predictions,
                                               scaling)

The first is the most convenient for predictions. The second is a single table, as required by
libraries that inspect models, such as SHAP. The third is what the scikit-learn estimator receives,
and its columns are described by ``features``.

Examples
--------
>>> from auto_datafusion import LowLevelFusion
>>> from auto_datafusion.datasets import load_recipe
>>> data = load_recipe("small_sample")
>>> result = LowLevelFusion(random_state=0, verbose=0).run(data.X, data.y)
>>> model = result["source_1", "source_2"].model
>>> model.features["source"].value_counts(sort=False).to_dict() == {
...     name: table.shape[1] for name, table in data.X.items()
... }
True
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from .._validation import check_same_index, check_y, located
from ..models.base import name_of
from ..preprocessing import PreprocessingChain
from ..tasks import get_task_profile
from ._checks import SourceLayout, check_new_data, label_of
from ._stages import PerSource, SourceStage

__all__ = ["FusedModel"]


class FusedModel:
    """Fitted model that predicts from several sources.

    Instances are created by the data fusion classes.

    Parameters
    ----------
    final_model : Regressor
        Fitted final model.
    stage : SourceStage
        Fitted calculations that precede the final model.
    layout : SourceLayout
        Columns of each source.
    level : {"low", "mid", "high"}
        Level of the fusion.
    separate : bool
        Whether the final model was fitted to held-out predictions, in which case the calculations
        of ``stage`` are not part of it.

    Attributes
    ----------
    combination : tuple of str
        Sources used.
    level : str
        Level of the fusion.
    final_model_ : Regressor
        Final model of this package. PLS offers, for instance, ``vip_scores()``.
    source_models_ : dict of str to Regressor
        Model of each source: the extractor that provides the scores (mid level) or the one that provides
        the predictions (high level). Empty at low level.
    source_preprocessing_ : dict of str to PreprocessingChain or None
        Fitted preprocessing of each source; ``None`` for sources without preprocessing.
    fused_preprocessing_ : PreprocessingChain or None
        Fitted preprocessing of the fused matrix; ``None`` when it was turned off.

    Examples
    --------
    >>> from auto_datafusion import HighLevelFusion
    >>> from auto_datafusion.datasets import load_recipe
    >>> data = load_recipe("small_sample")
    >>> result = HighLevelFusion(random_state=0, verbose=0).run(data.X, data.y)
    >>> model = result["source_1", "source_2"].model
    >>> model
    FusedModel(source_1+source_2, high level, LinearRegression)
    >>> model.features
                    column    source    variable
    0  source_1:prediction  source_1  prediction
    1  source_2:prediction  source_2  prediction
    >>> model.predict(data.X).shape
    (30,)
    """

    def __init__(
        self,
        final_model: Any,
        stage: SourceStage,
        layout: SourceLayout,
        level: str,
        separate: bool = False,
    ):
        self.final_model_ = final_model
        self.level = level
        self.combination = tuple(stage.combination)
        self._stage = stage
        self._layout = layout
        self._separate = separate
        encoders = stage.encoders_
        self.source_models_ = {} if level == "low" else dict(encoders)
        chains = {
            name: encoder if isinstance(encoder, PreprocessingChain) else encoder.preprocessing_
            for name, encoder in encoders.items()
        }
        self.source_preprocessing_ = {
            name: chain if chain.names else None for name, chain in chains.items()
        }
        fused = final_model.preprocessing_ if separate else stage.fused_chain_
        self.fused_preprocessing_ = fused if fused.names else None

    @property
    def estimator_(self) -> Any:
        """Fitted scikit-learn estimator of the final model (loadings, coefficients, importances)."""
        return self.final_model_.estimator_

    @property
    def features(self) -> pd.DataFrame:
        """Origin of each column of the final estimator.

        The rows follow the order of the columns that reach ``estimator_``, hence of its loadings,
        coefficients or importances. ``variable`` is the original label of the channel at low
        level, ``LV1``, ``LV2``, ... at mid level and ``prediction`` at high level. If a step of the
        fused matrix creates other columns, they are numbered: ``xrf:1``, ``xrf:2``, ``nir:1``, ... when it
        acts on each source, and ``fused:1``, ``fused:2``, ... when it acts on all columns together.
        """
        widths = self._stage.widths_
        rows = [
            (name, variable)
            for name, width in zip(self.combination, widths, strict=True)
            for variable in self._variables(name, width)
        ]
        created = self._created_columns()
        if [count for _, count in created] not in ([len(rows)], list(widths)):
            rows = [(name, number + 1) for name, count in created for number in range(count)]
        return pd.DataFrame(
            {
                "column": [f"{name}:{variable}" for name, variable in rows],
                "source": [name for name, _ in rows],
                "variable": pd.Series([variable for _, variable in rows]).infer_objects(),
            }
        )

    def join(self, X: Mapping[str, Any]) -> pd.DataFrame:
        """Place the sources of this model side by side in a single table.

        Parameters
        ----------
        X : dict of str to array-like
            One matrix per source, before preprocessing. Sources that take part in the fusion but
            not in this model are ignored.

        Returns
        -------
        pandas.DataFrame
            Joined table, whose columns are named ``source:variable``. It is accepted by
            :meth:`predict`, also after conversion to a matrix.
        """
        if not isinstance(X, Mapping):
            raise TypeError(
                "join requires a dictionary with one matrix per source, got "
                f"{type(X).__name__}."
            )
        return check_new_data(self._layout, X, self.combination)

    def fused_matrix(self, X: Any) -> pd.DataFrame:
        """Return the data that reach the final estimator, after all steps.

        Parameters
        ----------
        X : dict of str to array-like, or joined table
            Data in any of the formats accepted by :meth:`predict`.

        Returns
        -------
        pandas.DataFrame
            Matrix with the columns described in ``features``.
        """
        joined = self._joined(X)
        values = self.final_model_._process(self._input(joined))
        return pd.DataFrame(values, columns=self.features["column"].tolist(), index=joined.index)

    def predict(self, X: Any) -> np.ndarray:
        """Predict the target of new samples with the values learned from calibration.

        Parameters
        ----------
        X : dict of str to array-like, or joined table
            One matrix per source, the table returned by :meth:`join`, or a matrix with the same
            columns.

        Returns
        -------
        numpy.ndarray of shape (n_samples,)
            Predicted values.
        """
        return self.final_model_.predict(self._input(self._joined(X)))

    def evaluate(self, X: Any, y: Any, ddof: int = 1) -> Any:
        """Predict a set of samples and compute the figures of merit.

        Parameters
        ----------
        X : dict of str to array-like, or joined table
            Data in any of the formats accepted by :meth:`predict`.
        y : array-like of shape (n_samples,)
            Reference values.
        ddof : {1, 0}, default=1
            Delta degrees of freedom of the standard deviation used by the RPD.

        Returns
        -------
        RegressionMetrics
            Figures of merit of the set.
        """
        joined = self._joined(X)
        given = [X[name] for name in self.combination] if isinstance(X, Mapping) else [X]
        if any(isinstance(table, pd.DataFrame) for table in given):
            check_same_index(joined, y)
        target = check_y(y, n_samples=len(joined))
        profile = get_task_profile(self.final_model_)
        return profile.compute_metrics(target, self.predict(joined), ddof=ddof)

    def __repr__(self) -> str:
        """Return a short description."""
        final = name_of(self.final_model_)
        return f"{type(self).__name__}({label_of(self.combination)}, {self.level} level, {final})"

    def _joined(self, X: Any) -> pd.DataFrame:
        """Convert any accepted format to a validated joined table."""
        if isinstance(X, Mapping):
            return self.join(X)
        columns = self._layout.columns(self.combination)
        if isinstance(X, pd.DataFrame):
            if [str(column) for column in X.columns] != columns:
                raise ValueError(
                    "X must be a dictionary with one matrix per source, or the table returned by "
                    f"join, whose {len(columns)} columns are named as {columns[0]!r}."
                )
            return X.set_axis(columns, axis=1)
        values = np.asarray(X)
        if values.ndim != 2 or values.shape[1] != len(columns):
            raise ValueError(
                f"X must be a dictionary with one matrix per source, or a matrix with the "
                f"{len(columns)} columns of {', '.join(self.combination)} side by side, got an "
                f"object of shape {values.shape}."
            )
        return pd.DataFrame(values, columns=columns)

    def _input(self, joined: pd.DataFrame) -> pd.DataFrame:
        """Return the data expected by the final model."""
        if not self._separate:
            return joined
        with located("X"):
            predictions = self._stage.transform(joined.to_numpy(dtype=np.float64))
        return pd.DataFrame(predictions, columns=list(self.combination), index=joined.index)

    def _created_columns(self) -> list[tuple[str, int]]:
        """Return the number of columns after the steps of the fused matrix, by source if it is known."""
        last = self.fused_preprocessing_.steps_[-1] if self.fused_preprocessing_ is not None else None
        if isinstance(last, PerSource):
            return [(name, getattr(c, "n_features_out_", c.n_features_in_)) for name, c in last.steps_.items()]
        return [("fused", self.final_model_.preprocessing_.n_features_out_)]

    def _variables(self, name: str, width: int) -> list[Any]:
        """Name the columns delivered by one source."""
        if self._stage.method == "predict":
            return ["prediction"]
        if self.level != "low":
            words = self.source_models_[name].profile.components.split()
            initials = "".join(word[0].upper() for word in words)  # LV or PC
            return [f"{initials}{number}" for number in range(1, width + 1)]
        labels = self._layout.labels[name]
        return labels if len(labels) == width else list(range(1, width + 1))
