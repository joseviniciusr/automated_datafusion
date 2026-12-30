"""Extractors of the mid-level fusion.

Purpose
-------
The extractor summarizes each source in a few columns, before the final model. It is an analysis of its own,
whose only purpose is to retain the relevant information of the source. Two classes state how it is done,
separately from the settings of the other models of the fusion:

======================  =====================================  =============================================
Extractor               Scores of each source                  Number of scores
======================  =====================================  =============================================
:class:`PLSExtractor`   latent variables, which describe the   the one with the smallest cross-validation
                        source and its relation to ``y``       error of the PLS
:class:`PCRExtractor`   principal components, which describe   the one with the smallest cross-validation
                        only the source                        error of a regression between them and ``y``
======================  =====================================  =============================================

One extractor serves all sources, and each source selects its own number of scores.

Where each setting comes from
-----------------------------
Both classes follow the same rules. Each setting is decided separately, by the first of these places that states it:

====================  =========================  ================================  ===============
Setting               1. Extractor               2. Fusion                         3. Default
====================  =========================  ================================  ===============
number of scores      ``n_components``           ``space`` of the tuner            1 to 10
criterion             ``criterion``              ``criterion`` of the tuner        ``"rmsecv"``
folds                 ``cv``                     ``cv`` of the fusion              5
scaling by the PLS    ``scale``                  ``space`` of the tuner            ``False``
====================  =========================  ================================  ===============

Position in the architecture
----------------------------
:class:`~auto_datafusion.fusion.mid.MidLevelFusion` converts what it receives with :func:`as_extractor`.
From then on, an extractor is an :class:`Extractor`: a :class:`~auto_datafusion.models.base.Regressor` that
also contains what was declared, which :class:`~auto_datafusion.fusion._optimization.SharedTuner` consults
before the tuner of the fusion. The models of the results are ordinary ``Regressor`` objects.

Examples
--------
>>> from auto_datafusion import MidLevelFusion, PCRExtractor
>>> from auto_datafusion.datasets import load_recipe
>>> data = load_recipe("small_sample")
>>> result = MidLevelFusion(extractor=PCRExtractor((1, 4)), random_state=0, verbose=0).run(data.X, data.y)
>>> len(result.extractors["source_1"].search_history)
4
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar

import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.cross_decomposition import PLSRegression

from ..models.base import Regressor, as_model
from ..models.pcr import PCR
from ..spaces import resolve_space
from ..tasks import REGRESSION

__all__ = [
    "Extractor",
    "PCRExtractor",
    "PLSExtractor",
    "as_extractor",
    "declared_in",
    "has_own_selection",
    "label_of_model",
    "plain",
]

# Settings that state how the number of scores is selected.
_SELECTION = ("n_components", "criterion", "cv")


class _ExtractorSettings(BaseEstimator):
    """Common base of the classes that contain only the settings of an extractor."""

    # Text of the error in the places that require a model.
    _refusal: ClassVar[str]

    def __getattr__(self, name: str) -> Any:
        """Explain where the scores are to those who look for the methods of a model.

        Python calls this method only for names that do not exist.
        """
        text = f"{type(self).__name__!r} object has no attribute {name!r}"
        if name in ("fit", "transform", "fit_transform", "predict"):
            text += (
                ". It only contains the settings of the argument 'extractor' of MidLevelFusion, which trains "
                "the models. Those of a finished fusion are in result.extractors"
            )
        raise AttributeError(text)

    def _model(self) -> Any:
        """Create the regressor that these settings configure."""
        raise NotImplementedError


class PLSExtractor(_ExtractorSettings):
    """Extract the scores of each source with PLS, with settings that prevail over the tuner.

    It is given in the argument ``extractor`` of :class:`~auto_datafusion.fusion.mid.MidLevelFusion`, and applies
    to all sources. What is not declared (``None``) follows the fusion. **If nothing is stated anywhere, the number
    of latent variables of each source is selected from 1 to 10, by RMSECV, with 5 folds**, as in any other PLS of
    the package.

    Parameters
    ----------
    n_components : tuple, list, int or None, default=None
        Numbers of latent variables, in the notation of ``space``: an interval such as ``(1, 15)``, options
        such as ``[2, 4, 6]``, or a fixed number such as ``6``. All of them are tried in each source, and the one
        with the smallest cross-validation error is used. An interval is searched even with ``tuner=None``. Not
        declared: what the tuner states for ``PLSRegression``, which is **1 to 10** by default.
    criterion : {"rmsecv", "maecv"} or None, default=None
        Cross-validation error that selects the number of latent variables. Not declared: the criterion of
        the tuner, which is **"rmsecv"** by default.
    cv : int, splitter or None, default=None
        Folds used **only to select the number of latent variables**. An integer uses the seed of the fusion.
        Not declared: the folds of the fusion, which are **5** by default. The errors in the ranking always
        come from the folds of the fusion. If the fusion received a splitter, an integer is refused here,
        because it could separate replicates.
    preprocessing : None, transformer or list of transformers, default=None
        Steps of the extractor, executed after those of the argument ``preprocessing`` of the fusion.
    scale : bool or None, default=None
        Whether the PLS divides each variable by its standard deviation. Not declared: what the tuner states
        for ``PLSRegression``, which is ``False`` by default.

    See Also
    --------
    PCRExtractor : The same settings, for principal components.

    Notes
    -----
    It only contains settings, and hence has no ``fit``: the fusion creates and trains the models. To use the
    scores outside a fusion, train ``Regressor(PLSRegression(6, scale=False))`` and call ``transform``.

    Examples
    --------
    Another interval. The criterion and the folds are still those of the fusion:

    >>> from auto_datafusion import MidLevelFusion, PLSExtractor
    >>> fusion = MidLevelFusion(extractor=PLSExtractor((1, 15)))
    >>> fusion.extractor
    PLSExtractor(n_components=(1, 15))

    A fixed number, used in all sources without a search:

    >>> fusion = MidLevelFusion(extractor=PLSExtractor(6))
    """

    _refusal: ClassVar[str] = (
        "PLSExtractor is not a model: it contains the settings of the argument 'extractor' of MidLevelFusion, "
        "e.g. MidLevelFusion(extractor=PLSExtractor((1, 15))). Here, use PLSRegression(scale=False); the "
        "numbers of latent variables to be tried are given in the space of the Tuner."
    )

    def __init__(
        self,
        n_components: Any = None,
        criterion: str | None = None,
        cv: Any = None,
        preprocessing: Any = None,
        scale: bool | None = None,
    ):
        self.n_components = n_components
        self.criterion = criterion
        self.cv = cv
        self.preprocessing = preprocessing
        self.scale = scale

    def _model(self) -> PLSRegression:
        """Create the regressor that these settings configure."""
        return PLSRegression(scale=False if self.scale is None else self.scale)


class PCRExtractor(_ExtractorSettings):
    """Extract the scores of each source with a principal component analysis (PCA).

    It is given in the argument ``extractor`` of :class:`~auto_datafusion.fusion.mid.MidLevelFusion`, and applies
    to all sources. A PCA describes the source without using ``y``. To select the number of components, each source
    receives a **principal component regression** (PCR): the PCA followed by a linear regression between the scores
    and ``y``. **By default, 1 to 10 components are tried, and the number with the smallest RMSECV in 5 folds is
    used.** The settings follow the same rules as those of :class:`PLSExtractor`.

    Parameters
    ----------
    n_components : tuple, list, int or None, default=None
        Numbers of principal components, in the notation of ``space``: an interval such as ``(1, 15)``, options
        such as ``[2, 4, 6]``, or a fixed number such as ``6``. All of them are tried in each source, and the one
        with the smallest cross-validation error of the regression is used. An interval is searched even with
        ``tuner=None``. Not declared: what the tuner states for ``PCR``, which is **1 to 10** by default.
    criterion : {"rmsecv", "maecv"} or None, default=None
        Cross-validation error that selects the number of components. Not declared: the criterion of the tuner,
        which is **"rmsecv"** by default.
    cv : int, splitter or None, default=None
        Folds used **only to select the number of components**. An integer uses the seed of the fusion. Not
        declared: the folds of the fusion, which are **5** by default. The errors in the ranking always come from
        the folds of the fusion. If the fusion received a splitter, an integer is refused here, because it could
        separate replicates.
    preprocessing : None, transformer or list of transformers, default=None
        Steps of the extractor, executed after those of the argument ``preprocessing`` of the fusion. The PCA
        centers the variables, but does not scale them: use ``AutoScaler()`` if they have different units.

    See Also
    --------
    PLSExtractor : The same settings, for latent variables, which are computed with ``y``.

    Notes
    -----
    **The regression is not part of the fusion.** Only the scores reach the fused matrix. The regression selects the
    number of components and provides the error of the source on its own, with which the fusions are compared.

    A proportion of explained variance, such as 0.95, is refused. It says nothing about ``y``, and the number of
    components that it gives depends mainly on the noise and on the preprocessing.

    Examples
    --------
    >>> from auto_datafusion import MidLevelFusion, PCRExtractor
    >>> from auto_datafusion.datasets import load_recipe
    >>> data = load_recipe("small_sample")
    >>> fusion = MidLevelFusion(extractor=PCRExtractor(2), random_state=0, verbose=0)
    >>> result = fusion.run(data.X, data.y)
    >>> result.n_scores
    {'source_1': 2, 'source_2': 2}
    >>> result.best.model.features["column"].tolist()
    ['source_1:PC1', 'source_1:PC2', 'source_2:PC1', 'source_2:PC2']
    """

    _refusal: ClassVar[str] = (
        "PCRExtractor is not a model: it contains the settings of the argument 'extractor' of MidLevelFusion, "
        "e.g. MidLevelFusion(extractor=PCRExtractor((1, 15))). Here, use a regressor, such as "
        "PLSRegression(scale=False)."
    )

    def __init__(
        self,
        n_components: Any = None,
        criterion: str | None = None,
        cv: Any = None,
        preprocessing: Any = None,
    ):
        self.n_components = n_components
        self.criterion = criterion
        self.cv = cv
        self.preprocessing = preprocessing

    def _model(self) -> PCR:
        """Create the regressor that these settings configure."""
        return PCR()


# Class that contains the settings of each regressor used as an extractor.
_CLASSES: dict[type, type[_ExtractorSettings]] = {PLSRegression: PLSExtractor, PCR: PCRExtractor}


class Extractor(Regressor):
    """Model of the argument ``extractor``, with what the user declared for it (internal class).

    Parameters
    ----------
    model : PLSRegression or PCR
        Model that provides the scores.
    preprocessing : None, transformer or list of transformers, default=None
        Steps of the source.
    declared : dict, default=None
        Settings that prevail over those of the tuner: ``n_components``, ``criterion``, ``cv`` and ``scale``.
        Only those that were declared are present.

    Examples
    --------
    >>> from auto_datafusion import PLSExtractor
    >>> from auto_datafusion.fusion.extractors import as_extractor
    >>> as_extractor(PLSExtractor((1, 15), criterion="maecv")).declared
    {'n_components': (1, 15), 'criterion': 'maecv'}
    """

    def __init__(self, model: Any, preprocessing: Any = None, declared: dict[str, Any] | None = None):
        super().__init__(model, preprocessing)
        self.declared = declared

    @property
    def settings_name(self) -> str:
        """Name of the class in which the user writes the settings of this extractor."""
        return _CLASSES[type(self.model)].__name__

    def rewritten(self, values: Mapping[str, Any]) -> str | None:
        """Write the settings that declare some values and scale as this model does.

        Parameters
        ----------
        values : mapping
            Values of ``n_components`` or ``scale`` to be written.

        Returns
        -------
        str or None
            Text such as ``"PLSExtractor(6, scale=True)"``; ``None`` if the class of the settings cannot represent
            this model.
        """
        accepted = _CLASSES[type(self.model)]._get_param_names()
        if set(self._changed_parameters()) - set(accepted):
            return None
        written = {**({"scale": True} if self.hyperparameters().get("scale") else {}), **values}
        parts = [repr(written["n_components"])] if "n_components" in written else []
        parts += [f"scale={written['scale']!r}"] if "scale" in written else []
        return f"{self.settings_name}({', '.join(parts)})"

    def verify(self) -> None:
        """Verify what was declared, except the folds, which depend on the data.

        Returns
        -------
        None
            Nothing, if everything is valid.

        Raises
        ------
        ValueError or TypeError
            If the numbers of scores, the criterion or the scaling are invalid.
        """
        declared = declared_in(self)
        if not isinstance(declared.get("scale", False), (bool, np.bool_)):
            raise ValueError(f"scale must be True, False or None, got {declared['scale']!r}.")
        if "criterion" in declared:
            REGRESSION.get_criterion(declared["criterion"])
        if "n_components" in declared:
            number = declared["n_components"]
            if isinstance(number, (bool, np.bool_)):
                raise ValueError(f"n_components must be an interval, a list or a number, got {number!r}.")
            if isinstance(number, Mapping):
                raise TypeError(
                    "n_components must be an interval, a list or a number, which applies to all sources. Each "
                    f"source selects its own number, e.g. {self.settings_name}((1, 15))."
                )
            if isinstance(number, (float, np.floating)) and 0 < number < 1:
                raise ValueError(
                    f"n_components counts {self.profile.components}, got {number!r}. A proportion of explained "
                    "variance is not accepted, since the number is selected by the cross-validation error. Use "
                    f"an interval, e.g. {self.settings_name}((1, 10)), or a fixed number, e.g. "
                    f"{self.settings_name}(6)."
                )
            space = resolve_space(self, {"n_components": number}, None, allow_fixed=True)
            options = [option for item in space.dimensions.values() for option in item.to_list()]
            for option in options or space.fixed.values():
                clone(self).set_params(n_components=option)._check_hyperparameters()


def as_extractor(value: Any) -> Any:
    """Convert the argument ``extractor`` of a fusion.

    Parameters
    ----------
    value : PLSExtractor, PCRExtractor or regressor
        Argument given by the user, which is not modified.

    Returns
    -------
    Extractor or Regressor
        An :class:`Extractor` for the classes of settings and for ``PLSRegression``, which declares nothing. Other
        models are converted to a ``Regressor``, and mistakes are returned as they are.

    Examples
    --------
    >>> from sklearn.cross_decomposition import PLSRegression
    >>> from auto_datafusion import PLSExtractor
    >>> from auto_datafusion.fusion.extractors import as_extractor
    >>> as_extractor(PLSExtractor(3, scale=True)).declared, as_extractor(PLSRegression(4)).declared
    ({'n_components': 3, 'scale': True}, {})
    """
    if isinstance(value, _ExtractorSettings):
        given = {name: getattr(value, name, None) for name in (*_SELECTION, "scale")}
        declared = {name: item for name, item in given.items() if item is not None}
        return Extractor(value._model(), value.preprocessing, declared)
    model = as_model(value)
    if type(model) is Regressor and type(model.model) in _CLASSES:
        return Extractor(model.model, model.preprocessing, {})
    return model


def declared_in(model: Any) -> dict[str, Any]:
    """Return the settings that a model declares, which prevail over those of the tuner.

    Parameters
    ----------
    model : Regressor
        Any model of a fusion.

    Returns
    -------
    dict
        Empty for the models that are not extractors.

    Examples
    --------
    >>> from sklearn.svm import SVR
    >>> from auto_datafusion import Regressor
    >>> from auto_datafusion.fusion.extractors import declared_in
    >>> declared_in(Regressor(SVR()))
    {}
    """
    return (model.declared or {}) if isinstance(model, Extractor) else {}


def has_own_selection(model: Any) -> bool:
    """Tell whether an extractor declares how its number of scores is chosen.

    Parameters
    ----------
    model : Regressor
        Any model of a fusion.

    Returns
    -------
    bool
        Whether the numbers to be tried, the criterion or the folds were declared.

    Examples
    --------
    >>> from auto_datafusion import PCRExtractor
    >>> from auto_datafusion.fusion.extractors import as_extractor, has_own_selection
    >>> has_own_selection(as_extractor(PCRExtractor(cv=10))), has_own_selection(as_extractor(PCRExtractor()))
    (True, False)
    """
    return any(name in declared_in(model) for name in _SELECTION)


def label_of_model(model: Regressor) -> str:
    """Return the name of the class in which the user wrote the settings of a model.

    Parameters
    ----------
    model : Regressor
        Any model of a fusion.

    Returns
    -------
    str
        ``"PLSExtractor"`` or ``"PCRExtractor"`` if it declares how the number of scores is chosen, or the name of
        the regressor.

    Examples
    --------
    >>> from auto_datafusion import PLSExtractor
    >>> from auto_datafusion.fusion.extractors import as_extractor, label_of_model
    >>> label_of_model(as_extractor(PLSExtractor(3))), label_of_model(as_extractor(PLSExtractor()))
    ('PLSExtractor', 'PLSRegression')
    """
    return model.settings_name if has_own_selection(model) else model.name


def plain(model: Regressor) -> Regressor:
    """Return a copy of a model without the declarations, to be trained and stored in the results.

    Parameters
    ----------
    model : Regressor
        Any model of a fusion, which is not modified.

    Returns
    -------
    Regressor
        Model with the same regressor and the same preprocessing steps.

    Examples
    --------
    >>> from auto_datafusion import PLSExtractor
    >>> from auto_datafusion.fusion.extractors import as_extractor, plain
    >>> plain(as_extractor(PLSExtractor(3)))
    Regressor(model=PLSRegression(scale=False))
    """
    copy = clone(model)
    return Regressor(copy.model, copy.preprocessing) if isinstance(copy, Extractor) else copy
