"""Synthetic multi-source datasets for regression.

Purpose
-------
This module generates datasets made of several sources (blocks of predictors) that observe
the same samples, together with a target and the complete **ground truth**. They are used by
the test suite, by the documentation and by anyone who wishes to try the package without
data of their own.

The data reproduce the *style* of spectra. No parameter was estimated from measured data.

Position in the architecture
----------------------------
``datasets`` is independent of the models: it only depends on NumPy and pandas. The bundled
recipes live in the ``recipes`` folder of the package. The page ``docs/synthetic_data.md``
explains the generation step by step, with figures and a worked example in the same notation.

Generation strategy
-------------------
Data are generated from the *chemistry* to the *signal*, which is why the correct answer is
always known.

1. **Concentrations.** Every analyte *k* has a hidden concentration in each sample *i*:
   ``z_ik ~ Normal(0, 1)``. Some analytes are shared by all complementary sources, others are
   seen by one source only.
2. **Target.** With ``response="linear"``, ``y_i = 10 + sum_k c_k * z_ik + e_i``, in which the
   coefficients ``c_k`` are drawn between 0.7 and 1.3. With
   ``response="nonlinear"``, each concentration first goes through one of three functions,
   assigned cyclically: ``z``, ``(z**2 - 1) / sqrt(2)`` and ``tanh(2 z)``. The variance of
   ``e`` is ``Var(signal) * (1 / r2_max - 1)``, so that no model can be expected to exceed
   ``r2_max``.
3. **Peaks.** Along an axis ``t`` from 0 to 1, component *k* produces a Gaussian peak
   ``S_k(t) = exp(-(t - mu_k)**2 / (2 w_k**2))``. Its center ``mu_k`` and its width ``w_k`` are
   the same in all samples, and only its height ``h_ik`` varies.
4. **Signal.** The signal depends on the kind of source (see below).

Kinds of source
---------------
``"spectral"`` imitates visible and near-infrared spectra: broad peaks, a smooth baseline and
noise of the same magnitude in every channel::

    height    h_ik   = 1 + 0.2 z_ik
    pure      p_i(t) = sum_k h_ik S_k(t) + 0.5 + 0.5 t + 0.3 t**2
    measured  x_i(t) = g_i p_i(t) + o_i + Normal(0, sigma**2)

``"counts"`` imitates X-ray fluorescence and gamma-ray spectra: narrow peaks, integer values
and noise that grows with the signal::

    height    h_ik   = exp(0.25 z_ik)
    expected  l_i(t) = I [sum_k h_ik S_k(t) + 0.4 exp(-3 t) + 0.02]
    measured  x_i(t) ~ Poisson(g_i l_i(t))

The sums include the interferents. ``I`` is the ``intensity``. The gain
``g_i = exp(Normal(0, scatter**2))`` and the offset ``o_i = Normal(0, scatter**2)`` represent
light scattering, which SNV and MSC are intended to correct.

Roles
-----
``"complementary"``
    Sees the shared analytes and some analytes of its own. Combining complementary sources
    must improve the model.
``"redundant"``
    Sees the same analytes as another source. Adding it contributes no new information.
``"noise"``
    Sees no analyte. Its peaks are unrelated to the target.

Every source also contains **interferents**, i.e. peaks that vary at random.

Reproducibility
---------------
:class:`numpy.random.RandomState` is used because NumPy guarantees that its sequence never
changes between versions, which is not the case of the newer generators. Counts are identical
across versions, whereas continuous signals may differ in the last digit. Each source has its
own random stream, so that appending a noise source leaves all other sources unchanged.

A dataset is described completely by its **recipe**, a JSON file in which all parameters are
explicit, defaults included. A later change of defaults does not affect existing recipes.

Examples
--------
>>> from auto_datafusion.datasets import make_multisource_regression
>>> data = make_multisource_regression(
...     n_samples=50, sources=2, n_features=[100, 31], random_state=0
... )
>>> {name: block.shape for name, block in data.X.items()}
{'source_1': (50, 100), 'source_2': (50, 31)}
>>> data.y.shape
(50,)
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields, replace
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

__all__ = [
    "SourceSpec",
    "GroundTruth",
    "MultisourceDataset",
    "make_multisource_regression",
    "load_recipe",
    "list_recipes",
]

RECIPE_VERSION = 1
KINDS = ("spectral", "counts")
ROLES = ("complementary", "redundant", "noise")
RESPONSES = ("linear", "nonlinear")

_TARGET_MEAN = 10.0
_DEFAULT_WIDTH = {"spectral": 0.05, "counts": 0.01}
_DEFAULTS = {"n_features": 200, "kinds": "spectral", "roles": None}

# Identifiers of the independent random streams derived from ``random_state``.
_STREAM_SHARED, _STREAM_UNIQUE, _STREAM_SIGNAL, _STREAM_TARGET = range(4)


@dataclass(frozen=True)
class SourceSpec:
    """Detailed description of one source.

    Parameters left as ``None`` receive the value given to
    :func:`make_multisource_regression` or, for ``peak_width``, the default of the kind.

    Parameters
    ----------
    name : str
        Unique name of the source.
    n_features : int, default=200
        Number of channels (at least 2).
    kind : {"spectral", "counts"}, default="spectral"
        Style of the signal.
    role : {"complementary", "redundant", "noise"}, default="complementary"
        Relationship between the source and the target.
    redundant_of : str, optional
        For redundant sources, the complementary source whose analytes are repeated. By
        default, the first complementary source.
    n_interferents : int, default=3
        Number of peaks unrelated to the target.
    peak_width : float, optional
        Mean standard deviation of the peaks, as a fraction of the axis. Defaults to 0.05
        for ``"spectral"`` and 0.01 for ``"counts"``.
    noise : float, optional
        Only for ``"spectral"``: standard deviation of the noise relative to the mean
        standard deviation of the pure signal.
    intensity : float, optional
        Only for ``"counts"``: expected counts of a peak of unit height. Higher values mean
        lower relative noise.
    scatter : float, optional
        Dispersion of the gain and, for ``"spectral"``, of the offset.

    Raises
    ------
    ValueError
        If any value is invalid or does not apply to the kind or role chosen.

    Examples
    --------
    >>> from auto_datafusion.datasets import SourceSpec
    >>> SourceSpec("xrf", n_features=700, kind="counts", intensity=2000).role
    'complementary'
    """

    name: str
    n_features: int = 200
    kind: str = "spectral"
    role: str = "complementary"
    redundant_of: str | None = None
    n_interferents: int = 3
    peak_width: float | None = None
    noise: float | None = None
    intensity: float | None = None
    scatter: float | None = None

    def __post_init__(self) -> None:
        """Validate the specification as soon as it is created."""
        where = f"Source {self.name!r}"
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("The name of a source must be a non-empty string.")
        _check_option(f"{where}: kind", self.kind, KINDS)
        _check_option(f"{where}: role", self.role, ROLES)
        _check_integer(f"{where}: n_features", self.n_features, 2)
        _check_integer(f"{where}: n_interferents", self.n_interferents, 0)
        if self.peak_width is not None:
            _check_number(f"{where}: peak_width", self.peak_width, 0, 1, open_low=True)
        if self.noise is not None:
            _check_number(f"{where}: noise", self.noise, 0)
        if self.intensity is not None:
            _check_number(f"{where}: intensity", self.intensity, 0, open_low=True)
        if self.scatter is not None:
            _check_number(f"{where}: scatter", self.scatter, 0)
        if self.kind == "counts" and self.noise is not None:
            raise ValueError(
                f"{where}: noise does not apply to counts, whose noise follows from "
                "counting statistics. Use intensity instead."
            )
        if self.kind == "spectral" and self.intensity is not None:
            raise ValueError(f"{where}: intensity applies only to counts. Use noise instead.")
        if self.role != "redundant" and self.redundant_of is not None:
            raise ValueError(f"{where}: redundant_of applies only to role='redundant'.")


@dataclass(frozen=True)
class GroundTruth:
    """Everything that is known about a synthetic dataset.

    Parameters
    ----------
    concentrations : pandas.DataFrame of shape (n_samples, n_analytes)
        Hidden concentrations of the analytes.
    coefficients : pandas.Series
        Contribution of each analyte to the target.
    signal : pandas.Series
        Target without noise.
    r2_max : float
        Expected coefficient of determination of a perfect model.
    roles : dict
        Role of each source.
    analytes : dict
        Names of the analytes seen by each source.
    peaks : dict of pandas.DataFrame
        For each source, the center and the width of the peaks (fractions of the axis), the
        name of the channel closest to each center and whether the peak is an interferent.

    Examples
    --------
    >>> from auto_datafusion.datasets import make_multisource_regression
    >>> truth = make_multisource_regression(sources=2, random_state=0).truth
    >>> truth.analytes["source_2"]
    ['shared_1', 'source_2_1', 'source_2_2']
    """

    concentrations: pd.DataFrame
    coefficients: pd.Series
    signal: pd.Series
    r2_max: float
    roles: dict[str, str]
    analytes: dict[str, list[str]]
    peaks: dict[str, pd.DataFrame]


@dataclass(frozen=True)
class MultisourceDataset:
    """Synthetic dataset returned by :func:`make_multisource_regression`.

    Parameters
    ----------
    X : dict of pandas.DataFrame
        One block of predictors per source. All blocks share the same index.
    y : pandas.Series
        Target, with the same index as the blocks.
    truth : GroundTruth
        Complete description of how the data were generated.
    recipe : dict
        All parameters required to generate the dataset again.

    Examples
    --------
    >>> from auto_datafusion.datasets import make_multisource_regression
    >>> data = make_multisource_regression(n_samples=30, sources=1, random_state=0)
    >>> data.X["source_1"].index.equals(data.y.index)
    True
    """

    X: dict[str, pd.DataFrame]
    y: pd.Series
    truth: GroundTruth = field(repr=False)
    recipe: dict[str, Any] = field(repr=False)

    def save_recipe(self, path: str | Path, name: str | None = None) -> Path:
        """Write the recipe of the dataset to a JSON file.

        Parameters
        ----------
        path : str or pathlib.Path
            Destination file. An existing file is overwritten.
        name : str, optional
            Name recorded in the recipe. By default, the name of the file.

        Returns
        -------
        pathlib.Path
            Path of the file.
        """
        path = Path(path)
        content = {**self.recipe, "name": name or path.stem}
        path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
        return path


def make_multisource_regression(
    n_samples: int = 120,
    sources: int | Sequence[SourceSpec] = 3,
    n_features: int | Sequence[int] = 200,
    roles: str | Sequence[str] | None = None,
    kinds: str | Sequence[str] = "spectral",
    response: str = "linear",
    r2_max: float = 0.95,
    noise: float = 0.1,
    intensity: float = 1000,
    scatter: float = 0.0,
    n_shared: int = 1,
    n_unique: int = 2,
    random_state: int | None = 0,
) -> MultisourceDataset:
    """Generate a regression dataset observed by several sources.

    The function may be used in two ways. In the simple form, ``sources`` is the number of
    sources, and ``n_features``, ``roles`` and ``kinds`` are either one value for all of them
    or a list with one value per source. In the detailed form, ``sources`` is a list of
    :class:`SourceSpec`, which gives control over every aspect of each source.

    Parameters
    ----------
    n_samples : int, default=120
        Number of samples (at least 2).
    sources : int or sequence of SourceSpec, default=3
        Number of sources or their detailed specifications.
    n_features : int or sequence of int, default=200
        Number of channels of the sources (simple form only).
    roles : str or sequence of str, optional
        Roles of the sources (simple form only). All are complementary by default.
    kinds : str or sequence of str, default="spectral"
        Kinds of the sources (simple form only).
    response : {"linear", "nonlinear"}, default="linear"
        Relationship between concentrations and target.
    r2_max : float, default=0.95
        Expected coefficient of determination of a perfect model, in the interval (0, 1].
    noise : float, default=0.1
        Relative noise of spectral sources that do not specify it.
    intensity : float, default=1000
        Intensity of counting sources that do not specify it.
    scatter : float, default=0.0
        Scattering of sources that do not specify it.
    n_shared : int, default=1
        Number of analytes seen by all complementary sources.
    n_unique : int, default=2
        Number of additional analytes seen by each complementary source only.
    random_state : int or None, default=0
        Seed. With ``None`` a random seed is drawn and recorded in the recipe.

    Returns
    -------
    MultisourceDataset
        Object with the attributes ``X``, ``y``, ``truth`` and ``recipe``.

    Raises
    ------
    ValueError
        If a list does not have one element per source, if no source is complementary, or if
        any value is outside its domain.

    Notes
    -----
    The equations are given in the documentation of :mod:`auto_datafusion.datasets`.

    Examples
    --------
    Simple form:

    >>> from auto_datafusion.datasets import SourceSpec, make_multisource_regression
    >>> data = make_multisource_regression(
    ...     sources=3, n_features=[700, 31, 300], roles=["complementary", "complementary", "noise"]
    ... )
    >>> data.truth.roles["source_3"]
    'noise'

    Detailed form:

    >>> data = make_multisource_regression(
    ...     sources=[
    ...         SourceSpec("xrf", n_features=700, kind="counts"),
    ...         SourceSpec("vis", n_features=31, role="redundant", noise=0.3),
    ...     ]
    ... )
    >>> list(data.X)
    ['xrf', 'vis']
    """
    _check_integer("n_samples", n_samples, 2)
    _check_integer("n_shared", n_shared, 0)
    _check_integer("n_unique", n_unique, 0)
    if n_shared + n_unique == 0:
        raise ValueError("At least one analyte is required: n_shared + n_unique must exceed 0.")
    _check_option("response", response, RESPONSES)
    _check_number("r2_max", r2_max, 0, 1, open_low=True)
    _check_number("noise", noise, 0)
    _check_number("intensity", intensity, 0, open_low=True)
    _check_number("scatter", scatter, 0)
    if random_state is None:
        random_state = int(np.random.SeedSequence().generate_state(1)[0])
    _check_integer("random_state", random_state, 0, 2**32 - 1)

    specs = _resolve_specs(sources, n_features, roles, kinds, noise, intensity, scatter)
    index = pd.Index([f"S{i:0{len(str(n_samples))}d}" for i in range(1, n_samples + 1)])

    concentrations, seen = _draw_concentrations(specs, n_samples, n_shared, n_unique, random_state)
    concentrations.index = index
    blocks, peaks = {}, {}
    for position, spec in enumerate(specs):
        rng = _stream(random_state, _STREAM_SIGNAL, position)
        block, table = _generate_block(spec, concentrations[seen[spec.name]], rng)
        blocks[spec.name], peaks[spec.name] = block, table

    y, signal, coefficients = _generate_target(concentrations, response, r2_max, random_state)
    recipe = {
        "recipe_version": RECIPE_VERSION,
        "name": "unnamed",
        "random_state": int(random_state),
        "n_samples": int(n_samples),
        "response": response,
        "r2_max": float(r2_max),
        "n_shared": int(n_shared),
        "n_unique": int(n_unique),
        "sources": [asdict(spec) for spec in specs],
    }
    truth = GroundTruth(
        concentrations=concentrations,
        coefficients=coefficients,
        signal=signal,
        r2_max=float(r2_max),
        roles={spec.name: spec.role for spec in specs},
        analytes=seen,
        peaks=peaks,
    )
    return MultisourceDataset(X=blocks, y=y, truth=truth, recipe=recipe)


def load_recipe(recipe: str | Path | Mapping[str, Any]) -> MultisourceDataset:
    """Generate the dataset described by a recipe.

    Parameters
    ----------
    recipe : str, pathlib.Path or mapping
        Name of a bundled recipe (see :func:`list_recipes`), path of a JSON file, or the
        content of a recipe.

    Returns
    -------
    MultisourceDataset
        The dataset, identical to the one from which the recipe was saved.

    Raises
    ------
    FileNotFoundError
        If there is neither a bundled recipe nor a file with the name given.
    ValueError
        If the recipe has missing or unknown fields or an unsupported version.

    Examples
    --------
    >>> from auto_datafusion.datasets import load_recipe
    >>> data = load_recipe("reference_linear")
    >>> data.y.size
    120
    """
    content = dict(recipe) if isinstance(recipe, Mapping) else _read_recipe(recipe)
    version = content.pop("recipe_version", None)
    if version != RECIPE_VERSION:
        raise ValueError(f"Unsupported recipe_version {version!r}; expected {RECIPE_VERSION}.")
    name = content.pop("name", "unnamed")
    expected = {"random_state", "n_samples", "response", "r2_max", "n_shared", "n_unique", "sources"}
    _check_fields("recipe", content, expected)
    source_fields = {item.name for item in fields(SourceSpec)}
    for source in content["sources"]:
        _check_fields("source of the recipe", source, source_fields)
    content["sources"] = [SourceSpec(**source) for source in content["sources"]]
    dataset = make_multisource_regression(**content)
    return replace(dataset, recipe={**dataset.recipe, "name": name})


def list_recipes() -> list[str]:
    """List the recipes distributed with the package.

    Returns
    -------
    list of str
        Names accepted by :func:`load_recipe`.

    Examples
    --------
    >>> from auto_datafusion.datasets import list_recipes
    >>> "reference_linear" in list_recipes()
    True
    """
    folder = resources.files(__package__) / "recipes"
    return sorted(item.name[:-5] for item in folder.iterdir() if item.name.endswith(".json"))


# ----------------------------------------------------------------------------------------
# Internal functions
# ----------------------------------------------------------------------------------------
def _resolve_specs(
    sources: Any,
    n_features: Any,
    roles: Any,
    kinds: Any,
    noise: float,
    intensity: float,
    scatter: float,
) -> list[SourceSpec]:
    """Convert both forms of the arguments into complete specifications."""
    if isinstance(sources, (int, np.integer)) and not isinstance(sources, bool):
        _check_integer("sources", sources, 1)
        count = int(sources)
        sizes = _one_per_source("n_features", n_features, count)
        role_list = _one_per_source("roles", _first(roles, "complementary"), count)
        kind_list = _one_per_source("kinds", kinds, count)
        specs = [
            SourceSpec(f"source_{i + 1}", n_features=sizes[i], kind=kind_list[i], role=role_list[i])
            for i in range(count)
        ]
    else:
        specs = list(sources) if isinstance(sources, (list, tuple)) else []
        if not specs or not all(isinstance(spec, SourceSpec) for spec in specs):
            raise ValueError("sources must be a positive integer or a non-empty list of SourceSpec.")
        given = {"n_features": n_features, "roles": roles, "kinds": kinds}
        repeated = [
            name
            for name, value in given.items()
            if not (value is None or np.isscalar(value)) or value != _DEFAULTS[name]
        ]
        if repeated:
            raise ValueError(
                f"{', '.join(repeated)} cannot be combined with a list of SourceSpec: define "
                "these values in each SourceSpec."
            )
    names = [spec.name for spec in specs]
    if len(set(names)) != len(names):
        raise ValueError(f"The names of the sources must be unique, got {names}.")
    complementary = [spec.name for spec in specs if spec.role == "complementary"]
    if not complementary:
        raise ValueError(
            "At least one source must be complementary; otherwise the target would be "
            "unrelated to the data."
        )

    complete = []
    for spec in specs:
        original = spec.redundant_of
        if spec.role == "redundant":
            original = original or complementary[0]
            if original not in complementary:
                raise ValueError(
                    f"Source {spec.name!r}: redundant_of={original!r} is not a complementary "
                    f"source. Available: {complementary}."
                )
        is_spectral = spec.kind == "spectral"
        complete.append(
            replace(
                spec,
                n_features=int(spec.n_features),
                redundant_of=original,
                peak_width=float(_first(spec.peak_width, _DEFAULT_WIDTH[spec.kind])),
                noise=float(_first(spec.noise, noise)) if is_spectral else None,
                intensity=None if is_spectral else float(_first(spec.intensity, intensity)),
                scatter=float(_first(spec.scatter, scatter)),
            )
        )
    return complete


def _draw_concentrations(
    specs: list[SourceSpec], n_samples: int, n_shared: int, n_unique: int, seed: int
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Draw the hidden concentrations and list the analytes seen by each source."""
    shared = [f"shared_{k + 1}" for k in range(n_shared)]
    columns = [pd.DataFrame(
        _stream(seed, _STREAM_SHARED, 0).normal(size=(n_samples, n_shared)), columns=shared
    )]
    seen: dict[str, list[str]] = {}
    for position, spec in enumerate(specs):
        if spec.role == "complementary":
            own = [f"{spec.name}_{k + 1}" for k in range(n_unique)]
            values = _stream(seed, _STREAM_UNIQUE, position).normal(size=(n_samples, n_unique))
            columns.append(pd.DataFrame(values, columns=own))
            seen[spec.name] = shared + own
    for spec in specs:
        if spec.role == "redundant":
            seen[spec.name] = list(seen[spec.redundant_of])
        elif spec.role == "noise":
            seen[spec.name] = []
    ordered = {spec.name: seen[spec.name] for spec in specs}
    return pd.concat(columns, axis=1), ordered


def _generate_target(
    concentrations: pd.DataFrame, response: str, r2_max: float, seed: int
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Combine the concentrations into the target and add noise."""
    rng = _stream(seed, _STREAM_TARGET, 0)
    n_samples, n_analytes = concentrations.shape
    # Noise is drawn first so that it does not depend on the number of analytes.
    standard_noise = rng.normal(size=n_samples)
    coefficients = pd.Series(rng.uniform(0.7, 1.3, n_analytes), index=concentrations.columns)
    values = concentrations.to_numpy()
    if response == "nonlinear":
        functions = (lambda z: z, lambda z: (z**2 - 1) / np.sqrt(2), lambda z: np.tanh(2 * z))
        values = np.column_stack(
            [functions[k % 3](values[:, k]) for k in range(n_analytes)]
        )
    signal = values @ coefficients.to_numpy()
    deviation = np.sqrt(signal.var() * (1 / r2_max - 1))
    index = concentrations.index
    return (
        pd.Series(_TARGET_MEAN + signal + deviation * standard_noise, index=index, name="target"),
        pd.Series(_TARGET_MEAN + signal, index=index, name="signal"),
        coefficients,
    )


def _generate_block(
    spec: SourceSpec, analytes: pd.DataFrame, rng: np.random.RandomState
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate the measured signal of one source and the table of its peaks."""
    n_samples = analytes.shape[0]
    interferents = [f"interferent_{k + 1}" for k in range(spec.n_interferents)]
    levels = np.hstack([analytes.to_numpy(), rng.normal(size=(n_samples, len(interferents)))])
    n_peaks = levels.shape[1]
    axis = np.linspace(0, 1, spec.n_features)

    # One peak per slot, in random order: peaks may overlap but never coincide.
    slots = (rng.permutation(n_peaks) + 0.5) / max(n_peaks, 1)
    centers = 0.05 + 0.9 * (slots + rng.uniform(-0.25, 0.25, n_peaks) / max(n_peaks, 1))
    widths = spec.peak_width * rng.uniform(0.7, 1.3, n_peaks)
    # Peaks narrower than a channel could fall between two of them and vanish.
    widths = np.maximum(widths, 0.6 / (spec.n_features - 1))
    shapes = np.exp(-0.5 * ((axis - centers[:, None]) / widths[:, None]) ** 2)

    gain = np.exp(spec.scatter * rng.normal(size=(n_samples, 1)))
    if spec.kind == "spectral":
        baseline = 0.5 + 0.5 * axis + 0.3 * axis**2
        pure = (1 + 0.2 * levels) @ shapes + baseline
        offset = spec.scatter * rng.normal(size=(n_samples, 1))
        deviation = spec.noise * pure.std(axis=0).mean()
        measured = gain * pure + offset + deviation * rng.normal(size=pure.shape)
    else:
        baseline = 0.4 * np.exp(-3 * axis) + 0.02
        expected = spec.intensity * (np.exp(0.25 * levels) @ shapes + baseline)
        measured = rng.poisson(gain * expected).astype(np.float64)

    digits = len(str(spec.n_features))
    channels = [f"{spec.name}_{j:0{digits}d}" for j in range(1, spec.n_features + 1)]
    nearest = np.rint(centers * (spec.n_features - 1)).astype(int)
    table = pd.DataFrame(
        {
            "center": centers,
            "width": widths,
            "channel": [channels[j] for j in nearest],
            "interferent": [False] * analytes.shape[1] + [True] * len(interferents),
        },
        index=list(analytes.columns) + interferents,
    )
    return pd.DataFrame(measured, index=analytes.index, columns=channels), table


def _stream(seed: int, purpose: int, position: int) -> np.random.RandomState:
    """Return an independent random stream for one purpose and one source."""
    return np.random.RandomState([seed, purpose, position])


def _read_recipe(recipe: str | Path) -> dict[str, Any]:
    """Read a recipe from a file or, failing that, from the bundled ones."""
    path = Path(recipe)
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    if str(recipe) in list_recipes():
        bundled = resources.files(__package__) / "recipes" / f"{recipe}.json"
        return json.loads(bundled.read_text(encoding="utf-8"))
    raise FileNotFoundError(
        f"No recipe file or bundled recipe named {str(recipe)!r}. Bundled: {list_recipes()}."
    )


def _check_fields(what: str, content: Mapping[str, Any], expected: set[str]) -> None:
    """Require exactly the expected fields."""
    missing, unknown = sorted(expected - set(content)), sorted(set(content) - expected)
    if missing or unknown:
        raise ValueError(f"Invalid {what}: missing fields {missing}, unknown fields {unknown}.")


def _one_per_source(name: str, value: Any, count: int) -> list[Any]:
    """Expand a single value or verify that a list has one element per source."""
    if isinstance(value, str) or np.isscalar(value):
        return [value] * count
    values = list(value)
    if len(values) != count:
        raise ValueError(
            f"{name} must hold one value per source: expected {count}, got {len(values)}."
        )
    return values


def _first(value: Any, default: Any) -> Any:
    """Return ``value`` unless it is ``None``."""
    return default if value is None else value


def _check_option(name: str, value: Any, options: tuple[str, ...]) -> None:
    """Require one of the options."""
    if value not in options:
        raise ValueError(f"{name} must be one of {options}, got {value!r}.")


def _check_integer(name: str, value: Any, low: int, high: int | None = None) -> None:
    """Require an integer within the limits."""
    valid = isinstance(value, (int, np.integer)) and not isinstance(value, bool)
    if not valid or value < low or (high is not None and value > high):
        limits = f">= {low}" if high is None else f"between {low} and {high}"
        raise ValueError(f"{name} must be an integer {limits}, got {value!r}.")


def _check_number(
    name: str, value: Any, low: float, high: float | None = None, open_low: bool = False
) -> None:
    """Require a finite number within the limits."""
    valid = isinstance(value, (int, float, np.number)) and not isinstance(value, bool)
    valid = valid and np.isfinite(value) and (value > low if open_low else value >= low)
    if not valid or (high is not None and value > high):
        sign = ">" if open_low else ">="
        upper = "" if high is None else f" and <= {high}"
        raise ValueError(f"{name} must be a number {sign} {low}{upper}, got {value!r}.")
