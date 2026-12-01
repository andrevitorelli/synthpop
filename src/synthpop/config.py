"""Configuration loading, validation and hashing.

The YAML file (``configs/default.yaml``) is parsed into frozen dataclasses. Unknown or
missing keys and invalid values raise ``ConfigError``. The config hash is a SHA-256 of the
canonical JSON form of the parsed config, so it is stable under YAML reformatting but
changes with any value.
"""

from __future__ import annotations

import dataclasses
import hashlib
import itertools
import json
import types
import typing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised when a configuration file is malformed or has invalid values."""


@dataclass(frozen=True)
class CosmologyConfig:
    """Cosmology settings.

    Attributes
    ----------
    name : str
        Name of an ``astropy.cosmology`` realization (e.g. ``"Planck18"``).
    """

    name: str = "Planck18"


@dataclass(frozen=True)
class EnvironmentConfig:
    """Settings that define the environment variable u′.

    Attributes
    ----------
    z_min, z_max : float
        Redshift range covered by the slices.
    dz_slice : float
        Δz, width of the redshift slices.
    r_smooth : float
        R, comoving transverse smoothing scale [h⁻¹ Mpc].
    nside : int
        HEALPix nside of the density maps (power of two).
    frac_min : float
        Minimum smoothed unmasked fraction S[f_pix] for a pixel to have a valid δ_g / u′.
    """

    z_min: float
    z_max: float
    dz_slice: float
    r_smooth: float
    nside: int
    frac_min: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.z_min < self.z_max:
            raise ConfigError("environment: need 0 <= z_min < z_max")
        if self.dz_slice <= 0.0 or self.dz_slice > self.z_max - self.z_min:
            raise ConfigError("environment: need 0 < dz_slice <= z_max - z_min")
        n_slices = (self.z_max - self.z_min) / self.dz_slice
        if abs(n_slices - round(n_slices)) > 1e-6:
            raise ConfigError("environment: (z_max - z_min) must be a multiple of dz_slice")
        if self.r_smooth <= 0.0:
            raise ConfigError("environment: r_smooth must be positive")
        if self.nside < 1 or self.nside & (self.nside - 1):
            raise ConfigError("environment: nside must be a positive power of two")
        if not 0.0 < self.frac_min <= 1.0:
            raise ConfigError("environment: frac_min must be in (0, 1]")


@dataclass(frozen=True)
class SelectionConfig:
    """Galaxy selection cuts (dereddened AB magnitudes).

    Attributes
    ----------
    mag_limit_i : float
        Faint i-band limit of the modelled population: sampling truncates here and
        validation compares data and model brighter than this.
    fit_mag_limit_i : float
        Faint i-band limit of the sample the model is *fitted* on (≥ ``mag_limit_i``).
        Fitting a little fainter than the sampling limit keeps the hard magnitude edge
        outside the region that matters, which a Gaussian mixture cannot represent.
    mag_bright_i : float
        Bright i-band limit of the training sample.
    snr_min_i : float
        Minimum i-band signal-to-noise for training galaxies (the selection band).
    snr_min_grz : float
        Minimum signal-to-noise in each of g, r and z for training galaxies. Kept low so
        that faint red galaxies at high z are not removed by their weak g-band flux.
    tracer_mag_limit_i : float
        Faint i-band limit of the density-tracer sample.
    star_galaxy_min : int
        Minimum value of the star/galaxy classifier (``star_galaxy`` column, DES EXT_MASH,
        0 = most star-like … 4 = most galaxy-like) for an object to count as a galaxy.
    """

    mag_limit_i: float
    fit_mag_limit_i: float
    mag_bright_i: float
    snr_min_i: float
    snr_min_grz: float
    tracer_mag_limit_i: float
    star_galaxy_min: int

    def __post_init__(self) -> None:
        if self.mag_bright_i >= self.mag_limit_i:
            raise ConfigError("selection: need mag_bright_i < mag_limit_i")
        if self.fit_mag_limit_i < self.mag_limit_i:
            raise ConfigError("selection: need fit_mag_limit_i >= mag_limit_i")
        if self.snr_min_i <= 0.0 or self.snr_min_grz <= 0.0:
            raise ConfigError("selection: snr_min_i and snr_min_grz must be positive")
        if not 0 <= self.star_galaxy_min <= 4:
            raise ConfigError("selection: star_galaxy_min must be in [0, 4]")


@dataclass(frozen=True)
class ModelConfig:
    """Conditional GMM hyperparameters.

    Attributes
    ----------
    n_components : int
        K, number of mixture components.
    reg_covar : float
        Non-negative regularisation added to covariance diagonals (standardised units).
    max_iter : int
        Maximum EM iterations.
    n_init : int
        Number of EM initialisations.
    tol : float
        EM convergence tolerance.
    k_grid : tuple of int
        Candidate K values for selection by BIC on the held-out set. Empty → use
        ``n_components``.
    n_select : int
        Training rows used for each candidate fit during K selection (same number of
        held-out rows, or all of them if fewer, score the BIC).
    n_fit : int
        Maximum training rows for the final fit.
    """

    n_components: int
    reg_covar: float
    max_iter: int
    n_init: int
    tol: float
    k_grid: tuple[int, ...]
    n_select: int
    n_fit: int

    def __post_init__(self) -> None:
        if self.n_components < 1 or self.max_iter < 1 or self.n_init < 1:
            raise ConfigError("model: n_components, max_iter and n_init must be >= 1")
        if self.reg_covar < 0.0 or self.tol <= 0.0:
            raise ConfigError("model: need reg_covar >= 0 and tol > 0")
        if any(k < 1 for k in self.k_grid) or len(set(self.k_grid)) != len(self.k_grid):
            raise ConfigError("model: k_grid entries must be distinct and >= 1")
        if self.n_select < 1 or self.n_fit < 1:
            raise ConfigError("model: n_select and n_fit must be >= 1")


@dataclass(frozen=True)
class SeedsConfig:
    """Seeds for the explicit ``numpy.random.Generator`` objects used by each stage."""

    subsample: int
    fit: int
    sample: int
    split: int

    def __post_init__(self) -> None:
        if min(self.subsample, self.fit, self.sample, self.split) < 0:
            raise ConfigError("seeds: must be non-negative integers")


COLOURS: tuple[str, ...] = ("g_r", "r_i", "i_z")
"""Colour names usable in red/blue cuts (components 1-3 of y)."""

RED_CUT_MAG_PIVOT = 21.0
"""Pivot m_i of the colour–magnitude red cut: colour > threshold + slope (m_i − pivot)."""


@dataclass(frozen=True)
class RedCut:
    """Red/blue split for redshifts below ``z_max`` (and above the previous cut's z_max).

    A galaxy is red if colour > threshold + slope · (m_i − RED_CUT_MAG_PIVOT).
    """

    z_max: float
    colour: str
    threshold: float
    slope: float = 0.0

    def __post_init__(self) -> None:
        if self.colour not in COLOURS:
            raise ConfigError(f"validation.red_cuts: colour must be one of {COLOURS}")


@dataclass(frozen=True)
class ValidationConfig:
    """Held-out split and validation settings.

    Attributes
    ----------
    holdout_nside : int
        HEALPix nside of the superpixels assigned to the held-out set (spatial split).
    holdout_fraction : float
        Probability that a superpixel is held out.
    red_cuts : tuple of RedCut
        Fixed red/blue cuts, ordered by increasing z_max.
    """

    holdout_nside: int
    holdout_fraction: float
    red_cuts: tuple[RedCut, ...]

    def __post_init__(self) -> None:
        if self.holdout_nside < 1 or self.holdout_nside & (self.holdout_nside - 1):
            raise ConfigError("validation: holdout_nside must be a positive power of two")
        if not 0.0 < self.holdout_fraction < 1.0:
            raise ConfigError("validation: holdout_fraction must be in (0, 1)")
        zs = [c.z_max for c in self.red_cuts]
        if not zs or any(b <= a for a, b in itertools.pairwise(zs)):
            raise ConfigError("validation: red_cuts must be non-empty with increasing z_max")


@dataclass(frozen=True)
class Config:
    """Full synthpop configuration.

    Attributes
    ----------
    version : int
        Config schema/behaviour version; bump on any change to cuts, slicing, smoothing
        or ranking.
    """

    version: int
    cosmology: CosmologyConfig
    environment: EnvironmentConfig
    selection: SelectionConfig
    model: ModelConfig
    seeds: SeedsConfig
    validation: ValidationConfig

    def to_dict(self) -> dict[str, Any]:
        """Return the config as a plain nested dict."""
        return dataclasses.asdict(self)

    @property
    def hash(self) -> str:
        """SHA-256 hex digest of the canonical JSON form of the config."""
        blob = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode()).hexdigest()

    @property
    def short_hash(self) -> str:
        """First 12 hex characters of :attr:`hash`."""
        return self.hash[:12]


def _coerce(value: Any, typ: Any, where: str) -> Any:
    """Check/convert a scalar YAML value against a dataclass field type."""
    if typ is float:
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ConfigError(f"{where}: expected a number, got {value!r}")
        return float(value)
    if typ is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{where}: expected an integer, got {value!r}")
        return value
    if typ is str:
        if not isinstance(value, str):
            raise ConfigError(f"{where}: expected a string, got {value!r}")
        return value
    raise TypeError(f"unsupported field type {typ!r}")  # programming error


def _build(cls: type, data: Any, where: str) -> Any:
    """Recursively build dataclass ``cls`` from a mapping, rejecting unknown keys."""
    if not isinstance(data, dict):
        raise ConfigError(f"{where}: expected a mapping, got {type(data).__name__}")
    hints = typing.get_type_hints(cls)
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(data) - set(fields)
    if unknown:
        raise ConfigError(f"{where}: unknown key(s) {sorted(unknown)}")
    kwargs: dict[str, Any] = {}
    for name, field in fields.items():
        sub = f"{where}.{name}" if where else name
        if name not in data:
            has_default = field.default is not dataclasses.MISSING
            if has_default or field.default_factory is not dataclasses.MISSING:
                continue
            raise ConfigError(f"{sub}: missing required key")
        typ = hints[name]
        if typing.get_origin(typ) is tuple:
            elem = typing.get_args(typ)[0]
            if not isinstance(data[name], list):
                raise ConfigError(f"{sub}: expected a list")
            kwargs[name] = tuple(
                _build(elem, v, f"{sub}[{i}]") if dataclasses.is_dataclass(elem)
                else _coerce(v, elem, f"{sub}[{i}]")
                for i, v in enumerate(data[name])
            )  # fmt: skip
        elif dataclasses.is_dataclass(typ):
            kwargs[name] = _build(typ, data[name], sub)
        elif isinstance(typ, types.UnionType):
            raise TypeError(f"unsupported union type for {sub}")
        else:
            kwargs[name] = _coerce(data[name], typ, sub)
    return cls(**kwargs)


def config_from_dict(data: dict[str, Any]) -> Config:
    """Build and validate a :class:`Config` from a nested dict.

    Raises
    ------
    ConfigError
        On unknown/missing keys, wrong types or invalid values.
    """
    return _build(Config, data, "")


def load_config(path: str | Path) -> Config:
    """Load and validate a YAML configuration file.

    Parameters
    ----------
    path : str or Path
        Path to the YAML file (e.g. ``configs/default.yaml``).

    Returns
    -------
    Config
        The validated configuration.
    """
    with open(path) as fh:
        data = yaml.safe_load(fh)
    return config_from_dict(data)


REQUIRED_COLUMNS: tuple[str, ...] = (
    "id", "ra", "dec", "photoz", "photoz_err", "ebv", "star_galaxy",
    "flags_gold", "flags_foreground", "flags_footprint",
    *(f"flux_{b}" for b in "griz"), *(f"flux_err_{b}" for b in "griz"),
)  # fmt: skip
"""Logical column names every input catalogue must provide."""


@dataclass(frozen=True)
class ColumnMap:
    """Mapping from logical column names to the names used in a specific input file.

    Attributes
    ----------
    group : str
        HDF5 group holding the catalogue datasets.
    columns : dict[str, str]
        Logical name → file column name.
    fluxes_dereddened : bool
        Whether the ``flux_*`` columns are already corrected for Galactic extinction.
    sentinels : dict[str, float]
        Placeholder values marking missing measurements (``bad_value``, ``mag_floor``,
        ``photoz_bad``).
    extinction_coefficients : dict[str, float]
        R_b = A_b / E(B−V) per band.
    source : str
        What the names were verified against.
    """

    group: str
    columns: dict[str, str]
    fluxes_dereddened: bool
    sentinels: dict[str, float]
    extinction_coefficients: dict[str, float]
    source: str

    def __getitem__(self, logical: str) -> str:
        """File column name for a logical name."""
        try:
            return self.columns[logical]
        except KeyError:
            raise KeyError(f"no column mapped for logical name {logical!r}") from None


def load_columns(path: str | Path) -> ColumnMap:
    """Load ``configs/columns.yaml``.

    Raises
    ------
    ConfigError
        If the mapping is unverified, incomplete, or has null entries.
    """
    with open(path) as fh:
        data = yaml.safe_load(fh)
    if not data.get("verified", False):
        raise ConfigError(f"{path}: column mapping is not verified against the input schema")
    columns = data.get("columns") or {}
    missing = [k for k in REQUIRED_COLUMNS if not columns.get(k)]
    if missing:
        raise ConfigError(f"{path}: missing or null column names for {missing}")
    sentinels = {k: float(v) for k, v in (data.get("sentinels") or {}).items()}
    for key in ("bad_value", "mag_floor", "photoz_bad"):
        if key not in sentinels:
            raise ConfigError(f"{path}: sentinels.{key} is required")
    coeffs = data.get("extinction_coefficients") or {}
    if any(coeffs.get(b) is None for b in "griz"):
        raise ConfigError(f"{path}: extinction_coefficients needs g, r, i, z")
    return ColumnMap(
        group=str(data.get("group", "")),
        columns={str(k): str(v) for k, v in columns.items() if v},
        fluxes_dereddened=bool(data.get("fluxes_dereddened", False)),
        sentinels=sentinels,
        extinction_coefficients={b: float(coeffs[b]) for b in "griz"},
        source=str(data.get("source", "")),
    )
