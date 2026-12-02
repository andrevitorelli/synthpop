"""Galaxy selection for the training and density-tracer samples.

All functions are pure: they take a catalogue as a mapping of logical column name → array
(see ``configs/columns.yaml``) and return boolean masks or derived arrays.

Cuts (all magnitudes are dereddened AB, from the ``flux_*`` columns with ZERO_POINT):

- valid photometry: g, r, i, z fluxes and errors finite, positive, not the sentinel value;
- quality: in footprint, no foreground-mask flag, no Gold flag;
- galaxy: star/galaxy classifier ≥ ``star_galaxy_min``;
- signal-to-noise: F_i / σ_F,i ≥ ``snr_min_i`` and F_b / σ_F,b ≥ ``snr_min_grz`` for
  b ∈ {g, r, z};
- magnitude: ``mag_bright_i`` < m_i ≤ ``fit_mag_limit_i`` (training/fit sample);
- redshift: valid photo-z with ``z_min`` ≤ z < ``z_max``.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray

from synthpop.config import ColumnMap, EnvironmentConfig, SelectionConfig
from synthpop.photometry import BANDS, flux_to_mag, pack_phot

Catalogue = Mapping[str, NDArray]


def valid_photometry(cat: Catalogue, cmap: ColumnMap) -> NDArray[np.bool_]:
    """Objects with usable g, r, i, z fluxes and flux errors."""
    bad = cmap.sentinels["bad_value"]
    ok = np.ones(len(cat["ra"]), dtype=bool)
    for b in BANDS:
        f, e = cat[f"flux_{b}"], cat[f"flux_err_{b}"]
        ok &= np.isfinite(f) & np.isfinite(e) & (f > 0) & (e > 0) & (f != bad) & (e != bad)
    return ok


def quality_mask(cat: Catalogue) -> NDArray[np.bool_]:
    """In footprint (flag == 1), clean foreground mask (== 0) and clean Gold flags (== 0)."""
    return (cat["flags_footprint"] == 1) & (cat["flags_foreground"] == 0) & (cat["flags_gold"] == 0)


def galaxy_mask(cat: Catalogue, sel: SelectionConfig) -> NDArray[np.bool_]:
    """Star/galaxy classifier at or above ``sel.star_galaxy_min``."""
    return cat["star_galaxy"] >= sel.star_galaxy_min


def snr_mask(cat: Catalogue, snr_min_i: float, snr_min_grz: float) -> NDArray[np.bool_]:
    """S/N = F_b / σ_F,b ≥ ``snr_min_i`` for b = i and ≥ ``snr_min_grz`` for b ∈ {g, r, z}.

    Assumes :func:`valid_photometry` (positive errors).
    """
    ok = np.ones(len(cat["ra"]), dtype=bool)
    with np.errstate(divide="ignore", invalid="ignore"):
        for b in BANDS:
            threshold = snr_min_i if b == "i" else snr_min_grz
            ok &= cat[f"flux_{b}"] / cat[f"flux_err_{b}"] >= threshold
    return ok


def magnitudes(cat: Catalogue) -> NDArray[np.float64]:
    """Dereddened g, r, i, z magnitudes from the flux columns, shape (N, 4); NaN if F ≤ 0."""
    return np.stack([flux_to_mag(cat[f"flux_{b}"]) for b in BANDS], axis=-1)


def photoz_mask(cat: Catalogue, cmap: ColumnMap, z_min: float, z_max: float) -> NDArray[np.bool_]:
    """Valid photo-z (not the sentinel, finite) with z_min ≤ z < z_max."""
    z = cat["photoz"]
    return np.isfinite(z) & (z != cmap.sentinels["photoz_bad"]) & (z >= z_min) & (z < z_max)


def training_mask(
    cat: Catalogue,
    cmap: ColumnMap,
    sel: SelectionConfig,
    env: EnvironmentConfig,
    z_range: tuple[float, float] | None = None,
) -> NDArray[np.bool_]:
    """All cuts for the colour-model (training) sample; see the module docstring.

    ``z_range`` overrides the photo-z range (default: ``env.z_min``, ``env.z_max``).
    """
    ok = valid_photometry(cat, cmap) & quality_mask(cat) & galaxy_mask(cat, sel)
    ok &= snr_mask(cat, sel.snr_min_i, sel.snr_min_grz)
    with np.errstate(invalid="ignore"):
        m_i = flux_to_mag(cat["flux_i"])
        ok &= (m_i > sel.mag_bright_i) & (m_i <= sel.fit_mag_limit_i)
    z_lo, z_hi = z_range if z_range is not None else (env.z_min, env.z_max)
    return ok & photoz_mask(cat, cmap, z_lo, z_hi)


def tracer_mask(
    cat: Catalogue,
    cmap: ColumnMap,
    sel: SelectionConfig,
    env: EnvironmentConfig,
    z_range: tuple[float, float] | None = None,
) -> NDArray[np.bool_]:
    """Density-tracer sample: valid, clean galaxies with m_i ≤ ``tracer_mag_limit_i``.

    No S/N cut; photo-z must be valid and inside [z_min, z_max) so the tracer can be sliced.
    """
    ok = valid_photometry(cat, cmap) & quality_mask(cat) & galaxy_mask(cat, sel)
    with np.errstate(invalid="ignore"):
        ok &= flux_to_mag(cat["flux_i"]) <= sel.tracer_mag_limit_i
    z_lo, z_hi = z_range if z_range is not None else (env.z_min, env.z_max)
    return ok & photoz_mask(cat, cmap, z_lo, z_hi)


def to_cond_phot(cat: Catalogue) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Redshift z and photometry y = (m_i, g−r, r−i, i−z) for selected objects.

    Returns
    -------
    z : ndarray, shape (N,)
        Photo-z point estimate.
    phot : ndarray, shape (N, 4)
        y from dereddened magnitudes.
    """
    return np.asarray(cat["photoz"], dtype=np.float64), pack_phot(magnitudes(cat))
