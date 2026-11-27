"""Magnitudes, fluxes, extinction and the photometry vector y.

Conventions
-----------
- Magnitudes are AB. Unless a name says ``obs``/``red``, they are dereddened.
- Catalogue fluxes F relate to magnitudes through m = ZERO_POINT − 2.5 log₁₀(F).
- y (code name ``phot``) is the vector (m_i, g−r, r−i, i−z), the space the model works in.
  Band magnitudes are stored in the order ``BANDS = (g, r, i, z)``.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

ZERO_POINT: float = 30.0
"""DES catalogue flux zero point: m = ZERO_POINT − 2.5 log₁₀(F).

TODO(Milestone 3): verify against the DES Y6 Gold documentation / file headers and cite
the source here. This is the only place the zero point may be defined.
"""

BANDS: tuple[str, ...] = ("g", "r", "i", "z")
"""Band order of magnitude arrays."""

PHOT_NAMES: tuple[str, ...] = ("m_i", "g_r", "r_i", "i_z")
"""Names of the components of y = (m_i, g−r, r−i, i−z)."""

_POGSON = 2.5 / np.log(10.0)


def mag_to_flux(mag: ArrayLike) -> NDArray[np.float64]:
    """Convert AB magnitudes to catalogue fluxes, F = 10^(−0.4 (m − ZERO_POINT)).

    Parameters
    ----------
    mag : array_like
        Magnitudes m.

    Returns
    -------
    ndarray
        Fluxes F on the ZERO_POINT scale.
    """
    return 10.0 ** (-0.4 * (np.asarray(mag, dtype=np.float64) - ZERO_POINT))


def flux_to_mag(flux: ArrayLike) -> NDArray[np.float64]:
    """Convert catalogue fluxes to AB magnitudes, m = ZERO_POINT − 2.5 log₁₀(F).

    Parameters
    ----------
    flux : array_like
        Fluxes F on the ZERO_POINT scale.

    Returns
    -------
    ndarray
        Magnitudes m; NaN where F <= 0 or F is not finite.
    """
    flux = np.asarray(flux, dtype=np.float64)
    good = np.isfinite(flux) & (flux > 0.0)
    out = np.full(flux.shape, np.nan)
    out[good] = ZERO_POINT - 2.5 * np.log10(flux[good])
    return out


def flux_err_to_mag_err(flux: ArrayLike, flux_err: ArrayLike) -> NDArray[np.float64]:
    """First-order magnitude error, σ_m = (2.5 / ln 10) σ_F / F.

    Parameters
    ----------
    flux, flux_err : array_like
        Flux F and its 1σ error σ_F (same scale).

    Returns
    -------
    ndarray
        σ_m in magnitudes; NaN where F <= 0.
    """
    flux = np.asarray(flux, dtype=np.float64)
    flux_err = np.asarray(flux_err, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = _POGSON * flux_err / flux
    return np.where(flux > 0.0, out, np.nan)


def extinction(ebv: ArrayLike, coeff: ArrayLike) -> NDArray[np.float64]:
    """Extinction A_b = R_b · E(B−V).

    Parameters
    ----------
    ebv : array_like
        E(B−V) per object, shape ``(...)``.
    coeff : array_like
        Extinction coefficient(s) R_b: a scalar for one band, or shape ``(n_bands,)``.

    Returns
    -------
    ndarray
        A_b with shape ``ebv.shape + coeff.shape``.
    """
    ebv = np.asarray(ebv, dtype=np.float64)
    coeff = np.asarray(coeff, dtype=np.float64)
    return ebv[(...,) + (None,) * coeff.ndim] * coeff


def deredden(mag_obs: ArrayLike, ebv: ArrayLike, coeff: ArrayLike) -> NDArray[np.float64]:
    """Remove Galactic extinction: m = m_obs − R_b · E(B−V).

    Parameters
    ----------
    mag_obs : array_like
        Observed (reddened) magnitudes, shape ``ebv.shape + coeff.shape``.
    ebv : array_like
        E(B−V) per object.
    coeff : array_like
        R_b, scalar or shape ``(n_bands,)``.

    Returns
    -------
    ndarray
        Dereddened magnitudes (brighter, i.e. smaller, for E(B−V) > 0).
    """
    mag_obs = np.asarray(mag_obs, dtype=np.float64)
    a_b = extinction(ebv, coeff)
    if a_b.shape != mag_obs.shape:
        raise ValueError(f"shape mismatch: mag {mag_obs.shape} vs ebv⊗coeff {a_b.shape}")
    return mag_obs - a_b


def redden(mag: ArrayLike, ebv: ArrayLike, coeff: ArrayLike) -> NDArray[np.float64]:
    """Apply Galactic extinction: m_red = m + R_b · E(B−V). Inverse of :func:`deredden`.

    Parameters
    ----------
    mag : array_like
        Dereddened magnitudes, shape ``ebv.shape + coeff.shape``.
    ebv : array_like
        E(B−V) per object.
    coeff : array_like
        R_b, scalar or shape ``(n_bands,)``.

    Returns
    -------
    ndarray
        Reddened magnitudes.
    """
    mag = np.asarray(mag, dtype=np.float64)
    a_b = extinction(ebv, coeff)
    if a_b.shape != mag.shape:
        raise ValueError(f"shape mismatch: mag {mag.shape} vs ebv⊗coeff {a_b.shape}")
    return mag + a_b


def pack_phot(mags: ArrayLike) -> NDArray[np.float64]:
    """Convert band magnitudes (g, r, i, z) to y = (m_i, g−r, r−i, i−z).

    Parameters
    ----------
    mags : array_like
        Magnitudes, shape ``(..., 4)`` in ``BANDS`` order.

    Returns
    -------
    ndarray
        y with shape ``(..., 4)``.
    """
    mags = np.asarray(mags, dtype=np.float64)
    if mags.shape[-1] != len(BANDS):
        raise ValueError(f"last axis must have length {len(BANDS)} (g, r, i, z)")
    g, r, i, z = np.moveaxis(mags, -1, 0)
    return np.stack([i, g - r, r - i, i - z], axis=-1)


def unpack_phot(phot: ArrayLike) -> NDArray[np.float64]:
    """Convert y = (m_i, g−r, r−i, i−z) back to band magnitudes (g, r, i, z).

    Parameters
    ----------
    phot : array_like
        y, shape ``(..., 4)``.

    Returns
    -------
    ndarray
        Magnitudes with shape ``(..., 4)`` in ``BANDS`` order.
    """
    phot = np.asarray(phot, dtype=np.float64)
    if phot.shape[-1] != len(PHOT_NAMES):
        raise ValueError(f"last axis must have length {len(PHOT_NAMES)} {PHOT_NAMES}")
    m_i, g_r, r_i, i_z = np.moveaxis(phot, -1, 0)
    r = m_i + r_i
    return np.stack([r + g_r, r, m_i, m_i - i_z], axis=-1)


def phot_to_flux(phot: ArrayLike) -> NDArray[np.float64]:
    """Convert y = (m_i, g−r, r−i, i−z) to (g, r, i, z) fluxes on the ZERO_POINT scale.

    Parameters
    ----------
    phot : array_like
        y, shape ``(..., 4)``.

    Returns
    -------
    ndarray
        Fluxes, shape ``(..., 4)`` in ``BANDS`` order.
    """
    return mag_to_flux(unpack_phot(phot))
