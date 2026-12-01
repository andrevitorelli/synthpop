"""Tracer counts → mask-corrected, smoothed overdensity δ_g on HEALPix, per redshift slice.

Symbols (see CLAUDE.md)
-----------------------
n_pix  (``counts``)       tracer counts per pixel.
f_pix  (``frac``)         unmasked fraction of the pixel, from a high-resolution binary mask.
n̄                         mean tracer count per unit unmasked pixel, n̄ = Σ n_pix / Σ f_pix.
θ_R    (``theta_smooth``) angular smoothing scale of a slice, θ_R = R / D_M(z_mid).
δ_g    (``delta``)        smoothed overdensity.

Smoothing is a *normalised convolution* with a Gaussian kernel S of width σ = θ_R:

    δ_g = S[n_pix] / (n̄ · S[f_pix]) − 1,

which equals the smoothed n/(f n̄) − 1 away from mask edges and stays unbiased near them
(a uniform catalogue on any footprint gives δ_g ≈ 0). Pixels with f_pix = 0 or
S[f_pix] < ``frac_min`` are invalid and set to NaN.

All maps are full-sky HEALPix in RING ordering. Angles are degrees at interfaces.
"""

from __future__ import annotations

import healpy as hp
import numpy as np
from numpy.typing import ArrayLike, NDArray

from synthpop.config import EnvironmentConfig
from synthpop.cosmology import Cosmology


def slice_edges(env: EnvironmentConfig) -> NDArray[np.float64]:
    """Redshift slice edges z_min, z_min + Δz, …, z_max."""
    n = round((env.z_max - env.z_min) / env.dz_slice)
    return np.round(env.z_min + env.dz_slice * np.arange(n + 1), 10)


def slice_index(z: ArrayLike, edges: NDArray[np.float64]) -> NDArray[np.int64]:
    """Index of the slice [edges[k], edges[k+1]) containing each z; −1 outside the range."""
    z = np.asarray(z, dtype=np.float64)
    k = np.searchsorted(edges, z, side="right") - 1
    k[(z < edges[0]) | (z >= edges[-1]) | ~np.isfinite(z)] = -1
    return k


def count_map(ra: ArrayLike, dec: ArrayLike, nside: int) -> NDArray[np.float64]:
    """Tracer counts n_pix per RING pixel. ``ra``, ``dec`` in degrees."""
    pix = hp.ang2pix(nside, np.asarray(ra), np.asarray(dec), lonlat=True)
    return np.bincount(pix, minlength=hp.nside2npix(nside)).astype(np.float64)


def coverage_fraction(
    valid_pixels_nest: ArrayLike, nside_mask: int, nside: int
) -> NDArray[np.float64]:
    """Unmasked fraction f_pix of each RING pixel at ``nside`` from high-res valid pixels.

    Parameters
    ----------
    valid_pixels_nest : array_like of int
        NEST indices (at ``nside_mask``) of the valid (unmasked) mask pixels.
    nside_mask : int
        nside of the binary mask; must be ≥ ``nside`` (both powers of two).
    nside : int
        nside of the output map.

    Returns
    -------
    ndarray
        f_pix ∈ [0, 1] per RING pixel at ``nside``.
    """
    if nside_mask < nside:
        raise ValueError("nside_mask must be >= nside")
    shift = 2 * (int(np.log2(nside_mask)) - int(np.log2(nside)))
    parents = np.asarray(valid_pixels_nest, dtype=np.int64) >> shift
    counts = np.bincount(parents, minlength=hp.nside2npix(nside)).astype(np.float64)
    frac_nest = counts / float(1 << shift)
    return hp.reorder(frac_nest, n2r=True)


def accumulate_coverage(
    counts_nest: NDArray[np.float64], valid_pixels_nest: ArrayLike, nside_mask: int, nside: int
) -> None:
    """Add valid-pixel counts of one mask chunk to ``counts_nest`` (NEST, at ``nside``), in place.

    Use with :func:`coverage_fraction_from_counts` to build f_pix chunk by chunk.
    """
    shift = 2 * (int(np.log2(nside_mask)) - int(np.log2(nside)))
    parents = np.asarray(valid_pixels_nest, dtype=np.int64) >> shift
    counts_nest += np.bincount(parents, minlength=counts_nest.size)


def coverage_fraction_from_counts(
    counts_nest: NDArray[np.float64], nside_mask: int, nside: int
) -> NDArray[np.float64]:
    """f_pix (RING) from accumulated NEST valid-pixel counts."""
    shift = 2 * (int(np.log2(nside_mask)) - int(np.log2(nside)))
    return hp.reorder(counts_nest / float(1 << shift), n2r=True)


def smooth(m: NDArray[np.float64], theta_smooth_deg: float) -> NDArray[np.float64]:
    """Gaussian smoothing with σ = ``theta_smooth_deg`` (degrees) of a full-sky RING map.

    ``lmax`` is limited to where the Gaussian beam has fallen by e^{−12.5} (ℓ ≈ 5/σ), or
    3·nside − 1 if smaller.
    """
    nside = hp.npix2nside(m.size)
    sigma = np.radians(theta_smooth_deg)
    lmax = int(min(3 * nside - 1, np.ceil(5.0 / sigma)))
    return hp.smoothing(m, sigma=sigma, lmax=lmax, iter=1, use_pixel_weights=False)


def overdensity(
    counts: NDArray[np.float64],
    frac: NDArray[np.float64],
    theta_smooth_deg: float,
    frac_min: float,
) -> NDArray[np.float64]:
    """Mask-corrected smoothed overdensity δ_g = S[n] / (n̄ S[f]) − 1 (NaN where invalid).

    Parameters
    ----------
    counts : ndarray
        n_pix per RING pixel (tracers outside the mask must already be removed).
    frac : ndarray
        f_pix per RING pixel.
    theta_smooth_deg : float
        θ_R, Gaussian σ in degrees.
    frac_min : float
        Minimum S[f_pix] for a valid pixel.
    """
    if counts.shape != frac.shape:
        raise ValueError("counts and frac must have the same shape")
    nbar = counts.sum() / frac.sum()
    s_n = smooth(counts, theta_smooth_deg)
    s_f = smooth(frac, theta_smooth_deg)
    valid = (frac > 0) & (s_f >= frac_min)
    delta = np.full(counts.shape, np.nan)
    delta[valid] = s_n[valid] / (nbar * s_f[valid]) - 1.0
    return delta


def slice_overdensities(
    ra: ArrayLike,
    dec: ArrayLike,
    z: ArrayLike,
    frac: NDArray[np.float64],
    env: EnvironmentConfig,
    cosmo: Cosmology,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """δ_g maps for every redshift slice.

    Parameters
    ----------
    ra, dec : array_like
        Tracer positions [deg], already restricted to the mask.
    z : array_like
        Tracer photo-z, used only to assign slices.
    frac : ndarray
        f_pix at ``env.nside`` (RING).
    env : EnvironmentConfig
    cosmo : Cosmology

    Returns
    -------
    edges : ndarray, shape (n_slices + 1,)
    delta : ndarray, shape (n_slices, npix)
    """
    ra, dec = np.asarray(ra), np.asarray(dec)
    edges = slice_edges(env)
    k = slice_index(z, edges)
    deltas = np.empty((edges.size - 1, frac.size))
    for j in range(edges.size - 1):
        sel = k == j
        theta = float(cosmo.theta_smooth(0.5 * (edges[j] + edges[j + 1]), env.r_smooth))
        deltas[j] = overdensity(count_map(ra[sel], dec[sel], env.nside), frac, theta, env.frac_min)
    return edges, deltas
