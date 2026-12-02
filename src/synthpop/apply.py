"""Apply the model to a simulated galaxy catalogue (positions + true redshifts).

Steps, mirroring how the model was trained on DES:

1. **Photo-z.** Each galaxy gets a DES-like photo-z, z_phot = z_true + σ 𝒩(0, 1), with σ from
   the DES DNF_ZSIGMA distribution at its redshift (:class:`synthpop.reference.PhotoZErrorModel`).
2. **Tracers.** A random subsample with the DES tracer surface density in each photo-z slice,
   so u′ carries DES-like shot noise.
3. **Environment.** The identical pipeline as for DES (``environment.density`` +
   ``environment.rank``): counts per slice (by photo-z), f_pix from the simulation footprint,
   normalised Gaussian smoothing at R, area-weighted rank → u′.
4. **Photometry.** y ~ p(y | z_phot, u′), truncated at the modelled magnitude limits, then
   (g, r, i, z) dereddened AB magnitudes and fluxes (ZERO_POINT = 30).

Galaxies whose photo-z falls outside the slice range, or whose pixel has no valid u′, get no
photometry (NaN) and ``has_phot = False``. Number counts are the simulation's business: its
density and n(z) should follow the DES population (see :mod:`synthpop.reference`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from synthpop.config import Config
from synthpop.cosmology import Cosmology
from synthpop.environment.density import slice_edges, slice_index, slice_overdensities
from synthpop.environment.rank import EnvMaps, rank_slices
from synthpop.model.cgmm import ConditionalGMM
from synthpop.photometry import mag_to_flux, unpack_phot
from synthpop.reference import Reference

SKY_DEG2 = 4.0 * np.pi * (180.0 / np.pi) ** 2


def footprint_area_deg2(frac: NDArray[np.float64]) -> float:
    """Unmasked area [deg²] of a full-sky RING f_pix map."""
    return float(frac.sum() * SKY_DEG2 / frac.size)


def tracer_subsample(
    z_phot: ArrayLike,
    slice_edges: NDArray[np.float64],
    density_deg2: ArrayLike,
    area_deg2: float,
    rng: np.random.Generator,
) -> tuple[NDArray[np.bool_], NDArray[np.float64]]:
    """Random tracer subsample with a target surface density per photo-z slice.

    Returns the boolean tracer mask and the achieved/target density ratio per slice (< 1 where
    the simulation is sparser than the target, in which case every galaxy is a tracer).
    """
    k = slice_index(z_phot, slice_edges)
    target = np.asarray(density_deg2, dtype=np.float64) * area_deg2
    keep = np.zeros(k.shape, dtype=bool)
    ratio = np.zeros(slice_edges.size - 1)
    u = rng.random(k.shape)
    for j in range(slice_edges.size - 1):
        s = k == j
        n = int(s.sum())
        p = 1.0 if n == 0 else min(1.0, target[j] / n)
        keep[s] = u[s] < p
        ratio[j] = (n * p / target[j]) if target[j] > 0 else np.nan
    return keep, ratio


@dataclass
class Assignment:
    """Result of :func:`assign_photometry` (arrays aligned with the input galaxies)."""

    z_phot: NDArray[np.float64]
    is_tracer: NDArray[np.bool_]
    env: NDArray[np.float64]
    has_phot: NDArray[np.bool_]
    mags: NDArray[np.float64]  # (N, 4) dereddened g, r, i, z; NaN where has_phot is False
    tracer_density_ratio: NDArray[np.float64]
    env_maps: EnvMaps


def assign_photometry(
    ra: ArrayLike,
    dec: ArrayLike,
    z_true: ArrayLike,
    frac: NDArray[np.float64],
    model: ConditionalGMM,
    reference: Reference,
    cfg: Config,
    rng: np.random.Generator,
) -> Assignment:
    """Photo-z, environment and photometry for a simulated catalogue.

    Parameters
    ----------
    ra, dec : array_like
        Positions [deg].
    z_true : array_like
        True redshifts.
    frac : ndarray
        Simulation footprint as an f_pix map at ``cfg.environment.nside`` (RING).
    model : ConditionalGMM
        Fitted model of p(y | z, u′).
    reference : Reference
        DES reference (photo-z error model, tracer densities).
    cfg : Config
        Configuration used for the DES products (slices, R, nside, magnitude limits).
    rng : numpy.random.Generator
    """
    ra, dec = np.asarray(ra, dtype=np.float64), np.asarray(dec, dtype=np.float64)
    env_cfg = cfg.environment
    z_phot = reference.photoz_model.draw(z_true, rng)

    edges = np.asarray(reference.tracer_slice_edges, dtype=np.float64)
    cfg_edges = slice_edges(env_cfg)
    if edges.shape != cfg_edges.shape or not np.allclose(edges, cfg_edges):
        raise ValueError("reference tracer slices differ from the config's environment slices")
    is_tracer, ratio = tracer_subsample(z_phot, edges, reference.tracer_density_deg2,
                                        footprint_area_deg2(frac), rng)  # fmt: skip

    edges_e, deltas = slice_overdensities(ra[is_tracer], dec[is_tracer], z_phot[is_tracer], frac,
                                          env_cfg, Cosmology(cfg.cosmology.name))  # fmt: skip
    maps = EnvMaps.from_dense(edges_e, frac, deltas, rank_slices(deltas))
    env = maps.lookup(ra, dec, z_phot)

    has = np.isfinite(env) & (slice_index(z_phot, edges_e) >= 0)
    mags = np.full((ra.size, 4), np.nan)
    if has.any():
        cond = np.column_stack([z_phot[has], env[has]])
        y = model.sample(cond, rng, mag_limit_i=cfg.selection.mag_limit_i,
                         mag_bright_i=cfg.selection.mag_bright_i)  # fmt: skip
        mags[has] = unpack_phot(y)
    return Assignment(z_phot, is_tracer, env, has, mags, ratio, maps)


def output_columns(a: Assignment) -> dict[str, NDArray]:
    """Columns added to the simulated catalogue (upper case, GLASS style)."""
    flux = mag_to_flux(a.mags)
    cols: dict[str, NDArray] = {"Z_PHOT": a.z_phot, "ENV": a.env, "IS_TRACER": a.is_tracer,
                                "HAS_PHOT": a.has_phot}  # fmt: skip
    for j, b in enumerate("GRIZ"):
        cols[f"MAG_{b}"] = a.mags[:, j]
        cols[f"FLUX_{b}"] = flux[:, j]
    return cols
