"""DES reference quantities needed to apply the model to a simulated (e.g. GLASS) catalogue.

The model describes p(y | c, detected) for the DES population with
``mag_bright_i < m_i <= mag_limit_i``, conditioned on DNF photo-z. To use it on a simulation:

- the simulated galaxies should follow the DES population's surface density and n(z);
- each simulated galaxy gets a DES-like photo-z, drawn from a photo-z error model;
- environment is measured from a tracer subsample with the DES tracer density per slice.

This module computes those quantities from DES products:

``nz_phot``      dN/dz per deg² of the population vs DNF photo-z (histogram).
``sigma``        empirical distribution of DNF_ZSIGMA per photo-z bin (quantiles), defining
                 the error model z_phot = z_true + σ 𝒩(0, 1), σ drawn from that distribution.
``nz_true``      dN/dz per deg² vs true z, obtained by deconvolving ``nz_phot`` with the error
                 model (Richardson–Lucy), so that a simulation drawn from ``nz_true`` and given
                 photo-z reproduces ``nz_phot``.
``tracer``       tracer surface density per environment slice [deg⁻²].

Caveats: DNF_ZSIGMA is DNF's own uncertainty estimate (its calibration is not checked here);
the error model ignores its magnitude dependence (simulated galaxies have no magnitude yet).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from numpy.typing import ArrayLike, NDArray

QUANTILE_LEVELS = np.round(np.linspace(0.01, 0.99, 49), 4)
"""Levels at which the σ distribution is stored per redshift bin."""


@dataclass
class PhotoZErrorModel:
    """z_phot = z_true + σ · 𝒩(0, 1), with σ drawn from an empirical distribution per z bin.

    Attributes
    ----------
    z_edges : ndarray, shape (n_bins + 1,)
        Redshift bins in which the σ distribution is tabulated.
    levels : ndarray, shape (n_q,)
        Quantile levels.
    quantiles : ndarray, shape (n_bins, n_q)
        σ quantiles per bin (non-decreasing along the last axis).
    """

    z_edges: NDArray[np.float64]
    levels: NDArray[np.float64]
    quantiles: NDArray[np.float64]

    def _bin(self, z: NDArray) -> NDArray[np.int64]:
        return np.clip(np.searchsorted(self.z_edges, z, side="right") - 1, 0,
                       self.quantiles.shape[0] - 1)  # fmt: skip

    def draw_sigma(self, z: ArrayLike, rng: np.random.Generator) -> NDArray[np.float64]:
        """σ for each z, by inverse-CDF sampling of the tabulated quantiles of its bin."""
        z = np.asarray(z, dtype=np.float64)
        k = self._bin(z)
        u = rng.uniform(self.levels[0], self.levels[-1], z.shape)
        out = np.empty(z.shape)
        for j in np.unique(k):
            s = k == j
            out[s] = np.interp(u[s], self.levels, self.quantiles[j])
        return out

    def draw(self, z_true: ArrayLike, rng: np.random.Generator) -> NDArray[np.float64]:
        """DES-like photo-z for true redshifts ``z_true`` (no clipping)."""
        z_true = np.asarray(z_true, dtype=np.float64)
        return z_true + self.draw_sigma(z_true, rng) * rng.standard_normal(z_true.shape)

    def kernel(self, z_true_centres: NDArray, z_phot_edges: NDArray) -> NDArray[np.float64]:
        """K[t, p] = P(z_phot ∈ bin p | z_true = z_t), averaging the Gaussian over σ quantiles."""
        from scipy.special import ndtr

        k = self._bin(z_true_centres)
        sig = self.quantiles[k]  # (n_t, n_q), equal-weight σ mixture
        a = (z_phot_edges[None, None, :] - z_true_centres[:, None, None]) / sig[:, :, None]
        cdf = ndtr(a)  # (n_t, n_q, n_p + 1)
        return np.diff(cdf, axis=2).mean(axis=1)


def sigma_quantiles(
    z_phot: ArrayLike, sigma: ArrayLike, z_edges: NDArray[np.float64], min_count: int = 200
) -> NDArray[np.float64]:
    """σ quantiles at :data:`QUANTILE_LEVELS` per z bin; sparse bins copy the nearest filled bin."""
    z_phot, sigma = np.asarray(z_phot), np.asarray(sigma)
    nb = z_edges.size - 1
    q = np.full((nb, QUANTILE_LEVELS.size), np.nan)
    for j in range(nb):
        s = (z_phot >= z_edges[j]) & (z_phot < z_edges[j + 1]) & np.isfinite(sigma) & (sigma > 0)
        if s.sum() >= min_count:
            q[j] = np.quantile(sigma[s], QUANTILE_LEVELS)
    filled = np.flatnonzero(np.isfinite(q[:, 0]))
    if filled.size == 0:
        raise ValueError("no redshift bin has enough galaxies for σ quantiles")
    for j in range(nb):
        if not np.isfinite(q[j, 0]):
            q[j] = q[filled[np.argmin(np.abs(filled - j))]]
    return q


def deconvolve_nz(
    nz_phot: NDArray[np.float64], kernel: NDArray[np.float64], n_iter: int = 100
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Richardson–Lucy deconvolution of an observed photo-z histogram.

    Parameters
    ----------
    nz_phot : ndarray, shape (n_p,)
        Observed counts (or densities) per photo-z bin.
    kernel : ndarray, shape (n_t, n_p)
        K[t, p] = P(photo-z bin p | true bin t).
    n_iter : int
        Iterations (acts as regularisation; RL converges slowly towards the noisy solution).

    Returns
    -------
    nz_true : ndarray, shape (n_t,)
        Non-negative true-z histogram (same units as ``nz_phot``).
    predicted : ndarray, shape (n_p,)
        ``kernel.T @ nz_true``, for closure checks.
    """
    nz_true = np.maximum(nz_phot.astype(np.float64), 0.0) + 1e-12
    norm = kernel.sum(axis=1)
    norm = np.where(norm > 0, norm, 1.0)
    for _ in range(n_iter):
        pred = kernel.T @ nz_true
        ratio = np.divide(nz_phot, pred, out=np.zeros_like(pred), where=pred > 0)
        nz_true *= (kernel @ ratio) / norm
    return nz_true, kernel.T @ nz_true


@dataclass
class Reference:
    """DES reference quantities (see module docstring). Densities are per deg² (per unit z)."""

    z_edges: list[float]
    nz_phot_deg2: list[float]
    nz_true_deg2: list[float]
    sigma_z_edges: list[float]
    sigma_levels: list[float]
    sigma_quantiles: list[list[float]]
    tracer_slice_edges: list[float]
    tracer_density_deg2: list[float]
    area_deg2: float
    population: dict[str, Any]
    provenance: dict[str, Any] = field(default_factory=dict)

    @property
    def photoz_model(self) -> PhotoZErrorModel:
        """The photo-z error model."""
        return PhotoZErrorModel(np.asarray(self.sigma_z_edges), np.asarray(self.sigma_levels),
                                np.asarray(self.sigma_quantiles))  # fmt: skip

    def save(self, path: str | Path) -> None:
        """Write as YAML."""
        with open(path, "w") as fh:
            yaml.safe_dump(asdict(self), fh, sort_keys=False)

    @classmethod
    def load(cls, path: str | Path) -> Reference:
        """Read a YAML file written by :meth:`save`."""
        with open(path) as fh:
            return cls(**yaml.safe_load(fh))
