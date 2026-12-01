"""Per-slice rank of δ_g and its Gaussianisation u′ = Φ⁻¹(u).

This is the one ranking procedure shared by the DES data and any target map, so that the
model's environment input means the same thing for both (CLAUDE.md, design decision 2).

Definition: within a slice, u is the fraction of *valid pixels* with lower δ_g (an
area-weighted percentile; ties get their average rank), u = (rank − ½) / N_valid ∈ (0, 1),
and u′ = Φ⁻¹(u). Galaxies take the u′ of the pixel they sit in (:meth:`EnvMaps.lookup`).
Because u is defined over area, galaxies (which prefer dense pixels) have a u′ distribution
skewed to positive values; the conditional model learns that through the joint fit.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import healpy as hp
import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import ndtri
from scipy.stats import rankdata

from synthpop.environment.density import slice_index


def gaussianised_rank(delta: NDArray[np.float64]) -> NDArray[np.float64]:
    """u′ = Φ⁻¹(u) for every finite pixel of one slice map; NaN pixels stay NaN.

    Invariant under any strictly increasing transform of ``delta``.
    """
    env = np.full(delta.shape, np.nan)
    valid = np.isfinite(delta)
    n = int(valid.sum())
    if n == 0:
        return env
    u = (rankdata(delta[valid], method="average") - 0.5) / n
    env[valid] = ndtri(u)
    return env


def rank_slices(deltas: NDArray[np.float64]) -> NDArray[np.float64]:
    """Apply :func:`gaussianised_rank` to each slice map, shape (n_slices, npix)."""
    return np.stack([gaussianised_rank(d) for d in deltas])


@dataclass
class EnvMaps:
    """Per-slice δ_g and u′ maps stored on the footprint pixels only.

    Attributes
    ----------
    nside : int
        HEALPix nside (RING ordering).
    edges : ndarray, shape (n_slices + 1,)
        Redshift slice edges.
    pix : ndarray, shape (n_pix,)
        Sorted RING indices of the stored pixels (those with f_pix > 0).
    frac : ndarray, shape (n_pix,)
        f_pix of the stored pixels.
    delta : ndarray, shape (n_slices, n_pix)
        δ_g (NaN where invalid).
    env : ndarray, shape (n_slices, n_pix)
        u′ (NaN where invalid).
    """

    nside: int
    edges: NDArray[np.float64]
    pix: NDArray[np.int64]
    frac: NDArray[np.float64]
    delta: NDArray[np.float64]
    env: NDArray[np.float64]

    @classmethod
    def from_dense(
        cls,
        edges: NDArray[np.float64],
        frac: NDArray[np.float64],
        deltas: NDArray[np.float64],
        env_maps: NDArray[np.float64],
    ) -> EnvMaps:
        """Build from full-sky RING maps, keeping pixels with f_pix > 0."""
        pix = np.flatnonzero(frac > 0)
        return cls(
            hp.npix2nside(frac.size),
            np.asarray(edges, dtype=np.float64),
            pix,
            frac[pix],
            deltas[:, pix],
            env_maps[:, pix],
        )

    def lookup(self, ra: ArrayLike, dec: ArrayLike, z: ArrayLike) -> NDArray[np.float64]:
        """u′ for objects at (ra, dec) [deg] with redshift z.

        Objects outside the slice range, outside the stored pixels or in invalid pixels get NaN.
        """
        p = hp.ang2pix(self.nside, np.asarray(ra), np.asarray(dec), lonlat=True)
        k = slice_index(z, self.edges)
        idx = np.clip(np.searchsorted(self.pix, p), 0, self.pix.size - 1)
        ok = (k >= 0) & (self.pix[idx] == p)
        out = np.full(p.shape, np.nan)
        out[ok] = self.env[k[ok], idx[ok]]
        return out

    def save(self, path: str | Path) -> None:
        """Write to ``.npz`` (float32 maps, no pickle)."""
        path = Path(path)
        if path.suffix != ".npz":
            raise ValueError("path must end in .npz")
        np.savez(
            path,
            nside=np.int64(self.nside),
            edges=self.edges,
            pix=self.pix,
            frac=self.frac.astype(np.float32),
            delta=self.delta.astype(np.float32),
            env=self.env.astype(np.float32),
        )

    @classmethod
    def load(cls, path: str | Path) -> EnvMaps:
        """Read a file written by :meth:`save`."""
        with np.load(path, allow_pickle=False) as f:
            return cls(
                int(f["nside"]),
                f["edges"],
                f["pix"],
                f["frac"].astype(np.float64),
                f["delta"].astype(np.float64),
                f["env"].astype(np.float64),
            )
