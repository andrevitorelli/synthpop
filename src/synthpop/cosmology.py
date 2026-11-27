"""Cosmological distances used by synthpop.

Thin wrapper around an ``astropy.cosmology`` realization (default Planck18). The comoving
transverse distance D_M(z) is tabulated once on a fine grid and interpolated with a cubic
spline, because direct astropy evaluation is slow for millions of redshifts when radiation
and massive neutrinos are included.

Units
-----
- D_M is returned in h⁻¹ Mpc (the environment code works in h⁻¹ Mpc).
- The distance modulus μ uses the physical luminosity distance and is h-independent as
  returned: μ = 5 log₁₀(D_L / 10 pc).
- Angles are returned in degrees.
"""

from __future__ import annotations

import numpy as np
from astropy import cosmology as ap_cosmology
from astropy import units as u
from astropy.cosmology import realizations
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import CubicSpline


class Cosmology:
    """Distance calculator built on an astropy cosmology realization.

    Parameters
    ----------
    name : str
        Name of an ``astropy.cosmology`` realization, e.g. ``"Planck18"``.
    z_max : float
        Upper redshift of the interpolation table. Redshifts above it raise ``ValueError``.
    n_grid : int
        Number of table points in [0, z_max].

    Attributes
    ----------
    astropy : astropy.cosmology.FLRW
        The underlying astropy cosmology.
    h : float
        Dimensionless Hubble parameter, H₀ / (100 km s⁻¹ Mpc⁻¹).
    """

    def __init__(self, name: str = "Planck18", z_max: float = 3.0, n_grid: int = 3001) -> None:
        if name not in realizations.available:
            raise ValueError(
                f"unknown cosmology {name!r}; choose from {list(realizations.available)}"
            )
        if z_max <= 0.0 or n_grid < 4:
            raise ValueError("need z_max > 0 and n_grid >= 4")
        self.name = name
        self.astropy = getattr(ap_cosmology, name)
        self.h = float(self.astropy.h)
        self.z_max = float(z_max)
        grid = np.linspace(0.0, z_max, n_grid)
        d_m_mpc = self.astropy.comoving_transverse_distance(grid).to_value(u.Mpc)
        self._d_m_mpc = CubicSpline(grid, d_m_mpc)

    def _check_z(self, z: ArrayLike, *, positive: bool) -> NDArray[np.float64]:
        z = np.asarray(z, dtype=np.float64)
        if not np.all(np.isfinite(z)):
            raise ValueError("redshifts must be finite")
        if positive and np.any(z <= 0.0):
            raise ValueError("redshifts must be > 0")
        if np.any(z < 0.0) or np.any(z > self.z_max):
            raise ValueError(f"redshifts must lie in [0, {self.z_max}] (the table range)")
        return z

    def comoving_transverse_distance(self, z: ArrayLike) -> NDArray[np.float64]:
        """Comoving transverse distance D_M(z).

        Parameters
        ----------
        z : array_like
            Redshift(s), 0 <= z <= z_max.

        Returns
        -------
        ndarray
            D_M in h⁻¹ Mpc, same shape as ``z``.
        """
        z = self._check_z(z, positive=False)
        return self._d_m_mpc(z) * self.h

    def distance_modulus(self, z: ArrayLike) -> NDArray[np.float64]:
        """Distance modulus μ(z) = 5 log₁₀(D_L / 10 pc), with D_L = (1 + z) D_M.

        Parameters
        ----------
        z : array_like
            Redshift(s), 0 < z <= z_max.

        Returns
        -------
        ndarray
            μ in magnitudes, same shape as ``z``.
        """
        z = self._check_z(z, positive=True)
        d_l_mpc = (1.0 + z) * self._d_m_mpc(z)
        return 5.0 * np.log10(d_l_mpc) + 25.0

    def theta_smooth(self, z: ArrayLike, r_smooth: float) -> NDArray[np.float64]:
        """Angular smoothing scale θ_R(z) = R / D_M(z).

        Parameters
        ----------
        z : array_like
            Redshift(s), 0 < z <= z_max. For a slice, pass its midpoint z_mid.
        r_smooth : float
            R, comoving transverse smoothing scale [h⁻¹ Mpc].

        Returns
        -------
        ndarray
            θ_R in degrees, same shape as ``z``.
        """
        if r_smooth <= 0.0:
            raise ValueError("r_smooth must be positive")
        z = self._check_z(z, positive=True)
        return np.degrees(r_smooth / self.comoving_transverse_distance(z))
