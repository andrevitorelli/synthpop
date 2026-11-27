import numpy as np
import pytest
from astropy import units as u
from astropy.cosmology import WMAP9, Planck18

from synthpop.cosmology import Cosmology

Z = np.array([0.01, 0.05, 0.1, 0.35, 0.7, 1.0, 1.5, 2.9])


@pytest.fixture(scope="module")
def cosmo():
    return Cosmology("Planck18")


def test_d_m_matches_astropy(cosmo):
    expected = Planck18.comoving_transverse_distance(Z).to_value(u.Mpc) * Planck18.h
    np.testing.assert_allclose(cosmo.comoving_transverse_distance(Z), expected, rtol=1e-7)
    assert cosmo.comoving_transverse_distance(0.0) == 0.0


def test_theta_smooth_matches_astropy(cosmo):
    r_smooth = 3.0  # h^-1 Mpc comoving
    # Independent route: astropy's comoving arcsec per kpc, with R converted to kpc.
    r_kpc = r_smooth / Planck18.h * 1e3
    expected_deg = (r_kpc * Planck18.arcsec_per_kpc_comoving(Z).to_value(u.arcsec / u.kpc)) / 3600
    np.testing.assert_allclose(cosmo.theta_smooth(Z, r_smooth), expected_deg, rtol=1e-7)


def test_distance_modulus_matches_astropy(cosmo):
    np.testing.assert_allclose(cosmo.distance_modulus(Z), Planck18.distmod(Z).value, atol=1e-7)


def test_other_realization():
    c = Cosmology("WMAP9")
    expected = WMAP9.comoving_transverse_distance(Z).to_value(u.Mpc) * WMAP9.h
    np.testing.assert_allclose(c.comoving_transverse_distance(Z), expected, rtol=1e-7)


def test_range_checks(cosmo):
    with pytest.raises(ValueError):
        cosmo.comoving_transverse_distance(3.5)
    with pytest.raises(ValueError):
        cosmo.distance_modulus(0.0)
    with pytest.raises(ValueError):
        cosmo.theta_smooth(-0.1, 3.0)
    with pytest.raises(ValueError):
        cosmo.theta_smooth(0.5, 0.0)
    with pytest.raises(ValueError):
        Cosmology("NotACosmology")
