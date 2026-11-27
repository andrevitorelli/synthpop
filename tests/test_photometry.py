import numpy as np
import pytest

from synthpop.photometry import (
    ZERO_POINT,
    deredden,
    flux_err_to_mag_err,
    flux_to_mag,
    mag_to_flux,
    pack_phot,
    phot_to_flux,
    redden,
    unpack_phot,
)


def test_zero_point_definition():
    assert mag_to_flux(ZERO_POINT) == pytest.approx(1.0)
    assert flux_to_mag(1.0) == pytest.approx(ZERO_POINT)
    # 5 magnitudes = factor 100 in flux
    assert mag_to_flux(ZERO_POINT - 5.0) == pytest.approx(100.0)


def test_mag_flux_round_trip():
    rng = np.random.default_rng(0)
    mag = rng.uniform(14.0, 28.0, size=1000)
    np.testing.assert_allclose(flux_to_mag(mag_to_flux(mag)), mag, rtol=0, atol=1e-12)
    flux = rng.lognormal(3.0, 2.0, size=1000)
    np.testing.assert_allclose(mag_to_flux(flux_to_mag(flux)), flux, rtol=1e-12)


def test_non_positive_flux_gives_nan():
    out = flux_to_mag([-1.0, 0.0, np.nan, 10.0])
    assert np.all(np.isnan(out[:3]))
    assert np.isfinite(out[3])


def test_mag_err():
    # S/N = 10 -> sigma_m ~ 0.1086
    assert flux_err_to_mag_err(100.0, 10.0) == pytest.approx(2.5 / np.log(10) / 10)
    assert np.isnan(flux_err_to_mag_err(-1.0, 1.0))


def test_deredden_sign_and_inverse():
    rng = np.random.default_rng(1)
    mag_obs = rng.uniform(18.0, 24.0, size=(50, 4))
    ebv = rng.uniform(0.0, 0.2, size=50)
    coeff = np.array([3.2, 2.2, 1.6, 1.2])
    mag = deredden(mag_obs, ebv, coeff)
    # Extinction dims objects, so dereddened magnitudes are brighter (smaller).
    assert np.all(mag <= mag_obs)
    assert np.all(mag[ebv > 0] < mag_obs[ebv > 0])
    np.testing.assert_allclose(mag_obs - mag, ebv[:, None] * coeff)
    np.testing.assert_allclose(redden(mag, ebv, coeff), mag_obs)


def test_deredden_single_band_and_shape_check():
    np.testing.assert_allclose(deredden([20.0, 21.0], [0.1, 0.0], 2.0), [19.8, 21.0])
    with pytest.raises(ValueError):
        deredden(np.zeros((3, 4)), np.zeros(3), 2.0)


def test_pack_unpack():
    mags = np.array([[22.0, 21.0, 20.5, 20.2]])  # g, r, i, z
    phot = pack_phot(mags)
    np.testing.assert_allclose(phot, [[20.5, 1.0, 0.5, 0.3]])
    np.testing.assert_allclose(unpack_phot(phot), mags)
    rng = np.random.default_rng(2)
    many = rng.normal(21.0, 1.0, size=(10, 7, 4))
    np.testing.assert_allclose(unpack_phot(pack_phot(many)), many, atol=1e-12)
    np.testing.assert_allclose(phot_to_flux(pack_phot(many)), mag_to_flux(many), rtol=1e-12)
    with pytest.raises(ValueError):
        pack_phot(np.zeros((3, 5)))
