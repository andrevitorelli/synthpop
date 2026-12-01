"""Tests for environment/density.py, environment/rank.py and chunked mask reading."""

from pathlib import Path

import healpy as hp
import healsparse as hsp
import numpy as np
import pytest
from scipy import stats

from synthpop.config import load_config
from synthpop.data import query
from synthpop.environment import density, rank

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


def random_sphere(n, rng):
    """Uniform points on the sphere, (ra, dec) in degrees."""
    ra = rng.uniform(0.0, 360.0, n)
    dec = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, n)))
    return ra, dec


def footprint_pixels(nside_mask, rng):
    """NEST pixels of a masked footprint: a cap with random circular holes (star masks)."""
    npix = hp.nside2npix(nside_mask)
    ra, dec = hp.pix2ang(nside_mask, np.arange(npix), nest=True, lonlat=True)
    keep = dec > 30.0
    vec = hp.ang2vec(ra, dec, lonlat=True)
    for _ in range(40):
        c = hp.ang2vec(rng.uniform(0, 360), rng.uniform(35, 85), lonlat=True)
        keep &= vec @ c < np.cos(np.radians(rng.uniform(0.5, 2.0)))
    return np.flatnonzero(keep)


# --------------------------------------------------------------------------- slices
def test_slice_edges_and_index():
    cfg = load_config(CONFIG)
    edges = density.slice_edges(cfg.environment)
    np.testing.assert_allclose(edges, np.round(np.arange(0.1, 1.21, 0.1), 10))
    k = density.slice_index([0.05, 0.1, 0.15, 0.2, 1.19, 1.2, np.nan], edges)
    np.testing.assert_array_equal(k, [-1, 0, 0, 1, 10, -1, -1])


# --------------------------------------------------------------------------- coverage
def test_coverage_fraction_exact():
    nside_mask, nside = 64, 16  # 16 sub-pixels per output pixel
    sub = 1 << (2 * 2)
    valid = np.concatenate([np.arange(0, sub), np.arange(sub, sub + 4)])  # pixel 0 full, 1 quarter
    frac_ring = density.coverage_fraction(valid, nside_mask, nside)
    frac_nest = hp.reorder(frac_ring, r2n=True)
    assert frac_nest[0] == 1.0 and frac_nest[1] == 0.25 and frac_nest[2:].sum() == 0.0
    counts = np.zeros(hp.nside2npix(nside))
    density.accumulate_coverage(counts, valid[:10], nside_mask, nside)
    density.accumulate_coverage(counts, valid[10:], nside_mask, nside)
    np.testing.assert_array_equal(
        density.coverage_fraction_from_counts(counts, nside_mask, nside), frac_ring
    )
    with pytest.raises(ValueError):
        density.coverage_fraction(valid, 8, 16)


# --------------------------------------------------------------------------- mask correction
def test_uniform_randoms_on_masked_footprint_give_zero_overdensity():
    """CLAUDE.md required test: a uniform catalogue on a masked footprint gives δ_g ≈ 0."""
    rng = np.random.default_rng(10)
    nside_mask, nside = 256, 64
    valid = footprint_pixels(nside_mask, rng)
    frac = density.coverage_fraction(valid, nside_mask, nside)

    ra, dec = random_sphere(6_000_000, rng)
    inside = np.isin(hp.ang2pix(nside_mask, ra, dec, nest=True, lonlat=True), valid)
    counts = density.count_map(ra[inside], dec[inside], nside)

    theta = 3 * np.degrees(hp.nside2resol(nside))  # σ ≈ 3 pixels
    delta = density.overdensity(counts, frac, theta, frac_min=0.5)
    good = np.isfinite(delta)
    assert good.sum() > 0.8 * (frac > 0.5).sum()
    assert abs(np.mean(delta[good])) < 0.005

    # Edge pixels (partially masked or next to a hole) are unbiased too.
    edge = good & (frac < 0.99)
    assert edge.sum() > 200
    assert abs(np.mean(delta[edge])) < 0.01

    # Without the normalised convolution, edges would be biased low: check the test has teeth.
    nbar = counts.sum() / frac.sum()
    naive = density.smooth(counts / nbar, theta) - 1.0
    assert np.mean(naive[edge]) < -0.05


# --------------------------------------------------------------------------- ranks
def test_rank_invariant_under_monotonic_transforms():
    """CLAUDE.md required test: ranks are invariant to monotonic transforms of δ."""
    rng = np.random.default_rng(11)
    delta = rng.lognormal(0.0, 0.7, 20_000) - 1.0
    delta[rng.random(delta.size) < 0.1] = np.nan
    ref = rank.gaussianised_rank(delta)
    for f in (lambda d: 3.0 * d + 7.0, lambda d: np.log1p(d), lambda d: d**3, np.arctan):
        np.testing.assert_allclose(rank.gaussianised_rank(f(delta)), ref, equal_nan=True)
    np.testing.assert_array_equal(np.isnan(ref), np.isnan(delta))


def test_env_is_standard_normal_per_slice():
    """CLAUDE.md required test: u′ ~ 𝒩(0, 1) within each slice."""
    rng = np.random.default_rng(12)
    deltas = rng.lognormal(0.0, 0.8, (3, 30_000)) - 1.0
    deltas[:, :500] = np.nan
    env = rank.rank_slices(deltas)
    for e in env:
        v = e[np.isfinite(e)]
        assert abs(v.mean()) < 1e-3 and abs(v.std() - 1.0) < 5e-3
        assert stats.kstest(v, "norm").pvalue > 0.5


def test_rank_handles_ties_and_empty_maps():
    env = rank.gaussianised_rank(np.array([1.0, 1.0, 2.0, np.nan]))
    assert env[0] == env[1] < env[2] and np.isnan(env[3])
    assert np.all(np.isnan(rank.gaussianised_rank(np.full(5, np.nan))))


# --------------------------------------------------------------------------- env maps
def test_env_maps_lookup_and_round_trip(tmp_path):
    nside = 16
    npix = hp.nside2npix(nside)
    edges = np.array([0.1, 0.2, 0.3])
    frac = np.zeros(npix)
    frac[100:200] = 1.0
    deltas = np.full((2, npix), np.nan)
    deltas[:, 100:200] = np.arange(200)[None, 100:200] * np.array([[1.0], [-1.0]])
    maps = rank.EnvMaps.from_dense(edges, frac, deltas, rank.rank_slices(deltas))
    assert maps.pix.size == 100

    ra, dec = hp.pix2ang(nside, np.array([150, 150, 150, 5, 150]), lonlat=True)
    u = maps.lookup(ra, dec, [0.15, 0.25, 0.35, 0.15, 0.05])
    assert u[0] == pytest.approx(-u[1], abs=1e-12)  # opposite ordering in the two slices
    assert np.isnan(u[2]) and np.isnan(u[3]) and np.isnan(u[4])  # outside z range / footprint

    path = tmp_path / "env.npz"
    maps.save(path)
    back = rank.EnvMaps.load(path)
    np.testing.assert_allclose(back.lookup(ra, dec, [0.15, 0.25, 0.35, 0.15, 0.05]), u,
                               rtol=1e-6, equal_nan=True)  # fmt: skip
    with pytest.raises(ValueError):
        maps.save(tmp_path / "env.fits")


# --------------------------------------------------------------------------- slices end to end
def test_slice_overdensities_detects_injected_cluster():
    cfg = load_config(CONFIG)
    from dataclasses import replace

    from synthpop.cosmology import Cosmology

    env = replace(cfg.environment, nside=64, z_min=0.3, z_max=0.5, dz_slice=0.1)
    rng = np.random.default_rng(13)
    frac = np.ones(hp.nside2npix(64))
    ra, dec = random_sphere(2_000_000, rng)
    z = rng.uniform(0.3, 0.5, ra.size)
    # an overdensity at (ra, dec) = (100, 0) only in the first slice
    cra, cdec = 100.0 + rng.normal(0, 1.0, 40_000), rng.normal(0, 1.0, 40_000)
    ra, dec = np.concatenate([ra, cra]), np.concatenate([dec, cdec])
    z = np.concatenate([z, rng.uniform(0.3, 0.4, cra.size)])
    edges, deltas = density.slice_overdensities(ra, dec, z, frac, env, Cosmology())
    assert deltas.shape == (2, frac.size)
    p = hp.ang2pix(64, 100.0, 0.0, lonlat=True)
    assert deltas[0, p] > 1.0 and abs(deltas[1, p]) < 0.3
    u = rank.EnvMaps.from_dense(edges, frac, deltas, rank.rank_slices(deltas)).lookup(
        [100.0, 100.0], [0.0, 0.0], [0.35, 0.45]
    )
    assert u[0] > 2.5 and abs(u[1]) < 2.0


# --------------------------------------------------------------------------- mask I/O
def test_chunked_mask_reading_matches_direct(tmp_path):
    rng = np.random.default_rng(14)
    nside_mask, nside_cov, nside = 256, 4, 32
    valid = footprint_pixels(nside_mask, rng)
    m = hsp.HealSparseMap.make_empty(nside_cov, nside_mask, dtype=np.bool_, bit_packed=True)
    m[valid] = True
    path = tmp_path / "mask.hsp"
    m.write(str(path))

    frac = query.mask_fraction(path, nside)
    np.testing.assert_array_equal(frac, density.coverage_fraction(valid, nside_mask, nside))

    ra, dec = random_sphere(50_000, rng)
    expected = np.isin(hp.ang2pix(nside_mask, ra, dec, nest=True, lonlat=True), valid)
    np.testing.assert_array_equal(query.mask_contains(path, ra, dec), expected)
