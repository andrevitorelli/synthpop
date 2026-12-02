"""Tests for reference.py (photo-z error model, deconvolution) and apply.py / `synthpop sample`."""

import copy
import itertools
from dataclasses import replace
from pathlib import Path

import healpy as hp
import healsparse as hsp
import numpy as np
import pandas as pd
import pytest
import yaml
from astropy.table import Table
from scipy import stats

from synthpop import reference as R
from synthpop.apply import assign_photometry, footprint_area_deg2, output_columns, tracer_subsample
from synthpop.cli import main as cli_main
from synthpop.config import load_config
from synthpop.environment.density import slice_edges
from synthpop.environment.rank import EnvMaps
from synthpop.model.cgmm import ConditionalGMM
from synthpop.photometry import mag_to_flux

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "default.yaml"


def simple_error_model(sigma=0.05):
    edges = np.array([0.0, 1.0, 2.0])
    q = np.tile(sigma * np.linspace(0.6, 1.4, R.QUANTILE_LEVELS.size), (2, 1))
    return R.PhotoZErrorModel(edges, R.QUANTILE_LEVELS, q)


# --------------------------------------------------------------------------- reference
def test_sigma_quantiles_and_draw_reproduce_distribution():
    rng = np.random.default_rng(0)
    z = rng.uniform(0, 2, 200_000)
    sig = rng.lognormal(np.log(0.03 + 0.05 * z), 0.4)
    edges = np.round(np.arange(0, 2.01, 0.1), 10)
    q = R.sigma_quantiles(z, sig, edges)
    model = R.PhotoZErrorModel(edges, R.QUANTILE_LEVELS, q)
    zt = np.full(100_000, 1.05)
    drawn = model.draw_sigma(zt, rng)
    ref = sig[(z >= 1.0) & (z < 1.1)]
    # inverse-CDF draws within the 1–99% levels match the empirical distribution there
    lo, hi = np.quantile(ref, [0.01, 0.99])
    assert stats.ks_2samp(drawn, ref[(ref >= lo) & (ref <= hi)]).pvalue > 0.01
    zp = model.draw(zt, rng)
    assert abs(np.mean(zp - zt)) < 2e-3  # unbiased


def test_sigma_quantiles_fill_sparse_bins():
    z = np.concatenate([np.full(1000, 0.05), np.full(10, 0.95)])
    q = R.sigma_quantiles(z, np.full(z.size, 0.04), np.array([0.0, 0.1, 0.5, 1.0]))
    np.testing.assert_allclose(q[1], q[0])
    np.testing.assert_allclose(q[2], q[0])


def test_kernel_rows_normalised():
    model = simple_error_model()
    edges = np.round(np.arange(-0.5, 2.51, 0.02), 10)
    centres = np.array([0.3, 1.0, 1.7])
    np.testing.assert_allclose(model.kernel(centres, edges).sum(axis=1), 1.0, atol=1e-6)


def test_deconvolution_recovers_true_nz():
    model = simple_error_model(0.06)
    edges = np.round(np.arange(0.0, 2.0 + 1e-9, 0.02), 10)
    c = 0.5 * (edges[1:] + edges[:-1])
    nz_true = c**2 * np.exp(-((c / 0.45) ** 1.5))
    kern = model.kernel(c, edges)
    nz_obs = kern.T @ nz_true
    est, pred = R.deconvolve_nz(nz_obs, kern, n_iter=300)
    ok = nz_obs > 0.05 * nz_obs.max()
    assert np.max(np.abs(pred[ok] / nz_obs[ok] - 1)) < 0.02
    mid = (c > 0.2) & (c < 1.4)
    assert np.max(np.abs(est[mid] - nz_true[mid])) < 0.08 * nz_true.max()
    assert np.all(est >= 0)


def test_reference_round_trip(tmp_path):
    ref = R.Reference([0.0, 1.0], [1.0], [1.0], [0.0, 2.0], [0.5], [[0.05]], [0.1, 0.2], [10.0],
                      100.0, {"mag_limit_i": 23.0})  # fmt: skip
    ref.save(tmp_path / "r.yaml")
    back = R.Reference.load(tmp_path / "r.yaml")
    assert back == ref
    assert isinstance(back.photoz_model, R.PhotoZErrorModel)


# --------------------------------------------------------------------------- apply
def test_tracer_subsample_hits_target_density():
    rng = np.random.default_rng(1)
    edges = np.array([0.1, 0.2, 0.3])
    z = np.concatenate([rng.uniform(0.1, 0.2, 100_000), rng.uniform(0.2, 0.3, 1_000)])
    keep, ratio = tracer_subsample(z, edges, [100.0, 100.0], area_deg2=200.0, rng=rng)
    assert abs(keep[:100_000].sum() - 20_000) < 500  # 100 deg^-2 x 200 deg^2
    assert keep[100_000:].all()  # sparser than the target: everything is a tracer
    assert ratio[0] == pytest.approx(1.0) and ratio[1] == pytest.approx(0.05)


def make_setup(nside=64):
    cfg = load_config(CONFIG)
    cfg = replace(cfg, environment=replace(cfg.environment, nside=nside))
    edges = slice_edges(cfg.environment)
    # toy model: g−r redder in denser environments, m_i fainter at high z
    mu = np.array([0.6, 0.0, 21.0, 1.0, 0.5, 0.3])
    cov = np.diag([0.1, 1.0, 0.6, 0.05, 0.02, 0.02])
    cov[1, 3] = cov[3, 1] = 0.15  # env–(g−r) covariance
    model = ConditionalGMM.from_params([1.0], mu[None], cov[None])
    ref = R.Reference(
        z_edges=[0.0, 2.0], nz_phot_deg2=[1.0], nz_true_deg2=[1.0],
        sigma_z_edges=[0.0, 2.0], sigma_levels=R.QUANTILE_LEVELS.tolist(),
        sigma_quantiles=[(0.03 * np.ones(R.QUANTILE_LEVELS.size)).tolist()],
        tracer_slice_edges=edges.tolist(), tracer_density_deg2=[1.0] * (edges.size - 1),
        area_deg2=1.0, population={"mag_limit_i": 23.0},
    )  # fmt: skip
    return cfg, model, ref


def test_assign_photometry_end_to_end():
    cfg, model, ref = make_setup()
    rng = np.random.default_rng(2)
    nside = cfg.environment.nside
    _, dec_p = hp.pix2ang(nside, np.arange(hp.nside2npix(nside)), lonlat=True)
    frac = ((dec_p > 0) & (dec_p < 60)).astype(float)  # a band of sky
    n = 400_000
    ra = rng.uniform(0, 360, n)
    dec = np.degrees(np.arcsin(rng.uniform(0.0, np.sin(np.radians(60)), n)))
    z = rng.uniform(0.05, 1.3, n)
    a = assign_photometry(ra, dec, z, frac, model, ref, cfg, rng)

    assert footprint_area_deg2(frac) > 1000
    in_range = (a.z_phot >= 0.1) & (a.z_phot < 1.2)
    assert not a.has_phot[~in_range].any()
    assert a.has_phot[in_range].mean() > 0.9
    assert np.all(np.isfinite(a.mags[a.has_phot])) and np.all(np.isnan(a.mags[~a.has_phot]))
    m_i = a.mags[a.has_phot, 2]
    assert m_i.max() <= cfg.selection.mag_limit_i and m_i.min() > cfg.selection.mag_bright_i
    # env from the identical pipeline: ~N(0,1) per slice over area; g−r follows the model's env term
    gr = a.mags[a.has_phot, 0] - a.mags[a.has_phot, 1]
    assert stats.pearsonr(a.env[a.has_phot], gr)[0] > 0.2
    np.testing.assert_allclose(a.tracer_density_ratio, 1.0, atol=0.05)
    cols = output_columns(a)
    assert {"Z_PHOT", "ENV", "MAG_G", "FLUX_Z", "HAS_PHOT", "IS_TRACER"} <= set(cols)


def test_assign_photometry_rejects_mismatched_slices():
    cfg, model, ref = make_setup()
    bad = copy.deepcopy(ref)
    bad.tracer_slice_edges = [0.1, 0.3, 0.5]
    bad.tracer_density_deg2 = [1.0, 1.0]
    frac = np.ones(hp.nside2npix(cfg.environment.nside))
    with pytest.raises(ValueError, match="slices"):
        assign_photometry([0.0], [0.0], [0.5], frac, model, bad, cfg, np.random.default_rng(0))


# --------------------------------------------------------------------------- CLI
def write_small_config(tmp_path, nside=64):
    raw = yaml.safe_load(CONFIG.read_text())
    raw["environment"]["nside"] = nside
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(raw))
    return p


def test_cli_reference_and_sample(tmp_path):
    rng = np.random.default_rng(3)
    cfg_path = write_small_config(tmp_path)
    cfg, model, _ = make_setup()

    # --- inputs for `reference`: population sample + meta, mask, env maps
    nside_mask = 256
    _, dec_p = hp.pix2ang(nside_mask, np.arange(hp.nside2npix(nside_mask)), nest=True,
                             lonlat=True)  # fmt: skip
    valid = np.flatnonzero(dec_p > 0)
    m = hsp.HealSparseMap.make_empty(4, nside_mask, dtype=np.bool_, bit_packed=True)
    m[valid] = True
    m.write(str(tmp_path / "mask.hsp"))
    n = 200_000
    zt = rng.gamma(4.0, 0.15, n)
    zp = zt + 0.05 * rng.standard_normal(n)
    pop = pd.DataFrame({"ra": rng.uniform(0, 360, n),
                        "dec": np.degrees(np.arcsin(rng.uniform(-1, 1, n))), "photoz": zp,
                        "photoz_err": rng.uniform(0.03, 0.07, n),
                        "flux_i": mag_to_flux(rng.uniform(18, 23.4, n))})  # fmt: skip
    pop.to_parquet(tmp_path / "pop.parquet")
    (tmp_path / "pop.meta.yaml").write_text(yaml.safe_dump({"subsample": {"keep_fraction": 0.5}}))
    edges = slice_edges(cfg.environment)
    npix = hp.nside2npix(64)
    frac = np.zeros(npix)
    frac[hp.ang2pix(64, *hp.pix2ang(64, np.arange(npix), lonlat=True), lonlat=True)] = 0
    _, dec64 = hp.pix2ang(64, np.arange(npix), lonlat=True)
    frac[dec64 > 0] = 1.0
    nsl = edges.size - 1
    EnvMaps.from_dense(edges, frac, np.zeros((nsl, npix)), np.zeros((nsl, npix))).save(
        tmp_path / "env.npz"
    )
    (tmp_path / "env.meta.yaml").write_text(yaml.safe_dump(
        {"slices": [{"z_range": [float(a), float(b)], "n_tracers": 1_000_000}
                    for a, b in itertools.pairwise(edges)]}))  # fmt: skip

    assert cli_main(["reference", "--config", str(cfg_path), "--sample",
                     str(tmp_path / "pop.parquet"), "--mask", str(tmp_path / "mask.hsp"),
                     "--env-maps", str(tmp_path / "env.npz"), "--out",
                     str(tmp_path / "ref.yaml")]) == 0  # fmt: skip
    ref = R.Reference.load(tmp_path / "ref.yaml")
    assert ref.area_deg2 == pytest.approx(20626, rel=0.01)  # half sky
    assert ref.provenance["deconvolution"]["integrated_closure_error"] < 0.05
    # surface density: (# in mask with m_i <= 23) / keep / area
    m_i = 30 - 2.5 * np.log10(pop["flux_i"])
    expected = np.sum((pop["dec"] > 0) & (m_i <= 23.0) & (m_i > 16.0)) / 0.5 / ref.area_deg2
    assert ref.population["density_deg2_all_z"] == pytest.approx(expected, rel=0.02)

    # --- `sample` on a FITS catalogue with an .npy footprint
    model.save(tmp_path / "model.npz")
    ng = 150_000
    gal = Table({"RA": rng.uniform(0, 360, ng),
                 "DEC": np.degrees(np.arcsin(rng.uniform(0.05, 1.0, ng))),
                 "Z": rng.uniform(0.1, 1.2, ng), "E1": np.zeros(ng),
                 "SHELL": np.zeros(ng, dtype=np.int16)})  # big-endian int in FITS  # fmt: skip
    gal.write(tmp_path / "glass.fits")
    np.save(tmp_path / "vis.npy", frac)
    out = tmp_path / "out.parquet"
    assert cli_main(["sample", "--config", str(cfg_path), "--model", str(tmp_path / "model.npz"),
                     "--reference", str(tmp_path / "ref.yaml"), "--galaxies",
                     str(tmp_path / "glass.fits"), "--footprint", str(tmp_path / "vis.npy"),
                     "--out", str(out)]) == 0  # fmt: skip
    df = pd.read_parquet(out)
    meta = yaml.safe_load((tmp_path / "out.meta.yaml").read_text())
    assert len(df) == ng and {"RA", "E1", "MAG_I", "ENV", "Z_PHOT"} <= set(df.columns)
    assert meta["counts"]["n_with_photometry"] == int(df["HAS_PHOT"].sum()) > 0.8 * ng
    assert (df.loc[df.HAS_PHOT, "MAG_I"] <= 23.0).all()
    # --- `compare`: DES-like training parquet with env vs the simulated catalogue
    nd = 60_000
    des = pd.DataFrame(
        {
            "ra": rng.uniform(0, 360, nd),
            "dec": rng.uniform(1, 60, nd),
            "photoz": rng.uniform(0.1, 1.2, nd),
            "env": rng.normal(size=nd),
            **{
                f"flux_{b}": mag_to_flux(rng.uniform(19, 23, nd) + dm)
                for b, dm in zip("griz", (0.8, 0.3, 0.0, -0.2), strict=True)
            },
        }
    )
    des.to_parquet(tmp_path / "des_env.parquet")
    cmp_dir = tmp_path / "cmp"
    args = ["compare", "--config", str(cfg_path), "--data", str(tmp_path / "des_env.parquet"),
            "--sim", str(out), "--reference", str(tmp_path / "ref.yaml"), "--out-dir",
            str(cmp_dir), "--max-rows", "20000"]  # fmt: skip
    assert cli_main(args) == 0
    assert len(list(cmp_dir.glob("*.png"))) == 6
    summ = yaml.safe_load((cmp_dir / "summary.yaml").read_text())
    assert summ["density_deg2_in_env_range"]["sim_with_photometry"] > 0
