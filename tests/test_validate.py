"""Tests for validate.py, K selection, config v5 parsing and the fit/validate CLI."""

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from matplotlib.figure import Figure

from synthpop import validate as V
from synthpop.cli import main as cli_main
from synthpop.config import ConfigError, RedCut, config_from_dict, load_config
from synthpop.model.cgmm import ConditionalGMM, select_n_components
from synthpop.photometry import mag_to_flux

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "default.yaml"
EDGES = np.round(np.arange(0.1, 1.21, 0.1), 10)


@pytest.fixture(scope="module")
def raw():
    return yaml.safe_load(CONFIG.read_text())


# --------------------------------------------------------------------------- config v5
def test_config_v5_lists(raw):
    cfg = config_from_dict(raw)
    assert cfg.model.k_grid == tuple(raw["model"]["k_grid"])
    assert cfg.selection.fit_mag_limit_i >= cfg.selection.mag_limit_i
    assert isinstance(cfg.validation.red_cuts[0], RedCut)
    assert cfg.validation.red_cuts[-1].z_max == pytest.approx(1.2)
    assert len(cfg.hash) == 64  # tuples of dataclasses hash fine


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("validation", "red_cuts"), [{"z_max": 0.5, "colour": "u_g", "threshold": 1.0}]),
        (("validation", "red_cuts"), [{"z_max": 0.5, "colour": "g_r", "threshold": 1.0},
                                      {"z_max": 0.4, "colour": "g_r", "threshold": 1.0}]),
        (("validation", "red_cuts"), []),
        (("validation", "holdout_fraction"), 1.0),
        (("model", "k_grid"), [10, 10]),
        (("model", "k_grid"), "10"),
    ],
)  # fmt: skip
def test_config_v5_invalid(raw, path, value):
    bad = copy.deepcopy(raw)
    bad[path[0]][path[1]] = value
    with pytest.raises(ConfigError):
        config_from_dict(bad)


# --------------------------------------------------------------------------- split
def test_holdout_mask_is_spatial_and_reproducible():
    rng = np.random.default_rng(0)
    ra = rng.uniform(0, 360, 200_000)
    dec = np.degrees(np.arcsin(rng.uniform(-1, 1, ra.size)))
    a = V.holdout_mask(ra, dec, 8, 0.2, np.random.default_rng(5))
    b = V.holdout_mask(ra, dec, 8, 0.2, np.random.default_rng(5))
    np.testing.assert_array_equal(a, b)
    assert 0.15 < a.mean() < 0.25
    # objects in the same superpixel share a flag
    import healpy as hp

    pix = hp.ang2pix(8, ra, dec, lonlat=True)
    for p in np.unique(pix)[:50]:
        assert len(set(a[pix == p])) == 1


# --------------------------------------------------------------------------- statistics
def test_red_mask_uses_the_right_cut_per_redshift():
    cuts = (RedCut(0.5, "g_r", 1.0), RedCut(1.0, "r_i", 0.5, slope=0.1))
    # columns: m_i, g-r, r-i, i-z
    phot = np.array(
        [
            [21.0, 1.2, 0.0, 0.0],  # z=0.3: g-r 1.2 > 1.0 -> red
            [21.0, 0.8, 9.0, 0.0],  # z=0.3: g-r 0.8 -> blue (r-i ignored)
            [22.0, 0.0, 0.65, 0.0],  # z=0.7: r-i 0.65 > 0.5+0.1*(22-21)=0.6 -> red
            [22.0, 9.0, 0.55, 0.0],  # z=0.7: 0.55 < 0.6 -> blue
            [21.0, 9.0, 9.0, 9.0],
        ]
    )  # z=1.5: beyond the last cut -> not red
    red = V.red_mask(phot, np.array([0.3, 0.3, 0.7, 0.7, 1.5]), cuts)
    np.testing.assert_array_equal(red, [True, False, True, False, False])  # fmt: skip


def test_red_fraction_vs_env_counts():
    cuts = (RedCut(1.2, "g_r", 1.0),)
    z = np.array([0.15, 0.15, 0.15, 0.55])
    env = np.array([-2.0, -2.0, 2.0, 0.0])
    phot = np.array([[21, 1.5, 0, 0], [21, 0.5, 0, 0], [21, 1.5, 0, 0], [21, 1.5, 0, 0]], float)
    frac, n = V.red_fraction_vs_env(phot, z, env, EDGES, cuts)
    assert frac.shape == n.shape == (11, 5)
    assert n[0, 0] == 2 and frac[0, 0] == 0.5
    assert n[0, 4] == 1 and frac[0, 4] == 1.0
    assert n[4, 2] == 1 and n.sum() == 4


def test_percentiles_and_number_counts():
    rng = np.random.default_rng(1)
    z = rng.uniform(0.1, 1.2, 50_000)
    phot = rng.normal(size=(z.size, 4)) + z[:, None]
    pct = V.percentiles_vs_z(z, phot, EDGES)
    s = (z >= 0.5) & (z < 0.6)
    np.testing.assert_allclose(pct[4, :, 1], np.median(phot[s], axis=0))
    counts = V.number_counts(phot[:, 0], z, EDGES, np.linspace(-3, 5, 41))
    np.testing.assert_allclose(counts.sum(axis=1), 1.0)


def test_mean_loglik_per_slice_matches_logpdf():
    rng = np.random.default_rng(2)
    model = ConditionalGMM.from_params([1.0], np.array([[0.6, 0, 21, 1, 0.5, 0.3]]),
                                       np.eye(6)[None] * 0.1)  # fmt: skip
    cond = np.column_stack([rng.uniform(0.1, 1.2, 1000), rng.normal(size=1000)])
    phot = rng.normal([21, 1, 0.5, 0.3], 0.3, (1000, 4))
    ll = V.mean_loglik_per_slice(model, cond, phot, EDGES)
    s = (cond[:, 0] >= 0.3) & (cond[:, 0] < 0.4)
    assert ll[2] == pytest.approx(model.logpdf(phot[s], cond[s]).mean())


def test_select_n_components_on_heldout():
    rng = np.random.default_rng(3)
    k = rng.choice(3, 6000, p=[0.5, 0.3, 0.2])
    centres = np.array([[0.3, -1, 20, 1.5, 0.5, 0.3], [0.7, 0, 22, 0.5, 0.9, 0.4],
                        [1.0, 1, 22.5, 0.3, 0.4, 0.8]])  # fmt: skip
    x = centres[k] + rng.normal(scale=0.08, size=(k.size, 6))
    best, bics = select_n_components(x[:4000, :2], x[:4000, 2:], x[4000:, :2], x[4000:, 2:],
                                     [1, 3, 8], rng, n_init=2)  # fmt: skip
    assert best == 3 and set(bics) == {1, 3, 8}


def test_figures_render():
    rng = np.random.default_rng(4)
    z = rng.uniform(0.1, 1.2, 20_000)
    phot = np.column_stack([rng.uniform(17, 23, z.size), rng.normal(size=(z.size, 3)) + 0.5])
    sim = phot + rng.normal(scale=0.05, size=phot.shape)
    env = rng.normal(size=z.size)
    cuts = load_config(CONFIG).validation.red_cuts
    figs = [
        V.fig_colour_colour(z, phot, sim, EDGES, (1, 2), "test"),
        V.fig_percentiles_vs_z(0.5 * (EDGES[1:] + EDGES[:-1]), V.percentiles_vs_z(z, phot, EDGES),
                               V.percentiles_vs_z(z, sim, EDGES), "test"),
        V.fig_number_counts(*(V.number_counts(p[:, 0], z, EDGES, np.linspace(17, 23, 13))
                              for p in (phot, sim)), np.linspace(17, 23, 13), EDGES,
                            np.ones(11), "test"),
        V.fig_red_fraction(*V.red_fraction_vs_env(phot, z, env, EDGES, cuts),
                           V.red_fraction_vs_env(sim, z, env, EDGES, cuts)[0], EDGES, "test"),
    ]  # fmt: skip
    assert all(isinstance(f, Figure) for f in figs)
    for f in figs:
        V.plt.close(f)


# --------------------------------------------------------------------------- CLI end to end
def test_cli_fit_and_validate(tmp_path, raw):
    rng = np.random.default_rng(5)
    n = 30_000
    z = rng.uniform(0.1, 1.2, n)
    env = rng.normal(size=n)
    red = rng.random(n) < 0.2 + 0.1 * np.tanh(env)  # denser -> redder
    m_i = rng.uniform(19.0, 23.4, n)  # fit sample reaches past mag_limit_i = 23.0
    gr = np.where(red, 1.4, 0.6) + 0.1 * rng.normal(size=n)
    ri = np.where(red, 0.9, 0.4) * (0.5 + z) + 0.1 * rng.normal(size=n)
    iz = 0.3 + 0.3 * z + 0.05 * rng.normal(size=n)
    i, r = m_i, m_i + ri
    mags = {"g": r + gr, "r": r, "i": i, "z": i - iz}
    df = pd.DataFrame({"ra": rng.uniform(0, 360, n),
                       "dec": np.degrees(np.arcsin(rng.uniform(-1, 0.2, n))),
                       "photoz": z, "env": env,
                       **{f"flux_{b}": mag_to_flux(mags[b]) for b in "griz"}})  # fmt: skip
    df.loc[:99, "env"] = np.nan  # rows without env must be dropped
    data = tmp_path / "train_env.parquet"
    df.to_parquet(data)

    cfg = copy.deepcopy(raw)
    cfg["model"].update(k_grid=[2, 6], n_select=5000, n_fit=15000, max_iter=200)
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))

    model_path = tmp_path / "cgmm.npz"
    assert cli_main(["fit", "--config", str(cfg_path), "--data", str(data),
                     "--out", str(model_path)]) == 0  # fmt: skip
    meta = yaml.safe_load((tmp_path / "cgmm.meta.yaml").read_text())
    assert set(meta["k_selection"]["heldout_bic"]) == {2, 6}
    assert meta["n_fit"] <= 15000 and meta["mag_limit_i"] == 23.0

    out = tmp_path / "val"
    args = ["validate", "--config", str(cfg_path), "--data", str(data), "--model",
            str(model_path), "--out-dir", str(out), "--max-rows", "8000"]  # fmt: skip
    assert cli_main(args) == 0
    pngs = sorted(p.name for p in out.glob("*.png"))
    assert len(pngs) == 10 and "heldout_red_fraction_vs_env.png" in pngs
    summary = yaml.safe_load((out / "summary.yaml").read_text())
    assert set(summary["regions"]) == {"train", "heldout"}
    assert len(summary["regions"]["heldout"]["mean_loglik_per_slice"]) == 11
    # validation compares only the modelled population (m_i <= mag_limit_i)
    assert summary["compared_population"]["mag_limit_i"] == 23.0
    n_pop = int(np.sum((m_i <= 23.0) & np.isfinite(df["env"].to_numpy())))
    n_used = sum(r["n_galaxies_used"] for r in summary["regions"].values())
    assert n_used <= n_pop < n - 100
