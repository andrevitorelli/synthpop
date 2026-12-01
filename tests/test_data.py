"""Tests for data/query.py and data/clean.py on a synthetic HDF5 catalogue."""

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import yaml

from synthpop.cli import main as cli_main
from synthpop.config import ConfigError, load_columns, load_config
from synthpop.data import clean, query
from synthpop.photometry import mag_to_flux

ROOT = Path(__file__).resolve().parents[1]
COLUMNS = ROOT / "configs" / "columns.yaml"
CONFIG = ROOT / "configs" / "default.yaml"


@pytest.fixture(scope="module")
def cmap():
    return load_columns(COLUMNS)


@pytest.fixture(scope="module")
def cfg():
    return load_config(CONFIG)


def make_catalogue(n, rng):
    """Mostly-clean synthetic galaxies in logical-name form."""
    mags = np.column_stack([rng.uniform(19, 24, n) + d for d in (0.8, 0.3, 0.0, -0.2)])
    flux = mag_to_flux(mags)
    err = flux / rng.uniform(1, 60, (n, 4))  # S/N between 1 and 60
    cat = {
        "id": np.arange(n, dtype=np.int64),
        "ra": rng.uniform(0, 360, n),
        "dec": rng.uniform(-60, 0, n),
        "hpix_16384": rng.integers(0, 12 * 16384**2, n),
        "photoz": rng.uniform(0.0, 1.5, n),
        "photoz_err": rng.uniform(0.02, 0.2, n),
        "ebv": rng.uniform(0.005, 0.1, n),
        "star_galaxy": rng.integers(0, 5, n).astype(np.int16),
        "flags_gold": np.where(rng.random(n) < 0.1, 16, 0).astype(np.int32),
        "flags_foreground": np.where(rng.random(n) < 0.1, 128, 0).astype(np.int16),
        "flags_footprint": np.where(rng.random(n) < 0.05, 0, 1).astype(np.int32),
    }
    for j, b in enumerate("griz"):
        cat[f"flux_{b}"] = flux[:, j]
        cat[f"flux_err_{b}"] = err[:, j]
    return cat


def write_h5(path, cat, cmap):
    """Write a catalogue as the DES file does: one big-endian dataset per column in a group."""
    with h5py.File(path, "w") as f:
        g = f.create_group(cmap.group)
        for name, arr in cat.items():
            g.create_dataset(cmap[name], data=arr.astype(arr.dtype.newbyteorder(">")))


@pytest.fixture
def h5file(tmp_path, cmap):
    rng = np.random.default_rng(0)
    cat = make_catalogue(5000, rng)
    # inject sentinels into a few rows
    cat["flux_i"][:10] = cmap.sentinels["bad_value"]
    cat["photoz"][10:20] = cmap.sentinels["photoz_bad"]
    path = tmp_path / "gold.hdf5"
    write_h5(path, cat, cmap)
    return path, cat


# --------------------------------------------------------------------------- column map
def test_columns_yaml_loads(cmap):
    assert cmap.group == "gold"
    assert cmap["flux_i"] == "BDF_FLUX_I_CORRECTED"
    assert cmap.fluxes_dereddened
    assert set(cmap.extinction_coefficients) == set("griz")
    with pytest.raises(KeyError):
        cmap["not_a_column"]


def test_columns_yaml_rejects_unverified_or_incomplete(tmp_path):
    data = yaml.safe_load(COLUMNS.read_text())
    bad = dict(data, verified=False)
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(bad))
    with pytest.raises(ConfigError, match="not verified"):
        load_columns(p)
    bad = dict(data, columns={**data["columns"], "flux_g": None})
    p.write_text(yaml.safe_dump(bad))
    with pytest.raises(ConfigError, match="flux_g"):
        load_columns(p)


# --------------------------------------------------------------------------- query
def test_iter_chunks_covers_all_rows_in_native_order(h5file, cmap):
    path, cat = h5file
    assert query.n_rows(path, cmap) == 5000
    got = {"id": [], "flux_r": []}
    offsets = []
    for off, chunk in query.iter_chunks(path, cmap, ["id", "flux_r"], chunk_rows=1234):
        offsets.append(off)
        assert chunk["flux_r"].dtype.isnative and chunk["id"].dtype.isnative
        for k in got:
            got[k].append(chunk[k])
    assert offsets == list(range(0, 5000, 1234))
    np.testing.assert_array_equal(np.concatenate(got["id"]), cat["id"])
    np.testing.assert_array_equal(np.concatenate(got["flux_r"]), cat["flux_r"])


def test_scan_select_selection_and_subsample(h5file, cmap):
    path, cat = h5file
    names = ["id", "ra", "dec"]

    def select(c):
        return c["dec"] > -30.0

    full, stats = query.scan_select(
        path, cmap, names, select, np.random.default_rng(1), chunk_rows=700
    )
    np.testing.assert_array_equal(full["id"], cat["id"][cat["dec"] > -30.0])
    assert stats.rows_scanned == 5000 and stats.rows_selected == stats.rows_kept == len(full["id"])

    a, sa = query.scan_select(
        path, cmap, names, select, np.random.default_rng(1), keep_fraction=0.3, chunk_rows=700
    )
    b, _ = query.scan_select(
        path, cmap, names, select, np.random.default_rng(1), keep_fraction=0.3, chunk_rows=700
    )
    np.testing.assert_array_equal(a["id"], b["id"])  # reproducible
    assert set(a["id"]) <= set(full["id"])
    assert abs(sa.rows_kept / sa.rows_selected - 0.3) < 0.05
    with pytest.raises(ValueError):
        query.scan_select(path, cmap, names, select, np.random.default_rng(1), keep_fraction=0)


def test_sky_box_mask_with_ra_wrap():
    ra = np.array([355.0, 5.0, 180.0, 359.9, 0.0])
    dec = np.zeros(5)
    np.testing.assert_array_equal(
        query.sky_box_mask(ra, dec, (350.0, 10.0), (-1.0, 1.0)), [True, True, False, True, True]
    )
    np.testing.assert_array_equal(
        query.sky_box_mask(ra, dec, (170.0, 190.0), (-1.0, 1.0)), [False, False, True, False, False]
    )


# --------------------------------------------------------------------------- clean
def test_masks_reject_sentinels_flags_and_stars(cmap, cfg):
    rng = np.random.default_rng(2)
    cat = make_catalogue(2000, rng)
    cat["flux_g"][:5] = cmap.sentinels["bad_value"]
    cat["flux_err_z"][5:8] = -1.0
    cat["photoz"][8:12] = cmap.sentinels["photoz_bad"]
    m = clean.training_mask(cat, cmap, cfg.selection, cfg.environment)
    assert not m[:12].any()
    assert not m[cat["flags_footprint"] != 1].any()
    assert not m[cat["flags_gold"] != 0].any()
    assert not m[cat["flags_foreground"] != 0].any()
    assert not m[cat["star_galaxy"] < cfg.selection.star_galaxy_min].any()
    assert m.any()


def test_training_cuts_are_applied(cmap, cfg):
    rng = np.random.default_rng(3)
    cat = make_catalogue(5000, rng)
    m = clean.training_mask(cat, cmap, cfg.selection, cfg.environment)
    mags = clean.magnitudes(cat)
    snr = np.column_stack([cat[f"flux_{b}"] / cat[f"flux_err_{b}"] for b in "griz"])
    sel = cfg.selection
    assert np.all(snr[m, 2] >= sel.snr_min_i)
    assert np.all(snr[m][:, [0, 1, 3]] >= sel.snr_min_grz)
    # the grz threshold is genuinely lower than the i threshold: such objects survive
    assert np.any(m & (snr[:, 0] < sel.snr_min_i))
    assert np.all(mags[m, 2] <= cfg.selection.fit_mag_limit_i)
    assert np.all(mags[m, 2] > cfg.selection.mag_bright_i)
    z = cat["photoz"][m]
    assert np.all((z >= cfg.environment.z_min) & (z < cfg.environment.z_max))
    # Every object passing all individual criteria is kept (no hidden extra cuts).
    expected = (
        clean.valid_photometry(cat, cmap) & clean.quality_mask(cat)
        & clean.galaxy_mask(cat, cfg.selection) & (snr[:, 2] >= cfg.selection.snr_min_i)
        & np.all(snr[:, [0, 1, 3]] >= cfg.selection.snr_min_grz, axis=1)
        & (mags[:, 2] > cfg.selection.mag_bright_i) & (mags[:, 2] <= cfg.selection.fit_mag_limit_i)
        & (cat["photoz"] >= cfg.environment.z_min) & (cat["photoz"] < cfg.environment.z_max)
    )  # fmt: skip
    np.testing.assert_array_equal(m, expected)


def test_tracer_mask_has_no_snr_cut(cmap, cfg):
    rng = np.random.default_rng(4)
    cat = make_catalogue(5000, rng)
    t = clean.tracer_mask(cat, cmap, cfg.selection, cfg.environment)
    snr_i = cat["flux_i"] / cat["flux_err_i"]
    assert np.any(t & (snr_i < cfg.selection.snr_min_i))
    assert np.all(clean.magnitudes(cat)[t, 2] <= cfg.selection.tracer_mag_limit_i)


def test_to_cond_phot(cmap):
    cat = {
        "photoz": np.array([0.5]),
        **{
            f"flux_{b}": mag_to_flux(np.array([m]))
            for b, m in zip("griz", (22.0, 21.0, 20.5, 20.2), strict=True)
        },
    }
    z, phot = clean.to_cond_phot(cat)
    np.testing.assert_allclose(z, [0.5])
    np.testing.assert_allclose(phot, [[20.5, 1.0, 0.5, 0.3]], atol=1e-10)


# --------------------------------------------------------------------------- CLI
def test_cli_fetch_end_to_end(h5file, tmp_path):
    path, _ = h5file
    out = tmp_path / "out" / "train.parquet"
    rc = cli_main(
        [
            "fetch",
            "--config",
            str(CONFIG),
            "--columns",
            str(COLUMNS),
            "--gold",
            str(path),
            "--out",
            str(out),
            "--chunk-rows",
            "1000",
            "--dec-range",
            "-40",
            "0",
        ]
    )
    assert rc == 0
    df = pd.read_parquet(out)
    meta = yaml.safe_load((tmp_path / "out" / "train.meta.yaml").read_text())
    assert len(df) == meta["counts"]["rows_kept"] > 0
    assert (df["dec"] >= -40).all()
    assert (
        meta["config"]["version"] == load_config(CONFIG).version
        and len(meta["config"]["hash"]) == 64
    )
    assert meta["mag_limit_i"] == 23.0 and meta["caveats"]
    assert set(df.columns) >= {"id", "ra", "dec", "photoz", "flux_i", "hpix_16384"}
