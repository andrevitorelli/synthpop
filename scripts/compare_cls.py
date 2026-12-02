"""Angular power spectra of red and blue galaxies: DES vs a synthpop-painted simulation.

Both catalogues are restricted to the same footprint (the simulation's box ∩ the DES joint
mask) and the same modelled population (mag_bright_i < m_i <= mag_limit_i). Galaxies are split
into red and blue with the config's fixed per-redshift colour cuts, in photo-z slices.

Estimator (approximate, adequate for ratios on a common mask): overdensity per HEALPix pixel
δ_p = n_p / (n̄ f_p) − 1 on pixels with f_p ≥ f_cut (f_p = unmasked fraction), zero elsewhere;
pseudo-C_ℓ from ``healpy.anafast`` divided by the used sky fraction and the pixel window²,
minus the shot noise ⟨1/f⟩ / n̄_sr. Error bars are Gaussian, σ(C_b) = √(2/((2ℓ+1)Δℓ f_sky))
(C_b + N), ignoring mode coupling and the red–blue correlation (so ratio errors are
overestimated).

Usage
-----
    python scripts/compare_cls.py --config configs/default.yaml \
        --des data/interim/glassbox_population.parquet \
        --sim data/glass/des_like_v1/catalogue_synthpop.parquet \
        --mask /path/to/jointmask_DESY6_2024-06-04.hsp \
        --frac data/products/frac_nside2048.npy \
        --footprint data/glass/des_like_v1/footprint_nside1024.npy \
        --out-dir data/glass/des_like_v1/cls
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import healpy as hp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from synthpop.config import load_config
from synthpop.data import clean, query
from synthpop.environment.density import slice_edges, slice_index
from synthpop.photometry import pack_phot
from synthpop.validate import GRID, MODEL_COLOUR, TEXT, TEXT_2, red_mask

# Validated with the dataviz palette checker: population by colour, dataset by line style.
RED, BLUE = "#ec4647", "#257de0"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    for a in ("config", "des", "sim", "mask", "frac", "footprint", "out-dir"):
        p.add_argument(f"--{a}", required=True)
    p.add_argument("--nside", type=int, default=1024)
    p.add_argument("--f-cut", type=float, default=0.8, help="minimum f_p for a used pixel")
    p.add_argument("--slices", type=float, nargs="+", default=[0.2, 0.4, 0.6, 0.8, 1.0],
                   help="lower edges of the photo-z slices to analyse")  # fmt: skip
    p.add_argument("--lmin", type=int, default=30)
    p.add_argument("--lmax", type=int, default=1500)
    p.add_argument("--nbins", type=int, default=14)
    return p.parse_args()


def pseudo_cl(ra, dec, f, used, nside, lmax, pixwin2):
    """Shot-noise-subtracted C_ℓ of the overdensity of points (ra, dec) on the used pixels."""
    counts = np.bincount(hp.ang2pix(nside, ra, dec, lonlat=True), minlength=f.size).astype(float)
    nbar_pix = counts[used].sum() / f[used].sum()
    delta = np.zeros(f.size)
    delta[used] = counts[used] / (nbar_pix * f[used]) - 1.0
    fsky = used.mean()
    cl = hp.anafast(delta, lmax=lmax, use_pixel_weights=False) / fsky
    nbar_sr = nbar_pix / hp.nside2pixarea(nside)
    noise = np.mean(1.0 / f[used]) / nbar_sr
    return (cl - noise) / pixwin2, noise / pixwin2, int(counts[used].sum())


def bin_cl(cl, edges):
    """(2ℓ+1)-weighted band averages of C_ℓ and of ℓ over the bins [edges[i], edges[i+1])."""
    ell = np.arange(cl.size)
    w = 2 * ell + 1
    pairs = list(itertools.pairwise(edges))
    out = np.array([np.sum((w * cl)[a:b]) / np.sum(w[a:b]) for a, b in pairs])
    centres = np.array([np.sum((w * ell)[a:b]) / np.sum(w[a:b]) for a, b in pairs])
    return centres, out


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    sel = cfg.selection
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    nside, lmax = args.nside, args.lmax

    # ---- common footprint: simulation box ∩ DES joint mask, at nside
    vis = np.load(args.footprint)
    vis = hp.ud_grade(vis, nside) if hp.npix2nside(vis.size) != nside else vis
    frac_j = np.load(args.frac)
    frac_j = hp.ud_grade(frac_j, nside) if hp.npix2nside(frac_j.size) != nside else frac_j
    f = vis * frac_j
    used = f >= args.f_cut
    area = used.sum() * hp.nside2pixarea(nside, degrees=True)
    print(f"common footprint: {area:.1f} deg^2 (f >= {args.f_cut})", flush=True)

    # ---- catalogues: modelled population, in the joint mask (pixel cut applied via `used`)
    des = pd.read_parquet(args.des, columns=["ra", "dec", "photoz", *(f"flux_{b}" for b in "griz")])
    z_d, y_d = clean.to_cond_phot({c: des[c].to_numpy() for c in des.columns})
    ra_d, dec_d = des["ra"].to_numpy(), des["dec"].to_numpy()
    keep = (y_d[:, 0] > sel.mag_bright_i) & (y_d[:, 0] <= sel.mag_limit_i)
    keep &= query.mask_contains(args.mask, ra_d, dec_d)
    ra_d, dec_d, z_d, y_d = ra_d[keep], dec_d[keep], z_d[keep], y_d[keep]

    sim = pd.read_parquet(args.sim, columns=["RA", "DEC", "Z_PHOT", "HAS_PHOT", "MAG_G", "MAG_R",
                                             "MAG_I", "MAG_Z"])  # fmt: skip
    sim = sim[sim["HAS_PHOT"].to_numpy()]
    ra_s, dec_s, z_s = sim["RA"].to_numpy(), sim["DEC"].to_numpy(), sim["Z_PHOT"].to_numpy()
    y_s = pack_phot(sim[["MAG_G", "MAG_R", "MAG_I", "MAG_Z"]].to_numpy())
    keep = query.mask_contains(args.mask, ra_s, dec_s)
    ra_s, dec_s, z_s, y_s = ra_s[keep], dec_s[keep], z_s[keep], y_s[keep]
    print(f"DES: {ra_d.size:,} galaxies; simulation: {ra_s.size:,}", flush=True)

    edges_z = slice_edges(cfg.environment)
    pixwin2 = hp.pixwin(nside, lmax=lmax) ** 2
    l_edges = np.unique(np.geomspace(args.lmin, lmax + 1, args.nbins + 1).astype(int))
    fsky = used.mean()

    results: dict = {"footprint_deg2": float(area), "nside": nside, "f_cut": args.f_cut,
                     "ell_edges": l_edges.tolist(), "slices": {}}  # fmt: skip
    datasets = {"DES": (ra_d, dec_d, z_d, y_d), "GLASS+synthpop": (ra_s, dec_s, z_s, y_s)}
    slices = [z0 for z0 in args.slices]
    fig, axes = plt.subplots(len(slices), 2, figsize=(11, 3.0 * len(slices)), squeeze=False)

    for row, z0 in enumerate(slices):
        j = int(np.argmin(np.abs(edges_z[:-1] - z0)))
        za, zb = float(edges_z[j]), float(edges_z[j + 1])
        res_slice: dict = {}
        for name, (ra, dec, z, y) in datasets.items():
            in_slice = slice_index(z, edges_z) == j
            red = red_mask(y, z, cfg.validation.red_cuts)
            res = {}
            for pop, m in (("all", in_slice), ("red", in_slice & red), ("blue", in_slice & ~red)):
                cl, noise, n = pseudo_cl(ra[m], dec[m], f, used, nside, lmax, pixwin2)
                ell_c, cb = bin_cl(cl, l_edges)
                _, nb = bin_cl(np.full_like(cl, 1.0) * noise, l_edges)
                dl = np.diff(l_edges)
                err = np.sqrt(2.0 / ((2 * ell_c + 1) * dl * fsky)) * (np.abs(cb) + nb)
                res[pop] = {"n": n, "cl": cb, "err": err, "noise": nb}
            res["ell"] = ell_c
            res_slice[name] = res

        # ---- plots: left ℓ C_ℓ, right red/blue ratio
        ax = axes[row, 0]
        for name, ls, mk in (("DES", "-", "o"), ("GLASS+synthpop", "--", "s")):
            r = res_slice[name]
            for pop, col in (("red", RED), ("blue", BLUE)):
                ax.errorbar(r["ell"], r["ell"] * r[pop]["cl"], yerr=r["ell"] * r[pop]["err"],
                            color=col, ls=ls, marker=mk, ms=4, lw=1.5, capsize=0,
                            label=f"{name} {pop}")  # fmt: skip
        ax.set_xscale("log")
        ax.set_ylabel(r"$\ell\, C_\ell$", fontsize=9, color=TEXT_2)
        ax.set_title(f"{za:.1f} ≤ z < {zb:.1f}", fontsize=10, color=TEXT)
        ax2 = axes[row, 1]
        for name, col, ls, mk in (("DES", TEXT, "-", "o"),
                                  ("GLASS+synthpop", MODEL_COLOUR, "--", "s")):  # fmt: skip
            r = res_slice[name]
            ratio = r["red"]["cl"] / r["blue"]["cl"]
            rerr = np.abs(ratio) * np.hypot(r["red"]["err"] / r["red"]["cl"],
                                            r["blue"]["err"] / r["blue"]["cl"])  # fmt: skip
            ax2.errorbar(r["ell"], ratio, yerr=rerr, color=col, ls=ls, marker=mk, ms=4, lw=1.5,
                         capsize=0, label=name)  # fmt: skip
        ax2.axhline(1.0, color=GRID, lw=1)
        ax2.set_xscale("log")
        ax2.set_ylabel(r"$C_\ell^{\rm red} / C_\ell^{\rm blue}$", fontsize=9, color=TEXT_2)
        ax2.set_title(f"{za:.1f} ≤ z < {zb:.1f}: red/blue", fontsize=10, color=TEXT)
        for a in (ax, ax2):
            a.grid(color=GRID, lw=0.6)
            a.tick_params(colors=TEXT_2, labelsize=8)
            if row == len(slices) - 1:
                a.set_xlabel(r"$\ell$", fontsize=9, color=TEXT_2)
        if row == 0:
            ax.legend(frameon=False, fontsize=7, labelcolor=TEXT, ncol=2)
            ax2.legend(frameon=False, fontsize=8, labelcolor=TEXT)

        # ---- summary numbers
        def band(r, pop, lo, hi):
            s = (r["ell"] >= lo) & (r["ell"] < hi)
            return float(np.mean(r[pop]["cl"][s]))

        summ = {}
        for name, r in res_slice.items():
            summ[name] = {
                "n": {p: r[p]["n"] for p in ("all", "red", "blue")},
                "red_blue_ratio_l30_200": band(r, "red", 30, 200) / band(r, "blue", 30, 200),
                "red_blue_ratio_l200_1000": band(r, "red", 200, 1000) / band(r, "blue", 200, 1000),
                "cl_binned": {p: np.asarray(r[p]["cl"]).tolist() for p in ("all", "red", "blue")},
                "err_binned": {p: np.asarray(r[p]["err"]).tolist() for p in ("all", "red", "blue")},
            }  # fmt: skip
        g, d = res_slice["GLASS+synthpop"], res_slice["DES"]
        summ["bias_ratio_all_sim_over_des_l30_200"] = float(
            np.sqrt(band(g, "all", 30, 200) / band(d, "all", 30, 200))
        )
        summ["ell_centres"] = np.asarray(d["ell"]).tolist()
        results["slices"][f"{za:.1f}-{zb:.1f}"] = summ
        print(f"[{za:.1f},{zb:.1f}) red/blue C ratio  l=30-200: DES "
              f"{summ['DES']['red_blue_ratio_l30_200']:.2f}  sim "
              f"{summ['GLASS+synthpop']['red_blue_ratio_l30_200']:.2f} | l=200-1000: DES "
              f"{summ['DES']['red_blue_ratio_l200_1000']:.2f}  sim "
              f"{summ['GLASS+synthpop']['red_blue_ratio_l200_1000']:.2f} | "
              f"b_sim/b_DES(all, l<200) {summ['bias_ratio_all_sim_over_des_l30_200']:.2f}",
              flush=True)  # fmt: skip

    title = (
        f"Angular clustering of red and blue galaxies: DES (solid) vs GLASS + synthpop "
        f"(dashed), common footprint {area:.0f} deg²"
    )
    fig.suptitle(title, fontsize=10, color=TEXT)
    fig.tight_layout()
    fig.savefig(out / "cls_red_blue.png", dpi=130)
    with open(out / "cls_summary.yaml", "w") as fh:
        yaml.safe_dump(results, fh, sort_keys=False)
    print(f"-> {out}/cls_red_blue.png, cls_summary.yaml")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
