"""Command-line interface: ``synthpop fetch|density|fit|sample|validate``.

``fetch``, ``density``, ``fit`` and ``validate`` are implemented; ``sample`` is Milestone 6.
"""

from __future__ import annotations

import argparse
import itertools
import subprocess
import sys
from pathlib import Path

import numpy as np

_STAGES = {
    "fetch": "Milestone 3 (data fetch + clean)",
    "density": "Milestone 4 (environment)",
    "fit": "Milestone 5 (fit + validate on DES)",
    "validate": "Milestone 5 (fit + validate on DES)",
    "sample": "Milestone 6 (apply.py)",
}

CAVEATS = [
    "photo-z circularity: z is DNF photo-z derived from the same griz photometry",
    "truncation: only galaxies passing the selection (see cuts) are represented",
    "measurement noise: faint-end colours are noise-broadened",
]


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser."""
    parser = argparse.ArgumentParser(prog="synthpop", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in _STAGES:
        p = sub.add_parser(name)
        p.add_argument("--config", required=True, help="path to a YAML config")
        if name == "fetch":
            p.add_argument("--columns", default="configs/columns.yaml", help="column map YAML")
            p.add_argument("--gold", required=True, help="Y6 Gold HDF5 file")
            p.add_argument("--sample", choices=("training", "tracer"), default="training")
            p.add_argument("--out", required=True, help="output parquet")
            p.add_argument(
                "--keep-fraction",
                type=float,
                default=1.0,
                help="Bernoulli subsampling probability after cuts",
            )
            p.add_argument("--ra-range", type=float, nargs=2, metavar=("MIN", "MAX"))
            p.add_argument("--dec-range", type=float, nargs=2, metavar=("MIN", "MAX"))
            p.add_argument("--chunk-rows", type=int, default=4_000_000)
            p.add_argument(
                "--max-rows", type=int, default=None, help="scan only the first N rows (testing)"
            )
            p.add_argument(
                "--output-columns", nargs="+", default=None,
                help="logical columns to write (default: all read columns)",
            )  # fmt: skip
        if name == "density":
            p.add_argument("--tracer", required=True, help="tracer sample parquet (from fetch)")
            p.add_argument("--mask", required=True, help="binary healsparse footprint mask")
            p.add_argument("--out", required=True, help="output env maps (.npz)")
            p.add_argument(
                "--frac", default=None,
                help="f_pix cache (.npy): read if it exists, otherwise computed and written",
            )  # fmt: skip
            p.add_argument(
                "--annotate", nargs=2, action="append", default=[], metavar=("IN", "OUT"),
                help="add the env column (u') to a galaxy parquet; repeatable",
            )  # fmt: skip
        if name in ("fit", "validate"):
            p.add_argument("--data", required=True, help="training parquet with an env column")
        if name == "fit":
            p.add_argument("--out", required=True, help="output model (.npz)")
            p.add_argument("--k", type=int, default=None,
                           help="fixed K (skips selection over model.k_grid)")  # fmt: skip
        if name == "validate":
            p.add_argument("--model", required=True, help="fitted model (.npz)")
            p.add_argument("--out-dir", required=True, help="directory for figures + summary")
            p.add_argument("--max-rows", type=int, default=500_000,
                           help="max galaxies per region used for the plots")  # fmt: skip
        if name == "sample":
            p.add_argument("--map", required=True, help="target density map (FITS)")
            p.add_argument("--galaxies", required=True, help="galaxy catalogue (parquet)")
            p.add_argument("--out", required=True, help="output catalogue (parquet)")
    return parser


def _git_sha() -> str:
    try:
        repo = Path(__file__).resolve().parent
        out = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        dirty = subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _fetch(args: argparse.Namespace) -> int:
    from synthpop.config import REQUIRED_COLUMNS, load_columns, load_config
    from synthpop.data import clean, query

    cfg = load_config(args.config)
    cmap = load_columns(args.columns)
    names = list(REQUIRED_COLUMNS) + (["hpix_16384"] if "hpix_16384" in cmap.columns else [])
    mask_fn = clean.training_mask if args.sample == "training" else clean.tracer_mask

    def select(chunk: dict) -> np.ndarray:
        m = mask_fn(chunk, cmap, cfg.selection, cfg.environment)
        if args.ra_range or args.dec_range:
            m &= query.sky_box_mask(
                chunk["ra"],
                chunk["dec"],
                tuple(args.ra_range or (0.0, 360.0)),
                tuple(args.dec_range or (-90.0, 90.0)),
            )
        return m

    rng = np.random.default_rng(cfg.seeds.subsample)
    cat, stats = query.scan_select(
        args.gold,
        cmap,
        names,
        select,
        rng,
        keep_fraction=args.keep_fraction,
        chunk_rows=args.chunk_rows,
        stop=args.max_rows,
    )
    gold = Path(args.gold).resolve()
    meta = {
        "product": f"{args.sample} sample",
        "source": {
            "file": str(gold),
            "size_bytes": gold.stat().st_size,
            "columns_source": cmap.source,
            "fluxes_dereddened": cmap.fluxes_dereddened,
        },
        "cuts": {
            "sample": args.sample,
            "selection": vars(cfg.selection),
            "z_range": [cfg.environment.z_min, cfg.environment.z_max],
            "ra_range": args.ra_range,
            "dec_range": args.dec_range,
            "max_rows": args.max_rows,
        },
        "subsample": {
            "keep_fraction": args.keep_fraction,
            "seed": cfg.seeds.subsample,
            "chunk_rows": args.chunk_rows,
        },
        "counts": vars(stats),
        "config": {
            "path": str(Path(args.config).resolve()),
            "version": cfg.version,
            "hash": cfg.hash,
        },
        "code_git_sha": _git_sha(),
        "mag_limit_i": cfg.selection.mag_limit_i,
        "caveats": CAVEATS,
    }
    if args.output_columns:
        unknown = set(args.output_columns) - set(cat)
        if unknown:
            raise SystemExit(f"--output-columns: not read: {sorted(unknown)}")
        cat = {k: cat[k] for k in args.output_columns}
        meta["output_columns"] = list(args.output_columns)
    meta_path = query.write_parquet_with_meta(cat, args.out, meta)
    print(
        f"scanned {stats.rows_scanned:,}  selected {stats.rows_selected:,}  "
        f"kept {stats.rows_kept:,} -> {args.out} (+ {meta_path.name})"
    )
    return 0


def _density(args: argparse.Namespace) -> int:
    import pandas as pd
    import yaml

    from synthpop.config import load_config
    from synthpop.cosmology import Cosmology
    from synthpop.data import query
    from synthpop.environment.density import slice_index, slice_overdensities
    from synthpop.environment.rank import EnvMaps, rank_slices

    cfg = load_config(args.config)
    env_cfg = cfg.environment
    cosmo = Cosmology(cfg.cosmology.name)
    mask = Path(args.mask).resolve()

    frac_path = Path(args.frac) if args.frac else None
    if frac_path is not None and frac_path.exists():
        frac = np.load(frac_path, allow_pickle=False)
        if frac.size != 12 * env_cfg.nside**2:
            raise SystemExit(f"{frac_path}: f_pix map has the wrong nside")
        print(f"f_pix read from {frac_path}")
    else:
        frac = query.mask_fraction(mask, env_cfg.nside)
        if frac_path is not None:
            frac_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(frac_path, frac)
        print(f"f_pix computed from {mask.name}: unmasked area "
              f"{frac.sum() * 41252.96 / frac.size:.1f} deg^2")  # fmt: skip

    tr = pd.read_parquet(args.tracer, columns=["ra", "dec", "photoz"])
    ra, dec, z = (tr[c].to_numpy() for c in ("ra", "dec", "photoz"))
    inside = query.mask_contains(mask, ra, dec)
    print(f"tracers: {len(ra):,}, inside mask: {int(inside.sum()):,}")
    edges, deltas = slice_overdensities(ra[inside], dec[inside], z[inside], frac, env_cfg, cosmo)
    maps = EnvMaps.from_dense(edges, frac, deltas, rank_slices(deltas))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    maps.save(out)

    k = slice_index(z[inside], edges)
    slices = []
    for j in range(edges.size - 1):
        d = maps.delta[j]
        good = np.isfinite(d)
        zmid = 0.5 * (edges[j] + edges[j + 1])
        slices.append({
            "z_range": [float(edges[j]), float(edges[j + 1])],
            "theta_smooth_deg": float(cosmo.theta_smooth(zmid, env_cfg.r_smooth)),
            "n_tracers": int((k == j).sum()),
            "n_valid_pixels": int(good.sum()),
            "delta_std": float(np.std(d[good])) if good.any() else None,
        })  # fmt: skip
    meta = {
        "product": "environment maps (delta_g and u' per slice)",
        "tracer": str(Path(args.tracer).resolve()),
        "mask": str(mask),
        "nside": env_cfg.nside,
        "r_smooth_h-1Mpc": env_cfg.r_smooth,
        "frac_min": env_cfg.frac_min,
        "kernel": "Gaussian, sigma = theta_R(z_mid); normalised convolution S[n]/(nbar S[f]) - 1",
        "rank": "area-weighted percentile over valid pixels per slice, u' = Phi^-1(u)",
        "n_tracers_total": len(ra),
        "n_tracers_inside_mask": int(inside.sum()),
        "slices": slices,
        "config": {"version": cfg.version, "hash": cfg.hash},
        "code_git_sha": _git_sha(),
    }
    with open(out.with_name(out.stem + ".meta.yaml"), "w") as fh:
        yaml.safe_dump(meta, fh, sort_keys=False)
    print(f"env maps -> {out}")

    for src, dst in args.annotate:
        df = pd.read_parquet(src)
        df["env"] = maps.lookup(df["ra"].to_numpy(), df["dec"].to_numpy(), df["photoz"].to_numpy())
        src_meta_path = Path(src).with_name(Path(src).stem + ".meta.yaml")
        src_meta = yaml.safe_load(src_meta_path.read_text()) if src_meta_path.exists() else {}
        n_ok = int(np.isfinite(df["env"]).sum())
        ann_meta = {
            **src_meta,
            "env": {"maps": str(out.resolve()), "maps_config_hash": cfg.hash,
                    "n_with_env": n_ok, "n_without_env": len(df) - n_ok,
                    "code_git_sha": _git_sha()},
        }  # fmt: skip
        query.write_parquet_with_meta({c: df[c].to_numpy() for c in df.columns}, dst, ann_meta)
        print(f"annotated {src} -> {dst}: {n_ok:,} of {len(df):,} with env")
    return 0


def _load_env_sample(path: str) -> dict[str, np.ndarray]:
    """Read a training parquet with an env column; keep rows with finite u′."""
    import pandas as pd

    from synthpop.data import clean

    df = pd.read_parquet(path)
    if "env" not in df.columns:
        raise SystemExit(f"{path}: no env column (run `synthpop density --annotate`)")
    df = df[np.isfinite(df["env"].to_numpy())]
    cat = {c: df[c].to_numpy() for c in df.columns}
    z, phot = clean.to_cond_phot(cat)
    return {"ra": cat["ra"], "dec": cat["dec"], "z": z, "env": cat["env"], "phot": phot,
            "cond": np.column_stack([z, cat["env"]])}  # fmt: skip


def _split(cfg, d: dict[str, np.ndarray]) -> np.ndarray:
    from synthpop.validate import holdout_mask

    v = cfg.validation
    return holdout_mask(d["ra"], d["dec"], v.holdout_nside, v.holdout_fraction,
                        np.random.default_rng(cfg.seeds.split))  # fmt: skip


def _fit(args: argparse.Namespace) -> int:
    import time

    from synthpop.config import load_config
    from synthpop.model.cgmm import ConditionalGMM, select_n_components

    cfg = load_config(args.config)
    m = cfg.model
    d = _load_env_sample(args.data)
    held = _split(cfg, d)
    tr, ho = np.flatnonzero(~held), np.flatnonzero(held)
    rng = np.random.default_rng(cfg.seeds.fit)
    gmm_kw = {"reg_covar": m.reg_covar, "max_iter": m.max_iter, "n_init": m.n_init, "tol": m.tol}
    print(f"galaxies with env: {len(held):,}  train {tr.size:,}  held-out {ho.size:,}")

    bics: dict[int, float] = {}
    if args.k is not None:
        k_best = args.k
    elif m.k_grid:
        s_tr = rng.choice(tr, min(m.n_select, tr.size), replace=False)
        s_ho = rng.choice(ho, min(m.n_select, ho.size), replace=False)
        t0 = time.time()
        k_best, bics = select_n_components(d["cond"][s_tr], d["phot"][s_tr], d["cond"][s_ho],
                                           d["phot"][s_ho], m.k_grid, rng, **gmm_kw)  # fmt: skip
        for k, b in bics.items():
            print(f"  K={k:3d}  held-out BIC = {b:.6e}" + ("  <- best" if k == k_best else ""))
        print(f"  K selection took {time.time() - t0:.0f} s")
    else:
        k_best = m.n_components

    fit_idx = rng.choice(tr, min(m.n_fit, tr.size), replace=False)
    t0 = time.time()
    model = ConditionalGMM(n_components=k_best, **gmm_kw).fit(d["cond"][fit_idx],
                                                              d["phot"][fit_idx], rng)  # fmt: skip
    print(f"final fit K={k_best} on {fit_idx.size:,} galaxies in {time.time() - t0:.0f} s, "
          f"converged={model.converged_}")  # fmt: skip
    ll_ho = model.score(d["cond"][ho], d["phot"][ho])
    meta = {
        "data": str(Path(args.data).resolve()),
        "n_train_region": int(tr.size), "n_heldout_region": int(ho.size),
        "n_fit": int(fit_idx.size),
        "split": {"holdout_nside": cfg.validation.holdout_nside,
                  "holdout_fraction": cfg.validation.holdout_fraction, "seed": cfg.seeds.split},
        "k_selection": {"k_grid": list(m.k_grid), "n_select": m.n_select,
                        "heldout_bic": {int(k): float(b) for k, b in bics.items()},
                        "fixed_k": args.k},
        "heldout_mean_joint_loglik": float(ll_ho),
        "mag_limit_i": cfg.selection.mag_limit_i, "mag_bright_i": cfg.selection.mag_bright_i,
        "fit_mag_limit_i": cfg.selection.fit_mag_limit_i,
        "density": ("fitted on mag_bright_i < m_i <= fit_mag_limit_i; sample with "
                    "mag_bright_i < m_i <= mag_limit_i (rejection) to get p(y | c, detected)"),
        "config": {"version": cfg.version, "hash": cfg.hash},
        "code_git_sha": _git_sha(),
        "caveats": CAVEATS,
    }  # fmt: skip
    meta_path = model.save(args.out, metadata=meta)
    print(f"model -> {args.out} (+ {meta_path.name}); held-out mean log p(c,y) = {ll_ho:.4f}")
    return 0


def _validate(args: argparse.Namespace) -> int:
    import yaml

    from synthpop import validate as V
    from synthpop.config import load_config
    from synthpop.environment.density import slice_edges
    from synthpop.model.cgmm import ConditionalGMM

    cfg = load_config(args.config)
    model = ConditionalGMM.load(args.model)
    d = _load_env_sample(args.data)
    held = _split(cfg, d)
    # Compare only the modelled population: data brighter than mag_limit_i (the fit sample
    # may extend to fit_mag_limit_i), against samples truncated at the same limits.
    sel = cfg.selection
    in_pop = (d["phot"][:, 0] > sel.mag_bright_i) & (d["phot"][:, 0] <= sel.mag_limit_i)
    edges = slice_edges(cfg.environment)
    z_fine = np.round(np.arange(cfg.environment.z_min, cfg.environment.z_max + 1e-9, 0.05), 10)
    mag_edges = np.linspace(cfg.selection.mag_bright_i, cfg.selection.mag_limit_i, 36)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.seeds.sample)
    summary: dict = {
        "model": str(Path(args.model).resolve()),
        "data": str(Path(args.data).resolve()),
        "slices": [[float(a), float(b)] for a, b in itertools.pairwise(edges)],
        "compared_population": {"mag_bright_i": sel.mag_bright_i, "mag_limit_i": sel.mag_limit_i},
        "config": {"version": cfg.version, "hash": cfg.hash},
        "code_git_sha": _git_sha(),
        "regions": {},
    }
    for region, mask in (("train", ~held & in_pop), ("heldout", held & in_pop)):
        idx = np.flatnonzero(mask)
        if idx.size > args.max_rows:
            idx = np.sort(rng.choice(idx, args.max_rows, replace=False))
        z, env, phot, cond = d["z"][idx], d["env"][idx], d["phot"][idx], d["cond"][idx]
        sim = model.sample(cond, rng, mag_limit_i=cfg.selection.mag_limit_i,
                           mag_bright_i=cfg.selection.mag_bright_i)  # fmt: skip
        label = f"{region} region"
        figs = {
            "colour_gr_ri": V.fig_colour_colour(z, phot, sim, edges, (1, 2), label),
            "colour_ri_iz": V.fig_colour_colour(z, phot, sim, edges, (2, 3), label),
        }
        pd_, pm_ = V.percentiles_vs_z(z, phot, z_fine), V.percentiles_vs_z(z, sim, z_fine)
        figs["percentiles_vs_z"] = V.fig_percentiles_vs_z(0.5 * (z_fine[1:] + z_fine[:-1]),
                                                          pd_, pm_, label)  # fmt: skip
        cd, cm = (V.number_counts(p[:, 0], z, edges, mag_edges) for p in (phot, sim))
        n_slice = np.array([(V.slice_index(z, edges) == j).sum() for j in range(edges.size - 1)])
        figs["number_counts"] = V.fig_number_counts(cd, cm, mag_edges, edges, n_slice, label)
        fd, nd = V.red_fraction_vs_env(phot, z, env, edges, cfg.validation.red_cuts)
        fm, _ = V.red_fraction_vs_env(sim, z, env, edges, cfg.validation.red_cuts)
        figs["red_fraction_vs_env"] = V.fig_red_fraction(fd, nd, fm, edges, label)
        for name, fig in figs.items():
            fig.savefig(out / f"{region}_{name}.png", dpi=130)
            V.plt.close(fig)
        ll = V.mean_loglik_per_slice(model, cond, phot, edges)
        summary["regions"][region] = {
            "n_galaxies_used": int(idx.size),
            "mean_loglik_per_slice": [None if np.isnan(v) else float(v) for v in ll],
            "red_fraction_data": np.round(fd, 4).tolist(),
            "red_fraction_model": np.round(fm, 4).tolist(),
            "red_fraction_n": nd.tolist(),
            "median_colours_data": np.round(pd_[:, 1:, 1], 4).tolist(),
            "median_colours_model": np.round(pm_[:, 1:, 1], 4).tolist(),
        }  # fmt: skip
        print(f"{region}: {idx.size:,} galaxies; mean log p(y|c) per slice: "
              + " ".join(f"{v:.2f}" for v in ll))  # fmt: skip
    with open(out / "summary.yaml", "w") as fh:
        yaml.safe_dump(summary, fh, sort_keys=False)
    print(f"figures + summary.yaml -> {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``synthpop`` console script."""
    args = build_parser().parse_args(argv)
    if args.command == "fetch":
        return _fetch(args)
    if args.command == "density":
        return _density(args)
    if args.command == "fit":
        return _fit(args)
    if args.command == "validate":
        return _validate(args)
    print(
        f"synthpop {args.command}: not implemented yet ({_STAGES[args.command]})", file=sys.stderr
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
