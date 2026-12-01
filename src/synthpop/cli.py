"""Command-line interface: ``synthpop fetch|density|fit|sample|validate``.

``fetch`` is implemented (Milestone 3); the other stages arrive in later milestones.
"""

from __future__ import annotations

import argparse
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


def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``synthpop`` console script."""
    args = build_parser().parse_args(argv)
    if args.command == "fetch":
        return _fetch(args)
    if args.command == "density":
        return _density(args)
    print(
        f"synthpop {args.command}: not implemented yet ({_STAGES[args.command]})", file=sys.stderr
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
