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
    meta_path = query.write_parquet_with_meta(cat, args.out, meta)
    print(
        f"scanned {stats.rows_scanned:,}  selected {stats.rows_selected:,}  "
        f"kept {stats.rows_kept:,} -> {args.out} (+ {meta_path.name})"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``synthpop`` console script."""
    args = build_parser().parse_args(argv)
    if args.command == "fetch":
        return _fetch(args)
    print(
        f"synthpop {args.command}: not implemented yet ({_STAGES[args.command]})", file=sys.stderr
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
