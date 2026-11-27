"""Command-line interface: ``synthpop fetch|density|fit|sample|validate``.

Only argument parsing exists so far; each stage is implemented in a later milestone.
"""

from __future__ import annotations

import argparse
import sys

_STAGES = {
    "fetch": "Milestone 3 (data fetch + clean)",
    "density": "Milestone 4 (environment)",
    "fit": "Milestone 5 (fit + validate on DES)",
    "validate": "Milestone 5 (fit + validate on DES)",
    "sample": "Milestone 6 (apply.py)",
}


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser."""
    parser = argparse.ArgumentParser(prog="synthpop", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in _STAGES:
        p = sub.add_parser(name)
        p.add_argument("--config", required=True, help="path to a YAML config")
        if name == "sample":
            p.add_argument("--map", required=True, help="target density map (FITS)")
            p.add_argument("--galaxies", required=True, help="galaxy catalogue (parquet)")
            p.add_argument("--out", required=True, help="output catalogue (parquet)")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``synthpop`` console script."""
    args = build_parser().parse_args(argv)
    print(
        f"synthpop {args.command}: not implemented yet ({_STAGES[args.command]})", file=sys.stderr
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
