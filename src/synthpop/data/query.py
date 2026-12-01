"""Read DES Y6 Gold from a local HDF5 file: chunked column reads, streaming selection,
subsampling, and parquet output with provenance metadata.

The Y6 key-products Gold file stores one uncompressed dataset per column under a group
(``/gold``), with rows in no particular sky order. The efficient access pattern is therefore a
sequential scan in large row chunks, reading only the needed columns, applying cuts per chunk.
"""

from __future__ import annotations

import datetime as _dt
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import yaml
from numpy.typing import NDArray

from synthpop.config import ColumnMap

Selector = Callable[[dict[str, NDArray]], NDArray[np.bool_]]


def n_rows(path: str | Path, cmap: ColumnMap) -> int:
    """Number of rows in the catalogue (length of the ``ra`` column)."""
    with h5py.File(path, "r") as f:
        return int(f[cmap.group][cmap["ra"]].shape[0])


def iter_chunks(
    path: str | Path,
    cmap: ColumnMap,
    names: Sequence[str],
    chunk_rows: int = 4_000_000,
    start: int = 0,
    stop: int | None = None,
) -> Iterator[tuple[int, dict[str, NDArray]]]:
    """Yield ``(row_offset, {logical_name: array})`` for consecutive row chunks.

    Arrays are converted to native byte order (the file is big-endian).

    Parameters
    ----------
    path : str or Path
        HDF5 catalogue file.
    cmap : ColumnMap
        Logical → file column names.
    names : sequence of str
        Logical column names to read.
    chunk_rows : int
        Rows per chunk.
    start, stop : int
        Row range to scan (``stop=None`` means to the end).
    """
    with h5py.File(path, "r") as f:
        grp = f[cmap.group]
        dsets = {n: grp[cmap[n]] for n in names}
        total = next(iter(dsets.values())).shape[0]
        stop = total if stop is None else min(stop, total)
        for a in range(start, stop, chunk_rows):
            b = min(a + chunk_rows, stop)
            chunk = {
                n: d[a:b].astype(d.dtype.newbyteorder("="), copy=False) for n, d in dsets.items()
            }
            yield a, chunk


@dataclass
class ScanStats:
    """Bookkeeping for :func:`scan_select`."""

    rows_scanned: int = 0
    rows_selected: int = 0
    rows_kept: int = 0


def scan_select(
    path: str | Path,
    cmap: ColumnMap,
    names: Sequence[str],
    select: Selector,
    rng: np.random.Generator,
    keep_fraction: float = 1.0,
    chunk_rows: int = 4_000_000,
    start: int = 0,
    stop: int | None = None,
) -> tuple[dict[str, NDArray], ScanStats]:
    """Scan the catalogue, keep rows passing ``select``, then a Bernoulli subsample.

    Parameters
    ----------
    select : callable
        Maps a chunk ``{name: array}`` to a boolean mask (e.g. a ``clean.*_mask``).
    rng : numpy.random.Generator
        Draws the subsample; the result is reproducible for a fixed seed and chunk size.
    keep_fraction : float
        Probability of keeping each selected row, 0 < p ≤ 1.

    Returns
    -------
    cat : dict
        Concatenated kept rows.
    stats : ScanStats
    """
    if not 0.0 < keep_fraction <= 1.0:
        raise ValueError("keep_fraction must be in (0, 1]")
    parts: dict[str, list[NDArray]] = {n: [] for n in names}
    stats = ScanStats()
    for _, chunk in iter_chunks(path, cmap, names, chunk_rows, start, stop):
        n = len(next(iter(chunk.values())))
        mask = np.asarray(select(chunk), dtype=bool)
        stats.rows_scanned += n
        stats.rows_selected += int(mask.sum())
        if keep_fraction < 1.0:
            mask &= rng.random(n) < keep_fraction
        stats.rows_kept += int(mask.sum())
        for k in names:
            parts[k].append(chunk[k][mask])
    return {k: np.concatenate(v) for k, v in parts.items()}, stats


def sky_box_mask(
    ra: NDArray, dec: NDArray, ra_range: tuple[float, float], dec_range: tuple[float, float]
) -> NDArray[np.bool_]:
    """Objects inside an RA/Dec box [degrees]. RA ranges with ra_min > ra_max wrap through 0."""
    ra_min, ra_max = ra_range
    in_ra = (ra >= ra_min) & (ra < ra_max) if ra_min <= ra_max else (ra >= ra_min) | (ra < ra_max)
    return in_ra & (dec >= dec_range[0]) & (dec < dec_range[1])


def write_parquet_with_meta(
    cat: dict[str, NDArray], path: str | Path, meta: dict[str, Any]
) -> Path:
    """Write a catalogue to parquet and its provenance to ``<stem>.meta.yaml``.

    Returns the path of the metadata file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(cat).to_parquet(path, index=False)
    meta = {"written": _dt.datetime.now().astimezone().isoformat(timespec="seconds"), **meta}
    meta_path = path.with_name(path.stem + ".meta.yaml")
    with open(meta_path, "w") as fh:
        yaml.safe_dump(meta, fh, sort_keys=False)
    return meta_path


# --------------------------------------------------------------------------- binary masks
def _mask_layout(path: str | Path) -> tuple[NDArray[np.int64], int, int]:
    """Coverage pixels, nside_coverage and nside_sparse of a healsparse mask file."""
    import healsparse as hsp

    cov = hsp.HealSparseCoverage.read(str(path))
    cov_pix = np.flatnonzero(cov.coverage_mask)
    first = hsp.HealSparseMap.read(str(path), pixels=cov_pix[:1])
    return cov_pix, int(cov.nside_coverage), int(first.nside_sparse)


def mask_fraction(path: str | Path, nside: int) -> NDArray[np.float64]:
    """Unmasked fraction f_pix (RING, at ``nside``) of a binary healsparse mask.

    Reads the mask one coverage pixel at a time, so memory stays small even for
    nside 131072 masks that cannot be loaded whole.
    """
    import healsparse as hsp

    from synthpop.environment.density import accumulate_coverage, coverage_fraction_from_counts

    cov_pix, _, nside_mask = _mask_layout(path)
    counts = np.zeros(12 * nside**2)
    for c in cov_pix:
        m = hsp.HealSparseMap.read(str(path), pixels=[int(c)])
        accumulate_coverage(counts, m.valid_pixels, nside_mask, nside)
    return coverage_fraction_from_counts(counts, nside_mask, nside)


def mask_contains(path: str | Path, ra: NDArray, dec: NDArray) -> NDArray[np.bool_]:
    """Whether each position (ra, dec) [deg] lies in a valid pixel of a binary healsparse mask."""
    import healpy as hp
    import healsparse as hsp

    cov_pix, nside_cov, nside_mask = _mask_layout(path)
    pix = hp.ang2pix(nside_mask, np.asarray(ra), np.asarray(dec), nest=True, lonlat=True)
    shift = 2 * (int(np.log2(nside_mask)) - int(np.log2(nside_cov)))
    cov_of = pix >> shift
    order = np.argsort(cov_of, kind="stable")
    uniq, start = np.unique(cov_of[order], return_index=True)
    stop = np.append(start[1:], order.size)
    inside = np.zeros(pix.shape, dtype=bool)
    have = set(cov_pix.tolist())
    for c, a, b in zip(uniq, start, stop, strict=True):
        if int(c) not in have:
            continue
        idx = order[a:b]
        m = hsp.HealSparseMap.read(str(path), pixels=[int(c)])
        inside[idx] = np.asarray(m.get_values_pix(pix[idx]), dtype=bool)
    return inside
