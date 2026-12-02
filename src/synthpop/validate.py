"""Validation of the conditional model against DES data, per redshift slice.

Statistics are pure functions; figure functions return ``matplotlib.figure.Figure`` objects
(saving is left to the caller). Model samples are drawn at the data's own conditioning
values c = (z, u′), so data and model distributions are directly comparable.

Diagnostics (CLAUDE.md §Validation): colour–colour contours, colour percentiles vs z,
normalised i-band number counts, red fraction vs u′, and the held-out mean log-likelihood
per slice. Run on the training region and on the spatially held-out region.
"""

from __future__ import annotations

from collections.abc import Sequence

import healpy as hp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from numpy.typing import ArrayLike, NDArray

from synthpop.config import RED_CUT_MAG_PIVOT, RedCut
from synthpop.environment.density import slice_index
from synthpop.model.cgmm import ConditionalGMM

# Validated with the dataviz skill's palette checker (CVD ΔE 26.6, normal ΔE 35.2). Orange is
# < 3:1 on white, so every figure also uses line style (data solid, model dashed) + a legend.
DATA_COLOUR = "#257de0"
MODEL_COLOUR = "#f47230"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"

PHOT_LABELS = ("$m_i$", "$g-r$", "$r-i$", "$i-z$")
COLOUR_INDEX = {"g_r": 1, "r_i": 2, "i_z": 3}
ENV_BIN_EDGES = np.array([-np.inf, -0.84, -0.25, 0.25, 0.84, np.inf])
"""u′ bins: the quintiles of 𝒩(0, 1)."""


# --------------------------------------------------------------------------- split
def holdout_mask(
    ra: ArrayLike, dec: ArrayLike, nside: int, fraction: float, rng: np.random.Generator
) -> NDArray[np.bool_]:
    """Spatial held-out split: True for objects in randomly held-out HEALPix superpixels.

    Each superpixel at ``nside`` is held out with probability ``fraction``; the draw depends
    only on ``rng``, so the same seed always gives the same sky split.
    """
    held = rng.random(hp.nside2npix(nside)) < fraction
    return held[hp.ang2pix(nside, np.asarray(ra), np.asarray(dec), lonlat=True)]


# --------------------------------------------------------------------------- statistics
def red_mask(phot: NDArray[np.float64], z: ArrayLike, red_cuts: Sequence[RedCut]) -> NDArray:
    """Red/blue split with the fixed per-redshift-range cuts (NaN-free bool; False outside)."""
    z = np.asarray(z)
    zmax = np.array([c.z_max for c in red_cuts])
    k = np.searchsorted(zmax, z, side="right")  # first cut with z < z_max
    red = np.zeros(z.shape, dtype=bool)
    for j, cut in enumerate(red_cuts):
        s = k == j
        colour = phot[s, COLOUR_INDEX[cut.colour]]
        red[s] = colour > cut.threshold + cut.slope * (phot[s, 0] - RED_CUT_MAG_PIVOT)
    return red


def red_fraction_vs_env(
    phot: NDArray[np.float64],
    z: ArrayLike,
    env: ArrayLike,
    edges: NDArray[np.float64],
    red_cuts: Sequence[RedCut],
    env_edges: NDArray[np.float64] = ENV_BIN_EDGES,
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Red fraction per (slice, u′ bin) and the counts per bin, shapes (n_slices, n_env_bins)."""
    k = slice_index(z, edges)
    red = red_mask(phot, z, red_cuts)
    e = np.digitize(np.asarray(env), env_edges[1:-1])
    nz, ne = edges.size - 1, env_edges.size - 1
    n = np.zeros((nz, ne), dtype=np.int64)
    nred = np.zeros((nz, ne), dtype=np.int64)
    ok = k >= 0
    np.add.at(n, (k[ok], e[ok]), 1)
    np.add.at(nred, (k[ok], e[ok]), red[ok].astype(np.int64))
    with np.errstate(invalid="ignore", divide="ignore"):
        return nred / n, n


def percentiles_vs_z(
    z: ArrayLike, phot: NDArray[np.float64], z_edges: NDArray[np.float64],
    q: Sequence[float] = (16, 50, 84),
) -> NDArray[np.float64]:  # fmt: skip
    """Percentiles of each component of y per z bin, shape (n_bins, 4, len(q)); NaN if empty."""
    k = slice_index(z, z_edges)
    out = np.full((z_edges.size - 1, phot.shape[1], len(q)), np.nan)
    for j in range(z_edges.size - 1):
        s = k == j
        if s.sum() >= 10:
            out[j] = np.percentile(phot[s], q, axis=0).T
    return out


def number_counts(
    m_i: ArrayLike, z: ArrayLike, edges: NDArray[np.float64], mag_edges: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Normalised m_i histograms per slice (each sums to 1 over ``mag_edges``)."""
    k = slice_index(z, edges)
    m_i = np.asarray(m_i)
    out = np.zeros((edges.size - 1, mag_edges.size - 1))
    for j in range(edges.size - 1):
        h, _ = np.histogram(m_i[k == j], bins=mag_edges)
        out[j] = h / max(h.sum(), 1)
    return out


def mean_loglik_per_slice(
    model: ConditionalGMM, cond: NDArray, phot: NDArray, edges: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Mean log p(y | c) per slice (slice from c[:, 0] = z); NaN for empty slices."""
    ll = model.logpdf(phot, cond)
    k = slice_index(cond[:, 0], edges)
    return np.array([ll[k == j].mean() if np.any(k == j) else np.nan
                     for j in range(edges.size - 1)])  # fmt: skip


# --------------------------------------------------------------------------- figures
def _grid(n_panels: int, ncols: int = 4) -> tuple[Figure, NDArray]:
    nrows = int(np.ceil((n_panels + 1) / ncols))  # one spare panel for the legend
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 2.8 * nrows), squeeze=False)
    for ax in axes.flat:
        ax.tick_params(colors=TEXT_2, labelsize=8)
        for sp in ax.spines.values():
            sp.set_color(GRID)
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    return fig, axes


def _legend_panel(ax, title: str, labels: tuple[str, str] = ("DES data", "model")) -> None:
    ax.axis("off")
    handles = [Line2D([], [], color=DATA_COLOUR, lw=2, ls="-", label=labels[0]),
               Line2D([], [], color=MODEL_COLOUR, lw=2, ls="--", label=labels[1])]  # fmt: skip
    ax.legend(handles=handles, loc="center", frameon=False, fontsize=10, labelcolor=TEXT)
    ax.text(0.5, 0.15, title, ha="center", va="center", fontsize=9, color=TEXT_2,
            transform=ax.transAxes, wrap=True)  # fmt: skip


def _slice_title(ax, a: float, b: float, n: int) -> None:
    ax.set_title(f"{a:.1f} ≤ z < {b:.1f}  (N={n:,})", fontsize=9, color=TEXT)


def _mass_levels(h: NDArray, fractions: Sequence[float] = (0.95, 0.68)) -> list[float]:
    """Density levels enclosing the given probability mass (largest mass first)."""
    flat = np.sort(h.ravel())[::-1]
    cum = np.cumsum(flat) / flat.sum()
    levels = [flat[min(np.searchsorted(cum, f), flat.size - 1)] for f in fractions]
    return sorted(set(levels))


def fig_colour_colour(
    z: ArrayLike, phot_data: NDArray, phot_model: NDArray, edges: NDArray[np.float64],
    pair: tuple[int, int], title: str, z_model: ArrayLike | None = None,
    labels: tuple[str, str] = ("DES data", "model"),
) -> Figure:  # fmt: skip
    """68%/95% contours of data (solid) and model (dashed) in a colour–colour plane, per slice.

    ``z_model`` gives the model sample its own redshifts (independent catalogues); by default
    the model sample is aligned with the data (drawn at the data's own c).
    """
    k = slice_index(z, edges)
    km = k if z_model is None else slice_index(z_model, edges)
    fig, axes = _grid(edges.size - 1)
    for j in range(edges.size - 1):
        ax = axes.flat[j]
        s = k == j
        if s.sum() < 100:
            ax.set_visible(False)
            continue
        x_lo, x_hi = np.percentile(phot_data[s, pair[0]], [0.5, 99.5])
        y_lo, y_hi = np.percentile(phot_data[s, pair[1]], [0.5, 99.5])
        bins = [np.linspace(x_lo, x_hi, 60), np.linspace(y_lo, y_hi, 60)]
        sm = km == j
        for ph, ss, colour, ls in ((phot_data, s, DATA_COLOUR, "-"),
                                   (phot_model, sm, MODEL_COLOUR, "--")):  # fmt: skip
            if ss.sum() < 100:
                continue
            h, xe, ye = np.histogram2d(ph[ss, pair[0]], ph[ss, pair[1]], bins=bins)
            xc, yc = 0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1])
            ax.contour(xc, yc, h.T, levels=_mass_levels(h), colors=colour, linestyles=ls,
                       linewidths=1.5)  # fmt: skip
        ax.set_xlabel(PHOT_LABELS[pair[0]], fontsize=8, color=TEXT_2)
        ax.set_ylabel(PHOT_LABELS[pair[1]], fontsize=8, color=TEXT_2)
        _slice_title(ax, edges[j], edges[j + 1], int(s.sum()))
    for ax in axes.flat[edges.size - 1 :]:
        ax.axis("off")
    _legend_panel(axes.flat[edges.size - 1], title + "\ncontours enclose 68% and 95%", labels)
    fig.tight_layout()
    return fig


def fig_percentiles_vs_z(
    z_centres: NDArray, pct_data: NDArray, pct_model: NDArray, title: str,
    labels: tuple[str, str] = ("DES data", "model"),
) -> Figure:  # fmt: skip
    """Median (thick) and 16/84 percentiles (thin) of m_i and each colour vs z."""
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2))
    for c, ax in enumerate(axes):
        for pct, colour, ls, lab in ((pct_data, DATA_COLOUR, "-", labels[0]),
                                     (pct_model, MODEL_COLOUR, "--", labels[1])):  # fmt: skip
            ax.plot(z_centres, pct[:, c, 1], color=colour, ls=ls, lw=2, label=lab)
            ax.plot(z_centres, pct[:, c, 0], color=colour, ls=ls, lw=0.9)
            ax.plot(z_centres, pct[:, c, 2], color=colour, ls=ls, lw=0.9)
        ax.set_xlabel("z", fontsize=9, color=TEXT_2)
        ax.set_ylabel(PHOT_LABELS[c], fontsize=9, color=TEXT_2)
        ax.grid(color=GRID, lw=0.6)
        ax.tick_params(colors=TEXT_2, labelsize=8)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=TEXT)
    fig.suptitle(title + " — median (thick), 16th/84th percentiles (thin)", fontsize=10,
                 color=TEXT)  # fmt: skip
    fig.tight_layout()
    return fig


def fig_number_counts(
    counts_data: NDArray, counts_model: NDArray, mag_edges: NDArray, edges: NDArray,
    n_per_slice: NDArray, title: str, labels: tuple[str, str] = ("DES data", "model"),
) -> Figure:  # fmt: skip
    """Normalised m_i distributions per slice."""
    fig, axes = _grid(edges.size - 1)
    for j in range(edges.size - 1):
        ax = axes.flat[j]
        ax.stairs(counts_data[j], mag_edges, color=DATA_COLOUR, lw=1.8, ls="-")
        ax.stairs(counts_model[j], mag_edges, color=MODEL_COLOUR, lw=1.8, ls="--")
        ax.set_xlabel(PHOT_LABELS[0], fontsize=8, color=TEXT_2)
        ax.set_ylabel("fraction per bin", fontsize=8, color=TEXT_2)
        _slice_title(ax, edges[j], edges[j + 1], int(n_per_slice[j]))
    for ax in axes.flat[edges.size - 1 :]:
        ax.axis("off")
    _legend_panel(axes.flat[edges.size - 1], title + "\nnormalised i-band counts", labels)
    fig.tight_layout()
    return fig


def fig_red_fraction(
    frac_data: NDArray, n_data: NDArray, frac_model: NDArray, edges: NDArray, title: str,
    labels: tuple[str, str] = ("DES data", "model"),
) -> Figure:  # fmt: skip
    """Red fraction vs u′ quintile per slice; data with binomial error bars."""
    x = np.arange(frac_data.shape[1])
    labels = ["<−0.84", "−0.84–\n−0.25", "−0.25–\n0.25", "0.25–\n0.84", ">0.84"]
    fig, axes = _grid(edges.size - 1)
    for j in range(edges.size - 1):
        ax = axes.flat[j]
        with np.errstate(invalid="ignore", divide="ignore"):
            err = np.sqrt(frac_data[j] * (1 - frac_data[j]) / n_data[j])
        ax.errorbar(x, frac_data[j], yerr=err, color=DATA_COLOUR, ls="-", lw=1.8, marker="o",
                    ms=6, capsize=0, label=labels[0])  # fmt: skip
        ax.plot(x, frac_model[j], color=MODEL_COLOUR, ls="--", lw=1.8, marker="s", ms=6,
                label=labels[1])  # fmt: skip
        ax.set_xticks(x, labels, fontsize=7)
        ax.set_xlabel("u′ (environment rank)", fontsize=8, color=TEXT_2)
        ax.set_ylabel("red fraction", fontsize=8, color=TEXT_2)
        _slice_title(ax, edges[j], edges[j + 1], int(n_data[j].sum()))
    for ax in axes.flat[edges.size - 1 :]:
        ax.axis("off")
    _legend_panel(axes.flat[edges.size - 1], title + "\nred = fixed per-slice colour cut", labels)
    fig.tight_layout()
    return fig


def fig_nz(
    z_edges: NDArray, nz_a: NDArray, nz_b: NDArray, title: str,
    labels: tuple[str, str] = ("DES data", "simulation"),
) -> Figure:  # fmt: skip
    """Photo-z distributions (dN/dz per deg²) of two samples."""
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.stairs(nz_a, z_edges, color=DATA_COLOUR, lw=1.8, ls="-", label=labels[0])
    ax.stairs(nz_b, z_edges, color=MODEL_COLOUR, lw=1.8, ls="--", label=labels[1])
    ax.set_xlabel("photo-z", fontsize=9, color=TEXT_2)
    ax.set_ylabel("dN/dz per deg²", fontsize=9, color=TEXT_2)
    ax.grid(color=GRID, lw=0.6)
    ax.tick_params(colors=TEXT_2, labelsize=8)
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT)
    ax.set_title(title, fontsize=10, color=TEXT)
    fig.tight_layout()
    return fig
