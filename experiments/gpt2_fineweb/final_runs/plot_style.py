"""Plotting style and the curve plot used for the GPT-2 panels of the paper.

Methods are colored by name: "Norm Clip" and "Spectral Clip" always use the same color and marker.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FormatStrFormatter, FuncFormatter
from mpl_toolkits.axes_grid1.inset_locator import mark_inset


# ---------------------------------------------------------------------------
# Color palette (viridis, dark half only), keyed by method name
# ---------------------------------------------------------------------------
_VIRIDIS = plt.cm.viridis
VIRIDIS_MAX = 0.65  # upper cap. Anything past this is yellow-green or yellow.

VIRIDIS_NORM_CLIP         = _VIRIDIS(0.20)  # purple-blue
VIRIDIS_SPECTRAL_CONST    = _VIRIDIS(0.55)  # green-teal

METHOD_COLORS: dict[str, tuple[float, float, float, float]] = {
    "Norm Clip": VIRIDIS_NORM_CLIP,
    "Spectral Clip": VIRIDIS_SPECTRAL_CONST,
}

METHOD_MARKERS: dict[str, str] = {
    "Norm Clip": "s",
    "Spectral Clip": "o",
}


def colors_for_labels(labels):
    """Resolve colors per label, falling back to evenly spaced points of the dark half of viridis."""
    n = max(len(labels), 1)
    fallback = [_VIRIDIS(t) for t in np.linspace(0.05, VIRIDIS_MAX, n)]
    return [METHOD_COLORS.get(label, fallback[i]) for i, label in enumerate(labels)]


def markers_for_labels(labels, fallback=("s", "o", "d", ">", "<", "p", "*", "h")):
    cyc = itertools.cycle(fallback)
    return [METHOD_MARKERS.get(label, next(cyc)) for label in labels]


# ---------------------------------------------------------------------------
# Matplotlib rcParams
# ---------------------------------------------------------------------------
RCPARAMS: dict = {
    "font.family": "serif",
    "font.serif": ["cmr10"],
    "mathtext.fontset": "cm",
    "axes.unicode_minus": False,
    "axes.formatter.use_mathtext": True,
    "axes.edgecolor": "black",
    "axes.linewidth": 1.2,
}


def apply_rcparams():
    plt.rcParams.update(RCPARAMS)


# ---------------------------------------------------------------------------
# Plot style defaults
# ---------------------------------------------------------------------------
PLOT_STYLE: dict = {
    "figsize": (8, 6.5),
    "label_fontsize": 32,
    "tick_fontsize": 28,
    "legend_fontsize": 28,
    "markevery": 20,
    "markersize": 12,
    "linewidth": 2.0,
    "spine_linewidth": 1.6,
    "band_alpha": 0.2,
    "inset_bounds": (0.58, 0.30, 0.26, 0.20),
    "zoom_start_frac": 0.82,
    "inset_tick_fontsize": 18,
    "inset_linewidth": 1.6,
    "inset_markersize": 7,
    "inset_tick_length": 8,
    "inset_tick_width": 1.8,
    "inset_grid_alpha": 0.3,
    "connector_linewidth": 2.0,
    "connector_loc1": 2,
    "connector_loc2": 4,
    "inset_ema_alpha": 0.3,
}


# ---------------------------------------------------------------------------
# Curve helpers
# ---------------------------------------------------------------------------
def prepare_for_sns(runs, ema=None):
    dfs = []
    for i, run in enumerate(runs):
        df = pd.DataFrame(run, columns=["step", "value"])
        df["run"] = i
        dfs.append(df)
    df = pd.concat(dfs)
    if ema is not None:
        df["value"] = df.groupby("run")["value"].transform(
            lambda x: x.ewm(alpha=ema).mean()
        )
    return df


def ema_series(y, alpha: float = 0.3):
    return pd.Series(y).ewm(alpha=alpha, adjust=False).mean().to_numpy()


def k_fmt(x, _pos=None):
    if not np.isfinite(x):
        return ""
    if abs(x) >= 1000:
        v = x / 1000.0
        return f"{int(v)}k" if float(v).is_integer() else f"{v:g}k"
    return f"{int(x)}" if float(x).is_integer() else f"{x:g}"


def auto_tick_format(yticks):
    arr = np.asarray(yticks, dtype=float)
    if len(arr) < 2:
        return "%.1f"
    step = float(np.min(np.diff(np.sort(arr))))
    if step >= 1 - 1e-9:
        return "%.0f"
    if step >= 0.1 - 1e-9:
        return "%.1f"
    if step >= 0.01 - 1e-9:
        return "%.2f"
    return "%.3f"


# ---------------------------------------------------------------------------
# Output utility
# ---------------------------------------------------------------------------
def save_fig(fig, file_name):
    out = Path(file_name)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    print(f"Saved {out}")
    return out


# ---------------------------------------------------------------------------
# Unified curve plot (loss / accuracy)
# ---------------------------------------------------------------------------
def make_plot(
    runs,
    labels,
    file_name,
    *,
    style_override: dict | None = None,
    figsize=None,
    ylabel: str = "Train Loss",
    xlabel: str = "Iterations",
    is_log: bool = True,
    legend_loc: str = "upper right",
    curve_ema: float = 0.05,
    xlim=None,
    ylim=None,
    yticks=None,
    ytick_format=None,
    use_k_fmt: bool = False,
    show_band: bool = True,
    band_alpha=None,
    markevery=None,
    markersize=None,
    linewidth=None,
    spine_linewidth=None,
    label_fontsize=None,
    tick_fontsize=None,
    legend_fontsize=None,
    magnify: bool = False,
    inset_bounds=None,
    zoom_start_frac=None,
    inset_tick_fontsize=None,
    inset_linewidth=None,
    inset_markersize=None,
    inset_tick_length=None,
    inset_tick_width=None,
    connector_linewidth=None,
    connector_loc1=None,
    connector_loc2=None,
    inset_ema_alpha=None,
):
    """Unified training-curve plot with optional magnifier inset.

    `runs` holds one group per label. A group is a list of runs (seeds), and a run is a list of
    (step, value) pairs. The line is the mean over the runs of a group and the band is their range.
    Colors come from ``METHOD_COLORS`` keyed by ``labels``.
    """
    style = dict(PLOT_STYLE)
    if style_override:
        style.update(style_override)
    overrides = {
        "figsize": figsize,
        "label_fontsize": label_fontsize,
        "tick_fontsize": tick_fontsize,
        "legend_fontsize": legend_fontsize,
        "markevery": markevery,
        "markersize": markersize,
        "linewidth": linewidth,
        "spine_linewidth": spine_linewidth,
        "band_alpha": band_alpha,
        "inset_bounds": inset_bounds,
        "zoom_start_frac": zoom_start_frac,
        "inset_tick_fontsize": inset_tick_fontsize,
        "inset_linewidth": inset_linewidth,
        "inset_markersize": inset_markersize,
        "inset_tick_length": inset_tick_length,
        "inset_tick_width": inset_tick_width,
        "connector_linewidth": connector_linewidth,
        "connector_loc1": connector_loc1,
        "connector_loc2": connector_loc2,
        "inset_ema_alpha": inset_ema_alpha,
    }
    for k, v in overrides.items():
        if v is not None:
            style[k] = v

    colors = colors_for_labels(labels)
    markers = markers_for_labels(labels)

    fig, ax = plt.subplots(figsize=style["figsize"])
    grouped_curves = []
    for idx, (run, label) in enumerate(zip(runs, labels)):
        df = prepare_for_sns(run, curve_ema)
        grouped = df.groupby("step")["value"].agg(["mean", "min", "max"]).reset_index()
        grouped_curves.append((label, grouped, colors[idx], markers[idx]))
        ax.plot(
            grouped["step"], grouped["mean"],
            linewidth=style["linewidth"],
            marker=markers[idx], markevery=style["markevery"], markersize=style["markersize"],
            label=label, color=colors[idx], zorder=2,
        )
        if show_band:
            ax.fill_between(
                grouped["step"], grouped["min"], grouped["max"],
                alpha=style["band_alpha"], color=colors[idx],
            )

    if is_log:
        ax.set_yscale("log")
    if xlim is not None:
        ax.set_xlim(*xlim)
    if ylim is not None:
        ax.set_ylim(*ylim)

    ax.set_xlabel(xlabel, fontsize=style["label_fontsize"])
    ax.set_ylabel(ylabel, fontsize=style["label_fontsize"])
    ax.tick_params(axis="both", labelsize=style["tick_fontsize"])
    if use_k_fmt:
        ax.xaxis.set_major_formatter(FuncFormatter(k_fmt))
    ax.legend(
        fontsize=style["legend_fontsize"], loc=legend_loc,
        frameon=True, fancybox=False, edgecolor="black",
    )
    ax.grid(True)

    if yticks is not None:
        ax.set_yticks(np.array(yticks))
        fmt = ytick_format if ytick_format is not None else auto_tick_format(yticks)
        ax.yaxis.set_major_formatter(FormatStrFormatter(fmt))

    for spine in ax.spines.values():
        spine.set_edgecolor("black")
        spine.set_linewidth(style["spine_linewidth"])

    if magnify:
        x_all = np.concatenate([g["step"].to_numpy() for _, g, _, _ in grouped_curves])
        x_min = float(xlim[0]) if xlim is not None else float(np.min(x_all))
        x_max = float(xlim[1]) if xlim is not None else float(np.max(x_all))
        zx1 = x_min + style["zoom_start_frac"] * (x_max - x_min)
        zx2 = x_max
        zoom_vals = []
        for _, g, _, _ in grouped_curves:
            sm = ema_series(g["mean"], alpha=style["inset_ema_alpha"])
            mask = (g["step"] >= zx1) & (g["step"] <= zx2)
            zoom_vals.extend(sm[mask.to_numpy()].tolist())
        if not zoom_vals:
            zoom_vals = [
                float(ema_series(g["mean"], alpha=style["inset_ema_alpha"])[-1])
                for _, g, _, _ in grouped_curves
            ]
        zy1, zy2 = float(np.min(zoom_vals)), float(np.max(zoom_vals))
        y_pad = 0.08 * max(zy2 - zy1, 1e-6)
        zy1 -= y_pad
        zy2 += y_pad

        axins = ax.inset_axes(style["inset_bounds"])
        for label, g, color, marker in grouped_curves:
            axins.plot(
                g["step"],
                ema_series(g["mean"], alpha=style["inset_ema_alpha"]),
                linewidth=style["inset_linewidth"],
                marker=marker,
                markevery=style["markevery"],
                markersize=style["inset_markersize"],
                color=color,
                zorder=2,
            )
        axins.set_xlim(zx1, zx2)
        axins.set_ylim(zy1, zy2)
        axins.grid(True, alpha=style["inset_grid_alpha"])
        axins.tick_params(axis="both", labelsize=style["inset_tick_fontsize"])
        axins.tick_params(
            axis="x", which="major", direction="out",
            length=style["inset_tick_length"], width=style["inset_tick_width"],
            bottom=True, top=False, labelbottom=False,
        )
        axins.tick_params(
            axis="y", which="major", direction="out",
            length=style["inset_tick_length"], width=style["inset_tick_width"],
            left=True, right=False,
        )
        for sp in axins.spines.values():
            sp.set_edgecolor("black")
            sp.set_linewidth(style["connector_linewidth"])
        pp, p1, p2 = mark_inset(
            ax, axins,
            loc1=style["connector_loc1"], loc2=style["connector_loc2"],
            fc="none", ec="black", lw=style["connector_linewidth"],
        )
        for art in (pp, p1, p2):
            art.set_zorder(10)

    plt.tight_layout()
    save_fig(fig, file_name)
    return fig, ax
