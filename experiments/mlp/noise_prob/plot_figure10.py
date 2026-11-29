"""Both panels of Figure 10: final train loss of the MLP against the probability of noise injection.

Panel (a): norm clipping against spectral clipping, SGDM and Adam, probabilities 0.5 to 1.0.
Panel (b): spectral clipping against SPECTRA, SGDM and Adam, probabilities 0.1 to 1.0.
Curves are medians over the ten report seeds. Bands are interquartile ranges.

    python plot_figure10.py --results results --out figures

--results is the folder that holds noise_prob_ablation/<cell>/cell_summary.json (written by noise_prob_ablation.py)
and spectra/<cell>/cell_summary.json (written by spectra_mlp.py). Both paths are relative to the current folder.
Output: MLP_noise_prob_ablation.pdf (panel a), MLP_noise_prob_spectra.pdf (panel b) and PNG previews.

The canvas is 1.25 times the 450.56 x 309.6 pt panel of the three-panel rows of the paper, with the same absolute
font sizes (axis labels 32 pt, tick labels 28 pt, legend 28 pt). The y-axis is extended upwards until the legend is
clear of the curves.
"""
import argparse
import json
import statistics
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["cmr10"],
    "mathtext.fontset": "cm",
    "axes.unicode_minus": False,
    "axes.formatter.use_mathtext": True,
    "axes.edgecolor": "black",
    "axes.linewidth": 1.2,
})
matplotlib.rcParams["pdf.fonttype"] = 42
SCALE = 0.4 / 0.32
PAGE = (450.56 * SCALE, 309.6 * SCALE)
LEFT, BOTTOM, RIGHT, TOP = 99.189, 77.4, 450.56 - 441.755, 309.6 - 297.216
AXES = (LEFT, BOTTOM, PAGE[0] - LEFT - RIGHT, PAGE[1] - BOTTOM - TOP)
LEGEND = dict(fontsize=28, frameon=True, fancybox=False, edgecolor="black", framealpha=0.85,
              borderpad=0.2, labelspacing=0.15, handlelength=1.0, handletextpad=0.4, borderaxespad=0.15)
# Colours of the paper figures: points of the viridis colour map.
NORM_RGB = plt.cm.viridis(0.20)
OURS_RGB = plt.cm.viridis(0.55)
SPECTRA_RGB = tuple(plt.cm.viridis(0.05)[:3])
TOPS = (0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0, 20.0, 30.0)

# panel -> (file name, probabilities, [(label, optimizer, rule, colour, marker)])
PANELS = {
    "a": ("MLP_noise_prob_ablation", (0.5, 0.75, 0.9, 1.0),
          [("SGDM: Norm Clip", "sgdm", "norm", NORM_RGB, "s"), ("SGDM: Spectral Clip", "sgdm", "spectral", OURS_RGB, "o"),
           ("Adam: Norm Clip", "adam", "norm", NORM_RGB, "s"), ("Adam: Spectral Clip", "adam", "spectral", OURS_RGB, "o")]),
    "b": ("MLP_noise_prob_spectra", (0.1, 0.5, 0.75, 0.9, 1.0),
          [("Adam: Spectral Clipping", "adam", "spectral", OURS_RGB, "o"), ("Adam: SPECTRA", "adam", "spectra", SPECTRA_RGB, "X"),
           ("SGDM: Spectral Clipping", "sgdm", "spectral", OURS_RGB, "o"), ("SGDM: SPECTRA", "sgdm", "spectra", SPECTRA_RGB, "X")]),
}


def report_values(results, optimizer, rule, prob):
    folder = "spectra" if rule == "spectra" else "noise_prob_ablation"
    cell = json.loads((results / folder / f"{optimizer}_{rule}_p{prob}" / "cell_summary.json").read_text())
    assert cell["status"] == "complete"
    values = [v for v in cell["report_train"] if v is not None]
    assert len(values) == 10, (optimizer, rule, prob, len(values))
    return values


def dense(xs, ys, n=60):
    """Points along the drawn polyline: straight in x and in log y."""
    out = []
    for (x0, y0), (x1, y1) in zip(zip(xs, ys), zip(xs[1:], ys[1:])):
        for t in np.linspace(0.0, 1.0, n):
            out.append((x0 + t * (x1 - x0), 10 ** (np.log10(y0) + t * (np.log10(y1) - np.log10(y0)))))
    return out


def draw(panel, results, out):
    name, probs, series = PANELS[panel]
    fig = plt.figure(figsize=(PAGE[0] / 72, PAGE[1] / 72))
    ax = fig.add_axes([AXES[0] / PAGE[0], AXES[1] / PAGE[1], AXES[2] / PAGE[0], AXES[3] / PAGE[1]])
    occupied = []
    for label, optimizer, rule, color, marker in series:
        xs, mid, low, high = [], [], [], []
        for prob in probs:
            values = report_values(results, optimizer, rule, prob)
            xs.append(prob)
            mid.append(statistics.median(values))
            low.append(float(np.quantile(values, 0.25)))
            high.append(float(np.quantile(values, 0.75)))
        print(f"  {label:24s} " + "  ".join(f"p={p}: {m:.4f}" for p, m in zip(xs, mid)))
        ax.plot(xs, mid, linewidth=2.0, linestyle="-" if optimizer == "sgdm" else "--", marker=marker, markersize=12,
                markerfacecolor=color if optimizer == "sgdm" else "white", markeredgewidth=2.0, label=label, color=color, zorder=3)
        ax.fill_between(xs, low, high, alpha=0.15, color=color, linewidth=0)
        occupied += dense(xs, mid) + dense(xs, high)
    ax.set_yscale("log")
    ax.set_xticks(list(probs))
    ax.set_xticklabels([str(p) for p in probs])
    ax.set_xlabel("Noise probability", fontsize=32)
    ax.set_ylabel("Train Loss", fontsize=32)
    ax.tick_params(axis="both", labelsize=28, length=5, width=1.2)
    ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=12))
    ax.minorticks_off()
    ax.grid(True)
    for spine in ax.spines.values():
        spine.set_edgecolor("black")
        spine.set_linewidth(1.6)
    bottom, natural_top = ax.get_ylim()
    kwargs = dict(LEGEND, loc="upper left")
    margin = (12 / 2 + 2.0 + 5.0) * fig.dpi / 72          # marker radius, its edge and a clear gap of 5 pt, in pixels
    chosen = None
    for top in [t for t in TOPS if t >= natural_top * 0.999]:
        ax.set_ylim(bottom, top)
        legend = ax.legend(**kwargs)
        fig.canvas.draw()
        box = legend.get_window_extent()
        points = ax.transData.transform(np.array(occupied))
        inside = ((points[:, 0] > box.x0 - margin) & (points[:, 0] < box.x1 + margin)
                  & (points[:, 1] > box.y0 - margin) & (points[:, 1] < box.y1 + margin))
        if not inside.any():
            chosen = top
            break
    assert chosen is not None, "no upper limit clears the legend"
    axes_box = ax.get_window_extent()
    print(f"  panel {panel}: ylim ({bottom:.4g}, {chosen}) (natural top {natural_top:.3g}), legend takes "
          f"{box.width / axes_box.width:.0%} of the axes width and {box.height / axes_box.height:.0%} of its height")
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=200)
    plt.close(fig)
    return out / f"{name}.pdf"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results", help="folder with noise_prob_ablation/ and spectra/")
    parser.add_argument("--out", default="figures", help="output folder")
    options = parser.parse_args()
    for panel in ("a", "b"):
        print(f"panel {panel}")
        print("  saved", draw(panel, Path(options.results), Path(options.out)))
