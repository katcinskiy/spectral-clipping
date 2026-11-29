"""CIFAR-10N test-accuracy curves with the layer-wise norm clipping baseline added.

    python matched_comparison/plot.py

No Clip / Norm Clip / Spectral Clip: the final runs of the parent experiment (results/final,
five seeds). Layer-wise Norm Clip: the final runs of the matched comparison
(results/matched_comparison/final, three seeds). Line = mean over seeds, band = min/max over seeds.
One figure per label set. The Aggregate figure is the panel of Figure 2(a).
"""

import argparse
import json
from pathlib import Path

LABELS = ["Spectral Clip", "Norm Clip", "No Clip", "Layer-wise Norm Clip"]
PARENT_KEY = {"Spectral Clip": "spectral_const", "Norm Clip": "norm_clip", "No Clip": "no_clip"}
VIRIDIS = {"Spectral Clip": 0.55, "Norm Clip": 0.20, "No Clip": 0.05, "Layer-wise Norm Clip": 0.38}
MARKERS = {"Spectral Clip": "o", "Norm Clip": "s", "No Clip": "^", "Layer-wise Norm Clip": "D"}
FILES = {"aggre": "cifar10n_aggregate", "rand1": "cifar10n_random1", "worst": "cifar10n_worst"}


def curves(label_set, label, parent_results, results):
    """Per-seed lists of plain test accuracy after every epoch."""
    if label in PARENT_KEY:
        paths = sorted((parent_results / label_set / PARENT_KEY[label]).glob("*.json"))
        runs = [json.loads(p.read_text())["epoch_test_accuracy"] for p in paths]
        expected = 5
    else:
        runs = []
        for path in sorted((results / "final" / label_set / "layerwise_norm").glob("*.json")):
            d = json.loads(path.read_text())
            assert d["phase"] == "final" and d["status"] == "ok"
            runs.append(d["metrics"]["epoch_val_accs"])
        expected = 3
    if len(runs) != expected or not all(len(r) == 8 for r in runs):
        raise SystemExit(f"{label}, {label_set}: expected {expected} complete final runs with 8 epochs, found {len(runs)}")
    return runs


def plot(label_set, groups, out_stem):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import FormatStrFormatter, MultipleLocator
    from mpl_toolkits.axes_grid1.inset_locator import mark_inset

    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
        "axes.unicode_minus": False, "axes.formatter.use_mathtext": True,
        "axes.edgecolor": "black", "axes.linewidth": 1.2,
    })
    colors = [plt.cm.viridis(VIRIDIS[label]) for label in LABELS]
    x = np.arange(1, 9)
    stats = [(np.array(g).mean(0), np.array(g).min(0), np.array(g).max(0)) for g in groups]

    fig, ax = plt.subplots(figsize=(8, 6.5))
    for label, color, (mean, lo, hi) in zip(LABELS, colors, stats):
        ax.plot(x, mean, linewidth=2.0, marker=MARKERS[label], markevery=1, markersize=12,
                label=label, color=color, zorder=2)
        ax.fill_between(x, lo, hi, alpha=0.2, color=color)
    ax.set_xlim(0.8, 8.2)
    ax.set_ylim(0.2, 0.92)
    ax.set_xlabel("Epoch", fontsize=32)
    ax.set_ylabel("Test Accuracy", fontsize=32)
    ax.tick_params(axis="both", labelsize=28)
    ax.legend(fontsize=24, loc="lower right", frameon=True, fancybox=False, edgecolor="black")
    ax.grid(True)
    ax.set_yticks(np.array([0.2, 0.4, 0.6, 0.8]))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.set_xticks(range(1, 9))
    for spine in ax.spines.values():
        spine.set_edgecolor("black")
        spine.set_linewidth(1.6)

    # Magnified view of the last two epochs.
    axins = ax.inset_axes((0.56, 0.485, 0.28, 0.215))
    lo_all, hi_all = [], []
    for label, color, (mean, lo, hi) in zip(LABELS, colors, stats):
        axins.plot(x, mean, linewidth=1.6, marker=MARKERS[label], markevery=1, markersize=7, color=color, zorder=2)
        axins.fill_between(x, lo, hi, alpha=0.2, color=color, linewidth=0, zorder=1)
        lo_all.append(lo[x >= 7].min())
        hi_all.append(hi[x >= 7].max())
    pad = 0.08 * (max(hi_all) - min(lo_all))
    axins.set_xlim(6.9, 8.2)
    axins.set_ylim(min(lo_all) - pad, max(hi_all) + pad)
    axins.grid(True, alpha=0.3)
    axins.tick_params(axis="both", labelsize=18)
    axins.tick_params(axis="x", which="major", direction="out", length=8, width=1.8,
                      bottom=True, top=False, labelbottom=False)
    axins.tick_params(axis="y", which="major", direction="out", length=8, width=1.8, left=True, right=False)
    axins.yaxis.set_major_locator(MultipleLocator(0.02))
    axins.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    for spine in axins.spines.values():
        spine.set_edgecolor("black")
        spine.set_linewidth(2.0)
    for artist in mark_inset(ax, axins, loc1=2, loc2=4, fc="none", ec="black", lw=2.0):
        artist.set_zorder(10)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        path = out_stem.with_suffix("." + ext)
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(f"saved {path}")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--parent-results", type=Path, default=Path("results/final"),
                   help="final runs of the parent experiment (no clipping, norm clipping, spectral clipping)")
    p.add_argument("--results", type=Path, default=Path("results/matched_comparison"))
    p.add_argument("--out", type=Path, default=Path("results/matched_comparison/figures"))
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    for label_set, name in FILES.items():
        groups = [curves(label_set, label, args.parent_results, args.results) for label in LABELS]
        plot(label_set, groups, args.out / f"{name}_with_layerwise")
        final = {label: round(100 * sum(run[-1] for run in g) / len(g), 2) for label, g in zip(LABELS, groups)}
        print(label_set, final)


if __name__ == "__main__":
    main()
