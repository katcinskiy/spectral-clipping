"""Full vs. truncated SVD on CIFAR-10N Aggregate: endpoint table and accuracy curves.

Reads the runs written by train.py, prints epoch-20 test accuracy (plain and six-view TTA; mean and
sample SD over seeds, paired Full - Truncated differences) and plots the mean +- one sample SD of the
plain test accuracy after every epoch.
"""

import argparse
import json
import statistics
from pathlib import Path

SEEDS = [2101, 2102, 2103, 2104, 2105]
METHODS = {  # results subfolder: (label, color, marker)
    "svd": ("Full SVD", "#414487", "s"),
    "randomized_svd": ("Truncated SVD", "#1e9c89", "o"),
}


def load_runs(results, seeds):
    runs, missing = {}, []
    for method in METHODS:
        for seed in seeds:
            path = results / method / f"seed{seed}.json"
            if path.exists():
                runs[method, seed] = json.loads(path.read_text())
            else:
                missing.append(str(path))
    if missing:
        raise SystemExit("Missing results:\n  " + "\n  ".join(missing))
    return runs


def _mean_sd(values):
    sd = statistics.stdev(values) if len(values) > 1 else float("nan")
    return statistics.mean(values), sd


def report(runs, seeds):
    failed = [(m, s) for (m, s), r in runs.items() if r["status"] != "complete"]
    for m, s in failed:
        print(f"{METHODS[m][0]}, seed {s}: {runs[m, s]['status']} ({runs[m, s]['failure']})")
    if failed:
        print("Endpoint statistics need all runs to complete; skipped.")
        return

    print(f"Epoch-20 test accuracy (%), mean +- sample SD over {len(seeds)} seeds")
    for method, (label, _, _) in METHODS.items():
        cells = []
        for key in ("test_acc", "test_tta_acc"):
            values = [100 * runs[method, s][key] for s in seeds]
            cells.append("{:.2f} +- {:.2f}".format(*_mean_sd(values)))
        seconds = statistics.mean(sum(runs[method, s]["epoch_train_seconds"]) for s in seeds)
        print(f"  {label:<14} plain {cells[0]}   TTA {cells[1]}   train time {seconds:.1f}s/run")

    print("Paired difference Full - Truncated (pp), mean +- sample SD over seeds")
    for key, name in (("test_acc", "plain"), ("test_tta_acc", "TTA")):
        diffs = [100 * (runs["svd", s][key] - runs["randomized_svd", s][key]) for s in seeds]
        print("  {:<5} {:+.2f} +- {:.2f}".format(name, *_mean_sd(diffs)))


def plot(runs, seeds, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import FormatStrFormatter, MaxNLocator
    from mpl_toolkits.axes_grid1.inset_locator import mark_inset

    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
        "axes.unicode_minus": False, "axes.formatter.use_mathtext": True, "axes.edgecolor": "black",
        "axes.linewidth": 1.6, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white",
    })
    fig, ax = plt.subplots(figsize=(9.1, 6.5))
    complete = all(r["status"] == "complete" for r in runs.values())
    inset = ax.inset_axes([.60, .365, .27, .23]) if complete else None
    bounds, inset_bounds = [], []
    for method, (label, color, marker) in METHODS.items():
        curves = [runs[method, s]["epoch_test_acc"] for s in seeds]
        n = min(len(c) for c in curves)  # epochs observed for every seed
        acc = np.array([c[:n] for c in curves])
        x, mean = np.arange(1, n + 1), acc.mean(0)
        sd = acc.std(0, ddof=1) if len(acc) > 1 else np.zeros_like(mean)
        ax.fill_between(x, mean - sd, mean + sd, color=color, alpha=.20, linewidth=0)
        ax.plot(x, mean, color=color, marker=marker, linewidth=2, markersize=10, label=label, zorder=3)
        bounds += list(mean - sd) + list(mean + sd)
        if inset is not None:
            inset.fill_between(x, mean - sd, mean + sd, color=color, alpha=.20, linewidth=0)
            inset.plot(x, mean, color=color, marker=marker, linewidth=1.6, markersize=7)
            tail = x >= 16
            inset_bounds += list(mean[tail] - sd[tail]) + list(mean[tail] + sd[tail])

    low, high = min(.20, min(bounds) - .015), max(.94, max(bounds) + .015)
    ax.set(xlim=(.6, 20.4), ylim=(low, high), xticks=[1, 5, 10, 15, 20])
    ax.set_xlabel("Epoch", fontsize=32)
    ax.set_ylabel("Test Accuracy", fontsize=32)
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.tick_params(labelsize=28, length=5, width=1.2)
    ax.grid(True, color="#b0b0b0", linewidth=.8)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", fontsize=28, frameon=True, fancybox=False, edgecolor="black",
              framealpha=.85, handlelength=2, borderpad=.35)
    if inset is not None:
        inset.set(xlim=(15.8, 20.2), ylim=(min(inset_bounds) - .002, max(inset_bounds) + .002), xticks=[16, 18, 20])
        inset.tick_params(axis="x", labelbottom=False, bottom=False)
        inset.tick_params(axis="y", labelsize=18, length=6, width=1.6)
        inset.yaxis.set_major_locator(MaxNLocator(nbins=2, min_n_ticks=2))
        inset.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        inset.grid(True, color="#b0b0b0", alpha=.6, linewidth=.6)
        inset.set_axisbelow(True)
        for artist in mark_inset(ax, inset, loc1=2, loc2=4, fc="none", ec="black", lw=1.6):
            artist.set_zorder(4)
    fig.subplots_adjust(left=.14, right=.98, bottom=.14, top=.98)

    out.mkdir(parents=True, exist_ok=True)
    for ext, kwargs in (("pdf", {}), ("png", {"dpi": 180})):
        path = out / f"cifar10n_aggregate_svd20.{ext}"
        fig.savefig(path, bbox_inches="tight", pad_inches=.05, **kwargs)
        print(f"saved {path}")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path("results/svd_ablation"))
    p.add_argument("--out", type=Path, default=Path("figures"))
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = p.parse_args()

    runs = load_runs(args.results, args.seeds)
    report(runs, args.seeds)
    plot(runs, args.seeds, args.out)


if __name__ == "__main__":
    main()
