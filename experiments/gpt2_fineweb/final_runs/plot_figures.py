"""GPT-2 panels of the training-loss figure and of the validation-loss figure, three seeds.

Line = mean over seeds 0, 1, 2. Band = minimum and maximum over the seeds. Train loss is smoothed
with an exponential moving average (0.01). The validation loss of SGDM and Adam has one point every
100 updates and is not smoothed. The validation loss of Muon has one point per update and is
smoothed like the train loss.

All panels sit on a fixed 450.56 x 309.6 pt canvas with major ticks of length 5 and width 1.2 and a
compact legend. Curves, bands, smoothing and the zoom inset are drawn by plot_style.make_plot. This
script only puts the result on that canvas. Validation panels use the geometry of the train panel
of the same optimizer.

    python experiments/gpt2_fineweb/final_runs/plot_figures.py --runs runs --out figures

--runs holds one folder <optimizer>_<arm>_seed<seed> per run (written by run.py and the evaluation
scripts). The script also prints the validation loss after 2,000 updates of every method.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from plot_style import apply_rcparams, make_plot, prepare_for_sns, ema_series, colors_for_labels  # noqa: E402

apply_rcparams()
# Fonts are embedded as TrueType (pdf.fonttype 42). Matplotlib's default (Type 3 glyph outlines) is
# drawn thinner by PDF viewers.
matplotlib.rcParams["pdf.fonttype"] = 42
LABELS = ["Norm Clip", "Spectral Clip"]
ARMS = ("norm", "spectral")
SEEDS = (0, 1, 2)
EMA, INSET_EMA = 0.01, 0.3

PAGE = (450.56, 309.6)                       # pt
AXES_BOTTOM, AXES_HEIGHT = 77.4, 219.816     # pt, the same for every panel
AXES_X = {"sgdm": (80.396, 436.108), "muon": (94.104, 419.405), "adam": (80.064, 419.405)}   # left, right in pt
LEGEND = dict(fontsize=28, frameon=True, fancybox=False, edgecolor="black", framealpha=0.85,
              borderpad=0.2, labelspacing=0.15, handlelength=1.0, handletextpad=0.4, borderaxespad=0.15)


def training_rows(runs, optimizer, arm, seed):
    rows = [json.loads(line) for line in open(runs / f"{optimizer}_{arm}_seed{seed}" / "training.jsonl")]
    assert len(rows) == 2000, (optimizer, arm, seed, len(rows))
    return rows


def train_groups(runs, optimizer):
    return [[[(r["step"] - 1, r["loss_raw_update"]) for r in training_rows(runs, optimizer, arm, seed)] for seed in SEEDS] for arm in ARMS]


def grid_groups(runs, optimizer):
    groups = []
    for arm in ARMS:
        group = []
        for seed in SEEDS:
            data = json.load(open(runs / f"{optimizer}_{arm}_seed{seed}" / "grid_evaluation" / "grid_summary.json"))
            assert data["complete"] and data["arm"] == arm and data["seed"] == seed and len(data["points"]) == 20
            group.append([(p["step"], p["validation_nll"]) for p in data["points"]])
        groups.append(group)
    return groups


def to_original_canvas(fig, ax, optimizer, legend_loc):
    left, right = AXES_X[optimizer]
    fig.set_size_inches(PAGE[0] / 72, PAGE[1] / 72)
    ax.set_position([left / PAGE[0], AXES_BOTTOM / PAGE[1], (right - left) / PAGE[0], AXES_HEIGHT / PAGE[1]])
    ax.tick_params(axis="both", which="major", length=5, width=1.2)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, loc=legend_loc, **LEGEND)


def band_in_inset(ax, groups, smooth):
    """Min/max band over seeds inside the zoom inset, and inset limits that contain it."""
    axins = ax.child_axes[0]
    lows, highs = [], []
    for run, color in zip(groups, colors_for_labels(LABELS)):
        if smooth:
            g = prepare_for_sns(run, EMA).groupby("step")["value"].agg(["min", "max"]).reset_index()
            x, low, high = g["step"].to_numpy(), ema_series(g["min"], INSET_EMA), ema_series(g["max"], INSET_EMA)
        else:
            a = np.array(run)
            x, low, high = a[0, :, 0], a[:, :, 1].min(0), a[:, :, 1].max(0)
        axins.fill_between(x, low, high, alpha=0.3, color=color, linewidth=0, zorder=1)
        inside = x >= axins.get_xlim()[0]
        lows.append(low[inside].min())
        highs.append(high[inside].max())
    pad = 0.08 * (max(highs) - min(lows))
    axins.set_ylim(min(lows) - pad, max(highs) + pad)


def panel(out, name, optimizer, groups, legend_loc, inset=None, xticks=(0, 1000, 2000), inset_yticks=None, **arguments):
    fig, ax = make_plot(groups, labels=LABELS, file_name=str(out / "_scratch_make_plot.pdf"), legend_loc=legend_loc, is_log=False,
                        band_alpha=0.3, **arguments)
    if inset is not None:
        band_in_inset(ax, groups, smooth=inset)
        if inset_yticks is not None:
            ax.child_axes[0].set_yticks(list(inset_yticks))
    if xticks is not None:      # fixed tick values. Newer matplotlib would choose a denser set.
        ax.set_xticks(list(xticks))
    to_original_canvas(fig, ax, optimizer, legend_loc)
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=300)
    print("saved", name, "| xlim", tuple(round(float(v), 3) for v in ax.get_xlim()), "| ylim", tuple(round(float(v), 3) for v in ax.get_ylim()),
          "| x ticks", [round(float(t), 1) for t in ax.get_xticks()], "| inset ylim", (tuple(round(float(v), 4) for v in ax.child_axes[0].get_ylim()) if ax.child_axes else None))
    plt.close(fig)


def describe(values):
    return f"mean {np.mean(values):.4f} sd {np.std(values, ddof=1):.4f} per seed {np.round(values, 4).tolist()}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    runs, out = options.runs, options.out
    out.mkdir(parents=True, exist_ok=True)
    sgdm_train, sgdm_val = train_groups(runs, "sgdm"), grid_groups(runs, "sgdm")
    adam_train, adam_val = train_groups(runs, "adam"), grid_groups(runs, "adam")
    muon_rows = {arm: [training_rows(runs, "muon", arm, seed) for seed in SEEDS] for arm in ARMS}
    muon_train = [[[(r["step"] - 1, r["loss_raw_update"]) for r in rows] for rows in muon_rows[arm]] for arm in ARMS]
    muon_val = [[[(r["step"], r["heldout_loss"]) for r in rows] for rows in muon_rows[arm]] for arm in ARMS]

    # Train loss. Limits, ticks, legend corner and inset rectangle are fixed per optimizer.
    panel(out, "GPT2_LLM_SGDM_norm_vs_spectral_3seeds_tail_0.2_curveema_0.01", "sgdm", sgdm_train, "upper right",
          markevery=200, curve_ema=EMA, xlim=(0, None), ylim=(6.0, 7.5), magnify=False)
    muon = dict(markevery=70, curve_ema=EMA, xlim=(1300, 2000), xticks=(1500, 1750, 2000), magnify=True, inset_bounds=(0.66, 0.66, 0.30, 0.22), zoom_start_frac=0.82,
                connector_loc1=1, connector_loc2=3, inset_ema_alpha=INSET_EMA)
    panel(out, "GPT2_LLM_Muon_norm_vs_spectral_3seeds_band_tail_0.2_curveema_0.01", "muon", muon_train, "lower left", inset=True,
          ylim=(4.3, 4.5), yticks=[4.30, 4.35, 4.40, 4.45, 4.50], **muon)
    adam = dict(xlim=(0, 2000), ylim=(4, 6.5), yticks=[4.0, 4.5, 5.0, 5.5, 6.0, 6.5], magnify=True, inset_bounds=(0.64, 0.32, 0.30, 0.28), zoom_start_frac=0.82,
                connector_loc1=3, connector_loc2=4)
    panel(out, "GPT2_LLM_Adam_norm_vs_spectral_3seeds_band_tail_0.2_curveema_0.01", "adam", adam_train, "upper right", inset=True,
          markevery=200, curve_ema=EMA, inset_ema_alpha=INSET_EMA, **adam)

    # Validation loss, the same geometry as the train panel of the same optimizer.
    panel(out, "GPT2_LLM_SGDM_norm_vs_spectral_3seeds_validation_curve", "sgdm", sgdm_val, "upper right", ylabel="Validation Loss",
          markevery=2, curve_ema=None, xlim=(0, 2098.95), ylim=(6.0, 7.5), magnify=False)
    panel(out, "GPT2_LLM_Muon_norm_vs_spectral_3seeds_band_validation_tail_0.2_curveema_0.01", "muon", muon_val, "lower left", inset=True,
          ylabel="Validation Loss", ylim=(4.2, 4.4), yticks=[4.20, 4.25, 4.30, 4.35, 4.40],
          inset_yticks=(4.26, 4.28),   # two-decimal labels away from the lower edge, where the automatic label would touch the main curves
          **muon)
    panel(out, "GPT2_LLM_Adam_norm_vs_spectral_3seeds_validation_curve", "adam", adam_val, "upper right", inset=False,
          ylabel="Validation Loss", markevery=2, curve_ema=None, inset_ema_alpha=1.0, **adam)
    (out / "_scratch_make_plot.pdf").unlink(missing_ok=True)

    # Validation loss after 2,000 updates on the whole held-out set.
    for optimizer, groups in (("sgdm", sgdm_val), ("adam", adam_val)):
        for label, group in zip(LABELS, groups):
            print(f"validation loss after 2,000 updates: {optimizer} {label}: {describe([dict(run)[2000] for run in group])}")
    for arm, label in zip(ARMS, LABELS):
        final = [json.load(open(runs / f"muon_{arm}_seed{seed}" / "heldout_check.json"))["full_heldout"]["validation_nll"] for seed in SEEDS]
        print(f"validation loss after 2,000 updates: muon {label}: {describe(final)}")


if __name__ == "__main__":
    main()
