"""Aggregate the shards written by run.py and draw both panels of the quadratic separation figure:
(a) E[f(X_k) - f_*] vs k, (b) k * E[f(X_k) - f_*] vs k with the predicted limits (dashed)."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter  # noqa: E402

METHODS = ("norm", "spectral")         # drawing order
INDEX = {"spectral": 0, "norm": 1}     # row in the loss arrays
COLORS = {"norm": plt.cm.viridis(.20), "spectral": plt.cm.viridis(.55)}
MARKERS = {"norm": "s", "spectral": "o"}
LABELS = {"norm": "Norm Clip", "spectral": "Spectral Clip"}


def load(results):
    records = sorted((json.loads(p.read_text()) for p in results.glob("shard_*.json")), key=lambda r: r["shard"])
    assert records, f"no shard_*.json in {results}"
    assert len({r["seed"] for r in records}) == len(records), "shards must use distinct seeds"
    steps, arrays = None, []
    for record in records:
        assert record["parameters"] == records[0]["parameters"] and record["steps"] == records[0]["steps"]
        data = np.load(results / f"shard_{record['shard']}.npz", allow_pickle=False)
        if steps is None:
            steps = data["steps"]
        np.testing.assert_array_equal(steps, data["steps"])
        assert data["losses"].shape == (2, record["trajectories"], len(steps))
        assert np.isfinite(data["losses"]).all() and (data["losses"] >= 0).all()
        arrays.append(data["losses"])
    loss = np.concatenate(arrays, axis=1)  # (method, trajectory, recorded step)
    assert steps[0] == 0 and steps[-1] == records[0]["steps"] and (np.diff(steps) > 0).all()
    np.testing.assert_allclose(loss[:, :, 0], loss[0, 0, 0], atol=1e-14)
    return steps, loss, records


def summarize(steps, loss, records):
    params = records[0]["parameters"]
    n = loss.shape[1]
    mean = loss.mean(axis=1)
    half = 1.96 * loss.std(axis=1, ddof=1) / np.sqrt(n)  # pointwise approximate 95% MC half-width
    paired = loss[0, :, -1] - loss[1, :, -1]
    delta, delta_half = float(paired.mean()), float(1.96 * paired.std(ddof=1) / np.sqrt(n))
    lower = mean[0] < mean[1]
    j = len(lower)
    while j > 0 and lower[j - 1]:
        j -= 1
    summary = {
        "trajectories_per_method": n, "shards": len(records), "seeds": [r["seed"] for r in records],
        "steps": int(steps[-1]), "parameters": params,
        "predicted_limit": {m: params[m]["asymptotic_constant"] for m in ("spectral", "norm")},
        "predicted_norm_over_spectral_ratio": params["norm"]["asymptotic_constant"] / params["spectral"]["asymptotic_constant"],
        "final_mean_loss": dict(zip(["spectral", "norm"], mean[:, -1].tolist())),
        "final_mean_95_mc_half_width": dict(zip(["spectral", "norm"], half[:, -1].tolist())),
        "final_k_times_mean_loss": dict(zip(["spectral", "norm"], (steps[-1] * mean[:, -1]).tolist())),
        "final_k_times_95_mc_half_width": dict(zip(["spectral", "norm"], (steps[-1] * half[:, -1]).tolist())),
        "final_norm_over_spectral_ratio": float(mean[1, -1] / mean[0, -1]),
        "paired_final_spectral_minus_norm": {"mean": delta, "approximate_95_mc_interval": [delta - delta_half, delta + delta_half]},
        "first_stored_step_with_lower_spectral_mean": int(steps[np.flatnonzero(lower)[0]]) if lower.any() else None,
        "spectral_mean_lower_at_all_stored_steps_from": int(steps[j]) if j < len(steps) else None,
    }
    return mean, half, summary


def style(ax, ylabel, loc):
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Iteration", fontsize=32)
    ax.set_ylabel(ylabel, fontsize=32)
    ax.tick_params(labelsize=28, length=5, width=1.2)
    ax.tick_params(which="minor", length=3, width=1.0)
    ax.grid(True, color="#b0b0b0", linewidth=.8)
    ax.set_axisbelow(True)
    ax.legend(loc=loc, fontsize=28, frameon=True, fancybox=False, edgecolor="black",
              framealpha=.85, handlelength=2, borderpad=.35)


def save(fig, out, stem):
    # fixed canvas and margins so both panels have the same page size and axes box
    fig.subplots_adjust(left=.17, right=.97, bottom=.15, top=.97)
    fig.savefig(out / f"{stem}.pdf")
    fig.savefig(out / f"{stem}.png", dpi=150)
    plt.close(fig)


def plot(steps, mean, half, params, out):
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
        "axes.unicode_minus": False, "axes.formatter.use_mathtext": True,
        "axes.edgecolor": "black", "axes.linewidth": 1.6,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white",
    })
    xx = steps[1:]  # step 0 cannot be shown on a log axis

    # (a) expected excess loss
    fig, ax = plt.subplots(figsize=(9.1, 6.5))
    for m in METHODS:
        yy, hh = mean[INDEX[m], 1:], half[INDEX[m], 1:]
        ax.fill_between(xx, np.maximum(yy - hh, np.finfo(float).tiny), yy + hh, color=COLORS[m], alpha=.20, linewidth=0)
        ax.plot(xx, yy, color=COLORS[m], marker=MARKERS[m], markevery=28, markersize=12, linewidth=2, label=LABELS[m], zorder=3)
    style(ax, r"$\mathbb{E}[f(X_k)-f(X_*)]$", "lower left")
    save(fig, out, "qs_trace_quadratic_convergence")

    # (b) rescaled excess loss with the predicted limits
    fig, ax = plt.subplots(figsize=(9.1, 6.5))
    for m in METHODS:
        yy, hh = xx * mean[INDEX[m], 1:], xx * half[INDEX[m], 1:]
        ax.fill_between(xx, yy - hh, yy + hh, color=COLORS[m], alpha=.20, linewidth=0)
        ax.plot(xx, yy, color=COLORS[m], marker=MARKERS[m], markevery=28, markersize=12, linewidth=2, label=LABELS[m], zorder=3)
        ax.axhline(params[m]["asymptotic_constant"], color=COLORS[m], linestyle="--", linewidth=1.6, zorder=2)
    style(ax, r"$k\,\mathbb{E}[f(X_k)-f(X_*)]$", "center right")
    ax.yaxis.set_major_locator(FixedLocator([.3, .4, .6, 1.0]))
    ax.yaxis.set_major_formatter(FixedFormatter(["0.3", "0.4", "0.6", "1.0"]))
    ax.yaxis.set_minor_formatter(NullFormatter())
    save(fig, out, "qs_trace_quadratic_k_times_loss")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=Path("results/quadratic_separation"), help="directory written by run.py")
    p.add_argument("--out", type=Path, default=None, help="where to write figures and summary (default: --results)")
    args = p.parse_args()
    out = args.out or args.results
    out.mkdir(parents=True, exist_ok=True)

    steps, loss, records = load(args.results)
    mean, half, summary = summarize(steps, loss, records)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    np.savetxt(out / "curve_statistics.csv", np.column_stack([steps, mean.T, half.T]), delimiter=",",
               header="step,spectral_mean,norm_mean,spectral_95_mc_half_width,norm_95_mc_half_width", comments="")
    plot(steps, mean, half, summary["parameters"], out)
    print(json.dumps(summary, indent=2))
    print(f"Saved figures and summary to {out}")


if __name__ == "__main__":
    main()
