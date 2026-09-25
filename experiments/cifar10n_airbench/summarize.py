"""Summarize the final runs for every label set and method.

    python summarize.py --results results [--csv results/final_summary.csv]

Prints the mean and sample standard deviation over seeds of the plain test accuracy after every
epoch (the curves in the figures) and of the test accuracy with TTA after the last epoch.
"""

import argparse
import csv
import json
import statistics
from pathlib import Path

LABELS = {"aggre": "Aggregate", "rand1": "Random-1", "worst": "Worst"}
METHODS = ["no_clip", "norm_clip", "spectral_const"]


def mean_sd(values):
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default="results")
    parser.add_argument("--csv", default=None, help="optionally write per-epoch mean/sd to this CSV file")
    args = parser.parse_args()

    rows = []
    for labels, name in LABELS.items():
        for method in METHODS:
            runs = [json.loads(p.read_text()) for p in sorted((Path(args.results) / "final" / labels / method).glob("*.json"))]
            if not runs:
                continue
            done = [r for r in runs if r["status"] == "complete"]
            if len(done) < len(runs):
                print(f"WARNING: {name} {method}: {len(runs) - len(done)} of {len(runs)} runs diverged")
            if not done:
                continue
            curves = [mean_sd(accs) for accs in zip(*[r["epoch_test_accuracy"] for r in done])]
            tta_mean, tta_sd = mean_sd([r["test_tta_accuracy"] for r in done])
            print(f"{name:<10} {method:<15} seeds={len(done)}  test TTA = {100 * tta_mean:.2f} +- {100 * tta_sd:.2f}")
            print("    epoch test acc: " + "  ".join(f"{100 * m:.2f}+-{100 * s:.2f}" for m, s in curves))
            for epoch, (m, s) in enumerate(curves, start=1):
                rows.append([labels, method, epoch, m, s])
            rows.append([labels, method, "final_tta", tta_mean, tta_sd])

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["labels", "method", "epoch", "test_accuracy_mean", "test_accuracy_sd"])
            writer.writerows(rows)


if __name__ == "__main__":
    main()
