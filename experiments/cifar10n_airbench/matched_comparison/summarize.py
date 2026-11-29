"""Summarize the final runs of the matched comparison for every label set and method.

    python matched_comparison/summarize.py [--json results/matched_comparison/final_summary.json] [--csv curves.csv]

Prints the mean and sample standard deviation over the final seeds of the test accuracy with TTA
after the last epoch (the tables) and of the plain test accuracy after every epoch (the curves).
A cell with a numerically failed run has no mean: means are never taken over the surviving seeds only.
"""

import argparse
import csv
import json
import statistics
from pathlib import Path

LABELS = {"aggre": "Aggregate", "rand1": "Random-1", "worst": "Worst"}
METHODS = ["global_norm", "layerwise_norm", "spectral", "spectra"]
SEEDS = [1201, 1202, 1203]


def load_cell(results, labels, method, seeds):
    paths = [results / "final" / labels / method / f"{seed}.json" for seed in seeds]
    if not any(p.exists() for p in paths):
        return None
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise SystemExit("Missing final results:\n  " + "\n  ".join(missing))
    rows = [json.loads(p.read_text()) for p in paths]
    for row in rows:
        assert row["phase"] == "final" and row["status"] in ("ok", "failed_numerical")
    complete = all(r["status"] == "ok" for r in rows)
    vals = [r["metrics"]["tta_val_acc"] if r["status"] == "ok" else None for r in rows]
    cell = dict(seeds=list(seeds), candidate_id=rows[0]["candidate_id"], values=vals,
        mean=statistics.mean(vals) if complete else None,
        sample_sd=statistics.stdev(vals) if complete and len(vals) > 1 else None)
    if complete:
        curves = list(zip(*[r["metrics"]["epoch_val_accs"] for r in rows]))
        cell["epoch_mean"] = [statistics.mean(c) for c in curves]
        cell["epoch_sample_sd"] = [statistics.stdev(c) if len(c) > 1 else 0.0 for c in curves]
    return cell


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default="results/matched_comparison")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--json", default=None, help="optionally write the summary to this JSON file")
    parser.add_argument("--csv", default=None, help="optionally write per-epoch mean/sd to this CSV file")
    args = parser.parse_args()
    results = Path(args.results)

    cells, pairs, rows = {}, {}, []
    for labels, name in LABELS.items():
        for method in METHODS:
            cell = load_cell(results, labels, method, args.seeds)
            if cell is None:
                continue
            cells[labels + "/" + method] = cell
            if cell["mean"] is None:
                failed = [s for s, v in zip(cell["seeds"], cell["values"]) if v is None]
                print(f"{name:<10} {method:<15} config={cell['candidate_id']}  no mean: seeds {failed} failed numerically")
                continue
            print(f"{name:<10} {method:<15} config={cell['candidate_id']}  seeds={len(cell['seeds'])}  "
                  f"test TTA = {100 * cell['mean']:.2f} +- {100 * cell['sample_sd']:.2f}")
            print("    epoch test acc: " + "  ".join(
                f"{100 * m:.2f}+-{100 * s:.2f}" for m, s in zip(cell["epoch_mean"], cell["epoch_sample_sd"])))
            for epoch, (m, s) in enumerate(zip(cell["epoch_mean"], cell["epoch_sample_sd"]), start=1):
                rows.append([labels, method, epoch, m, s])
            rows.append([labels, method, "final_tta", cell["mean"], cell["sample_sd"]])
        if labels + "/spectral" not in cells:
            continue
        for baseline in ("global_norm", "layerwise_norm"):
            if labels + "/" + baseline not in cells:
                continue
            a = cells[labels + "/" + baseline]["values"]
            b = cells[labels + "/spectral"]["values"]
            delta = [y - x if x is not None and y is not None else None for x, y in zip(a, b)]
            mean = statistics.mean(delta) if all(v is not None for v in delta) else None
            pairs[labels + "/spectral_minus_" + baseline] = dict(differences=delta, mean=mean)
            if mean is not None:
                print(f"{name:<10} spectral - {baseline:<15} paired mean difference = {100 * mean:+.2f} pp")

    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(dict(cells=cells, paired_differences=pairs), indent=2) + "\n")
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["labels", "method", "epoch", "test_accuracy_mean", "test_accuracy_sd"])
            writer.writerows(rows)


if __name__ == "__main__":
    main()
