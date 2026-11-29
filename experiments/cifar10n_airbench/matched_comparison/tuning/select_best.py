"""Select one configuration per method by mean validation TTA accuracy over the tuning seeds.

    python matched_comparison/tuning/select_best.py --plan plans/matched_comparison.json

Selection needs the result of every planned tuning run of a method. A configuration with a
numerically failed tuning seed is not eligible. Ties go to the lowest configuration index.
"""

import argparse
import json
import math
import statistics
from pathlib import Path

SHOWN = ["filter_lr", "filter_momentum", "head_lr", "sgd_head_momentum", "bias_lr"]


def load_tuning_records(plan, method, results):
    records = {}
    for cid in range(plan["num_configs"]):
        for seed in plan["tune_seeds"]:
            path = results / "tune" / method / f"c{cid:03d}_s{seed}.json"
            if not path.exists():
                raise FileNotFoundError(f"Missing tuning result {path}: finish tuning before selecting")
            record = json.loads(path.read_text())
            if record["status"] not in ("ok", "failed_numerical"):
                raise RuntimeError(f"Incomplete tuning result {path}")
            records[cid, seed] = record
    return records


def rank(plan, method, records):
    """Scores of all configurations of one method and the selected one."""
    scores = []
    for cid in range(plan["num_configs"]):
        cohort = [records[cid, s] for s in plan["tune_seeds"]]
        failed = [r["seed"] for r in cohort if r["status"] != "ok"]
        values = [r["metrics"]["tta_val_acc"] if r["status"] == "ok" else None for r in cohort]
        if not all(v is None or isinstance(v, (int, float)) and math.isfinite(v) and 0 <= v <= 1 for v in values):
            raise RuntimeError("Invalid validation accuracy")
        scores.append(dict(candidate_id=cid, candidate=plan["candidates"][method][cid],
            values=values, failed_seeds=failed, mean=None if failed else statistics.mean(values)))
    eligible = [r for r in scores if r["mean"] is not None]
    if not eligible:
        raise RuntimeError("No eligible candidate for " + method)
    winner = max(eligible, key=lambda r: (r["mean"], -r["candidate_id"]))
    return scores, winner


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan", default="plans/matched_comparison.json")
    parser.add_argument("--results", default="results/matched_comparison")
    parser.add_argument("--methods", nargs="+", default=None, help="default: all methods of the plan")
    parser.add_argument("--out", default=None, help="default: <results>/selection.json")
    parser.add_argument("--scores-out", default=None, help="optionally write the scores of all configurations")
    args = parser.parse_args()

    plan = json.loads(Path(args.plan).read_text())
    assert not set(plan["tune_seeds"]) & set(plan["final_seeds"]), "final seeds must be fresh"
    results = Path(args.results)
    winners, scores, num_eligible = {}, {}, {}
    for method in args.methods or plan["methods"]:
        records = load_tuning_records(plan, method, results)
        for (cid, seed), record in records.items():
            candidate = plan["candidates"][method][cid]
            assert record["config"]["clipping"]["threshold"] == candidate["threshold"], "result does not match the plan"
            assert all(record["config"]["optimizer"][k] == v for k, v in candidate["optimizer"].items())
        scores[method], winners[method] = rank(plan, method, records)
        num_eligible[method] = sum(s["mean"] is not None for s in scores[method])

    selection = {
        "selection_rule": "mean clean-validation TTA accuracy over the tuning seeds, "
                          "a failed seed disqualifies the configuration, ties go to the lowest index",
        "tune_labels": plan["tune_labels"],
        "tune_seeds": plan["tune_seeds"],
        "final_labels": plan["final_labels"],
        "final_seeds": plan["final_seeds"],
        "num_configs": plan["num_configs"],
        "num_eligible": num_eligible,
        "winners": winners,
    }
    out = Path(args.out) if args.out else results / "selection.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(selection, indent=2) + "\n")
    if args.scores_out:
        Path(args.scores_out).write_text(json.dumps(scores, indent=2) + "\n")

    for method, w in winners.items():
        values = "  ".join(f"{k}={w['candidate']['optimizer'][k]:.4g}" for k in SHOWN)
        print(f"{method:<15} #{w['candidate_id']:03d}  val_tta={w['mean']:.4f}  eligible={num_eligible[method]}"
              f"/{plan['num_configs']}  {values}  threshold={w['candidate']['threshold']:.4g}")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
