"""Select one configuration per method by mean validation TTA accuracy over the tuning seeds.

    python tuning/select_best.py plans/main.json plans/lr_ext.json --out results/selection.json

A configuration with a diverged tuning seed is not eligible. Ties go to the earlier plan and then
to the lower index, so a later plan (lr_ext) replaces a selection only if it is strictly better.
"""

import argparse
import json
import statistics
from pathlib import Path

SHOWN = ["optimizer.filter_lr", "optimizer.filter_momentum", "optimizer.head_lr",
         "optimizer.sgd_head_momentum", "optimizer.bias_lr", "clipping.max_norm", "clipping.threshold"]


def score_plan(plan, position, results):
    scores = []
    for spec in plan["configs"]:
        runs = []
        for seed in plan["tune_seeds"]:
            path = results / "tune" / plan["search"] / spec["method"] / f"{spec['index']:03d}_{seed}.json"
            if not path.exists():
                raise FileNotFoundError(f"Missing tuning result {path}: finish tuning before selecting")
            runs.append(json.loads(path.read_text()))
        eligible = all(r["status"] == "complete" for r in runs)
        accs = [r["validation_tta_accuracy"] for r in runs]
        scores.append({
            **spec,
            "search": plan["search"],
            "plan_position": position,
            "eligible": eligible,
            "validation_tta_per_seed": accs,
            "validation_tta_mean": statistics.mean(accs) if eligible else None,
        })
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("plans", nargs="+", help="plan JSONs, in priority order for ties")
    parser.add_argument("--results", default="results")
    parser.add_argument("--out", default="results/selection.json")
    parser.add_argument("--scores-out", default=None, help="optionally write the scores of all configurations")
    args = parser.parse_args()

    plans = [json.loads(Path(p).read_text()) for p in args.plans]
    first = plans[0]
    for plan in plans[1:]:
        for key in ("tune_labels", "tune_seeds", "final_labels", "final_seeds"):
            assert plan[key] == first[key], f"plans disagree on {key}"
    assert not set(first["tune_seeds"]) & set(first["final_seeds"]), "final seeds must be fresh"

    scores = []
    for position, plan in enumerate(plans):
        scores += score_plan(plan, position, Path(args.results))

    selected = []
    for method in dict.fromkeys(s["method"] for s in scores):
        candidates = [s for s in scores if s["method"] == method and s["eligible"]]
        if not candidates:
            raise RuntimeError(f"No eligible configuration for {method}")
        selected.append(min(candidates, key=lambda s: (-s["validation_tta_mean"], s["plan_position"], s["index"])))

    selection = {
        "plans": [p["search"] for p in plans],
        "selection_metric": "mean validation TTA accuracy over the tuning seeds",
        "tune_labels": first["tune_labels"],
        "tune_seeds": first["tune_seeds"],
        "final_labels": first["final_labels"],
        "final_seeds": first["final_seeds"],
        "num_eligible": {s["method"]: sum(x["eligible"] for x in scores if x["method"] == s["method"]) for s in selected},
        "num_configs": {s["method"]: sum(x["method"] == s["method"] for x in scores) for s in selected},
        "selected": selected,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(selection, indent=2) + "\n")
    if args.scores_out:
        Path(args.scores_out).write_text(json.dumps(scores, indent=2) + "\n")

    for s in selected:
        values = "  ".join(f"{k.split('.')[-1]}={s['overrides'][k]:.4g}" for k in SHOWN if k in s["overrides"])
        print(f"{s['method']:<15} {s['search']}#{s['index']:03d}  val_tta={s['validation_tta_mean']:.4f}  {values}")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
