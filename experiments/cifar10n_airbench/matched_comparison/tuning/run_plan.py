"""Run the trainings of the tuning plan or of the final evaluation in one process.

    python matched_comparison/tuning/run_plan.py --plan plans/matched_comparison.json    # tuning: configs x tuning seeds x methods
    python matched_comparison/tuning/run_plan.py --configs                               # final: recorded configs/<method>.yaml
    python matched_comparison/tuning/run_plan.py --selection results/matched_comparison/selection.json   # final: own selection

The model is built and compiled once and reused for all trainings of the process, because
compilation takes much longer than one training. With --task-id i --num-tasks n only trainings
i, i + n, i + 2n, ... are run, so the same command works as one task of a job array.
Trainings whose result file already exists are skipped.
"""

import argparse
import json
import sys
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parents[1]
for _path in (str(EXP_DIR), str(EXP_DIR / "tuning")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from make_plan import FINAL_LABELS, FINAL_SEEDS, METHODS as ALL_METHODS  # noqa: E402


def tuning_jobs(plan, methods, results):
    for cid in range(plan["num_configs"]):
        for seed in plan["tune_seeds"]:
            for method in methods:
                candidate = plan["candidates"][method][cid]
                out = results / "tune" / method / f"c{cid:03d}_s{seed}.json"
                yield method, candidate, "tune", plan["tune_labels"], seed, out


def final_jobs(methods, candidates, labels, seeds, results):
    """candidates[method] is a selected candidate, or None to use configs/<method>.yaml unchanged."""
    for label in labels:
        for seed in seeds:
            for method in methods:
                yield method, candidates[method], "final", label, seed, results / "final" / label / method / f"{seed}.json"


def make_config(train, method, candidate, phase, labels, seed, args):
    cfg = train.load_config(method)
    if candidate is not None:
        cfg.candidate_id = candidate["candidate_id"]
        for key, value in candidate["optimizer"].items():
            cfg.optimizer[key] = value
        cfg.clipping.threshold = candidate["threshold"]
    cfg.experiment.seed = seed
    cfg.experiment.phase = phase
    cfg.data.train_labels = labels
    cfg.data.path = str(args.data_path)
    cfg.data.noise_path = str(args.noise_path)
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--plan", help="plan JSON written by make_plan.py (tuning runs)")
    source.add_argument("--configs", action="store_true", help="final runs of the configurations recorded in configs/")
    source.add_argument("--selection", help="selection JSON written by select_best.py (final runs)")
    parser.add_argument("--methods", nargs="+", default=None, choices=ALL_METHODS, help="default: all methods")
    parser.add_argument("--results", default="results/matched_comparison")
    parser.add_argument("--data-path", default="cifar10", help="CIFAR-10 cache directory")
    parser.add_argument("--noise-path", default=None, help="CIFAR-10N label file (default: <data-path>/CIFAR-10_human.pt)")
    parser.add_argument("--task-id", type=int, default=None)
    parser.add_argument("--num-tasks", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true", help="list the trainings without running them")
    args = parser.parse_args()
    args.data_path = Path(args.data_path)
    args.noise_path = Path(args.noise_path) if args.noise_path else args.data_path / "CIFAR-10_human.pt"
    results = Path(args.results)

    if args.plan:
        plan = json.loads(Path(args.plan).read_text())
        jobs = list(tuning_jobs(plan, args.methods or plan["methods"], results))
    elif args.configs:
        methods = args.methods or ALL_METHODS
        jobs = list(final_jobs(methods, {m: None for m in methods}, FINAL_LABELS, FINAL_SEEDS, results))
    else:
        selection = json.loads(Path(args.selection).read_text())
        methods = args.methods or list(selection["winners"])
        candidates = {m: selection["winners"][m]["candidate"] for m in methods}
        jobs = list(final_jobs(methods, candidates, selection["final_labels"], selection["final_seeds"], results))
    if args.task_id is not None:
        jobs = jobs[args.task_id::args.num_tasks]
    jobs = [job for job in jobs if not job[-1].exists()]
    if args.dry_run:
        for method, candidate, phase, labels, seed, out in jobs:
            cid = "recorded config" if candidate is None else f"config={candidate['candidate_id']}"
            print(f"{phase} {labels} {method} {cid} seed={seed} -> {out}")
        return
    if not jobs:
        return

    import torch
    import train

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required.")
    model = None
    for method, candidate, phase, labels, seed, out in jobs:
        if out.exists():
            continue
        cfg = make_config(train, method, candidate, phase, labels, seed, args)
        if model is None:
            model = train.build_model(cfg)
            train.print_columns(train.logging_columns_list, is_head=True)
        record = train.run_training(model, cfg)
        train.write_json(str(out), record)
        accuracy = "" if record["metrics"] is None else f"  tta_val_acc={record['metrics']['tta_val_acc']:.4f}"
        print(f"{phase} {labels} {method} config={record['candidate_id']} seed={seed}: {record['status']}{accuracy}",
              flush=True)


if __name__ == "__main__":
    main()
