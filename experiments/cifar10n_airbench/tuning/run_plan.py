"""Run the trainings of a tuning plan or of the final evaluation, one train.py process per training.

    python tuning/run_plan.py --plan plans/main.json               # tuning: configs x tuning seeds
    python tuning/run_plan.py --selection results/selection.json   # final: label sets x selected configs x final seeds

With --task-id i --num-tasks n only trainings i, i + n, i + 2n, ... are run, so the same command
works as one task of a job array. Trainings whose result file already exists are skipped.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parents[1]


def quoted(value):
    value = str(value)
    if "'" in value:
        raise ValueError(f"Paths with single quotes are not supported: {value}")
    return f"'{value}'"


def tuning_jobs(plan, results):
    for spec in plan["configs"]:
        for seed in plan["tune_seeds"]:
            out = results / "tune" / plan["search"] / spec["method"] / f"{spec['index']:03d}_{seed}.json"
            yield spec, "tune", plan["tune_labels"], seed, out


def final_jobs(selection, results):
    for labels in selection["final_labels"]:
        for spec in selection["selected"]:
            for seed in selection["final_seeds"]:
                yield spec, "final", labels, seed, results / "final" / labels / spec["method"] / f"{seed}.json"


def command(spec, phase, labels, seed, out, args):
    return [
        sys.executable, "-u", str(EXP_DIR / "train.py"), f"--config-name={spec['config_name']}",
        *[f"{key}={value!r}" for key, value in spec["overrides"].items()],
        f"experiment.seed={seed}",
        f"experiment.phase={phase}",
        f"experiment.output={quoted(out)}",
        f"data.train_labels={labels}",
        f"data.path={quoted(args.data_path)}",
        f"data.noise_path={quoted(args.noise_path)}",
        f"hydra.run.dir={quoted(out.parent)}",
        "hydra.output_subdir=null",
        "hydra/job_logging=disabled",
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--plan", help="plan JSON written by make_plan.py (tuning runs)")
    source.add_argument("--selection", help="selection JSON written by select_best.py (final runs)")
    parser.add_argument("--results", default="results")
    parser.add_argument("--data-path", default="cifar10", help="CIFAR-10 cache directory")
    parser.add_argument("--noise-path", default=None, help="CIFAR-10N label file (default: <data-path>/CIFAR-10_human.pt)")
    parser.add_argument("--task-id", type=int, default=None)
    parser.add_argument("--num-tasks", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    args = parser.parse_args()
    args.data_path = Path(args.data_path).resolve()
    args.noise_path = Path(args.noise_path).resolve() if args.noise_path else args.data_path / "CIFAR-10_human.pt"
    results = Path(args.results).resolve()

    if args.plan:
        jobs = list(tuning_jobs(json.loads(Path(args.plan).read_text()), results))
    else:
        jobs = list(final_jobs(json.loads(Path(args.selection).read_text()), results))
    if args.task_id is not None:
        jobs = jobs[args.task_id::args.num_tasks]

    for spec, phase, labels, seed, out in jobs:
        if out.exists():
            continue
        cmd = command(spec, phase, labels, seed, out, args)
        if args.dry_run:
            print(" ".join(cmd))
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.with_suffix(".log").open("w") as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True, cwd=EXP_DIR)
        status = json.loads(out.read_text())["status"]
        print(f"{phase} {labels} {spec['method']} config={spec['index']} seed={seed}: {status}", flush=True)


if __name__ == "__main__":
    main()
