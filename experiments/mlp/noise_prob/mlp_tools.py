#!/usr/bin/env python
"""Offline driver for the MLP experiment with heavy-tailed gradient noise.

It runs the unchanged experiments/mlp/train.py as a subprocess. The wandb module is replaced by
offline_wandb/wandb.py, which writes the logged train and validation losses to a JSON file.

    python mlp_tools.py fixed --name NAME --base adam_spectral_const --set training.lr=1e-3 clipping.threshold=1 --seeds 0-9

The value reported for a run is the mean of the logged train/loss over the last 5% of the logged points.
Results go to results/fixed/NAME/ next to this file.
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]   # repository root, train.py is started from there
STUB = HERE / "offline_wandb"
RESULTS = HERE / "results"
TAIL_FRACTION = 0.05   # a run is scored by the mean train loss over the last 5% of the logged points

ADAM_SPECTRAL = {"optimizer.type": "adam", "clipping.enabled": "true", "clipping.type": "spectral_clip"}

# Fixed overrides that --base adds in front of --set.
ARMS = {
    "adam_spectral_const": dict(fixed={**ADAM_SPECTRAL, "clipping.spectral_clip_mode": "const"}),
}


def summarize(data):
    train = [row["train/loss"] for row in data["history"] if "train/loss" in row]
    val = [row["validation/loss"] for row in data["history"] if "validation/loss" in row]
    tail = train[int(round((1 - TAIL_FRACTION) * len(train))):]
    return dict(finished=bool(data.get("finished")), logged_points=len(train),
                tail_mean=sum(tail) / len(tail), last_logged=train[-1],
                final_val=val[-1] if val else None,
                min_step_loss=data.get("summary", {}).get("train/min_loss"))


def run_once(overrides, seed, out_json):
    out_json = Path(out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="mlp_hydra_"))
    command = ([sys.executable, "experiments/mlp/train.py"]
               + [f"{key}={value}" for key, value in overrides.items()]
               + [f"seed={seed}", f"hydra.run.dir={work}", "hydra.output_subdir=null",
                  "hydra/job_logging=disabled", "hydra/hydra_logging=disabled"])
    env = dict(os.environ, WANDB_STUB_OUT=str(out_json), PYTHONPATH=str(STUB), PYTHONDONTWRITEBYTECODE="1",
               TQDM_DISABLE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    start = time.time()
    process = subprocess.run(command, cwd=REPO, env=env, capture_output=True, text=True)
    result = dict(seed=seed, overrides=dict(overrides), returncode=process.returncode,
                  seconds=round(time.time() - start, 1))
    shutil.rmtree(work, ignore_errors=True)
    if process.returncode == 0 and out_json.exists():
        result.update(summarize(json.loads(out_json.read_text())))
    else:
        lines = process.stderr.strip().splitlines()
        result.update(finished=False, error=lines[-1] if lines else "no output file")
    return result


def parse_seeds(text):
    seeds = []
    for part in text.split(","):
        if "-" in part:
            low, high = part.split("-")
            seeds.extend(range(int(low), int(high) + 1))
        else:
            seeds.append(int(part))
    return seeds


def run_fixed(name, overrides, seeds, jobs, extra=None):
    out_dir = RESULTS / "fixed" / name
    with ThreadPoolExecutor(jobs) as pool:
        rows = list(pool.map(lambda seed: run_once(overrides, seed, out_dir / f"seed_{seed}.json"), seeds))
    good = [row["tail_mean"] for row in rows if row.get("finished") and math.isfinite(row["tail_mean"])]
    stats = dict(name=name, overrides=overrides, seeds=seeds, finished=len(good), runs=rows, **(extra or {}))
    if good:
        ordered = sorted(good)
        stats.update(mean=sum(good) / len(good), median=ordered[len(ordered) // 2] if len(ordered) % 2
                     else (ordered[len(ordered) // 2 - 1] + ordered[len(ordered) // 2]) / 2,
                     minimum=ordered[0], maximum=ordered[-1])
    (out_dir / "summary.json").write_text(json.dumps(stats, indent=1))
    return stats


def describe(stats):
    if not stats.get("finished"):
        return f"{stats['name']:26s} no finished runs"
    values = " ".join(f"{row['tail_mean']:.4f}" if row.get("finished") else "FAILED" for row in stats["runs"])
    line = (f"{stats['name']:26s} median {stats['median']:.4f}  mean {stats['mean']:.4f}  "
            f"min {stats['minimum']:.4f}  max {stats['maximum']:.4f}  ({stats['finished']}/{len(stats['runs'])} finished)")
    return line + f"\n{'':26s} per seed: {values}"


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    fixed = sub.add_parser("fixed")
    fixed.add_argument("--name", required=True)
    fixed.add_argument("--base", choices=tuple(ARMS))
    fixed.add_argument("--set", nargs="*", default=[])
    fixed.add_argument("--seeds", default="0-4")
    fixed.add_argument("--jobs", type=int, default=6)
    options = parser.parse_args()

    overrides = {}
    if options.base in ARMS:
        overrides.update(ARMS[options.base]["fixed"])
    for item in options.set:
        key, value = item.split("=", 1)
        overrides[key] = value
    print(describe(run_fixed(options.name, overrides, parse_seeds(options.seeds), options.jobs)), flush=True)


if __name__ == "__main__":
    main()
