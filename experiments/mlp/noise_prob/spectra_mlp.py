#!/usr/bin/env python
"""SPECTRA on the MLP experiment with heavy-tailed gradient noise (Figure 10(b)).

Same protocol as noise_prob_ablation.py, whose search, selection and report code is reused unchanged. Only the
command that starts one training run differs (see run_once). 300-trial TPE search over the learning rate
(log-uniform [1e-4, 1e-1]) and the clipping level c (log-uniform [0.01, 10]) with 12 parallel workers. The three best
trials are re-run on selection seeds 2000-2004. The configuration with the lowest median is run on report seeds 0-9.

The optimizer update is post-processed by the SPECTRA class as released by its authors (Newton-Schulz soft operator,
10 iterations). Gradients are not clipped (see train_entry.py).
Base optimizers: SGD with momentum 0.9 ("sgdm") and Adam, as in the main experiment.
Reference cells (same protocol, the gradient is clipped before the optimizer): results/noise_prob_ablation
(norm clipping, our spectral clipping).

    python spectra_mlp.py list
    python spectra_mlp.py index 0 --jobs 12
    python spectra_mlp.py selected --jobs 10      # report runs only, with the values of selected_hyperparameters.json
    python spectra_mlp.py collect
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
import mlp_tools as T             # noqa: E402
import noise_prob_ablation as N   # noqa: E402  (also sets CUDA_VISIBLE_DEVICES="" for the training subprocesses)

ENTRY = HERE / "train_entry.py"
ROOT = HERE / "results" / "spectra"
REFERENCE = HERE / "results" / "noise_prob_ablation"


def run_once(overrides, seed, out_json):
    """mlp_tools.run_once with one change: the run is started through train_entry.py, with torch.compile switched off.
    The Newton-Schulz kernel of SPECTRA is decorated with @torch.compile. Eager execution computes the same thing and
    avoids a compilation in each of the 325 short CPU processes of a cell."""
    out_json = Path(out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="mlp_hydra_"))
    if any(key.startswith("+spectra.") for key in overrides):
        script = str(ENTRY)
    else:
        script = "experiments/mlp/train.py"   # reference rules (norm clipping, our spectral clipping): the unchanged script
    command = ([sys.executable, script]
               + [f"{key}={value}" for key, value in overrides.items()]
               + [f"seed={seed}", f"hydra.run.dir={work}", "hydra.output_subdir=null",
                  "hydra/job_logging=disabled", "hydra/hydra_logging=disabled"])
    env = dict(os.environ, WANDB_STUB_OUT=str(out_json), PYTHONPATH=str(T.STUB), PYTHONDONTWRITEBYTECODE="1",
               TQDM_DISABLE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1",
               TORCH_COMPILE_DISABLE="1", TORCHDYNAMO_DISABLE="1")
    start = time.time()
    process = subprocess.run(command, cwd=T.REPO, env=env, capture_output=True, text=True)
    result = dict(seed=seed, overrides=dict(overrides), returncode=process.returncode,
                  seconds=round(time.time() - start, 1))
    shutil.rmtree(work, ignore_errors=True)
    if process.returncode == 0 and out_json.exists():
        result.update(T.summarize(json.loads(out_json.read_text())))
    else:
        lines = process.stderr.strip().splitlines()
        result.update(finished=False, error=lines[-1] if lines else "no output file")
    return result


T.run_once = run_once   # noise_prob_ablation calls T.run_once(...) for every training run

RULES = {"spectra": dict(fixed={"clipping.enabled": "false"}, threshold="+spectra.clip_c")}
N.RULES.update(RULES)
BASES = ("sgdm", "adam")
CELLS = [(optimizer, rule, prob) for prob in N.PROBS for rule in RULES for optimizer in BASES]   # cells 0-9
LABELS = {"norm": "norm clipping (gradient)", "spectral": "spectral clipping (gradient), ours",
          "spectra": "SPECTRA as released (update)"}


def load(path):
    return json.loads(path.read_text()) if path.exists() else None


def describe(item):
    params = ", ".join(f"{key.split('.')[-1]} {value:.4g}" for key, value in item["chosen_params"].items())
    validation = "-" if item["validation_median"] is None else f"{item['validation_median']:.3f}"
    edge = ", ".join(item["chosen_at_edge"]) or "inside the range"
    if item["train_median"] is None:
        return f"all report runs failed ({item['report_failures']}), {params}"
    return (f"train {item['train_median']:.4f} [{item['train_min']:.4f}, {item['train_max']:.4f}]  held-out {validation}  "
            f"failed {item['report_failures']}/10  | {params} ({edge}), diverged search trials "
            f"{item['diverged_trials']}/{item['trials']}, {item['mean_seconds_per_run']:.0f} s per run")


def progress(name):
    rows = [json.loads(path.read_text()) for path in sorted((ROOT / name / "search").glob("trial_*.result.json"))]
    if not rows:
        return "not started"
    good = sorted((row for row in rows if row["value"] < N.FAILURE_VALUE), key=lambda row: row["value"])
    best = " | ".join(f"{row['value']:.4f} ({', '.join(f'{k.split(chr(46))[-1]} {v:.3g}' for k, v in row['params'].items())})"
                      for row in good[:3])
    return f"search {len(rows)}/300, {len(rows) - len(good)} diverged, best so far: {best or '-'}"


def collect():
    table = {}
    for prob in N.PROBS:
        lines = []
        for optimizer in BASES:
            for rule in ("norm", "spectral"):
                item = load(REFERENCE / N.cell_name(optimizer, rule, prob) / "cell_summary.json")
                if item and item.get("status") == "complete":
                    lines.append(f"  {optimizer:4s} {LABELS[rule]:38s} {describe(item)}")
            for rule in RULES:
                name = N.cell_name(optimizer, rule, prob)
                item = load(ROOT / name / "cell_summary.json")
                if item and item.get("status") == "complete":
                    table[name] = item
                    lines.append(f"  {optimizer:4s} {LABELS[rule]:38s} {describe(item)}")
                elif item:
                    lines.append(f"  {optimizer:4s} {LABELS[rule]:38s} {item.get('status')}")
                elif (ROOT / name).exists():
                    lines.append(f"  {optimizer:4s} {LABELS[rule]:38s} {progress(name)}")
        if any("SPECTRA" in line for line in lines if "not started" not in line):
            print(f"=== noise probability {prob}: train loss at the end, median over report seeds 0-9 [min, max]")
            print("\n".join(lines))
    N.write_json(ROOT / "summary.json", table)
    print(f"cells complete: {len(table)}/{len(CELLS)}")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    index = sub.add_parser("index")
    index.add_argument("number", type=int)
    index.add_argument("--jobs", type=int, default=12)
    index.add_argument("--trials", type=int, default=300)
    selected = sub.add_parser("selected")
    selected.add_argument("--jobs", type=int, default=10)
    sub.add_parser("collect")
    sub.add_parser("list")
    options = parser.parse_args()
    if options.mode == "list":
        for number, cell in enumerate(CELLS):
            print(number, N.cell_name(*cell))
    elif options.mode == "collect":
        collect()
    elif options.mode == "selected":
        for optimizer, rule, prob in CELLS:
            N.run_selected(ROOT, optimizer, rule, prob, options.jobs, T.parse_seeds("0-9"))
    else:
        optimizer, rule, prob = CELLS[options.number]
        N.run_cell(ROOT, optimizer, rule, prob, options.trials, options.jobs, 3,
                   T.parse_seeds("2000-2004"), T.parse_seeds("0-9"))


if __name__ == "__main__":
    main()
