#!/usr/bin/env python
"""Noise-probability study for the MLP experiment with heavy-tailed gradient noise (Figure 10).

One cell = (optimizer, clipping rule, probability of injecting the noise at a step).
Optimizers: Adam, SGDM (momentum 0.9). Rules: norm clipping, spectral clipping with a constant threshold.
Everything except noise.prob is the setup of the main experiment (unchanged experiments/mlp/train.py, 30,000 steps).

For each cell:
  1. search     300-trial Bayesian search (Optuna TPE) over the learning rate and the clipping threshold.
                The learning rate is in [1e-4, 1e-1] and the threshold in [0.01, 10]. Both are sampled
                log-uniformly, so that small thresholds are explored as densely as large ones.
                Every trial has its own seed (1000 + trial number). Objective: mean logged train loss over
                the last 5% of the logged points. Diverged runs get the value 10.
  2. selection  The three best trials are re-run on five selection seeds (2000-2004). The configuration with
                the lowest median is kept (failed runs count as 10).
  3. report     That configuration is run on ten fresh seeds (0-9). These ten runs are what is reported.

    python noise_prob_ablation.py list                    # the 20 cells and their numbers
    python noise_prob_ablation.py cell --optimizer adam --rule norm --prob 0.5 --jobs 12
    python noise_prob_ablation.py index 7 --jobs 12       # the same, cell chosen by its number (job array)
    python noise_prob_ablation.py selected --jobs 10      # step 3 only, with the values of selected_hyperparameters.json
    python noise_prob_ablation.py collect                 # table and ablation_summary.json
"""
import argparse
import json
import math
import os
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""   # CPU runs. The training subprocesses inherit this setting.
import mlp_tools as T  # noqa: E402

HERE = Path(__file__).resolve().parent
SELECTED = HERE / "selected_hyperparameters.json"
PROBS = ("0.1", "0.5", "0.75", "0.9", "1.0")
OPTIMIZERS = {
    "adam": {"optimizer.type": "adam", "clipping.enabled": "true"},
    "sgdm": {"optimizer.type": "sgd", "optimizer.momentum": "0.9", "clipping.enabled": "true"},
}
RULES = {
    "norm": dict(fixed={"clipping.type": "norm_clip"}, threshold="clipping.max_norm"),
    "spectral": dict(fixed={"clipping.type": "spectral_clip", "clipping.spectral_clip_mode": "const"},
                     threshold="clipping.threshold"),
}
LR_RANGE, THRESHOLD_RANGE = (1e-4, 1e-1), (0.01, 10.0)
FAILURE_VALUE = 10.0
SEARCH_SEED_BASE = 1000
CELLS = [(optimizer, rule, prob) for prob in PROBS for optimizer in OPTIMIZERS for rule in RULES]


def cell_name(optimizer, rule, prob):
    return f"{optimizer}_{rule}_p{prob}"


def cell_spec(optimizer, rule, prob):
    fixed = {**OPTIMIZERS[optimizer], **RULES[rule]["fixed"], "noise.prob": prob}
    space = {"training.lr": LR_RANGE, RULES[rule]["threshold"]: THRESHOLD_RANGE}
    return fixed, space


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=1))
    temporary.replace(path)


def value_of(result):
    if not result.get("finished") or not math.isfinite(result.get("tail_mean", math.nan)):
        return FAILURE_VALUE
    return result["tail_mean"]


def run_and_keep_summary(overrides, seed, out_json, keep_history):
    """One training run. The per-step history (70 KB) is kept only where it is needed for curves."""
    result = T.run_once(overrides, seed, out_json)
    if not keep_history:
        for path in (Path(out_json), Path(str(out_json) + ".partial")):
            if path.exists():
                path.unlink()
    return result


def search(root, name, fixed, space, trials, jobs):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    out_dir = root / name / "search"
    out_dir.mkdir(parents=True, exist_ok=True)
    distributions = {key: optuna.distributions.FloatDistribution(low, high, log=True) for key, (low, high) in space.items()}
    sampler = optuna.samplers.TPESampler(seed=0, n_startup_trials=30, multivariate=True, constant_liar=True)
    study = optuna.create_study(study_name=name, sampler=sampler, direction="minimize")
    previous = sorted(out_dir.glob("trial_*.result.json"))
    for path in previous:   # resume after an interruption: finished trials are not repeated
        row = json.loads(path.read_text())
        study.add_trial(optuna.trial.create_trial(params=row["params"], distributions=distributions, value=row["value"],
                                                  user_attrs=dict(result=row["result"], file=path.name)))
    # After a resume, file numbers (and seeds) continue after the highest number already on disk.
    offset = (max(json.loads(path.read_text())["number"] for path in previous) + 1 - len(previous)) if previous else 0

    def objective(trial):
        params = {key: trial.suggest_float(key, low, high, log=True) for key, (low, high) in space.items()}
        overrides = {**fixed, **{key: repr(value) for key, value in params.items()}}
        number = trial.number + offset
        result = run_and_keep_summary(overrides, SEARCH_SEED_BASE + number, out_dir / f"trial_{number:04d}.json", keep_history=False)
        value = value_of(result)
        trial.set_user_attr("result", result)
        write_json(out_dir / f"trial_{number:04d}.result.json", dict(number=number, params=params, value=value, result=result))
        return value

    remaining = trials - len(previous)
    if remaining > 0:
        study.optimize(objective, n_trials=remaining, n_jobs=jobs)
    rows = []
    for trial in study.trials:
        if trial.state != optuna.trial.TrialState.COMPLETE:
            continue
        result = trial.user_attrs.get("result", {})
        rows.append(dict(number=trial.number, value=trial.value, params=trial.params, seed=result.get("seed"),
                         finished=result.get("finished"), final_val=result.get("final_val"), seconds=result.get("seconds")))
    return rows


def run_on_seeds(overrides, seeds, out_dir, jobs, keep_history):
    out_dir.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(jobs) as pool:
        return list(pool.map(lambda seed: run_and_keep_summary(overrides, seed, out_dir / f"seed_{seed}.json", keep_history), seeds))


def at_edge(params, space):
    """Names of the parameters whose selected value lies within 10% (in log scale) of an end of its range."""
    flagged = []
    for key, (low, high) in space.items():
        position = (math.log(params[key]) - math.log(low)) / (math.log(high) - math.log(low))
        if position < 0.1 or position > 0.9:
            flagged.append(f"{key} at {'lower' if position < 0.1 else 'upper'} end")
    return flagged


def run_cell(root, optimizer, rule, prob, trials, jobs, top, select_seeds, report_seeds):
    name = cell_name(optimizer, rule, prob)
    fixed, space = cell_spec(optimizer, rule, prob)
    done = root / name / "cell_summary.json"
    if done.exists():
        print(f"{name}: already complete")
        return
    started = time.time()
    rows = search(root, name, fixed, space, trials, jobs)
    good = sorted((row for row in rows if row["value"] < FAILURE_VALUE), key=lambda row: row["value"])
    print(f"{name}: search done, {len(rows)} trials, {len(rows) - len(good)} diverged, {time.time() - started:.0f} s", flush=True)
    if not good:
        write_json(done, dict(cell=name, optimizer=optimizer, rule=rule, noise_prob=float(prob), status="no finished trial",
                              trials=len(rows)))
        return
    candidates = []
    for rank, row in enumerate(good[:top]):
        overrides = {**fixed, **{key: repr(value) for key, value in row["params"].items()}}
        runs = run_on_seeds(overrides, select_seeds, root / name / "selection" / f"candidate_{rank}", jobs, keep_history=False)
        values = [value_of(run) for run in runs]
        candidates.append(dict(rank=rank, trial=row["number"], search_value=row["value"], params=row["params"],
                               selection_values=values, selection_median=statistics.median(values),
                               selection_failures=sum(value >= FAILURE_VALUE for value in values)))
    chosen = min(candidates, key=lambda item: (item["selection_median"], item["rank"]))
    overrides = {**fixed, **{key: repr(value) for key, value in chosen["params"].items()}}
    runs = run_on_seeds(overrides, report_seeds, root / name / "report", jobs, keep_history=True)
    finished = [run for run in runs if value_of(run) < FAILURE_VALUE]
    train = [run["tail_mean"] for run in finished]
    validation = [run["final_val"] for run in finished if run.get("final_val") is not None]
    with_failures = [value_of(run) for run in runs]
    summary = dict(
        cell=name, optimizer=optimizer, rule=rule, noise_prob=float(prob), status="complete",
        fixed=fixed, space={key: list(bounds) for key, bounds in space.items()}, sampling="log-uniform",
        sampler="optuna TPESampler(seed=0, n_startup_trials=30, multivariate=True, constant_liar=True)",
        objective=f"mean logged train/loss over the last {T.TAIL_FRACTION:.0%} of logged points",
        trials=len(rows), diverged_trials=len(rows) - len(good), parallel_workers=jobs,
        search_top10=[dict(number=row["number"], value=row["value"], params=row["params"], seed=row["seed"]) for row in good[:10]],
        candidates=candidates, chosen_rank=chosen["rank"], chosen_trial=chosen["trial"], chosen_params=chosen["params"],
        chosen_at_edge=at_edge(chosen["params"], space),
        report_seeds=list(report_seeds), report_train=[run.get("tail_mean") if value_of(run) < FAILURE_VALUE else None for run in runs],
        report_validation=[run.get("final_val") if value_of(run) < FAILURE_VALUE else None for run in runs],
        report_failures=len(runs) - len(finished),
        train_median=statistics.median(train) if train else None, train_min=min(train) if train else None,
        train_max=max(train) if train else None,
        train_median_failures_as_10=statistics.median(with_failures),
        validation_median=statistics.median(validation) if validation else None,
        mean_seconds_per_run=statistics.mean(row["seconds"] for row in rows if row.get("seconds")),
        wall_seconds=round(time.time() - started, 1))
    write_json(done, summary)
    edge = f"  [{', '.join(summary['chosen_at_edge'])}]" if summary["chosen_at_edge"] else ""
    print(f"{name}: train median {summary['train_median']} (min {summary['train_min']}, max {summary['train_max']}), "
          f"failures {summary['report_failures']}/{len(runs)}, chosen {chosen['params']}{edge}, "
          f"{summary['wall_seconds']:.0f} s", flush=True)


def run_selected(root, optimizer, rule, prob, jobs, report_seeds):
    """Step 3 alone. The configuration recorded in selected_hyperparameters.json is run on the report seeds.
    The summary has the report fields of run_cell. The search fields are set to "no search" (0 trials)."""
    name = cell_name(optimizer, rule, prob)
    fixed, space = cell_spec(optimizer, rule, prob)
    done = root / name / "cell_summary.json"
    if done.exists():
        print(f"{name}: already complete")
        return
    started = time.time()
    record = json.loads(SELECTED.read_text())[name]
    params = {key: float(record["params"][key]) for key in space}
    overrides = {**fixed, **{key: repr(value) for key, value in params.items()}}
    runs = run_on_seeds(overrides, report_seeds, root / name / "report", jobs, keep_history=True)
    finished = [run for run in runs if value_of(run) < FAILURE_VALUE]
    train = [run["tail_mean"] for run in finished]
    validation = [run["final_val"] for run in finished if run.get("final_val") is not None]
    with_failures = [value_of(run) for run in runs]
    summary = dict(
        cell=name, optimizer=optimizer, rule=rule, noise_prob=float(prob), status="complete",
        fixed=fixed, space={key: list(bounds) for key, bounds in space.items()},
        objective=f"mean logged train/loss over the last {T.TAIL_FRACTION:.0%} of logged points",
        trials=0, diverged_trials=0, parallel_workers=jobs,
        chosen_from=SELECTED.name, chosen_params=params, chosen_at_edge=at_edge(params, space),
        report_seeds=list(report_seeds), report_train=[run.get("tail_mean") if value_of(run) < FAILURE_VALUE else None for run in runs],
        report_validation=[run.get("final_val") if value_of(run) < FAILURE_VALUE else None for run in runs],
        report_failures=len(runs) - len(finished),
        train_median=statistics.median(train) if train else None, train_min=min(train) if train else None,
        train_max=max(train) if train else None,
        train_median_failures_as_10=statistics.median(with_failures),
        validation_median=statistics.median(validation) if validation else None,
        mean_seconds_per_run=statistics.mean(run["seconds"] for run in runs),
        wall_seconds=round(time.time() - started, 1))
    write_json(done, summary)
    print(f"{name}: train median {summary['train_median']} (paper runs {record['paper_train_median']}), "
          f"failures {summary['report_failures']}/{len(runs)}, {summary['wall_seconds']:.0f} s", flush=True)


def collect(root):
    table = {}
    for optimizer, rule, prob in CELLS:
        path = root / cell_name(optimizer, rule, prob) / "cell_summary.json"
        if path.exists():
            table[cell_name(optimizer, rule, prob)] = json.loads(path.read_text())
    write_json(root / "ablation_summary.json", table)

    def cell(optimizer, rule, prob):
        item = table.get(cell_name(optimizer, rule, prob))
        if not item or item.get("status") != "complete" or item["train_median"] is None:
            return None
        return item

    for optimizer in OPTIMIZERS:
        print(f"=== {optimizer}: train loss at the end, median over the report seeds [min, max], failed runs")
        print(f"{'prob':>5s}  {'norm clipping':>34s}  {'spectral clipping':>34s}  {'norm/spectral':>13s}")
        for prob in PROBS:
            cells = [cell(optimizer, rule, prob) for rule in RULES]
            texts = [f"{c['train_median']:.4f} [{c['train_min']:.4f}, {c['train_max']:.4f}] f{c['report_failures']}" if c else "-" for c in cells]
            ratio = f"{cells[0]['train_median'] / cells[1]['train_median']:.2f}" if all(cells) else "-"
            print(f"{prob:>5s}  {texts[0]:>34s}  {texts[1]:>34s}  {ratio:>13s}")
        for prob in PROBS:
            for rule in RULES:
                c = cell(optimizer, rule, prob)
                if c:
                    params = ", ".join(f"{key.split('.')[-1]} {value:.4g}" for key, value in c["chosen_params"].items())
                    validation = "-" if c["validation_median"] is None else f"{c['validation_median']:.3f}"
                    print(f"      p={prob} {rule:8s}: {params}, validation median {validation}, "
                          f"diverged search trials {c['diverged_trials']}/{c['trials']}, {', '.join(c['chosen_at_edge']) or 'inside the range'}")
    print(f"cells complete: {sum(1 for item in table.values() if item.get('status') == 'complete')}/{len(CELLS)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="results/noise_prob_ablation")
    sub = parser.add_subparsers(dest="mode", required=True)
    for mode in ("cell", "index"):
        item = sub.add_parser(mode)
        if mode == "cell":
            item.add_argument("--optimizer", choices=tuple(OPTIMIZERS), required=True)
            item.add_argument("--rule", choices=tuple(RULES), required=True)
            item.add_argument("--prob", required=True)
        else:
            item.add_argument("number", type=int)
        item.add_argument("--trials", type=int, default=300)
        item.add_argument("--jobs", type=int, default=6)
        item.add_argument("--top", type=int, default=3)
        item.add_argument("--select-seeds", default="2000-2004")
        item.add_argument("--report-seeds", default="0-9")
    item = sub.add_parser("selected")
    item.add_argument("--jobs", type=int, default=10)
    item.add_argument("--report-seeds", default="0-9")
    sub.add_parser("collect")
    sub.add_parser("list")
    options = parser.parse_args()
    root = (HERE / options.root).resolve()
    if options.mode == "collect":
        collect(root)
    elif options.mode == "list":
        for number, (optimizer, rule, prob) in enumerate(CELLS):
            print(number, cell_name(optimizer, rule, prob))
    elif options.mode == "selected":
        for optimizer, rule, prob in CELLS:
            run_selected(root, optimizer, rule, prob, options.jobs, T.parse_seeds(options.report_seeds))
    else:
        optimizer, rule, prob = CELLS[options.number] if options.mode == "index" else (options.optimizer, options.rule, options.prob)
        run_cell(root, optimizer, rule, prob, options.trials, options.jobs, options.top,
                 T.parse_seeds(options.select_seeds), T.parse_seeds(options.report_seeds))


if __name__ == "__main__":
    main()
