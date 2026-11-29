"""GPT-2 (124M): validation loss at matched tokens and at matched wall-clock time, with a clock that treats both arms alike.

Every run has 2,000 updates and a model snapshot every 100 updates, scored on the whole held-out set by
final_runs/grid_evaluate.py. training.jsonl stores the elapsed time of every update.

Clocks, all per run from training.jsonl (elapsed_seconds is stamped at the end of an update, before its snapshot is written):
  raw      elapsed_seconds as recorded
  nowrite  the interval after every update that wrote a snapshot is replaced by the median update time of the run.
           Everything else, the first update included, is kept
  updates  as nowrite, and the first update (which contains compilation) is replaced by the median update time too
The raw clock contains the writing of model snapshots, which depends on the file system and not on the method.
Snapshot updates = every 100 updates.

Matched tokens = validation loss of the snapshot at update 2000. Matched time = loss of the spectral run at the time the
norm run of the same seed finishes its 2000 updates, linear interpolation in time between snapshots 100 updates apart.
Standard deviations are sample standard deviations (ddof = 1) over seeds 0, 1, 2.

Nothing is trained here. Usage:

    python experiments/gpt2_fineweb/matched_time/compare_matched_time.py --optimizer sgdm \
        --norm-runs runs --spectral-runs timing_runs

--norm-runs holds <optimizer>_norm_seed<seed>, --spectral-runs holds <optimizer>_spectral_seed<seed>.
"""
import argparse
import json
import statistics
from pathlib import Path

import numpy as np

CLOCKS = ("raw", "nowrite", "updates")


def load(folder, optimizer, arm, seed):
    rd = Path(folder) / f"{optimizer}_{arm}_seed{seed}"
    assert (rd / "completed.json").exists() and (rd / "training.jsonl").exists(), rd
    rows = [json.loads(line) for line in open(rd / "training.jsonl")]
    assert len(rows) == 2000 and rows[-1]["step"] == 2000, rd
    grid = json.load(open(rd / "grid_evaluation" / "grid_summary.json"))
    assert grid.get("complete"), rd
    points = grid["points"]
    assert [p["step"] for p in points] == list(range(100, 2001, 100)), rd
    elapsed = np.array([r["elapsed_seconds"] for r in rows])
    assert [r["step"] for r in rows] == list(range(1, 2001)) and np.all(np.diff(elapsed) > 0)
    dt = np.diff(np.concatenate([[0.0], elapsed]))            # dt[k] = duration of update k+1 (index k)
    median = float(np.median(dt))
    writers = set(range(100, 2000, 100))
    nowrite = dt.copy()
    for s in writers:                                         # the write of update s is inside the interval of update s+1
        nowrite[s] = median
    updates = nowrite.copy()
    updates[0] = median
    removed = float(dt.sum() - nowrite.sum())
    clocks = {"raw": elapsed, "nowrite": np.cumsum(nowrite), "updates": np.cumsum(updates)}
    steps = np.array([p["step"] for p in points])
    return dict(clocks=clocks, steps=steps, val=np.array([p["validation_nll"] for p in points]), median=median,
                removed=removed, first=float(dt[0]), run=rd.name)


def at_time(run, clock, budget):
    times = run["clocks"][clock][run["steps"] - 1]
    if budget >= times[-1]:
        return float(run["val"][-1])
    assert budget >= times[0]
    return float(np.interp(budget, times, run["val"]))


def ms(values):
    return f"{statistics.mean(values):.4f} +- {statistics.stdev(values):.4f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--optimizer", choices=("sgdm", "adam", "muon"), required=True)
    parser.add_argument("--norm-runs", type=Path, required=True)
    parser.add_argument("--spectral-runs", type=Path, required=True)
    options = parser.parse_args()
    optimizer = options.optimizer

    norm = [load(options.norm_runs, optimizer, "norm", seed) for seed in range(3)]
    final_norm = [float(n["val"][-1]) for n in norm]
    print(f"== {optimizer}: norm after 2000 updates {ms(final_norm)}  per seed {[round(v, 4) for v in final_norm]}")
    print(f"   norm: median update {statistics.mean(n['median'] for n in norm):.4f} s, first update "
          f"{[round(n['first'], 1) for n in norm]} s, snapshot writing removed {[round(n['removed'], 1) for n in norm]} s, "
          f"total raw {[round(float(n['clocks']['raw'][-1]), 1) for n in norm]} s")
    runs = [load(options.spectral_runs, optimizer, "spectral", seed) for seed in range(3)]
    final = [float(r["val"][-1]) for r in runs]
    wins = sum(f < n for f, n in zip(final, final_norm))
    print(f" - spectral: after 2000 updates {ms(final)} (lower on {wins}/3), median update "
          f"{statistics.mean(r['median'] for r in runs):.4f} s = +{100 * (statistics.mean(r['median'] for r in runs) / statistics.mean(n['median'] for n in norm) - 1):.1f}% "
          f"per update, snapshot writing removed {[round(r['removed'], 1) for r in runs]} s")
    for clock in CLOCKS:
        values = [at_time(r, clock, float(n["clocks"][clock][-1])) for r, n in zip(runs, norm)]
        diffs = [v - f for v, f in zip(values, final_norm)]
        wins = sum(d < 0 for d in diffs)
        print(f"     matched time, clock {clock:8s}: {ms(values)}  per seed {[round(v, 4) for v in values]}  "
              f"minus norm {[round(d, 4) for d in diffs]}  lower on {wins}/3")


if __name__ == "__main__":
    main()
