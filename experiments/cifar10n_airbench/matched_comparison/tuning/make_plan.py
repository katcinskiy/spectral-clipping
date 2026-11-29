"""Generate the random-search plan of the matched comparison.

    python matched_comparison/tuning/make_plan.py     # plans/matched_comparison.json

200 configurations are drawn with seed 20261110. Each configuration is six independent uniform
numbers. The first five give the optimizer values, which are shared by all methods. The sixth is
a quantile that is mapped log-uniformly onto the threshold range of each method. SPECTRA uses the
range and therefore the thresholds of spectral clipping. The plan is fully determined by the seed.
"""

import argparse
import json
import math
import random
from pathlib import Path

METHODS = ("global_norm", "layerwise_norm", "spectral", "spectra")
DESIGN_SEED = 20261110
NUM_CONFIGS = 200
TUNE_LABELS = "aggre"
TUNE_SEEDS = (1101, 1102, 1103)
FINAL_LABELS = ("aggre", "rand1", "worst")
FINAL_SEEDS = (1201, 1202, 1203)
THRESHOLD_RANGE = {  # log-uniform
    "global_norm": (.01, 20.),
    "layerwise_norm": (.01, 20.),
    "spectral": (.001, 5.),
    "spectra": (.001, 5.),
}


def logdraw(q, low, high):
    return math.exp(math.log(low) + q * math.log(high / low))


def make_candidates():
    rng = random.Random(DESIGN_SEED)
    candidates = {method: [] for method in METHODS}
    for cid in range(NUM_CONFIGS):
        u = [rng.random() for _ in range(6)]
        opt = dict(filter_lr=logdraw(u[0], 5e-4, .3),
                   head_lr=logdraw(u[1], .05, 1.5),
                   bias_lr=logdraw(u[2], .005, .2),
                   filter_momentum=.5 + .48 * u[3],
                   sgd_head_momentum=.5 + .48 * u[4])
        for method in METHODS:
            lo, hi = THRESHOLD_RANGE[method]
            candidates[method].append(dict(candidate_id=cid, optimizer=dict(opt),
                threshold=logdraw(u[5], lo, hi), threshold_quantile=u[5]))
    return candidates


def make_plan():
    return dict(
        design_seed=DESIGN_SEED,
        num_configs=NUM_CONFIGS,
        methods=list(METHODS),
        tune_labels=TUNE_LABELS,
        tune_seeds=list(TUNE_SEEDS),
        final_labels=list(FINAL_LABELS),
        final_seeds=list(FINAL_SEEDS),
        candidates=make_candidates(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="plans/matched_comparison.json")
    args = parser.parse_args()

    plan = make_plan()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(plan, indent=2) + "\n")
    runs = NUM_CONFIGS * len(TUNE_SEEDS) * len(METHODS)
    print(f"Wrote {NUM_CONFIGS} configurations for each of {len(METHODS)} methods ({runs} tuning trainings) to {out}")


if __name__ == "__main__":
    main()
