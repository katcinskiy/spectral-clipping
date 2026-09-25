"""Generate a random-search plan from the `search` blocks of the method configs.

    python tuning/make_plan.py main     # 200 configurations for each of no_clip, norm_clip, spectral_const
    python tuning/make_plan.py lr_ext   # 200 more no_clip configurations with a lower filter_lr range

At every index the methods share the same optimizer draws, and the norm and spectral thresholds
share one quantile q ~ U(0, 1), mapped log-uniformly onto their own ranges. The plan is fully
determined by the search seed.
"""

import argparse
import json
import math
import random
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parents[1]
METHODS = {"no_clip": "sgdm_no_clip", "norm_clip": "sgdm_norm_clip", "spectral_const": "sgdm_spectral_const_clip"}
SEARCH_SEEDS = {"main": 20260921, "lr_ext": 20260924}
NUM_CONFIGS = 200
TUNE_LABELS = "aggre"
TUNE_SEEDS = [1101, 1102, 1103]
FINAL_LABELS = ["aggre", "rand1", "worst"]
FINAL_SEEDS = [2101, 2102, 2103, 2104, 2105]
SHARED = "log_uniform_shared"


def flatten(tree, prefix=""):
    flat = {}
    for key, value in tree.items():
        if "distribution" in value:
            flat[prefix + key] = value
        else:
            flat.update(flatten(value, prefix + key + "."))
    return flat


def load_spaces(search):
    from omegaconf import OmegaConf

    spaces = {}
    for method, config_name in METHODS.items():
        cfg = OmegaConf.to_container(OmegaConf.load(EXP_DIR / "configs" / f"{config_name}.yaml"))
        if search in cfg.get("search", {}):
            spaces[method] = flatten(cfg["search"][search])
    if not spaces:
        raise ValueError(f"No method config defines search.{search}")
    return spaces


def draw(rng, spec):
    lo, hi = float(spec["min"]), float(spec["max"])
    if spec["distribution"] == "log_uniform":
        return math.exp(rng.uniform(math.log(lo), math.log(hi)))
    if spec["distribution"] == "uniform":
        return rng.uniform(lo, hi)
    raise ValueError(f"Unknown distribution {spec['distribution']!r}")


def sample(spaces, seed, num_configs):
    """Returns [{method, config_name, index, overrides}] for every index and method."""
    def optimizer_space(space):
        return [(k, s) for k, s in space.items() if s["distribution"] != SHARED]

    shared = optimizer_space(next(iter(spaces.values())))
    for method, space in spaces.items():
        if optimizer_space(space) != shared:
            raise ValueError(f"{method}: the non-threshold search space must be the same for all methods")
    has_threshold = any(s["distribution"] == SHARED for space in spaces.values() for s in space.values())

    rng = random.Random(seed)
    configs = []
    for index in range(num_configs):
        values = {key: draw(rng, spec) for key, spec in shared}
        q = rng.random() if has_threshold else None
        for method, space in spaces.items():
            overrides = dict(values)
            for key, spec in space.items():
                if spec["distribution"] == SHARED:
                    lo, hi = float(spec["min"]), float(spec["max"])
                    overrides[key] = math.exp(math.log(lo) + q * math.log(hi / lo))
            configs.append({"method": method, "config_name": METHODS[method], "index": index, "overrides": overrides})
    return configs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("search", choices=sorted(SEARCH_SEEDS))
    parser.add_argument("--out", default=None, help="default: plans/<search>.json")
    args = parser.parse_args()

    spaces = load_spaces(args.search)
    plan = {
        "search": args.search,
        "search_seed": SEARCH_SEEDS[args.search],
        "num_configs": NUM_CONFIGS,
        "methods": list(spaces),
        "tune_labels": TUNE_LABELS,
        "tune_seeds": TUNE_SEEDS,
        "final_labels": FINAL_LABELS,
        "final_seeds": FINAL_SEEDS,
        "configs": sample(spaces, SEARCH_SEEDS[args.search], NUM_CONFIGS),
    }
    out = Path(args.out or f"plans/{args.search}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(plan, indent=2) + "\n")
    print(f"Wrote {len(plan['configs'])} configurations "
          f"({len(plan['configs']) * len(TUNE_SEEDS)} tuning trainings) to {out}")


if __name__ == "__main__":
    main()
