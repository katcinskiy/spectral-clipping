"""Table of the approximation diagnostic from the matrix_rows.jsonl files of the three runs.

    python experiments/gpt2_fineweb/rank_diagnostic/summarize.py --runs diagnostic

--runs holds seed0, seed1 and seed2 (written by run.py). Every row is one of the 48 attention/MLP weight-gradient
matrices at one of the updates 200, 400, ..., 2000. Three seeds give 1,440 matrix samples.

Reported: how often the first unprocessed singular value (number 65) exceeds the threshold, the largest number of
singular values above the threshold in a sample, and the relative Frobenius error of the actual clipped gradient
against exact clipping with a full SVD in float64. The matrix samples of one run are not independent runs.
"""
import argparse
import json
import statistics
from pathlib import Path


def quantile(values, q):
    a = sorted(values)
    t = (len(a) - 1) * q
    i = int(t)
    return a[i] + (a[min(i + 1, len(a) - 1)] - a[i]) * (t - i)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    options = parser.parse_args()
    steps = list(range(200, 2001, 200))
    rows = []
    for seed in options.seeds:
        t = options.runs / f"seed{seed}"
        c = json.loads((t / "completed.json").read_text())
        assert c["status"] == "completed" and c["seed"] == seed and c["completed_updates"] == 2000
        rs = [json.loads(line) for line in (t / "matrix_rows.jsonl").read_text().splitlines()]
        expected = {(step, f"transformer.h.{layer}.{kind}.weight") for step in steps for layer in range(12)
                    for kind in ("attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj")}
        assert len(rs) == len(expected) and {(r["update"], r["name"]) for r in rs} == expected
        for r in rs:
            assert r["seed"] == seed and r["rank"] == 64 and r["dtype"] == r["post_dtype"] == "torch.float32"
            assert r["finite"] and r["reference_recon_residual"] < 1e-10
            assert r["violation"] == (r["sigma_rank_plus_1"] > r["tau"])
        rows += rs

    errors = [r["rel_error_svd"] for r in rows]
    print(f"matrix samples: {len(rows)} ({len(options.seeds)} seeds x {len(steps)} updates x 48 matrices)")
    print(f"sigma_65 > tau: {sum(r['violation'] for r in rows)} of {len(rows)}")
    print(f"largest number of singular values above tau in a sample: {max(r['excess_count'] for r in rows)}")
    print(f"relative error against exact clipping: median {100 * statistics.median(errors):.3f}%, "
          f"95th percentile {100 * quantile(errors, .95):.3f}%, maximum {100 * max(errors):.3f}%")
    print("update  samples  sigma_65>tau  median error %  95th percentile %  median sigma_65/tau")
    for step in steps:
        rs = [r for r in rows if r["update"] == step]
        es = [r["rel_error_svd"] for r in rs]
        print(f"{step:6d}  {len(rs):7d}  {sum(r['violation'] for r in rs):12d}  {100 * statistics.median(es):14.3f}  "
              f"{100 * quantile(es, .95):17.3f}  {statistics.median(r['sigma_rank_plus_1_over_tau'] for r in rs):19.3f}")


if __name__ == "__main__":
    main()
