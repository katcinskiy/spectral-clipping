"""The two clippers of clipping_fast.py: same clipping, less time?

Compares FastSpectralClipperConstVectorNorm (biases and LayerNorm weights clipped as g * min(1, tau/||g||)) with
FastSpectralClipperConst (every parameter through the randomized SVD. A vector is an n x 1 matrix, so its rank-1
SVD is exact) on GPT-2 124M, the model of the GPT-2 runs.

Checks, for real gradients (one forward/backward on random tokens, bf16 autocast) and random gradients, fp32 and bf16:
1. Vectors: new vs original, and both vs the exact g * min(1, tau/||g||) computed in float64.
2. Matrices: the new clipper vs the original restricted to the matrices, from the same RNG seed. Must be bitwise
   equal: the matrix code is the same. In the full original call the vector SVDs also draw random numbers, so
   there the matrices get other random test matrices. That difference is compared with a change of seed.

Timing: same model, random 1e-3 gradients, 8 warm-up and 40 timed calls, torch.cuda.synchronize() around each call.

    python experiments/gpt2_fineweb/matched_time/check_clippers.py --output check_clippers.json
"""
import argparse
import copy
import json
import statistics
import sys
import time
from pathlib import Path

import torch
from transformers import GPT2Config, GPT2LMHeadModel

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from clipping_fast import FastSpectralClipperConst, FastSpectralClipperConstVectorNorm  # noqa: E402

TAU = 0.007387282796138144          # threshold of the Adam runs
CONFIGS = [(64, 10, 2), (32, 10, 1), (8, 5, 1)]   # rank, p, power iterations: SGDM/Adam runs, rank-32 test, Muon runs
REPEATS, WARMUP = 40, 8

orig = FastSpectralClipperConst
new = FastSpectralClipperConstVectorNorm


def clipper(cls, model, cfg, only=None):
    rank, p, n_iter = cfg
    c = cls(model, threshold=TAU, r_max=rank, randomized_p=p, randomized_n_iter=n_iter)
    if only is not None:
        c.param_names = {n for n in c.param_names if n in only}
    return c


def clipped(cls, model, grads, cfg, seed, only=None):
    c = clipper(cls, model, cfg, only)
    for n, p in model.named_parameters():
        p.grad = grads[n].clone()
    torch.manual_seed(seed)
    c.clip(model)
    return {n: p.grad.detach().clone() for n, p in model.named_parameters()}


def rel(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-300)).item()


def check(model, grads, cfg, vectors, matrices):
    out = {}
    o_full = clipped(orig, model, grads, cfg, seed=0)
    n_full = clipped(new, model, grads, cfg, seed=0)
    # vectors
    norms = {n: grads[n].double().norm().item() for n in vectors}
    exact = {n: grads[n].double() * min(1.0, TAU / norms[n]) if norms[n] > 0 else grads[n].double() for n in vectors}
    clip_v = [n for n in vectors if norms[n] > TAU]
    keep_v = [n for n in vectors if norms[n] <= TAU]
    out["vectors"] = dict(
        count=len(vectors), clipped=len(clip_v), not_clipped=len(keep_v),
        max_rel_new_vs_original=max(rel(n_full[n], o_full[n]) for n in vectors),
        max_rel_new_vs_exact=max(rel(n_full[n], exact[n]) for n in vectors),
        max_rel_original_vs_exact=max(rel(o_full[n], exact[n]) for n in vectors),
        not_clipped_bitwise_equal=all(torch.equal(n_full[n], o_full[n]) for n in keep_v),
        max_abs_norm_after_minus_tau_new=max((n_full[n].double().norm().item() - TAU) for n in clip_v) if clip_v else None,
        has_nan=any(not torch.isfinite(n_full[n]).all() for n in vectors),
    )
    # matrices: unchanged code path, compared from the same seed
    o_mat = clipped(orig, model, grads, cfg, seed=0, only=set(matrices))
    o_full_seed1 = clipped(orig, model, grads, cfg, seed=1)
    out["matrices"] = dict(
        count=len(matrices),
        bitwise_equal_to_original_same_seed=all(torch.equal(n_full[n], o_mat[n]) for n in matrices),
        max_rel_new_vs_original_full_call=max(rel(n_full[n], o_full[n]) for n in matrices),
        max_rel_original_seed0_vs_seed1=max(rel(o_full_seed1[n], o_full[n]) for n in matrices),
    )
    return out


def timed(c, model, grads):
    times = []
    for i in range(WARMUP + REPEATS):
        for n, p in model.named_parameters():
            p.grad = grads[n].clone()
        torch.cuda.synchronize()
        start = time.perf_counter()
        c.clip(model)
        torch.cuda.synchronize()
        if i >= WARMUP:
            times.append(time.perf_counter() - start)
    return dict(median=statistics.median(times), minimum=min(times), maximum=max(times))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=Path("check_clippers.json"))
    options = parser.parse_args()

    torch.manual_seed(0)
    device = torch.device("cuda")
    model = GPT2LMHeadModel(GPT2Config()).to(device)
    params = dict(model.named_parameters())
    names = clipper(orig, model, CONFIGS[0]).param_names
    vectors = sorted(n for n in names if min(params[n].reshape(params[n].shape[0], -1).shape) == 1)
    matrices = sorted(n for n in names if n not in vectors)
    print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__, f"| clipped tensors: {len(matrices)} matrices, {len(vectors)} vectors", flush=True)

    # gradient sets
    model.train()
    x = torch.randint(0, model.config.vocab_size, (8, 1024), device=device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        model(input_ids=x, labels=x).loss.backward()
    real = {n: p.grad.detach().clone() for n, p in params.items()}
    model.zero_grad(set_to_none=True)
    g = torch.Generator(device=device).manual_seed(1)
    rand = {n: torch.randn(p.shape, device=device, generator=g) * 1e-3 for n, p in params.items()}
    mixed = {}
    for i, (n, p) in enumerate(params.items()):
        scale = 10 ** (-5 + 3 * torch.rand((), device=device, generator=g).item())   # 1e-5 .. 1e-2
        mixed[n] = torch.randn(p.shape, device=device, generator=g) * scale
    mixed[vectors[0]] = torch.zeros_like(mixed[vectors[0]])
    sets = {"real_fp32": real, "random_1e-3_fp32": rand, "random_mixed_scales_with_zero_fp32": mixed,
            "real_bf16": {n: t.bfloat16() for n, t in real.items()},
            "random_mixed_scales_with_zero_bf16": {n: t.bfloat16() for n, t in mixed.items()}}

    model_bf16 = copy.deepcopy(model).bfloat16()   # a bf16 .grad needs a bf16 parameter

    report = dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, tau=TAU, vectors=vectors, matrices=matrices, checks={}, timing=[])
    for set_name, grads in sets.items():
        for cfg in CONFIGS:
            r = check(model_bf16 if set_name.endswith("bf16") else model, grads, cfg, vectors, matrices)
            report["checks"][f"{set_name} rank{cfg[0]} p{cfg[1]} it{cfg[2]}"] = r
            v, m = r["vectors"], r["matrices"]
            print(f"[check] {set_name:38s} rank {cfg[0]:2d} p {cfg[1]:2d} it {cfg[2]}: vectors {v['clipped']:3d} clipped / {v['not_clipped']:3d} not,"
                  f" new vs original {v['max_rel_new_vs_original']:.1e}, new vs exact {v['max_rel_new_vs_exact']:.1e}, original vs exact {v['max_rel_original_vs_exact']:.1e},"
                  f" unclipped bitwise {v['not_clipped_bitwise_equal']}, nan {v['has_nan']} | matrices bitwise (same seed) {m['bitwise_equal_to_original_same_seed']},"
                  f" vs full original call {m['max_rel_new_vs_original_full_call']:.1e}, original seed 0 vs 1 {m['max_rel_original_seed0_vs_seed1']:.1e}", flush=True)

    for cfg in CONFIGS:
        row = dict(rank=cfg[0], p=cfg[1], n_iter=cfg[2])
        row["original_all"] = timed(clipper(orig, model, cfg), model, rand)
        row["original_vectors"] = timed(clipper(orig, model, cfg, set(vectors)), model, rand)
        row["new_all"] = timed(clipper(new, model, cfg), model, rand)
        row["new_vectors"] = timed(clipper(new, model, cfg, set(vectors)), model, rand)
        report["timing"].append(row)
        ms = {k: row[k]["median"] * 1000 for k in ("original_all", "original_vectors", "new_all", "new_vectors")}
        print(f"[time] rank {cfg[0]:2d} p {cfg[1]:2d} it {cfg[2]}: original {ms['original_all']:6.1f} ms (vectors {ms['original_vectors']:5.1f})"
              f" -> new {ms['new_all']:6.1f} ms (vectors {ms['new_vectors']:5.1f})", flush=True)

    options.output.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
