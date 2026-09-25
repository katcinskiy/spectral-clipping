"""Quadratic separation: spectral vs norm clipping on a dense 3x3 quadratic with rank-one Pareto noise.

Monte Carlo over independent trajectories. Both methods see the same noise matrix at every
iteration of every trajectory (common random numbers). Clipping uses an exact full SVD in float64.
"""

import argparse
import json
import os
import platform
import time
from multiprocessing import Pool
from pathlib import Path

# One BLAS thread per process, as in the original runs.
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402

# Problem (paper setting): H = Q diag(1, 2, 4) Q^T with Q = I - 2 w w^T, w = (1, 2, 3) / sqrt(14).
DIM = 3
H_EIGENVALUES = [1.0, 2.0, 4.0]
HOUSEHOLDER_VECTOR = [1.0, 2.0, 3.0]
X_STAR = np.array([[1.0, -1.0, 0.5], [0.5, 1.0, -0.5], [-1.0, 0.5, 1.0]]) / 3.0
A0 = 1.0                  # noise scale: amplitude a = a0 * (1 + Pareto(kappa))
KAPPA = 1.5               # tail index
SPECTRAL_THRESHOLD = 0.5  # tau = a0 / 2
K0 = 10.0                 # step size c / (k + k0)


def root_bisect(function, low, high):
    assert function(low) < 0 < function(high)
    for _ in range(100):
        middle = (low + high) / 2
        if function(middle) < 0:
            low = middle
        else:
            high = middle
    return (low + high) / 2


def norm_coefficients(b, a0, kappa, d):
    """Mean slope lambda_b and clipped noise moment q_b of norm clipping at threshold b."""
    ratio = b / a0
    gamma = (1 - 1 / d**2) * kappa / (kappa + 1)
    if ratio <= 1:
        return gamma * ratio, b**2
    delta = 1 - gamma
    return (1 - delta * ratio**(-kappa),
            a0**2 * (2 * ratio**(2 - kappa) - kappa) / (2 - kappa))


def parameters(h_eigenvalues=H_EIGENVALUES, d=DIM, a0=A0, kappa=KAPPA, tau=SPECTRAL_THRESHOLD):
    """Step-size constants c, thresholds and predicted limits of k * (E f(X_k) - f_*).

    Spectral: tau fixed, c = t_H / lambda_sp. Norm: b and c = t_H / lambda_b minimize the
    asymptotic constant Psi_H(t_H) * q_b / lambda_b^2.
    """
    h = np.array(h_eigenvalues)
    lower = 1 / (2 * h.min())
    derivative = lambda t: np.mean(h * t * (h * t - 1) / (2 * t * h - 1)**2)
    upper = 2 / h.min()
    while derivative(upper) <= 0:
        upper *= 2
    t = root_bisect(derivative, lower * (1 + 1e-10), upper)
    psi = t**2 / (2 * d) * np.sum(h / (2 * t * h - 1))

    delta = (1 + kappa / d**2) / (kappa + 1)
    equation = lambda r: (2 - kappa) * r**2 - (kappa + 2) * delta * r**(2 - kappa) + kappa**2 * delta
    upper = 2.0
    while equation(upper) <= 0:
        upper *= 2
    b = a0 * root_bisect(equation, 1.0, upper)

    assert 0 < tau < a0
    lambda_sp = (d - 1)**2 / d**2 + 2 * (d - 1) / d**2 * tau * kappa / ((kappa + 1) * a0)
    lambda_norm, q_norm = norm_coefficients(b, a0, kappa, d)
    return {
        "t_H": float(t), "psi_H": float(psi),
        "spectral": {"threshold": tau, "lambda": lambda_sp, "q0": tau**2,
                     "c": t / lambda_sp, "asymptotic_constant": psi * tau**2 / lambda_sp**2},
        "norm": {"threshold": b, "lambda": lambda_norm, "q0": q_norm,
                 "c": t / lambda_norm, "asymptotic_constant": psi * q_norm / lambda_norm**2},
    }


def problem():
    w = np.array(HOUSEHOLDER_VECTOR)
    w /= np.linalg.norm(w)
    q = np.eye(DIM) - 2 * np.outer(w, w)
    h = (q * np.array(H_EIGENVALUES)[None, :]) @ q.T
    return h, X_STAR, -h @ X_STAR


def spectral_clip(g, threshold):
    u, s, vh = np.linalg.svd(g, full_matrices=False)
    return (u * np.minimum(s, threshold)[..., None, :]) @ vh


def norm_clip(g, threshold):
    norm = np.linalg.norm(g, axis=(-2, -1), keepdims=True)
    return g * np.minimum(1.0, threshold / np.maximum(norm, np.finfo(float).tiny))


def excess_loss(x, h, x_star):
    error = x - x_star
    return 0.5 * np.sum(error * (h @ error), axis=(-2, -1))


def check(params):
    """Cheap sanity checks of the problem, the clipping maps and the derived constants."""
    h, x_star, b = problem()
    np.testing.assert_allclose(np.linalg.eigvalsh(h), H_EIGENVALUES, atol=1e-14)
    np.testing.assert_allclose(h @ x_star + b, 0, atol=1e-14)
    assert np.count_nonzero(h - np.diag(np.diag(h))) == 6  # H is dense
    g = np.array([[3.0, 0, 0], [0, 1.0, 0], [0, 0, 0.1]])
    np.testing.assert_allclose(spectral_clip(g, 0.5), np.diag([0.5, 0.5, 0.1]), atol=1e-14)
    np.testing.assert_allclose(norm_clip(g, 0.5), g * 0.5 / np.linalg.norm(g), atol=1e-14)
    np.testing.assert_allclose(spectral_clip(np.zeros((3, 3)), 0.5), 0)
    np.testing.assert_allclose(norm_clip(np.zeros((3, 3)), 0.5), 0)
    rng = np.random.default_rng(719)
    y = rng.normal(size=(16, 3, 3))
    clipped = spectral_clip(y, 0.5)
    assert np.max(np.linalg.svd(clipped, compute_uv=False)) <= 0.5 + 1e-13
    assert np.max(np.linalg.norm(norm_clip(y, 0.5), axis=(1, 2))) <= 0.5 + 1e-13
    np.testing.assert_allclose(spectral_clip(clipped, 0.5), clipped, atol=1e-13)
    # f(X) = 0.5 <X, H X> + <B, X>: gradient and excess-loss identity
    direction = rng.normal(size=(3, 3))
    x = y[0]
    objective = lambda z: 0.5 * np.sum(z * (h @ z)) + np.sum(b * z)
    finite_diff = (objective(x + 1e-5 * direction) - objective(x - 1e-5 * direction)) / 2e-5
    np.testing.assert_allclose(finite_diff, np.sum((h @ x + b) * direction), rtol=1e-9)
    np.testing.assert_allclose(objective(x) - objective(x_star), excess_loss(x, h, x_star), atol=1e-13)
    # the norm threshold is the global minimizer of q_b / lambda_b^2
    best = params["norm"]["q0"] / params["norm"]["lambda"]**2
    for threshold in np.geomspace(0.01, 100, 1001):
        lam, q0 = norm_coefficients(threshold, A0, KAPPA, DIM)
        assert q0 / lam**2 >= best - 1e-12
    # isotropic H recovers t_H = 1, Psi_H = 1/2
    iso = parameters(h_eigenvalues=[1.0] * DIM)
    np.testing.assert_allclose([iso["t_H"], iso["psi_H"]], [1, 0.5], atol=1e-13)


def recorded_steps(steps):
    return np.unique(np.concatenate(([0], np.arange(1, 21), np.rint(np.geomspace(21, steps, 300)).astype(int))))


def run_shard(params, seed, n, steps, shard=0, log_every=5000):
    """Simulate n trajectories for both methods; return excess losses (2, n, len(points))."""
    d = DIM
    rng = np.random.default_rng(seed)
    h, x_star, b = problem()
    x = np.zeros((2, n, d, d), dtype=np.float64)  # x[0]: spectral, x[1]: norm; X_0 = 0
    points = recorded_steps(steps)
    losses = np.empty((2, n, len(points)), dtype=np.float64)
    losses[:, :, 0] = excess_loss(x, h, x_star)
    point_index = 1
    max_amplitude = 0.0
    start = time.monotonic()
    for k in range(steps):
        # rank-one noise a * u v^T with Haar directions u, v and Pareto amplitude a
        u, v = rng.normal(size=(2, n, d))
        u /= np.linalg.norm(u, axis=-1, keepdims=True)
        v /= np.linalg.norm(v, axis=-1, keepdims=True)
        a = A0 * (1 + rng.pareto(KAPPA, size=n))
        max_amplitude = max(max_amplitude, float(a.max()))
        noise = a[:, None, None] * u[:, :, None] * v[:, None, :]
        g = h @ (x - x_star) + noise
        x[0] -= params["spectral"]["c"] / (k + K0) * spectral_clip(g[0], params["spectral"]["threshold"])
        x[1] -= params["norm"]["c"] / (k + K0) * norm_clip(g[1], params["norm"]["threshold"])
        if k + 1 == points[point_index]:
            values = excess_loss(x, h, x_star)
            assert np.isfinite(values).all() and (values >= 0).all(), f"Nonfinite result at step {k + 1}"
            losses[:, :, point_index] = values
            point_index += 1
        if (k + 1) % log_every == 0:
            print(f"shard {shard}: step {k + 1}/{steps}, {time.monotonic() - start:.0f}s", flush=True)
    assert point_index == len(points)
    details = {"elapsed_seconds": time.monotonic() - start, "largest_sampled_amplitude": max_amplitude,
               "H": h.tolist(), "X_star": x_star.tolist(), "B": b.tolist()}
    return points, losses, details


def run_and_save(job):
    shard, args, params = job
    n = args.trajectories // args.shards
    seed = args.seed + shard
    points, losses, details = run_shard(params, seed, n, args.steps, shard, args.log_every)
    np.savez_compressed(args.out / f"shard_{shard}.npz", steps=points, losses=losses)
    record = {"shard": shard, "seed": seed, "trajectories": n, "steps": args.steps,
              "methods": ["spectral", "norm"], "parameters": params,
              "numpy": np.__version__, "python": platform.python_version(), **details}
    (args.out / f"shard_{shard}.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"shard {shard} done in {details['elapsed_seconds']:.0f}s", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--trajectories", type=int, default=4096, help="total number of trajectories")
    p.add_argument("--steps", type=int, default=1_000_000, help="number of iterations")
    p.add_argument("--shards", type=int, default=16, help="independent random streams")
    p.add_argument("--shard", type=int, default=None, help="run only this shard (e.g. a Slurm array index)")
    p.add_argument("--processes", type=int, default=1, help="shards run in parallel on this machine")
    p.add_argument("--seed", type=int, default=240924, help="shard i uses seed + i")
    p.add_argument("--log-every", type=int, default=5000)
    p.add_argument("--out", type=Path, default=Path("results/quadratic_separation"))
    p.add_argument("--check-only", action="store_true", help="run the sanity checks and print the constants")
    args = p.parse_args()
    assert args.trajectories % args.shards == 0, "--trajectories must be divisible by --shards"
    assert args.steps >= 21

    params = parameters()
    check(params)
    print(json.dumps(params, indent=2), flush=True)
    if args.check_only:
        return

    args.out.mkdir(parents=True, exist_ok=True)
    shards = range(args.shards) if args.shard is None else [args.shard]
    assert all(0 <= s < args.shards for s in shards)
    jobs = [(s, args, params) for s in shards]
    if args.processes > 1:
        with Pool(args.processes) as pool:
            list(pool.imap_unordered(run_and_save, jobs))
    else:
        for job in jobs:
            run_and_save(job)


if __name__ == "__main__":
    main()
