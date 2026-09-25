# Quadratic separation

Numerical illustration of Theorem 3.6 (spectral vs norm clipping on a quadratic with heavy-tailed rank-one noise). Reproduces Appendix D.7 and its figure: panel (a) shows $\mathbb{E}f(X_k)-f_*$ against $k$, and panel (b) shows $k(\mathbb{E}f(X_k)-f_*)$ with the predicted limits.

Only numpy and matplotlib are needed; no GPU.

## Protocol

- Objective: $f(X)=\tfrac12\langle X, HX\rangle+\langle B,X\rangle$ with $X\in\mathbb{R}^{3\times3}$ and $B=-HX_*$. $H=Q\,\mathrm{diag}(1,2,4)\,Q^\top$ with the Householder reflection $Q=I-2ww^\top$, $w=(1,2,3)/\sqrt{14}$, so $H$ is dense. $X_*$ is a fixed dense matrix (`X_STAR` in `run.py`) and $X_0=0$.
- Noise: rank one ($r=1$), $a\,uv^\top$ with independent Haar directions $u,v\in S^2$ and Pareto amplitude $a=a_0(1+\mathrm{Pareto}(\kappa))$, where $a_0=1$ and $\kappa=1.5$. The stochastic gradient is $H(X_k-X_*)+a\,uv^\top$.
- Recursion: $X_{k+1}=X_k-\frac{c}{k+k_0}\,\mathrm{clip}(G_k)$ with $k_0=10$.
  - Spectral clipping: exact float64 SVD, every singular value clamped at $\tau=a_0/2$, with $c=t_H/\lambda_{\mathrm{sp}}\approx1.386$.
  - Norm clipping: Frobenius clipping at $b\approx1.240$ with $c=t_H/\lambda_b\approx1.210$. These values minimize the norm-clipping asymptotic constant $\Psi_H(t_H)\,q_b/\lambda_b^2$.
  - $t_H\approx0.801$ and $\Psi_H(t_H)\approx0.354$.
  - All constants are computed in closed form or by bisection in `parameters()`. None are tuned on simulations.
- Predicted limits of $k(\mathbb{E}f(X_k)-f_*)$: 0.265 for spectral clipping and 1.174 for norm clipping, a ratio of 4.43.
- Monte Carlo setup:
  - $10^6$ iterations and 4096 independent trajectories, split into 16 shards of 256 trajectories.
  - Shard $i$ uses `numpy.random.default_rng(240924 + i)`.
  - Common random numbers: both methods receive the same noise matrix at every iteration of every trajectory.
  - The excess loss of every trajectory is stored at $k=0,1,\dots,20$ and at about 300 log-spaced steps from 21 to $10^6$, 320 distinct steps in total.
- Uncertainty: pointwise approximate 95% Monte Carlo intervals for the mean, computed as $1.96\cdot\mathrm{sd}/\sqrt{4096}$.

## Run

Paper setting. From the repo root, run 16 shards in parallel on one machine:

```bash
python experiments/quadratic_separation/run.py --out results/quadratic_separation --processes 16
python experiments/quadratic_separation/plot.py --results results/quadratic_separation
```

Each shard is single-threaded and took about 11-13 minutes on a server CPU core. On 16 cores the full run takes about that long; one process running all 16 shards takes about 3 hours. The shards can also run as a job array, one shard per task:

```bash
#SBATCH --array=0-15
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:45:00
python -u experiments/quadratic_separation/run.py --shard "$SLURM_ARRAY_TASK_ID" --out results/quadratic_separation
```

Quick check. This run uses $10^4$ iterations and 256 trajectories and takes a few seconds per shard:

```bash
python experiments/quadratic_separation/run.py --steps 10000 --trajectories 256 --shards 4 --processes 4 --out results/qs_quick
python experiments/quadratic_separation/plot.py --results results/qs_quick
```

Use `python experiments/quadratic_separation/run.py --check-only` to run only the sanity checks and print the derived constants. The checks cover $H$, $X_*$, both clipping maps, the gradient and the global optimality of $b$.

## Outputs

`run.py` writes one pair of files per shard to `--out`:

- `shard_<i>.npz`: arrays `steps` (320,) and `losses` (2, 256, 320). The first axis is (spectral, norm).
- `shard_<i>.json`: seed, sizes, derived constants, run time and the largest sampled amplitude.

`plot.py` writes the following to `--out` (by default the results directory):

- `qs_trace_quadratic_convergence.{pdf,png}`: panel (a).
- `qs_trace_quadratic_k_times_loss.{pdf,png}`: panel (b), with dashed lines at the predicted limits.
- `curve_statistics.csv`: mean and 95% half-width per method at every stored step.
- `summary.json`: final values, the paired final difference and the first stored step from which spectral clipping has the lower mean.

Expected values in the paper setting at $k=10^6$:

- $k(\mathbb{E}f(X_k)-f_*)$ is $0.264\pm0.004$ for spectral clipping and $1.164\pm0.018$ for norm clipping.
- The ratio is 4.41, against the predicted 4.43.
- Spectral clipping has the lower mean excess loss at every stored step $k\ge3$.
