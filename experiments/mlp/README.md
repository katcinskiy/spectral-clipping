# MLP with heavy-tailed gradient noise

This folder reproduces the synthetic MLP regression experiment of the paper:

- Figure 2(b): training loss of SGDM and Adam with norm clipping and spectral clipping. This includes the curve of Adam with spectral clipping.
- Figure 10(a): final training loss against the probability of noise injection, norm clipping against spectral clipping.
- Figure 10(b): the same comparison between spectral clipping and SPECTRA.

`train.py`, `noise.py` and `configs/` are the main experiment. The folder [`noise_prob/`](noise_prob/) holds the code for Figure 10 and an offline driver that runs `train.py` on several seeds without a wandb account.

## The task

- **Data.** 10,000 samples with inputs x ~ N(0, I) in dimension 100 and target y = x1 · x2 · x3. 80% are used for training and 20% for validation.
- **Model.** An MLP with three hidden layers of width 100, ReLU activations and no biases. It has four weight matrices.
- **Training.** MSE loss, batch size 32, 30,000 steps. The optimizer is SGD with momentum 0.9 (SGDM) or Adam.
- **Noise.** At every step, with probability `noise.prob` (0.1 in the main experiment), a rank-one matrix s · u vᵀ is added to the gradient of every weight matrix. The amplitude s is two-sided Pareto with scale 5 and shape 1.1. u and v are random unit vectors. See `noise.py`.
- **Clipping.** The gradient is clipped after the noise is added and before the optimizer step. Norm clipping uses the global L2 norm of all gradients. Spectral clipping clamps the singular values of each gradient matrix with the clippers of the root [`clipping.py`](../../clipping.py) (constant, EMA or quantile threshold).
- **Logging.** `train/loss` is the mean training loss since the previous log. It is logged at each of the first 20 steps and then every 25 steps, 1,220 points in total. `validation/loss` is logged every 250 steps.

## Requirements

`torch`, `numpy`, `hydra-core`, `omegaconf`, `tqdm` and `wandb` for `train.py`. The scripts in `noise_prob/` also need `optuna` (search) and `matplotlib` (figure). They do not need `wandb`. The runs of Figure 10 used Python 3.12, PyTorch 2.11, Optuna 4.8.0 and hydra-core 1.3.2.

## Main experiment (Figure 2(b))

Every method is tuned with a Bayesian wandb sweep that minimizes `train/loss`. The sweep files are in `configs/`:

| file | method | tuned values | runs |
|---|---|---|---|
| `sweep_sgdm_norm_clip.yaml` | SGDM, norm clipping | `training.lr`, `clipping.max_norm` | 300 |
| `sweep_sgdm_spectral_const.yaml` | SGDM, spectral clipping, constant threshold | `training.lr`, `clipping.threshold` | 300 |
| `sweep_sgdm_spectral_ema.yaml` | SGDM, spectral clipping, EMA threshold | `training.lr` | 100 |
| `sweep_sgdm_spectral_quantile.yaml` | SGDM, spectral clipping, quantile threshold | `training.lr`, `clipping.quantile_q` | 100 |
| `sweep_adam_no_clip.yaml` | Adam, no clipping | `training.lr` | 100 |
| `sweep_adam_norm_clip.yaml` | Adam, norm clipping | `training.lr`, `clipping.max_norm` | 300 |
| `sweep_adam_spectral_const.yaml` | Adam, spectral clipping, constant threshold | `training.lr`, `clipping.threshold` | 300 |

The learning rate is log-uniform on [1e-4, 1e-1]. `clipping.max_norm` and `clipping.threshold` are uniform on [0.01, 10], except in `sweep_adam_spectral_const.yaml`, where the threshold is uniform on [0.01, 1]. `clipping.quantile_q` is uniform on [0.5, 0.99].

Run a sweep from the repository root:

```bash
wandb sweep experiments/mlp/configs/sweep_sgdm_norm_clip.yaml
wandb agent <sweep-id>
```

A single run takes the same values as hydra overrides. The next section has an example.

Each curve of Figure 2(b) is one run of a sweep. For the first six sweeps it is the run with the lowest mean of `train/loss` over the last 5% of the logged points. The curves are smoothed with an exponential moving average with coefficient 0.05. The sweep runs of the paper used `seed=42`. To fix the seed in a sweep, add a `seed` entry with `value: 42` under `parameters`, as in `sweep_adam_spectral_const.yaml`.

## Adam with spectral clipping in Figure 2(b)

**Tuning.** `configs/sweep_adam_spectral_const.yaml` is the sweep behind this curve: Bayesian search over the learning rate (log-uniform on [1e-4, 1e-1]) and the constant threshold (uniform on [0.01, 1]), 300 runs, seed 42.

```bash
wandb sweep experiments/mlp/configs/sweep_adam_spectral_const.yaml
wandb agent <sweep-id>
```

**Selected configuration.** The curve in Figure 2(b) is the run of this sweep with `training.lr=0.0010735001876127515` and `clipping.threshold=0.3515229277837069`. To repeat this single run, from the repository root:

```bash
python experiments/mlp/train.py seed=42 optimizer.type=adam clipping.enabled=true clipping.type=spectral_clip clipping.spectral_clip_mode=const training.lr=0.0010735001876127515 clipping.threshold=0.3515229277837069
```

**Ten seeds, offline.** The same configuration on seeds 0-9, without wandb:

```bash
cd experiments/mlp/noise_prob
python mlp_tools.py fixed --seeds 0-9 --jobs 10 --name fig2b_adam_spectral_const --base adam_spectral_const --set training.lr=0.0010735001876127515 clipping.threshold=0.3515229277837069
```

This writes `results/fixed/fig2b_adam_spectral_const/seed_<seed>.json` (logged train and validation losses of each run) and `summary.json`. It prints the mean of `train/loss` over the last 5% of the logged points for every seed.

**Expected output.** The run shown in Figure 2(b) has a value of 0.0153. Our ten runs with seeds 0-9 gave a median of 0.0181 (minimum 0.0126, maximum 0.0227). A single run of this code with seed 42 does not reproduce the curve of the figure point by point.

## Noise probability (Figure 10)

Run the commands of this section from `experiments/mlp/noise_prob/`. Everything runs on CPU. Results go to `results/` in that folder.

### Protocol

One cell is a triple (optimizer, clipping rule, noise probability). The optimizers are SGDM and Adam. The probabilities are 0.1, 0.5, 0.75, 0.9 and 1.0. Everything except `noise.prob` is the setup of the main experiment, and `train.py` is used unchanged. Every cell is tuned on its own in three steps:

1. **Search.** 300 trials of Optuna TPE (`TPESampler(seed=0, n_startup_trials=30, multivariate=True, constant_liar=True)`) with 12 parallel workers. Two values are tuned: the learning rate on [1e-4, 1e-1] and the clipping level on [0.01, 10], both log-uniform. Trial number n trains with seed 1000 + n. The objective is the mean of `train/loss` over the last 5% of the logged points. A diverged run gets the value 10.
2. **Selection.** The three best trials are run again on seeds 2000-2004. The configuration with the lowest median is kept.
3. **Report.** The kept configuration is run on seeds 0-9. The figure shows the median of the ten values. The band is the interquartile range.

This differs from the sweeps of the main experiment in three points. The tuner is Optuna TPE instead of a wandb sweep. The clipping level is sampled log-uniformly instead of uniformly. The reported value is a median over ten seeds of a configuration that was selected on other seeds.

### Figure 10(a): norm clipping and spectral clipping

`noise_prob_ablation.py` has 20 cells: 5 probabilities × 2 optimizers × 2 rules (norm clipping with `clipping.max_norm`, spectral clipping with a constant `clipping.threshold`).

```bash
python noise_prob_ablation.py list                 # cell numbers 0-19
python noise_prob_ablation.py index 7 --jobs 12    # search, selection and report for one cell
python noise_prob_ablation.py collect              # table of all finished cells
```

A cell can also be chosen by name: `python noise_prob_ablation.py cell --optimizer adam --rule norm --prob 0.5 --jobs 12`. A cell writes `results/noise_prob_ablation/<cell>/cell_summary.json`, with the trials of the search in `search/` and the ten report runs in `report/`. An interrupted search continues from the trials on disk. A finished cell is skipped.

Panel (a) shows the probabilities 0.5 to 1.0. The spectral clipping cells with probability 0.1 appear in panel (b). The norm clipping cells with probability 0.1 are only in the table below.

### Figure 10(b): SPECTRA

`spectra_mlp.py` runs the same three steps for SPECTRA, 10 cells: 5 probabilities × 2 base optimizers.

```bash
python spectra_mlp.py list                 # cell numbers 0-9
python spectra_mlp.py index 0 --jobs 12
python spectra_mlp.py collect              # SPECTRA next to the cells of noise_prob_ablation.py
```

Results go to `results/spectra/<cell>/`.

- **Implementation.** `spectra_vendor/` holds `spectra.py`, `post_process.py` and `LICENSE` (Apache License 2.0) from https://github.com/mlolab/llm-spectral-clipping at commit `ed9df11d797aa94f312f4d7810d5f8cd8ddc9897`. The files are unmodified. `PROVENANCE.json` lists their source URLs and SHA-256 hashes. The empty `__init__.py` was added for the import.
- **How it is applied.** `train_entry.py` starts the unchanged `train.py` with `torch.optim.SGD` and `torch.optim.Adam` wrapped in the `SPECTRA` class: `post_process="clip"`, `apply_to="2d"`, `ns_steps=10`, `ns_float32=True`. This is post-clipping of the optimizer update. `apply_to="2d"` covers all four weight matrices. The gradient is not clipped (`clipping.enabled=false`). The optional pre-clipping of the SPECTRA release is off by default and is not used.
- **Tuned values.** The learning rate and the level `clip_c`, with the ranges and the three steps above.
- **torch.compile.** The Newton-Schulz kernel of SPECTRA is decorated with `@torch.compile`. The runs set `TORCH_COMPILE_DISABLE=1` and `TORCHDYNAMO_DISABLE=1`, so it runs eagerly.

The curves of spectral clipping in panel (b) are the cells of `noise_prob_ablation.py`.

### Report runs without the search

`selected_hyperparameters.json` records, for each of the 30 cells, the selected values in full precision (`params`), the number of the search trial they come from (`search_trial`) and the median of our ten report runs (`paper_train_median`). The `selected` mode skips the search and the selection. It runs these configurations on seeds 0-9 and writes the same `cell_summary.json` files:

```bash
python noise_prob_ablation.py selected --jobs 10    # 20 cells, 200 runs
python spectra_mlp.py selected --jobs 10            # 10 cells, 100 runs
```

### Figure

```bash
python plot_figure10.py --results results --out figures
```

`--results` and `--out` are relative paths. The script reads `results/noise_prob_ablation/<cell>/cell_summary.json` and `results/spectra/<cell>/cell_summary.json`. It writes `figures/MLP_noise_prob_ablation.{pdf,png}` (panel (a)) and `figures/MLP_noise_prob_spectra.{pdf,png}` (panel (b)), and prints the plotted medians. It needs all cells of a panel, each with ten finished report runs.

### Expected output

Final training loss in our runs (mean of `train/loss` over the last 5% of the logged points), median over the ten report seeds. No report run failed.

| noise probability | SGDM, norm clipping | SGDM, spectral clipping | SGDM, SPECTRA | Adam, norm clipping | Adam, spectral clipping | Adam, SPECTRA |
|---|---|---|---|---|---|---|
| 0.1 | 0.0076 | 0.0037 | 0.0055 | 0.0151 | 0.0165 | 0.0078 |
| 0.5 | 0.0254 | 0.0078 | 0.0203 | 0.0231 | 0.0155 | 0.0419 |
| 0.75 | 0.0521 | 0.0092 | 0.0341 | 0.0445 | 0.0162 | 0.0719 |
| 0.9 | 0.0956 | 0.0114 | 0.0463 | 0.0926 | 0.0169 | 0.1045 |
| 1.0 | 0.1651 | 0.0125 | 0.0538 | 0.2580 | 0.0192 | 0.1362 |

A repeated search may not give exactly these numbers. The search runs 12 trials in parallel, so the order in which results reach the sampler depends on timing, and another configuration can be selected. The `selected` mode removes this source of variation. Runs can still differ across hardware and library versions.

### Cost

One training run uses one CPU thread. A cell has 300 search runs, 15 selection runs and 10 report runs. With 12 workers, a cell took 28 to 60 minutes for norm clipping, 76 to 112 minutes for spectral clipping and 135 to 153 minutes for SPECTRA. The cells are independent. `slurm_array.sh` is a generic Slurm array wrapper, one cell per task:

```bash
sbatch --array=0-19 slurm_array.sh noise_prob_ablation.py
sbatch --array=0-9 slurm_array.sh spectra_mlp.py
```

### Offline logging

`train.py` logs through `wandb`. The scripts in `noise_prob/` start it as a subprocess with `offline_wandb/` first on `PYTHONPATH`. The module `offline_wandb/wandb.py` implements the part of wandb that `train.py` uses (`init`, `log`, `summary`, `finish`) and writes the logged losses to a JSON file. `train.py` itself is not changed, and no wandb account or network access is needed. This module is how the drivers read the result of a run, so it is required.

### Files in `noise_prob/`

| file | purpose |
|---|---|
| `mlp_tools.py` | starts one `train.py` run offline and summarizes it, `fixed` mode for a configuration on several seeds |
| `noise_prob_ablation.py` | search, selection and report for the cells of norm clipping and spectral clipping |
| `spectra_mlp.py` | the same for SPECTRA |
| `train_entry.py` | starts `train.py` with the optimizer wrapped in SPECTRA |
| `spectra_vendor/` | SPECTRA as released, with license and provenance |
| `offline_wandb/wandb.py` | offline stand-in for the wandb calls of `train.py` |
| `selected_hyperparameters.json` | selected values of all 30 cells |
| `plot_figure10.py` | both panels of Figure 10 |
| `slurm_array.sh` | example Slurm array wrapper |
