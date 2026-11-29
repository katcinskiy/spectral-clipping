# MLP with heavy-tailed gradient noise

This folder reproduces the synthetic MLP regression experiment of the paper:

- Figure 2(b): training loss of SGDM and Adam with norm clipping and spectral clipping.
- Figure 10(a): final training loss against the probability of noise injection, norm clipping against spectral clipping.
- Figure 10(b): the same comparison between spectral clipping and SPECTRA.

`train.py`, `noise.py` and `configs/` are the main experiment. The folder [`noise_prob/`](noise_prob/) holds the code for Figure 10.

## The task

- **Data.** 10,000 samples with inputs x ~ N(0, I) in dimension 100 and target y = x1 · x2 · x3. 80% are used for training and 20% for validation.
- **Model.** An MLP with three hidden layers of width 100, ReLU activations and no biases.
- **Training.** MSE loss, batch size 32, 30,000 steps. The optimizer is SGD with momentum 0.9 (SGDM) or Adam.
- **Noise.** At every step, with probability `noise.prob` (0.1 in the main experiment), a rank-one matrix s · u vᵀ is added to the gradient of every weight matrix. The amplitude s is two-sided Pareto with scale 5 and shape 1.1. See `noise.py`.
- **Clipping.** The gradient is clipped after the noise is added and before the optimizer step. Norm clipping uses the global L2 norm of all gradients. Spectral clipping uses the clippers of the root [`clipping.py`](../../clipping.py).

Requirements: `torch`, `numpy`, `hydra-core`, `omegaconf`, `tqdm` and `wandb` for `train.py`. The scripts in `noise_prob/` need `optuna` and `matplotlib` and do not need `wandb`.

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

The learning rate is log-uniform on [1e-4, 1e-1]. The thresholds are uniform, with the ranges given in the sweep files. Run a sweep from the repository root:

```bash
wandb sweep experiments/mlp/configs/sweep_sgdm_norm_clip.yaml
wandb agent <sweep-id>
```

Each curve of Figure 2(b) is one run of a sweep, smoothed with an exponential moving average with coefficient 0.05. The sweep runs of the paper used `seed=42`.

The curve of Adam with spectral clipping is the run of `sweep_adam_spectral_const.yaml` with `training.lr=0.0010735001876127515` and `clipping.threshold=0.3515229277837069`. To repeat this single run:

```bash
python experiments/mlp/train.py seed=42 optimizer.type=adam clipping.enabled=true clipping.type=spectral_clip clipping.spectral_clip_mode=const training.lr=0.0010735001876127515 clipping.threshold=0.3515229277837069
```

The same configuration on seeds 0-9, without wandb:

```bash
cd experiments/mlp/noise_prob
python mlp_tools.py fixed --seeds 0-9 --jobs 10 --name fig2b_adam_spectral_const --base adam_spectral_const --set training.lr=0.0010735001876127515 clipping.threshold=0.3515229277837069
```

The run shown in Figure 2(b) has a final training loss of 0.0153 (mean of `train/loss` over the last 5% of the logged points). Our ten runs with seeds 0-9 gave a median of 0.0181. A single run of this code with seed 42 does not reproduce the curve of the figure point by point.

## Noise probability (Figure 10)

Run the commands of this section from `experiments/mlp/noise_prob/`. Everything runs on CPU. Results go to `results/` in that folder.

One cell is a triple (optimizer, clipping rule, noise probability). The optimizers are SGDM and Adam. The probabilities are 0.1, 0.5, 0.75, 0.9 and 1.0. Everything except `noise.prob` is the setup of the main experiment, and `train.py` is used unchanged. Every cell is tuned on its own in three steps:

1. **Search.** 300 trials of Optuna TPE with 12 parallel workers. Two values are tuned: the learning rate on [1e-4, 1e-1] and the clipping level on [0.01, 10], both log-uniform. The objective is the mean of `train/loss` over the last 5% of the logged points.
2. **Selection.** The three best trials are run again on seeds 2000-2004. The configuration with the lowest median is kept.
3. **Report.** The kept configuration is run on seeds 0-9. The figure shows the median of the ten values. The band is the interquartile range.

**Norm clipping and spectral clipping** (20 cells):

```bash
python noise_prob_ablation.py list                 # cell numbers 0-19
python noise_prob_ablation.py index 7 --jobs 12    # search, selection and report for one cell
python noise_prob_ablation.py collect              # table of all finished cells
```

**SPECTRA** (10 cells):

```bash
python spectra_mlp.py list                 # cell numbers 0-9
python spectra_mlp.py index 0 --jobs 12
python spectra_mlp.py collect              # SPECTRA next to the cells of noise_prob_ablation.py
```

`train_entry.py` starts the unchanged `train.py` with `torch.optim.SGD` and `torch.optim.Adam` wrapped in the SPECTRA class of its authors: `post_process="clip"`, `apply_to="2d"`, `ns_steps=10`, `ns_float32=True`. This is post-clipping of the optimizer update. The gradient is not clipped, and the optional pre-clipping of the SPECTRA release is not used. The tuned values are the learning rate and the level `clip_c`. The authors' files are in [`../third_party/spectra_vendor/`](../third_party/spectra_vendor/), unmodified, from https://github.com/mlolab/llm-spectral-clipping at commit `ed9df11d797aa94f312f4d7810d5f8cd8ddc9897`.

**Report runs without the search.** `selected_hyperparameters.json` records the selected values of all 30 cells in full precision. The `selected` mode runs them on seeds 0-9:

```bash
python noise_prob_ablation.py selected --jobs 10    # 20 cells, 200 runs
python spectra_mlp.py selected --jobs 10            # 10 cells, 100 runs
```

**Figure.**

```bash
python plot_figure10.py --results results --out figures
```

### Expected output

Final training loss in our runs, median over the ten report seeds.

| noise probability | SGDM, norm clipping | SGDM, spectral clipping | SGDM, SPECTRA | Adam, norm clipping | Adam, spectral clipping | Adam, SPECTRA |
|---|---|---|---|---|---|---|
| 0.1 | 0.0076 | 0.0037 | 0.0055 | 0.0151 | 0.0165 | 0.0078 |
| 0.5 | 0.0254 | 0.0078 | 0.0203 | 0.0231 | 0.0155 | 0.0419 |
| 0.75 | 0.0521 | 0.0092 | 0.0341 | 0.0445 | 0.0162 | 0.0719 |
| 0.9 | 0.0956 | 0.0114 | 0.0463 | 0.0926 | 0.0169 | 0.1045 |
| 1.0 | 0.1651 | 0.0125 | 0.0538 | 0.2580 | 0.0192 | 0.1362 |

A repeated search may select another configuration, because the 12 parallel trials reach the sampler in an order that depends on timing. The `selected` mode removes this source of variation. With 12 workers, a cell took between 28 minutes (norm clipping) and 153 minutes (SPECTRA).

### Files in `noise_prob/`

| file | purpose |
|---|---|
| `mlp_tools.py` | starts one `train.py` run offline and summarizes it, `fixed` mode for a configuration on several seeds |
| `noise_prob_ablation.py` | search, selection and report for the cells of norm clipping and spectral clipping |
| `spectra_mlp.py` | the same for SPECTRA |
| `train_entry.py` | starts `train.py` with the optimizer wrapped in SPECTRA |
| `offline_wandb/wandb.py` | offline stand-in for the wandb calls of `train.py`, required by the scripts above |
| `selected_hyperparameters.json` | selected values of all 30 cells |
| `plot_figure10.py` | both panels of Figure 10 |
