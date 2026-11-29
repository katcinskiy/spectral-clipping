# CIFAR-10N: matched comparison with layer-wise norm clipping and SPECTRA

This folder reproduces the CIFAR-10N results that compare four methods under one search protocol:

- Table 3: test accuracy of global norm clipping, layer-wise norm clipping and constant spectral clipping.
- Figure 2(a): the layer-wise norm clipping curve.
- Figure 6(a-c) and Table 2: the comparison with SPECTRA.

All four methods train the AirBench CifarNet with Nesterov SGDM on the CIFAR-10N labels. Every method gets the same tuning budget, the same 200 random optimizer configurations, the same seeds and the same data split. The folder has its own training code, because several details differ from the parent experiment ([`../`](../)). The differences are listed at the end.

## Methods

All methods act on the same six trainable convolution filters. The head and the biases are trained by a separate SGDM optimizer and are never clipped.

- **Global norm clipping** (`global_norm`). The six filter gradients are scaled by `min(1, threshold / (global L2 norm + 1e-6))`.
- **Layer-wise norm clipping** (`layerwise_norm`). Each filter gradient is scaled by `min(1, threshold / (its own L2 norm + 1e-6))`. The threshold is the same constant for every filter. It is not divided by sqrt(6).
- **Spectral clipping** (`spectral`). Each filter gradient is reshaped to `out_channels x (in_channels * 9)`. Its top singular values are clamped to a constant threshold with `clip_singular_values_randomized_svd` from the root [`clipping.py`](../../../clipping.py), with rank 10, oversampling 5 and one power iteration.
- **SPECTRA** (`spectra`). The SPECTRA authors' optimizer wrapper is put around the SGDM optimizer of the six filters: `SPECTRA(filter_sgd, clip_c=threshold, apply_to="all")`. All other options keep the authors' defaults. The wrapper lets SGDM take its step, recovers the update from the weight difference and applies the authors' soft spectral clipping with 10 Newton-Schulz iterations to the update. This is post-clipping only. The gradient pre-clipping option of the upstream training code is off by default and is not used.
The norm reductions and the scaling of the two norm clippers are computed in FP32 and copied back to the FP16 gradients (`clippers.py`). The three gradient clippers run after the backward pass and before the momentum update.

### Vendored SPECTRA code

`spectra_vendor/` holds `spectra.py`, `post_process.py` and `LICENSE` (Apache 2.0) of the SPECTRA authors' repository https://github.com/mlolab/llm-spectral-clipping at commit `ed9df11d797aa94f312f4d7810d5f8cd8ddc9897`. The files are byte-identical copies. `spectra_vendor/PROVENANCE.json` lists their source URLs and SHA-256 hashes. An empty `__init__.py` was added for the import. `official_spectra.py` builds the wrapper and checks the two source hashes every time it does so.

## Protocol

- **Data.** The 50,000 CIFAR-10 training images are split once into 45,000 training and 5,000 validation images with `torch.randperm` (CPU generator, seed 20261106). The first 5,000 indices of the permutation are the validation images. Training uses one CIFAR-10N label set: `aggre`, `rand1` or `worst`. Validation uses the original clean labels. The validation images are excluded from training and from the whitening statistics. The whitening layer is initialized from the first 5,000 training images of the split. `train.py` checks the label file, the labels and the split against SHA-256 fingerprints of the data used for the paper (`data.check_fingerprints`).
- **Training.**
  - Schedule: 8 epochs with batch size 2,000. Incomplete batches are dropped, which gives 22 steps per epoch and 176 steps in total.
  - Loss: summed cross-entropy with label smoothing 0.2.
  - Augmentation: flip and 2-pixel translation.
  - Optimizer: Nesterov SGDM for the filters and, separately, for the head and biases. The head and bias groups use weight decay `2e-6 * batch_size / lr`. The filters have no weight decay.
  - Learning rate: linear decay to zero. The whitening bias is trained for the first 3 epochs only.
  - Execution: the model is compiled with `torch.compile(mode="max-autotune")`. It is built and compiled once per process, before the seeds are set. Every training then calls `random.seed`, `torch.manual_seed` and `torch.cuda.manual_seed_all` with its seed and re-initializes the weights.
- **Search.**
  - Size: 200 random configurations (search seed 20261110), each evaluated for every method.
  - Draws: each configuration is six independent uniform numbers. `filter_lr`, `head_lr` and `bias_lr` are log-uniform on [0.0005, 0.3], [0.05, 1.5] and [0.005, 0.2]. `filter_momentum` and `sgd_head_momentum` are uniform on [0.5, 0.98]. At every index, all methods share these five optimizer values.
  - Thresholds: the sixth number is a quantile that is mapped log-uniformly to the threshold of each method. The range is [0.01, 20] for global and layer-wise norm clipping and [0.001, 5] for spectral clipping and SPECTRA. At every index, SPECTRA therefore uses the same optimizer values and the same threshold value as spectral clipping.
  - The exact mapping is `tuning/make_plan.py`.
- **Tuning.** Every configuration is trained on the Aggregate labels with seeds 1101, 1102 and 1103. This gives 600 trainings per method. Its score is the mean clean-validation accuracy after epoch 8, with 6-view test-time augmentation (TTA). A configuration with a numerically failed seed is not eligible. A numerical failure is a non-finite loss, gradient, parameter, optimizer state or output, or a failed SVD. Ties go to the lowest index. The test set is not read during tuning.
- **Final runs.** The selected configuration of each method is reused unchanged for Aggregate, Random-1 and Worst. Each is trained with 3 new seeds (1201, 1202, 1203) on the same 45,000 training images, with no refit on 50,000. This gives 9 trainings per method.
  - Tables: the test accuracy with TTA after epoch 8, mean and sample standard deviation over the 3 seeds.
  - Curves: the plain (no TTA) test accuracy after every epoch.
- **Paired randomness.** The randomized SVD of spectral clipping draws from a forked RNG that is re-seeded at every step with `seed + 1000003 + step`. SPECTRA draws no random numbers. For a given seed, all four methods therefore see the same initialization, augmentations and batch order.

## Selected configurations

The selected configurations are recorded in `configs/<method>.yaml` with full precision. The validation column is the selection score.

| method | index | filter lr | filter momentum | head lr | head momentum | bias lr | threshold | validation (%) |
|---|---|---|---|---|---|---|---|---|
| global norm clipping | 120 | 0.04993 | 0.8667 | 0.2387 | 0.9385 | 0.009369 | 14.04 | 90.06 |
| layer-wise norm clipping | 25 | 0.06499 | 0.9082 | 0.1764 | 0.8565 | 0.07458 | 4.617 | 89.93 |
| spectral clipping | 149 | 0.05921 | 0.5338 | 0.08873 | 0.6211 | 0.07013 | 0.8364 | 90.62 |
| SPECTRA | 156 | 0.03001 | 0.8993 | 0.1443 | 0.7070 | 0.1632 | 0.1622 | 90.55 |

## Setup

Requirements: `torch`, `torchvision`, `numpy` and `omegaconf`. `plot.py` also needs `matplotlib`. Prepare CIFAR-10 and the CIFAR-10N label file as described in the *Setup* section of the [parent README](../README.md). Run all commands from `experiments/cifar10n_airbench/`, so that the data in `cifar10/` is shared with the parent experiment.

## Running

A single training uses the method config, which is the selected configuration:

```bash
python matched_comparison/train.py --config-name=spectral experiment.seed=1201 data.train_labels=worst
python matched_comparison/train.py --config-name=layerwise_norm experiment.seed=1101 experiment.phase=tune
```

`--config-name` is `global_norm`, `layerwise_norm`, `spectral` or `spectra`. Further arguments are `key=value` overrides of `configs/base.yaml`. `experiment.phase=final` (the default) evaluates on the test set. `experiment.phase=tune` evaluates on the clean validation split and does not read the test set.

To repeat the final runs without redoing the search (9 trainings per method, 36 in total):

```bash
python matched_comparison/tuning/run_plan.py --configs
python matched_comparison/summarize.py --json results/matched_comparison/final_summary.json
```

To redo the full protocol (600 tuning trainings per method, 2,400 in total):

```bash
python matched_comparison/tuning/make_plan.py                                        # plans/matched_comparison.json
python matched_comparison/tuning/run_plan.py --plan plans/matched_comparison.json    # 2,400 trainings (seeds 1101-1103, Aggregate)
python matched_comparison/tuning/select_best.py --plan plans/matched_comparison.json # results/matched_comparison/selection.json
python matched_comparison/tuning/run_plan.py --selection results/matched_comparison/selection.json   # 36 final trainings
python matched_comparison/summarize.py --json results/matched_comparison/final_summary.json
```

`run_plan.py` runs its trainings one after another in one process and reuses the compiled model. It skips trainings whose result file already exists. `--methods spectra` (one or more method names) restricts a command to some methods. This works for `run_plan.py` and `select_best.py`. With `--task-id i --num-tasks n`, `run_plan.py` runs every n-th training starting at i, so several GPUs can share one plan:

```bash
python matched_comparison/tuning/run_plan.py --plan plans/matched_comparison.json --task-id 0 --num-tasks 4
```

The layer-wise curve of Figure 2(a) is drawn together with the three curves of the parent experiment. It needs the final runs of the parent experiment in `results/final/` (see the parent README) and the layer-wise final runs of this folder:

```bash
python matched_comparison/tuning/run_plan.py --configs --methods layerwise_norm
python matched_comparison/plot.py
```

The tests of the search design, the selection rule and the clipping operators:

```bash
python -m unittest -v matched_comparison/test_science.py
```

## Outputs

- `plans/matched_comparison.json`: the 200 configurations of every method. The plan is determined by the search seed. `exp` and `log` can differ in the last bit between platforms, so a regenerated learning rate or threshold can differ from the paper's value in the last bit. `configs/` holds the exact selected values.
- `results/matched_comparison/tune/<method>/c<index>_s<seed>.json`: one tuning run each. It contains `status` (`ok` or `failed_numerical`), the resolved config and `metrics`.
- `results/matched_comparison/selection.json`: the selected configuration of each method, with its three validation accuracies. `select_best.py` also prints it. The expected selection is the table above.
- `results/matched_comparison/final/<labels>/<method>/<seed>.json`: one final run each.
- `metrics` keeps the AirBench names in both phases. `val_acc` and `tta_val_acc` are the accuracies on the evaluation split, without and with TTA. `epoch_val_accs` has the plain accuracy after every epoch. The evaluation split (`eval_split`) is the clean validation split in tuning runs and the test set in final runs.
- `summarize.py` prints, for every label set and method, the mean and sample standard deviation of the test accuracy with TTA and of the per-epoch plain test accuracy. It also prints the paired differences between spectral clipping and the two norm clipping baselines. `--csv` writes the per-epoch values to a file.
- `plot.py` writes `results/matched_comparison/figures/cifar10n_{aggregate,random1,worst}_with_layerwise.{pdf,png}`. The lines are means over seeds and the bands span the minimum and maximum over seeds. The three parent curves have five seeds and the layer-wise curve has three.

## Expected results

Test accuracy with TTA after epoch 8 (%, mean ± sample standard deviation over seeds 1201-1203). The runs in the paper gave these numbers.

Table 3:

| labels | global norm clipping | layer-wise norm clipping | spectral clipping |
|---|---|---|---|
| Aggregate | 89.10 ± 0.10 | 89.36 ± 0.03 | 89.92 ± 0.14 |
| Random-1 | 88.27 ± 0.14 | 88.12 ± 0.09 | 88.77 ± 0.16 |
| Worst | 82.04 ± 0.13 | 82.31 ± 0.20 | 82.86 ± 0.47 |

SPECTRA with the same protocol:

| labels | SPECTRA |
|---|---|
| Aggregate | 89.82 ± 0.10 |
| Random-1 | 88.45 ± 0.30 |
| Worst | 82.61 ± 0.06 |

cuDNN autotuning and model compilation are enabled, so results are not bitwise reproducible across GPUs and library versions. Expect small deviations. The paper's runs used PyTorch 2.11 with CUDA 13.0, torchvision 0.26 and omegaconf 2.3.

## Runtime

The numbers below are from the paper's runs on one recent data-center GPU per process.

- The first training of a process took 130 to 210 s, most of it compilation. Every later training took 2.4 to 4.3 s.
- Peak allocated GPU memory was 4.3 GiB in the first training of a process and 1.7 GiB in later ones.
- The tuning runs were split over 4 processes. For global norm, layer-wise norm and spectral clipping together (1,800 trainings) each process ran for about 34 minutes. For SPECTRA (600 trainings) each process ran for about 15 minutes.

Starting one process per training would spend almost all time on compilation. Use `run_plan.py` for more than a few trainings. `experiment.compile_model=false` runs the model eagerly. The paper's runs did not use this setting.

## Differences from the parent experiment

The parent folder holds the experiment with no clipping, norm clipping and spectral clipping (five final seeds). This folder differs from it in these points:

- The split is a random permutation with seed 20261106. The parent uses a class-stratified split.
- The model is compiled. The parent runs eagerly. The model is built before the seeds are set, so the same seed gives a different initialization than in the parent.
- The search has 200 new draws with seed 20261110, and `filter_lr` is drawn from [0.0005, 0.3] in one search. The parent draws `filter_lr` from [0.005, 0.3] and extends the range for no clipping only.
- The final runs use 3 seeds (1201-1203). The parent uses 5 seeds (2101-2105).
- Global norm clipping is computed in FP32 with `threshold / (norm + 1e-6)`. The parent calls `torch.nn.utils.clip_grad_norm_` on the FP16 gradients.
- The RNG of the randomized SVD is re-seeded with `seed + 1000003 + step`. The parent uses `seed * 1000003 + step + 1`.
- Non-finite parameters and optimizer states are checked after every step.
- Final runs evaluate only on the test set.
- There is no arm without clipping.
