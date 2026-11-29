# CIFAR-10N: matched comparison with layer-wise norm clipping and SPECTRA

This folder reproduces the CIFAR-10N results that compare four methods under one search protocol:

- Table 3: test accuracy of global norm clipping, layer-wise norm clipping and constant spectral clipping.
- Figure 2(a): the layer-wise norm clipping curve.
- Figure 6(a-c) and Table 2: the comparison with SPECTRA.

All four methods train the AirBench CifarNet with Nesterov SGDM on the CIFAR-10N labels. Every method gets the same tuning budget, the same 200 random optimizer configurations, the same seeds and the same data split. The folder has its own training code, because several details differ from the parent experiment ([`../`](../)): the split is a random permutation, the model is compiled, the search has new draws, and the final runs use 3 seeds.

## Methods

All methods act on the same six trainable convolution filters. The head and the biases are trained by a separate SGDM optimizer and are never clipped.

- **Global norm clipping** (`global_norm`). The six filter gradients are scaled by `min(1, threshold / (global L2 norm + 1e-6))`.
- **Layer-wise norm clipping** (`layerwise_norm`). Each filter gradient is scaled by `min(1, threshold / (its own L2 norm + 1e-6))`. The threshold is the same constant for every filter.
- **Spectral clipping** (`spectral`). Each filter gradient is reshaped to `out_channels x (in_channels * 9)`. Its top singular values are clamped to a constant threshold with `clip_singular_values_randomized_svd` from the root [`clipping.py`](../../../clipping.py), with rank 10, oversampling 5 and one power iteration.
- **SPECTRA** (`spectra`). The SPECTRA authors' optimizer wrapper is put around the SGDM optimizer of the six filters: `SPECTRA(filter_sgd, clip_c=threshold, apply_to="all")`. All other options keep the authors' defaults. This is post-clipping of the optimizer update only. The gradient pre-clipping option of the upstream training code is off by default and is not used.

The authors' files are in [`../../third_party/spectra_vendor/`](../../third_party/spectra_vendor/), unmodified, from https://github.com/mlolab/llm-spectral-clipping at commit `ed9df11d797aa94f312f4d7810d5f8cd8ddc9897`. `official_spectra.py` builds the wrapper and checks the hashes of the two source files.

## Protocol

- **Data.** The 50,000 CIFAR-10 training images are split once into 45,000 training and 5,000 validation images (seed 20261106). Training uses one CIFAR-10N label set: `aggre`, `rand1` or `worst`. Validation uses the original clean labels.
- **Training.** 8 epochs with batch size 2,000, summed cross-entropy with label smoothing 0.2, flip and 2-pixel translation, linear decay of the learning rate to zero. The model is compiled with `torch.compile`.
- **Search.** 200 random configurations (search seed 20261110), each evaluated for every method. `filter_lr`, `head_lr` and `bias_lr` are log-uniform on [0.0005, 0.3], [0.05, 1.5] and [0.005, 0.2]. The two momenta are uniform on [0.5, 0.98]. The threshold is log-uniform on [0.01, 20] for the two norm clippers and on [0.001, 5] for spectral clipping and SPECTRA. The exact mapping is `tuning/make_plan.py`.
- **Tuning.** Every configuration is trained on the Aggregate labels with seeds 1101, 1102 and 1103. Its score is the mean clean-validation accuracy after epoch 8 with test-time augmentation (TTA). The test set is not read during tuning.
- **Final runs.** The selected configuration of each method is reused unchanged for Aggregate, Random-1 and Worst, with seeds 1201, 1202 and 1203. Tables report the test accuracy with TTA after epoch 8. Curves show the plain test accuracy after every epoch.

## Selected configurations

The selected configurations are recorded in `configs/<method>.yaml` with full precision. The validation column is the selection score.

| method | index | filter lr | filter momentum | head lr | head momentum | bias lr | threshold | validation (%) |
|---|---|---|---|---|---|---|---|---|
| global norm clipping | 120 | 0.04993 | 0.8667 | 0.2387 | 0.9385 | 0.009369 | 14.04 | 90.06 |
| layer-wise norm clipping | 25 | 0.06499 | 0.9082 | 0.1764 | 0.8565 | 0.07458 | 4.617 | 89.93 |
| spectral clipping | 149 | 0.05921 | 0.5338 | 0.08873 | 0.6211 | 0.07013 | 0.8364 | 90.62 |
| SPECTRA | 156 | 0.03001 | 0.8993 | 0.1443 | 0.7070 | 0.1632 | 0.1622 | 90.55 |

## Running

Requirements: `torch`, `torchvision`, `numpy` and `omegaconf`. `plot.py` also needs `matplotlib`. Prepare CIFAR-10 and the CIFAR-10N label file as described in the *Setup* section of the [parent README](../README.md). Run all commands from `experiments/cifar10n_airbench/`.

A single training with the selected configuration of a method (`global_norm`, `layerwise_norm`, `spectral` or `spectra`):

```bash
python matched_comparison/train.py --config-name=spectral experiment.seed=1201 data.train_labels=worst
```

The final runs without the search (9 trainings per method, 36 in total):

```bash
python matched_comparison/tuning/run_plan.py --configs
python matched_comparison/summarize.py --json results/matched_comparison/final_summary.json
```

The full protocol (600 tuning trainings per method, 2,400 in total):

```bash
python matched_comparison/tuning/make_plan.py                                        # plans/matched_comparison.json
python matched_comparison/tuning/run_plan.py --plan plans/matched_comparison.json    # 2,400 tuning trainings
python matched_comparison/tuning/select_best.py --plan plans/matched_comparison.json # results/matched_comparison/selection.json
python matched_comparison/tuning/run_plan.py --selection results/matched_comparison/selection.json   # 36 final trainings
python matched_comparison/summarize.py --json results/matched_comparison/final_summary.json
```

`run_plan.py` runs its trainings in one process and reuses the compiled model. It skips trainings whose result file already exists. `--methods` restricts a command to some methods. `--task-id i --num-tasks n` runs every n-th training, so several GPUs can share one plan.

The layer-wise curve of Figure 2(a) is drawn together with the three curves of the parent experiment. It needs the final runs of the parent experiment in `results/final/` and the layer-wise final runs of this folder:

```bash
python matched_comparison/tuning/run_plan.py --configs --methods layerwise_norm
python matched_comparison/plot.py
```

Results are written to `results/matched_comparison/` (`tune/`, `selection.json`, `final/<labels>/<method>/<seed>.json`, `figures/`).

## Expected results

Test accuracy with TTA after epoch 8 (%, mean ± sample standard deviation over seeds 1201-1203). The runs in the paper gave these numbers.

| labels | global norm clipping | layer-wise norm clipping | spectral clipping | SPECTRA |
|---|---|---|---|---|
| Aggregate | 89.10 ± 0.10 | 89.36 ± 0.03 | 89.92 ± 0.14 | 89.82 ± 0.10 |
| Random-1 | 88.27 ± 0.14 | 88.12 ± 0.09 | 88.77 ± 0.16 | 88.45 ± 0.30 |
| Worst | 82.04 ± 0.13 | 82.31 ± 0.20 | 82.86 ± 0.47 | 82.61 ± 0.06 |

cuDNN autotuning and model compilation are enabled, so results are not bitwise reproducible across GPUs and library versions. The paper's runs used PyTorch 2.11 with CUDA 13.0. The first training of a process takes 2 to 4 minutes, most of it compilation. Every later training takes a few seconds.
