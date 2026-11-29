# CIFAR-10N: CifarNet with SGDM and gradient clipping

This folder reproduces the CIFAR-10N experiment in Section 6.1, *Training CifarNet on CIFAR-10N*:

- Figure 2(a): test accuracy with the Aggregate labels.
- Figure 6: test accuracy with the Random-1 and Worst labels.
- The table of selected hyperparameters in Appendix G, *Hyperparameter Tuning Details*.

The airbench CifarNet is trained with SGDM on the CIFAR-10N human labels. We compare three settings:

- no clipping;
- norm clipping, where the six trainable convolution filters are clipped by their global L2 norm;
- spectral clipping with a constant threshold, applied to each filter's gradient reshaped to `out_channels x (in_channels * 9)`.

Spectral clipping uses `clip_singular_values_randomized_svd` from the root [`clipping.py`](../../clipping.py). It computes a randomized truncated SVD with rank 10, oversampling 5 and one power iteration. The top singular values are clamped to the threshold and the rest of the gradient is left unchanged. Both clipping methods act on the gradient before the momentum update. The head and the biases are never clipped.

## Protocol

- **Data.** The 50,000 CIFAR-10 training images are split once into 45,000 training and 5,000 validation images, with 500 validation images per class. Within each class, images are ranked by SHA-256 of `20260921:class:index`. Training uses one CIFAR-10N label set: `aggre`, `rand1` or `worst`. Their noise rates on the 45k training images are 9.06%, 17.18% and 40.14%. Validation always uses the original clean labels. Test accuracy is measured on the clean 10,000-image CIFAR-10 test set, and only in final runs. The whitening layer is initialized from the first 5,000 training images.
- **Training.**
  - Schedule: 8 epochs with batch size 2,000. Incomplete batches are dropped, which gives 22 steps per epoch and 176 steps in total.
  - Loss: summed cross-entropy with label smoothing 0.2.
  - Augmentation: flip and 2-pixel translation.
  - Optimizer: Nesterov SGDM for the filters and, separately, for the head and biases. The head and bias groups use weight decay `2e-6 * batch_size / lr`, as in airbench. The filters have no weight decay.
  - Learning rate: linear decay to zero. The whitening bias is trained for the first 3 epochs only.
  - Execution: eager PyTorch (no `torch.compile`).
- **Search.**
  - Size: 200 random configurations (search seed 20260921), each evaluated for all three methods.
  - Shared draws: at every index, the three methods share the same five optimizer values. `filter_lr`, `head_lr` and `bias_lr` are log-uniform on [0.005, 0.3], [0.05, 1.5] and [0.005, 0.2]. `filter_momentum` and `sgd_head_momentum` are uniform on [0.5, 0.98].
  - Thresholds: one quantile q ~ U(0, 1) per index is mapped log-uniformly to the norm threshold on [0.01, 20] and the spectral threshold on [0.001, 5].
  - The exact spaces are the `search` blocks in `configs/*.yaml`.
- **Learning-rate extension for no clipping.** The no-clipping `filter_lr` selected in the main search (5.6e-3) was on the lower boundary of its range. We therefore drew 200 more no-clipping configurations (search `lr_ext`, seed 20260924), with `filter_lr` log-uniform on [5e-4, 5e-3] and the other ranges unchanged. A configuration from this extension replaces the earlier selection only if it is strictly better.
- **Tuning.** Every configuration is trained on the Aggregate labels with seeds 1101, 1102 and 1103. Its score is the mean validation accuracy after epoch 8, with 6-view test-time augmentation (TTA). A configuration with a diverged seed is not eligible. Ties go to the lowest index.
- **Final runs.** The selected configuration of each method is reused unchanged for Aggregate, Random-1 and Worst. Each is trained with 5 new seeds (2101-2105), which gives 45 runs on the same 45k training images, with no refit on 50k.
  - Figures: mean and one sample standard deviation over the 5 seeds of the plain (no TTA) test accuracy after every epoch.
  - Table: the test accuracy with TTA after epoch 8.
- **Paired randomness.** The randomized SVD draws from its own CUDA random stream, re-seeded at every step with `seed * 1000003 + step + 1`. For a given seed, all three methods therefore see the same initialization, augmentations and batch order.

## Setup

Requirements: `torch`, `torchvision`, `numpy`, `hydra-core` and `omegaconf`. `wandb` is optional and off by default. Run all commands from this folder.

CIFAR-10 is downloaded by torchvision into `cifar10/` and cached as `cifar10/train.pt` and `cifar10/test.pt`. The CIFAR-10N labels are the file `data/CIFAR-10_human.pt` in the official CIFAR-10N repository (https://github.com/UCSC-REAL/cifar-10-100n). Put it at `cifar10/CIFAR-10_human.pt`:

```bash
mkdir -p cifar10
curl -L -o cifar10/CIFAR-10_human.pt https://github.com/UCSC-REAL/cifar-10-100n/raw/main/data/CIFAR-10_human.pt
python -c "import torchvision; [torchvision.datasets.CIFAR10('cifar10', train=t, download=True) for t in (True, False)]"
```

The label file is a pickled dictionary, so it is loaded with `weights_only=False`. Only use the official file. `train.py` checks its SHA-256 (`data.noise_sha256`) and checks that its `clean_label` field matches the CIFAR-10 training labels.

## Running

A single training uses the method config's defaults, which are the selected configurations from Appendix G:

```bash
python train.py --config-name=sgdm_spectral_const_clip experiment.seed=2101 experiment.phase=final data.train_labels=worst
python train.py --config-name=sgdm_norm_clip experiment.seed=1101          # tuning phase, Aggregate labels
```

`experiment.phase=tune` evaluates only on the clean validation split. `experiment.phase=final` also evaluates on the test set.

The full protocol takes 1,800 + 600 tuning runs and 45 final runs. One training takes about 20 s on a recent data-center GPU and needs less than 5 GB of GPU memory.

```bash
python tuning/make_plan.py main                   # plans/main.json: 200 configs x 3 methods
python tuning/make_plan.py lr_ext                 # plans/lr_ext.json: 200 no-clipping configs
python tuning/run_plan.py --plan plans/main.json      # 1800 trainings (seeds 1101-1103, Aggregate)
python tuning/run_plan.py --plan plans/lr_ext.json    # 600 trainings
python tuning/select_best.py plans/main.json plans/lr_ext.json --out results/selection.json
python tuning/run_plan.py --selection results/selection.json   # 45 final trainings
python summarize.py --results results --csv results/final_summary.csv
```

`run_plan.py` starts one `train.py` process per training and skips trainings whose result file already exists. With `--task-id i --num-tasks n` it runs every n-th training starting at i. `tuning/slurm_array.sh` is a generic Slurm array wrapper around it:

```bash
sbatch tuning/slurm_array.sh --plan plans/main.json
```

## Outputs

- `plans/<search>.json`: the enumerated configurations as Hydra overrides of the method configs. The plans are deterministic. The 800 generated configurations are identical to the ones used for the paper.
- `results/tune/<search>/<method>/<index>_<seed>.json`: one tuning run each. It contains `status` (`complete` or `diverged`), `epoch_validation_accuracy`, `validation_tta_accuracy`, `train_noise_rate` and the resolved config.
- `results/selection.json`: the selected configuration of each method. `select_best.py` also prints it. The expected selection is:

  | method | search / index | filter lr | filter momentum | head lr | head momentum | bias lr | threshold |
  |---|---|---|---|---|---|---|---|
  | no clipping | `lr_ext` / 89 | 3.008e-3 | 0.8676 | 0.08315 | 0.7523 | 0.06676 | - |
  | norm clipping | `main` / 103 | 0.1524 | 0.9323 | 0.1020 | 0.9356 | 0.03479 | 5.292 |
  | spectral clipping | `main` / 87 | 0.07670 | 0.6492 | 0.1257 | 0.5745 | 0.07381 | 2.239 |

  The main search alone selects no-clipping configuration `main` / 135 (`filter_lr` 5.56e-3). The `lr_ext` search replaces it.
- `results/final/<labels>/<method>/<seed>.json`: one final run each. It additionally contains `epoch_test_accuracy` (8 values) and `test_tta_accuracy`.
- `summarize.py` prints, for every label set and method, the mean and standard deviation of the per-epoch test accuracy and of the final TTA test accuracy.

cuDNN autotuning is enabled, so results are not bitwise reproducible across GPUs and library versions. The paper's runs used PyTorch 2.11.

The `svd_ablation/` subfolder has the full vs. truncated SVD comparison and its own README.

The [`matched_comparison/`](matched_comparison/) subfolder has the matched comparison with layer-wise norm clipping (Table 3 and the layer-wise curve of Figure 2(a)) and the comparison with SPECTRA (Figure 6(a-c) and Table 2). It has its own training code and README.
