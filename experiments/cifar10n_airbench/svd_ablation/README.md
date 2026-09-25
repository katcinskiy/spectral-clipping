# CIFAR-10N: full vs. truncated SVD

This folder reproduces Figure 7(b), *Test accuracy on CIFAR-10N Aggregate: full vs. truncated SVD*. It also backs the claim in Section 5.2 that spectral clipping with a randomized truncated SVD costs little in accuracy compared with full SVD. Both methods train for 20 epochs on 5 paired seeds with the same hyperparameters. The only difference is how the singular values of each gradient are computed. This folder does no tuning.

## Protocol

- **Data.** We use the CIFAR-10 training images with the CIFAR-10N *Aggregate* labels. A fixed stratified split holds out 5,000 training images (500 per class, with clean labels) for validation. The other 45,000 images carry 9.06% label noise. Test accuracy is measured on the clean 10,000-image CIFAR-10 test set. The split ranks each class by SHA-256 (see `cifar10n.py`), and the code checks it against the split used for the paper.
- **Model and training.**
  - Model: AirBench CifarNet. Weights are FP16 and BatchNorm is FP32. The fixed whitening layer is initialized from the first 5,000 training images.
  - Schedule: batch size 2,000, which gives 22 steps per epoch (1,000 reshuffled images are dropped each epoch). 20 epochs = 440 steps.
  - Augmentation: random flip and 2-pixel random translation.
  - Loss: summed cross-entropy with label smoothing 0.2, computed in FP32.
  - Optimizer: SGD with Nesterov momentum. The learning rates decay linearly over the 440 steps. The whitening bias is trained only for the first 3 epochs (66 steps).
- **Hyperparameters.** These are configuration 087 of the parent CIFAR-10N experiment ([`../`](../)). There it was selected for randomized SVD by clean-validation TTA accuracy after 8 epochs. It is used here unchanged for both methods. `configs/base.yaml` has the full-precision values.

  | | |
  |---|---|
  | spectral threshold τ | 2.2394 |
  | filter lr / momentum | 0.0767 / 0.6492 |
  | head lr | 0.1257 |
  | bias lr | 0.0738 |
  | head and bias momentum | 0.5745 |
  | weight decay | 2e-6 · 2000 / lr on head and biases, none on filters |

- **Clipping.** Clipping runs after the backward pass and before the optimizer step, so before momentum. The gradient of each of the six 3×3 conv filters is reshaped to (out, in·9), and its singular values are clamped at τ. This is computed in FP32 and cast back to FP16. The whitening layer, head and biases are not clipped. Both methods use the functions in the root [`clipping.py`](../../../clipping.py).
  - Full SVD (`configs/full_svd.yaml`): `torch.linalg.svd`, and all singular values are clamped.
  - Truncated SVD (`configs/randomized_svd.yaml`): `torch.svd_lowrank` with rank r = 10, oversampling p = 5 (q = 15) and one power iteration. Only the top 10 singular values are clamped: `G + U (min(S, τ) − S) Vᵀ`.
- **Pairing.** Each run is seeded with its seed (2101–2105). The random sketch of the truncated SVD comes from a CUDA generator. That generator is reseeded at every step inside a forked RNG. So, for a given seed, both methods start from the same initialization and see the same data order and augmentations.
- **Evaluation.**
  - Curves: plain test accuracy after every epoch, shown as mean ± one sample SD over the 5 seeds.
  - Endpoint: six-view TTA test accuracy after epoch 20 (flip × {no shift, two 1-pixel shifts}).

## Run

Run everything from the repository root.

1. Download the official `CIFAR-10_human.pt` into `cifar10/`. It is in the `data/` folder of the CIFAR-10N repository (https://github.com/UCSC-REAL/cifar-10-100n).
2. Build the CIFAR-10 cache (torchvision downloads it) and check the labels:

   ```bash
   python3 experiments/cifar10n_airbench/svd_ablation/cifar10n.py   # aggre: label noise ... = 9.06%
   ```

3. Do the ten runs. Each needs one GPU and takes about 1 minute on a recent GPU. The runs are independent, so they can run in parallel.

   ```bash
   for method in full_svd randomized_svd; do
     for seed in 2101 2102 2103 2104 2105; do
       python3 experiments/cifar10n_airbench/svd_ablation/train.py --config-name=$method experiment.seed=$seed
     done
   done
   ```

4. Make the figure and the endpoint table:

   ```bash
   python3 experiments/cifar10n_airbench/svd_ablation/plot.py
   ```

Each run writes `results/svd_ablation/{svd,randomized_svd}/seed<seed>.json`. The file holds the per-epoch validation and test accuracy, the epoch-20 plain and TTA accuracy, and the per-epoch training time. A run is skipped if its result file already exists.

Paths are Hydra overrides: `data.path=...`, `data.noise_path=...`, `experiment.out_dir=...`. To also log to Weights & Biases, set `wandb.enabled=true`.

## Expected output

`plot.py` writes `figures/cifar10n_aggregate_svd20.{pdf,png}` (Figure 7(b)) and prints the epoch-20 endpoints. The runs in the paper gave these numbers (%, mean ± sample SD over 5 seeds):

| | plain | six-view TTA |
|---|---|---|
| Full SVD | 88.52 ± 0.25 | 90.50 ± 0.17 |
| Truncated SVD (r = 10) | 88.46 ± 0.30 | 90.38 ± 0.17 |

The paired difference (Full − Truncated) is +0.07 ± 0.21 pp plain and +0.12 ± 0.32 pp with TTA. The paper runs used PyTorch 2.11 with CUDA 13.0, one GPU per run. Runs are not bitwise reproducible, because of `cudnn.benchmark` and differences in hardware and library versions. Expect small deviations.

**Cost.** At every step, a full SVD of an m×n gradient (up to 256×2304 here) costs O(mn·min(m,n)). The randomized SVD costs O(mn(r+p)). `train.py` records the training time of each epoch, and `plot.py` prints the mean time per method. These timings depend on the hardware and on what else is running on the GPU.
