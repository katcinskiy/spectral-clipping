# Spectral Clipping

Code accompanying the paper *Gradient Clipping Beyond Vector Norms: A Spectral Approach for Matrix-Valued Parameters*.

Instead of rescaling a gradient by its $\ell_2$ norm, we clamp every singular value of the gradient matrix above a threshold $\tau$ down to $\tau$. The repo has three threshold strategies and the experiments that reproduce the figures and tables in the paper.

## Quick start

```python
from clipping import (
    SpectralClipperConst,     # fixed threshold
    SpectralClipperEMA,       # EMA of sigma_max
    SpectralClipperQuantile,  # sliding-window quantile of sigma_max
)

clipper = SpectralClipperEMA(model, ema_coef=0.9)

for batch in loader:
    loss = model(batch).loss
    loss.backward()
    clipper.clip(model)
    optimizer.step()
    optimizer.zero_grad()
```

Embedding-style parameters (`wte`, `wpe`, `embed_tokens`, `lm_head`, ...) are skipped by default. 

## Experiments

Each subfolder is self-contained (its own entry-point script, plus configs and sweep or tuning files where the experiment needs them). Folders with their own README describe the full protocol and the expected outputs there. [`experiments/third_party/`](experiments/third_party/) holds the unmodified SPECTRA implementation of its authors, used by the comparisons in `mlp` and `cifar10n_airbench`.

- [`experiments/trace_regression`](experiments/trace_regression/) — synthetic trace regression. Reproduces the gradient-bias plot.
- [`experiments/quadratic_separation`](experiments/quadratic_separation/) — numerical check of the separation theorem between spectral and norm clipping: clipped SGD on a $3\times3$ matrix quadratic with heavy-tailed (Pareto) rank-one noise, compared against the predicted limits of $k(\mathbb{E}f(X_k)-f_*)$. Needs only numpy and matplotlib, no GPU.
- [`experiments/mlp`](experiments/mlp/) — small MLP under heavy-tailed Pareto noise. Compares SGDM and Adam with norm and spectral clipping. The [`noise_prob/`](experiments/mlp/noise_prob/) subfolder has the study over the probability of noise injection and the comparison with SPECTRA on this problem.
- [`experiments/cifar10n_airbench`](experiments/cifar10n_airbench/) — CIFAR-10N (real human label noise: Aggregate, Random-1 and Worst labels) on the AirBench CifarNet. Compares SGDM with no clipping, norm clipping, and spectral clipping, including the hyperparameter search. The [`svd_ablation/`](experiments/cifar10n_airbench/svd_ablation/) subfolder compares spectral clipping with full vs truncated (randomized) SVD. The [`matched_comparison/`](experiments/cifar10n_airbench/matched_comparison/) subfolder has the matched comparison with layer-wise norm clipping and the comparison with SPECTRA.
- [`experiments/cifar10_airbench`](experiments/cifar10_airbench/) — the same comparison on CIFAR-10 with clean labels, also on the AirBench CifarNet.
- [`experiments/gpt2_fineweb`](experiments/gpt2_fineweb/) — GPT-2 pretraining on FineWeb with the HF Trainer. Compares Muon, SGDM, and Adam under norm vs spectral clipping. The folder also has the three-seed runs with validation loss, the diagnostic of the randomized approximation, and the comparison at matched wall-clock time.
- [`experiments/nanogpt_shakespeare`](experiments/nanogpt_shakespeare/) — char-level nanoGPT on tiny-Shakespeare, with SGDM and Muon under norm vs spectral clipping.
- [`experiments/memory`](experiments/memory/) — peak GPU memory overhead of spectral clipping compared with norm clipping, for one AdamW training step of GPT-2 at four sizes (124M to 1.5B parameters).
