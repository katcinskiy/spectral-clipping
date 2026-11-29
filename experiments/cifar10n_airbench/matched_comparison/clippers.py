"""Gradient clipping operators of the matched comparison.

Both operators act on the gradients of the six trainable convolution filters, after the backward
pass and before the SGDM update. The head and the biases are never clipped.
"""

import math
import os
import sys

import torch

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir, os.pardir))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from clipping import clip_singular_values_randomized_svd  # noqa: E402


class FP32NormClipper:
    """Global or layer-wise L2 norm clipping with every reduction in FP32.

    global_norm: all six gradients are scaled by min(1, threshold / (global norm + 1e-6)).
    layerwise_norm: each gradient is scaled by min(1, threshold / (its own norm + 1e-6)).
    The layer-wise threshold is the same constant for every filter. It is not divided by sqrt(6).
    """

    def __init__(self, parameters, names, threshold, method):
        if method not in ("global_norm", "layerwise_norm"):
            raise ValueError(f"Unknown norm clipping method {method!r}")
        self.parameters = list(parameters)
        self.names = list(names)
        self.threshold = float(threshold)
        self.method = method
        self.steps = 0
        if not math.isfinite(self.threshold) or self.threshold <= 0:
            raise ValueError("Threshold must be positive and finite")

    def clip(self, model):
        if len(self.parameters) != 6 or any(p.grad is None for p in self.parameters):
            raise RuntimeError("Missing gradient in the six-filter norm scope")
        with torch.no_grad():
            grads = [p.grad for p in self.parameters]
            # Check the entries first, then compute every norm in FP32. Do not scale first.
            # Finite FP16 entries can still produce an overflowing norm.
            if not all(torch.isfinite(g).all().item() for g in grads):
                raise FloatingPointError("Nonfinite filter gradient before norm clipping")
            layer_norms = torch.stack([torch.linalg.vector_norm(g.float()) for g in grads])
            global_norm = torch.linalg.vector_norm(layer_norms)
            if not torch.isfinite(layer_norms).all().item() or not torch.isfinite(global_norm).item():
                raise FloatingPointError("Nonfinite FP32 gradient norm before norm clipping")
            norms = global_norm.expand_as(layer_norms) if self.method == "global_norm" else layer_norms
            coefficients = (self.threshold / (norms + 1e-6)).clamp(max=1.0)
            if not torch.isfinite(coefficients).all().item():
                raise FloatingPointError("Nonfinite norm clipping coefficient")
            for gradient, coefficient in zip(grads, coefficients):
                # Multiply in FP32 as well. A 0-D FP32 coefficient combined directly with an
                # FP16 tensor can otherwise be cast to FP16.
                gradient.copy_(gradient.float() * coefficient)
            post_layer_norms = torch.stack([torch.linalg.vector_norm(g.float()) for g in grads])
            post_global_norm = torch.linalg.vector_norm(post_layer_norms)
            if not torch.isfinite(post_layer_norms).all().item() or not torch.isfinite(post_global_norm).item():
                raise FloatingPointError("Nonfinite filter gradient after norm clipping")
        self.steps += 1


class IsolatedSpectralClipper:
    """Constant-threshold spectral clipping with the randomized truncated SVD of the root clipping.py.

    Each filter gradient is reshaped to out_channels x (in_channels * 9). The top `rank` singular
    values are clamped to the threshold and the rest of the gradient is left unchanged.
    The random sketch draws from a forked RNG that is re-seeded at every step with
    seed + 1000003 + step. Clipping therefore does not change the initialization, augmentation
    and batch-order randomness of the run.
    """

    def __init__(self, parameters, names, threshold, seed, rank=10, randomized_p=5, randomized_n_iter=1):
        self.params, self.names, self.seed = list(parameters), list(names), int(seed)
        self.threshold = float(threshold)
        self.rank, self.randomized_p, self.randomized_n_iter = int(rank), int(randomized_p), int(randomized_n_iter)
        self.steps = 0

    @torch.no_grad()
    def clip(self, model):
        grads = [p.grad for p in self.params if p.grad is not None]
        if len(grads) != 6:
            raise RuntimeError("Missing gradient in the six-filter spectral scope")
        if not bool(torch.stack([torch.isfinite(g).all() for g in grads]).all()):
            raise FloatingPointError("Nonfinite spectral target gradients")
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(self.seed + 1000003 + self.steps)
            self._clip_all()
        if not bool(torch.stack([torch.isfinite(g).all() for g in grads]).all()):
            raise FloatingPointError("Nonfinite spectral output gradients")
        self.steps += 1

    def _clip_all(self):
        for param in self.params:
            grad = param.grad.data
            original_shape = grad.shape
            grad_2d = grad.reshape(grad.shape[0], -1)
            clipped_grad, _ = clip_singular_values_randomized_svd(
                grad_2d,
                tau=self.threshold,
                rank=self.rank,
                p=self.randomized_p,
                n_iter=self.randomized_n_iter,
            )
            param.grad.data = clipped_grad.reshape(original_shape)


def build_clipper(cfg, parameters, names):
    """Gradient clipper for cfg.clipping.type. SPECTRA has none: it post-processes the optimizer update."""
    if len(parameters) != 6 or len(names) != 6 or not all(p.ndim == 4 and p.requires_grad for p in parameters):
        raise RuntimeError("Clipping scope must be exactly six trainable convolution filters")
    kind = str(cfg.clipping.type)
    if kind in ("global_norm", "layerwise_norm"):
        return FP32NormClipper(parameters, names, cfg.clipping.threshold, kind)
    if kind == "spectral":
        return IsolatedSpectralClipper(
            parameters, names, cfg.clipping.threshold, cfg.experiment.seed,
            rank=cfg.clipping.r_max,
            randomized_p=cfg.clipping.randomized_p,
            randomized_n_iter=cfg.clipping.randomized_n_iter,
        )
    if kind == "spectra":
        return None
    raise ValueError(f"Unknown clipping.type={kind!r}. Use global_norm, layerwise_norm, spectral or spectra.")
