"""Constant-threshold spectral clippers used for the GPT-2 runs.

Two clippers are defined here. They apply the same operator to matrices.
They differ only in how vector-shaped parameters are handled.

`FastSpectralClipperConst` is the clipper of the three-seed runs behind the
training-loss and validation-loss figures and of the approximation diagnostic.
Every parameter except the embeddings goes through the randomized SVD. A bias
or LayerNorm weight is treated as an n x 1 matrix.

`FastSpectralClipperConstVectorNorm` is the faster clipper of the runs behind
the matched wall-clock comparison. A gradient whose 2-D view has one column or
one row is scaled by min(1, threshold / norm) directly. Matrices go through the
same randomized SVD as before.

For a vector both clippers compute the same quantity up to rounding. The first
clipper also draws random numbers for the vector SVDs. The random test matrices
of the matrix SVDs therefore differ between the two clippers for the same seed,
and training runs agree within seed-to-seed variation, not bitwise.

The clipped gradients of `FastSpectralClipperConst` are the same as those of
`SpectralClipperConst(method="randomized_svd")` in the root `clipping.py`.
"""
import torch


@torch.no_grad()
def svd_randomized_torch(
    A: torch.Tensor,
    k: int,
    p: int = 5,
    n_iter: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Randomized SVD via torch.svd_lowrank."""
    m, n = A.shape
    k_eff = min(k, m, n)
    q = min(k_eff + p, m, n)
    U, S, V = torch.svd_lowrank(A, q=q, niter=n_iter)
    return U[:, :k_eff], S[:k_eff], V[:, :k_eff]


@torch.no_grad()
def clip_singular_values_randomized_svd(
    B: torch.Tensor,
    tau: float,
    rank: int,
    p: int = 5,
    n_iter: int = 1,
) -> tuple[torch.Tensor, float, int]:
    """
    Clip singular values using randomized SVD.
    Returns: (clipped_matrix, max_sv, num_clipped)
    """
    input_dtype = B.dtype
    # torch.svd_lowrank is unstable/not fully supported for bf16/fp16 in some paths.
    # Compute clipping in fp32 and cast back to original dtype.
    B_work = B.float() if input_dtype in (torch.float16, torch.bfloat16) else B

    k = min(rank, B_work.shape[0], B_work.shape[1])
    U, S, V = svd_randomized_torch(B_work, k=k, p=p, n_iter=n_iter)
    max_sv = S[0].item() if S.numel() > 0 else 0.0
    num_clipped = int((S > tau).sum().item()) if S.numel() > 0 else 0
    S_clipped = torch.clamp(S, max=tau)
    delta = S_clipped - S
    clipped = B_work + (U * delta) @ V.T
    if clipped.dtype != input_dtype:
        clipped = clipped.to(input_dtype)
    return clipped, max_sv, num_clipped


class FastSpectralClipperConst:
    """
    Fast gradient clipper using randomized SVD with a fixed spectral threshold.
    """

    def __init__(
        self,
        model,
        threshold: float,
        r_max: int = 5,
        randomized_p: int = 5,
        randomized_n_iter: int = 1,
    ):
        self.threshold = float(threshold)
        self.r_max = r_max
        self.randomized_p = randomized_p
        self.randomized_n_iter = randomized_n_iter

        self.param_names = set()
        for param_name, param in model.named_parameters():
            is_embedding = (
                ('word_embeddings' in param_name or
                 'position_embeddings' in param_name or
                 'token_type_embeddings' in param_name or
                 'embed_tokens' in param_name or
                 'lm_head' in param_name or
                 'wpe' in param_name or
                 'wte' in param_name) and
                'LayerNorm' not in param_name
            )
            if not is_embedding:
                self.param_names.add(param_name)

    @torch.no_grad()
    def clip(self, model):
        """
        Clip gradients using randomized SVD with a fixed threshold.
        """
        for param_name, param in model.named_parameters():
            if param.grad is None:
                continue

            if param_name not in self.param_names:
                continue

            grad = param.grad.data
            original_shape = grad.shape
            grad_2d = grad.reshape(grad.shape[0], -1)

            clipped_grad, _, _ = clip_singular_values_randomized_svd(
                grad_2d,
                tau=self.threshold,
                rank=self.r_max,
                p=self.randomized_p,
                n_iter=self.randomized_n_iter,
            )
            param.grad.data = clipped_grad.reshape(original_shape)


class FastSpectralClipperConstVectorNorm(FastSpectralClipperConst):
    """
    Same clipper with vector-shaped parameters clipped by their norm.
    """

    @torch.no_grad()
    def clip(self, model):
        """
        Clip gradients using randomized SVD with a fixed threshold.

        A gradient whose 2-D view has one column or one row (biases, LayerNorm weights) has a single
        singular value, equal to its Euclidean norm, and the rank-1 randomized SVD is exact for it.
        Clipping that value to the threshold is the same as scaling the gradient by
        min(1, threshold / norm), which is computed directly here instead of through an SVD call.
        Matrices go through the randomized SVD exactly as before.
        """
        for param_name, param in model.named_parameters():
            if param.grad is None:
                continue

            if param_name not in self.param_names:
                continue

            grad = param.grad.data
            original_shape = grad.shape
            grad_2d = grad.reshape(grad.shape[0], -1)

            if min(grad_2d.shape) == 1:
                norm = torch.linalg.vector_norm(grad, dtype=torch.float32)
                scale = torch.where(norm > self.threshold, self.threshold / norm, torch.ones_like(norm))
                # In fp32 and cast once, like the SVD path (for fp32 gradients both casts are no-ops).
                param.grad.data = (grad.float() * scale).to(grad.dtype)
                continue

            clipped_grad, _, _ = clip_singular_values_randomized_svd(
                grad_2d,
                tau=self.threshold,
                rank=self.r_max,
                p=self.randomized_p,
                n_iter=self.randomized_n_iter,
            )
            param.grad.data = clipped_grad.reshape(original_shape)
