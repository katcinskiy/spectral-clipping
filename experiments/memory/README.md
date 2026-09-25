# Memory overhead

Reproduces **Table 5** in **Appendix H ("Memory Overhead")**: the peak GPU memory of one AdamW training step of GPT-2 at four model sizes, with spectral clipping and with standard norm clipping.

## Protocol

- **Models**: randomly initialized HF `GPT2LMHeadModel` (SDPA attention, fp32 weights):

  | `--model`     | size  | layers | heads | width | microbatch | accumulation |
  |---------------|-------|-------:|------:|------:|-----------:|-------------:|
  | `gpt2`        | 124M  | 12     | 12    | 768   | 64         | 2            |
  | `gpt2-medium` | 355M  | 24     | 16    | 1024  | 16         | 8            |
  | `gpt2-large`  | 774M  | 36     | 20    | 1280  | 8          | 16           |
  | `gpt2-xl`     | 1.56B | 48     | 25    | 1600  | 4          | 32           |

- **Step**: global batch 128 sequences of length 1024. Each microbatch runs under bf16 autocast, and gradient accumulation fills the global batch. The model is wrapped in `torch.compile`. The optimizer is AdamW (lr 1e-4, other settings default). Inputs are random tokens (seed 42), because memory does not depend on the data, so no dataset is needed.
- **Clipping** (`--mode`):
  - `norm`: `torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)`.
  - `spectral`: constant-threshold spectral clipping with a randomized truncated SVD (`torch.svd_lowrank`), rank `r = 64`, oversampling `randomized_p = 10`, `randomized_n_iter = 2` power iterations, threshold 0.01. Embeddings (`wte`, which is tied to the LM head, and `wpe`) are skipped. Every other parameter is clipped, and 1-D parameters (biases, LayerNorm) are treated as `n x 1` matrices. The threshold has no effect on memory, because the low-rank correction is computed and added for every matrix.
- **Measurement**: one warm-up step (`torch.compile`, AdamW state allocation, clipping kernels) comes first. The next full step is then measured in three phases, with `torch.cuda.reset_peak_memory_stats()` before each phase: forward/backward over all microbatches, then clipping, then `optimizer.step()`. All values come from `torch.cuda.max_memory_allocated()` and `torch.cuda.memory_allocated()`, i.e. tensors held by PyTorch's caching allocator, not reserved or `nvidia-smi` memory.

## How to run

You need one CUDA GPU, PyTorch and `transformers`. Parameters, gradients and the two AdamW moments alone take 16 bytes per parameter (about 23 GiB for `gpt2-xl`), and activations come on top of that.

```bash
cd experiments/memory

# All four models x {norm, spectral}, one process per run.
bash run_all.sh

# A single configuration.
python measure_training_memory.py --model gpt2-xl --mode spectral --rank 64
```

`run_all.sh` reads the optional environment variables `OUT_DIR` (default `./memory_results`), `MODELS`, `MODES`, `RANK` and `PYTHON`, for example `MODELS="gpt2 gpt2-medium" MODES=spectral bash run_all.sh`. On a cluster, submit `bash run_all.sh` from a job script that requests one GPU.

## Output

Each run prints one line (all memory values in MiB = 1024^2 bytes):

```
RESULT model=gpt2-xl mode=spectral rank=64 microbatch=4 accumulation=32 parameters=... forward_backward_peak_MiB=... before_clip_MiB=... clip_peak_MiB=... clip_workspace_MiB=... optimizer_peak_MiB=... training_peak_MiB=...
```

`run_all.sh` saves each run's full log to `OUT_DIR/<model>_<mode>.log`, collects the `RESULT` lines in `OUT_DIR/results.txt`, and writes `nvidia-smi` output to `OUT_DIR/nvidia-smi.txt`.

| field | meaning |
|-------|---------|
| `parameters` | number of unique parameters (the LM head is tied to `wte`) |
| `forward_backward_peak_MiB` | peak during the forward/backward passes of all microbatches |
| `before_clip_MiB` | memory in use right before clipping (weights, accumulated gradients, AdamW state) |
| `clip_peak_MiB` | peak during the clipping call |
| `clip_workspace_MiB` | `clip_peak - before_clip`: extra memory the clipping routine allocates on top of what is already in use |
| `optimizer_peak_MiB` | peak during `optimizer.step()` |
| `training_peak_MiB` | peak of the whole step, i.e. the maximum of the three phase peaks |

For each model, Table 5 reports the peak memory of the whole step (`training_peak_MiB`) and the clip workspace (`clip_workspace_MiB`) under both clipping modes. The overhead of spectral clipping is the difference between its `training_peak_MiB` and the value for norm clipping. For spectral clipping, most of the workspace comes from the dense correction `(U * delta) @ V.T` and the new gradient it produces. That is about two fp32 copies of the largest weight matrix. The truncated-SVD factors themselves take only `O((m + n)(r + p))`. Absolute numbers depend on the GPU and on the CUDA, PyTorch and `transformers` versions. Table 5 was measured on one NVIDIA RTX PRO 6000 Blackwell Server Edition GPU. A rerun of all eight configurations on the same machine, which logged torch 2.11.0+cu130 (CUDA 13.0) and transformers 5.7.0, gave the same peak memory for every configuration.

## Files

- `measure_training_memory.py`: one measurement (`--model`, `--mode`, `--rank`, and `--no-compile` for debugging only).
- `run_all.sh`: runs all models and modes.
- `clipping_fast.py`: the spectral clipper that was used for the table (`FastSpectralClipperConst`). It gives the same clipped gradients as `SpectralClipperConst(method="randomized_svd")` in the root `clipping.py`. Its temporaries live for slightly different times, however (for example, `S_clipped` stays alive during the dense update, and the root version keeps the previous matrix's SVD factors until the next one is computed). The workspace is exactly what this experiment measures, so the original code is kept here unchanged.
