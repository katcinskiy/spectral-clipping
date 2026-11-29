# GPT-2 (124M) on FineWeb

GPT-2 (124M parameters, random initialization) is trained on FineWeb with the HF Trainer. SGDM, Adam and Muon are compared under norm clipping and under spectral clipping with a fixed threshold and a randomized truncated SVD.

| part | what it reproduces | where |
|---|---|---|
| Hyperparameter sweeps | the tuned learning rates and thresholds | `train.py`, `configs/`, `sweeps/` |
| Three-seed runs | Figure 3 (training loss) and Figure 9 (validation loss) | `final_runs/` |
| Approximation diagnostic | Table 7 (Appendix K) | `rank_diagnostic/` |
| Matched wall-clock time | validation loss at equal tokens and at equal time | `matched_time/` |

All commands below are run from the repository root.

## Setup

**Packages.** `torch`, `transformers`, `accelerate`, `datasets`, `hydra-core`, `omegaconf`, `wandb` and `numpy` for training. `pyarrow` for the held-out set. `matplotlib` and `pandas` for the figures. The runs of the paper used torch 2.11.0 (CUDA 13.0) and one NVIDIA RTX PRO 6000 Blackwell Server Edition GPU per run.

**Training data.** The first 2B GPT-2 tokens of the `sample-10BT` stream of `HuggingFaceFW/fineweb`, packed into blocks of 1,024 tokens:

```bash
python experiments/gpt2_fineweb/prepare_dataset.py --output-dir data/fineweb_2b_len_1024
```

**Training setup.** Sequence length 1,024. Two microbatches of 64 sequences are accumulated per update. Forward and backward passes run under bf16 autocast, and the model is wrapped in `torch.compile`. The learning rate follows a linear warmup and a cosine decay.

**Clipping.** Clipping runs after the backward pass and before the optimizer step.

- `clipping.mode=norm`: the global gradient norm is clipped to `clipping.max_grad_norm`.
- `clipping.mode=spectral`: every parameter except the embeddings (`wte` and `wpe`) is clipped on its own. The singular values of its gradient above `spectral.tau` are set to `spectral.tau`. They are computed with `torch.svd_lowrank` with rank `spectral.rank`, oversampling `spectral.randomized_p` and `spectral.randomized_n_iter` power iterations.

`clipping_fast.py` holds the two clippers that were used. With `spectral.vector_norm=false` (default) a vector-shaped parameter is treated as an n x 1 matrix and goes through the randomized SVD. With `spectral.vector_norm=true` it is scaled by `min(1, tau / norm)` directly, which is the same operator and is faster.

## Hyperparameter sweeps

`train.py` is the training entry point. `sweeps/` holds six Weights & Biases sweeps, one per optimizer and clipping type. Each is a Bayesian search with 50 runs of 2,000 updates that minimizes the training loss.

| optimizer | learning rate | norm threshold | spectral threshold |
|---|---|---|---|
| SGDM | 1e-4 to 0.1 | 0.01 to 5 | 0.001 to 0.1 |
| Adam | 3e-5 to 3e-3 | 0.01 to 5 | 0.001 to 0.1 |
| Muon | 1e-4 to 0.1 | 0.01 to 5 | 0.001 to 0.1 |

```bash
wandb sweep experiments/gpt2_fineweb/sweeps/sweep_sgdm_spectral.yaml
wandb agent <sweep-id>
```

Set `data.tokenized_dataset_path` in `configs/config.yaml` or as a fixed parameter of the sweep.

## Three-seed runs: Figures 3 and 9

Each tuned configuration is run with seeds 0, 1 and 2 for 2,000 updates. The configurations are in `configs/experiment/final_<optimizer>_<arm>.yaml` with full precision.

| optimizer | clipping | learning rate | threshold | rank / oversampling / power iterations | warmup updates | weight decay |
|---|---|---|---|---|---|---|
| SGDM | norm | 0.070387 | 2.1844 | | 200 | 0 |
| SGDM | spectral | 0.094178 | 0.0043422 | 64 / 10 / 2 | 200 | 0 |
| Adam | norm | 0.0011329 | 0.045645 | | 200 | 0 |
| Adam | spectral | 0.0018868 | 0.0073873 | 64 / 10 / 2 | 200 | 0 |
| Muon | norm | 0.012381 | 2.0614 | | 2000 | 0.1 |
| Muon | spectral | 0.013235 | 0.010268 | 8 / 5 / 1 | 2000 | 0.1 |

**Held-out set.** 15,036 blocks of 1,024 tokens from the start of the FineWeb shard `sample/10BT/014_00000.parquet`. The 2B training tokens end before this shard.

```bash
huggingface-cli download HuggingFaceFW/fineweb sample/10BT/014_00000.parquet --repo-type dataset \
    --revision 9bb295ddab0e05d785b879661af7260fed5140fc --local-dir data/fineweb_heldout_source
python experiments/gpt2_fineweb/final_runs/prepare_heldout.py \
    --parquet data/fineweb_heldout_source/sample/10BT/014_00000.parquet --output-dir data/fineweb_heldout
```

**SGDM and Adam.** `final_runs/run.py` trains one run and records the training loss and the elapsed time of every update. A model snapshot is saved every 100 updates and scored afterwards on the whole held-out set:

```bash
DATA=data/fineweb_2b_len_1024
HELDOUT=data/fineweb_heldout/heldout_tokens.uint16
RUNS=outputs/gpt2_fineweb/runs

for optimizer in sgdm adam; do
  for arm in norm spectral; do
    for seed in 0 1 2; do
      python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=1 \
          experiments/gpt2_fineweb/final_runs/run.py --optimizer $optimizer --arm $arm --seed $seed \
          --data $DATA --output $RUNS/${optimizer}_${arm}_seed${seed}
      python experiments/gpt2_fineweb/final_runs/grid_evaluate.py \
          --run-dir $RUNS/${optimizer}_${arm}_seed${seed} --heldout-tokens $HELDOUT --delete-snapshots
    done
  done
done
```

**Muon.** The current weights are scored after every update on one fixed batch of 128 held-out blocks. After training, the last weights are scored on the whole held-out set:

```bash
for arm in norm spectral; do
  for seed in 0 1 2; do
    python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=1 \
        experiments/gpt2_fineweb/final_runs/run.py --optimizer muon --arm $arm --seed $seed \
        --validation per_update --heldout-tokens $HELDOUT \
        --data $DATA --output $RUNS/muon_${arm}_seed${seed}
    python experiments/gpt2_fineweb/final_runs/check_heldout_scoring.py \
        --run-dir $RUNS/muon_${arm}_seed${seed} --heldout-tokens $HELDOUT --full
  done
done
```

Each run needs one GPU and its own new output folder. 2,000 updates took about 28 minutes with norm clipping and about 36 minutes with spectral clipping at rank 64. `--smoke-updates 3` stops a run after three updates.

**Figures and expected output.**

```bash
python experiments/gpt2_fineweb/final_runs/plot_figures.py --runs $RUNS --out outputs/gpt2_fineweb/figures
```

This writes the panels of Figure 3 and Figure 9. Lines are means over the three seeds and bands show the range over the seeds. The script also prints the validation loss after 2,000 updates. The runs of the paper gave (mean ± sample standard deviation over three seeds):

| optimizer | norm clipping | spectral clipping |
|---|---|---|
| SGDM | 6.314 ± 0.005 | 6.215 ± 0.001 |
| Adam | 4.134 ± 0.009 | 4.076 ± 0.005 |
| Muon | 4.241 ± 0.008 | 4.236 ± 0.002 |

Runs are not bitwise reproducible across hardware and library versions. For Adam, the training-loss panel of the paper was drawn from a second set of runs with the same configurations and seeds that saved no snapshots.

## Approximation diagnostic: Table 7

The diagnostic repeats the SGDM spectral-clipping run with seeds 0, 1 and 2 and observes the clipping call. On updates 200, 400, ..., 2000 the gradients of the 48 attention and MLP weight matrices are copied right before and right after the clipping call. The clipped gradient is compared with exact clipping of the same gradient, computed with a full SVD in float64. Three runs give 1,440 matrix samples.

```bash
DIAG=outputs/gpt2_fineweb/diagnostic
for seed in 0 1 2; do
  python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=1 \
      experiments/gpt2_fineweb/rank_diagnostic/run.py --seed $seed --data $DATA --output $DIAG/seed${seed}
done
python experiments/gpt2_fineweb/rank_diagnostic/summarize.py --runs $DIAG
```

The runs of the paper gave:

| quantity | value |
|---|---|
| samples in which singular value 65 exceeds the threshold | 0 of 1,440 |
| largest number of singular values above the threshold in one sample | 39 |
| relative Frobenius error against exact clipping, median | 0.028% |
| relative Frobenius error against exact clipping, 95th percentile | 0.162% |
| relative Frobenius error against exact clipping, maximum | 0.327% |

## Matched wall-clock time

Matched time means the validation loss of the spectral run at the moment when the norm-clipping run with the same seed finishes its 2,000 updates.

The matched-time values come from repeated spectral runs of the same configurations and seeds with `spectral.vector_norm=true` (option `--vector-norm` of `run.py`) and a snapshot every 100 updates. The norm runs of SGDM and Adam are the runs of the previous part. Muon norm clipping is run again with snapshots, because the clock of the Muon runs above contains the scoring after every update.

```bash
TIMING=outputs/gpt2_fineweb/timing_runs

for seed in 0 1 2; do
  for optimizer in sgdm adam muon; do
    python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=1 \
        experiments/gpt2_fineweb/final_runs/run.py --optimizer $optimizer --arm spectral --seed $seed --vector-norm \
        --data $DATA --output $TIMING/${optimizer}_spectral_seed${seed}
    python experiments/gpt2_fineweb/final_runs/grid_evaluate.py \
        --run-dir $TIMING/${optimizer}_spectral_seed${seed} --heldout-tokens $HELDOUT --delete-snapshots
  done
  python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=1 \
      experiments/gpt2_fineweb/final_runs/run.py --optimizer muon --arm norm --seed $seed \
      --data $DATA --output $TIMING/muon_norm_seed${seed}
  python experiments/gpt2_fineweb/final_runs/grid_evaluate.py \
      --run-dir $TIMING/muon_norm_seed${seed} --heldout-tokens $HELDOUT --delete-snapshots
done

python experiments/gpt2_fineweb/matched_time/compare_matched_time.py --optimizer sgdm --norm-runs $RUNS --spectral-runs $TIMING
python experiments/gpt2_fineweb/matched_time/compare_matched_time.py --optimizer adam --norm-runs $RUNS --spectral-runs $TIMING
python experiments/gpt2_fineweb/matched_time/compare_matched_time.py --optimizer muon --norm-runs $TIMING --spectral-runs $TIMING
```

The script prints three clocks. `raw` is the recorded time. `nowrite` replaces the interval after every update that wrote a snapshot by the median update time of the run. `updates` also replaces the first update, which contains compilation. The reported values use the `nowrite` clock. The runs of the paper gave (validation loss, mean ± sample standard deviation over three seeds):

| optimizer | norm clipping, 2,000 updates | spectral clipping, 2,000 updates | spectral clipping, matched time |
|---|---|---|---|
| SGDM | 6.314 ± 0.005 | 6.215 ± 0.001 | 6.221 ± 0.001 |
| Adam | 4.134 ± 0.009 | 4.080 ± 0.009 | 4.114 ± 0.011 |
| Muon | 4.240 ± 0.005 | 4.236 ± 0.003 | 4.258 ± 0.003 |

The spectral values of this table are from the repeated runs, so they differ from the table of the three-seed runs in the last digits. Timings depend on the hardware.

## Files

- `train.py`, `utils.py`: training entry point (Hydra) and helpers.
- `clipping_fast.py`: the two spectral clippers.
- `prepare_dataset.py`: packs the training data.
- `configs/`, `sweeps/`: defaults, the six tuned configurations (`configs/experiment/final_*.yaml`) and the six sweep definitions.
- `final_runs/run.py`: one 2,000-update run with per-update logs and snapshots or per-update validation.
- `final_runs/prepare_heldout.py`, `evaluation_core.py`, `grid_evaluate.py`, `check_heldout_scoring.py`: held-out set and its evaluation.
- `final_runs/plot_figures.py`, `plot_style.py`: the panels of Figures 3 and 9.
- `rank_diagnostic/run.py`, `rank_diagnostic/summarize.py`: the approximation diagnostic and its table.
- `matched_time/compare_matched_time.py`: validation loss at matched tokens and at matched time.
