# GPT-2 (124M) on FineWeb

GPT-2 (124M parameters, random initialization) is trained on FineWeb with the HF Trainer. SGDM, Adam and Muon are compared under norm clipping and under spectral clipping with a fixed threshold and a randomized truncated SVD.

This folder contains four parts.

| part | what it reproduces | where |
|---|---|---|
| Hyperparameter sweeps | the tuned learning rates and thresholds | `train.py`, `configs/`, `sweeps/` |
| Three-seed runs | Figure 3 (training loss) and Figure 9 (validation loss) | `final_runs/` |
| Approximation diagnostic | Table 7 (Appendix K) | `rank_diagnostic/` |
| Matched tokens and matched time | validation loss at equal tokens and at equal wall-clock time | `matched_time/` |

All commands below are run from the repository root.

## Setup

**Packages.** `torch`, `transformers`, `accelerate`, `datasets`, `hydra-core`, `omegaconf`, `wandb` and `numpy` for training. `pyarrow` for the held-out set. `matplotlib` and `pandas` for the figures. `torch.optim.Muon` is needed for the Muon runs.

The runs of the paper logged torch 2.11.0 (CUDA 13.0), accelerate 1.13.0, datasets 4.8.5, hydra-core 1.3.2 and omegaconf 2.3.0. The SGDM and Muon runs and the diagnostic used transformers 5.7.0. The Adam runs used transformers 5.4.0. Every run used one NVIDIA RTX PRO 6000 Blackwell Server Edition GPU.

**Training data.** The first 2B GPT-2 tokens of the `sample-10BT` stream of `HuggingFaceFW/fineweb`, packed into blocks of 1,024 tokens (1,953,125 blocks):

```bash
python experiments/gpt2_fineweb/prepare_dataset.py --output-dir data/fineweb_2b_len_1024
```

**Training setup shared by all parts.** Sequence length 1,024. Two microbatches of 64 sequences are accumulated per update, so one update sees 128 sequences (131,072 token slots). Forward and backward passes run under bf16 autocast, parameters and gradients are fp32, and the model is wrapped in `torch.compile`. The learning rate follows a linear warmup and a cosine decay.

**Clipping.** Clipping runs after the backward pass and before the optimizer step.

- `clipping.mode=norm`: the global gradient norm is clipped to `clipping.max_grad_norm`.
- `clipping.mode=spectral`: every parameter except the embeddings (`wte`, which is tied to the LM head, and `wpe`) is clipped on its own. The singular values of its gradient above `spectral.tau` are set to `spectral.tau`. They are computed with `torch.svd_lowrank` with rank `spectral.rank`, oversampling `spectral.randomized_p` and `spectral.randomized_n_iter` power iterations. Only the top `spectral.rank` singular values are processed. GPT-2 has 48 clipped weight matrices and 98 clipped vectors (biases and LayerNorm weights).

`clipping_fast.py` holds the two clippers that were used. `spectral.vector_norm` selects between them.

- `spectral.vector_norm=false` (default): `FastSpectralClipperConst`. A vector is treated as an n x 1 matrix and goes through the randomized SVD like every matrix.
- `spectral.vector_norm=true`: `FastSpectralClipperConstVectorNorm`. A vector is scaled by `min(1, tau / norm)` directly. Matrices go through the same code as before.

The single singular value of an n x 1 matrix is its norm, so both clippers apply the same operator. The second one is faster. See the note on the clippers in the last part.

## Hyperparameter sweeps

`train.py` is the training entry point. It reads `configs/config.yaml` and one of `configs/experiment/norm.yaml` and `configs/experiment/spectral.yaml`. The training length is set by `training.max_train_tokens`, or by `training.max_steps` if it is not null.

`sweeps/` holds six Weights & Biases sweeps, one per optimizer (SGDM, Adam, Muon) and clipping type. Each is a Bayesian search with 50 runs that minimizes the training loss.

| optimizer | learning rate | norm threshold | spectral threshold |
|---|---|---|---|
| SGDM | 1e-4 to 0.1 | 0.01 to 5 | 0.001 to 0.1 |
| Adam | 3e-5 to 3e-3 | 0.01 to 5 | 0.001 to 0.1 |
| Muon | 1e-4 to 0.1 | 0.01 to 5 | 0.001 to 0.1 |

```bash
wandb sweep experiments/gpt2_fineweb/sweeps/sweep_sgdm_spectral.yaml
wandb agent <sweep-id>
```

The sweep files do not set the data path or the training length. Set `data.tokenized_dataset_path` in `configs/config.yaml` or as a fixed parameter of the sweep. The tuning runs lasted 2,000 updates (`training.max_train_tokens=262144000`). The Muon sweeps ran with `training.warmup_steps=2000`, `training.weight_decay=0.1` and, for spectral clipping, rank 8, oversampling 5 and one power iteration.

## Three-seed runs: Figures 3 and 9

Each tuned configuration is run with seeds 0, 1 and 2 for 2,000 updates (262,144,000 token slots). The configurations are in `configs/experiment/final_<optimizer>_<arm>.yaml` with full precision.

| optimizer | clipping | learning rate | threshold | rank / oversampling / power iterations | warmup updates | weight decay |
|---|---|---|---|---|---|---|
| SGDM | norm | 0.070387 | 2.1844 | | 200 | 0 |
| SGDM | spectral | 0.094178 | 0.0043422 | 64 / 10 / 2 | 200 | 0 |
| Adam | norm | 0.0011329 | 0.045645 | | 200 | 0 |
| Adam | spectral | 0.0018868 | 0.0073873 | 64 / 10 / 2 | 200 | 0 |
| Muon | norm | 0.012381 | 2.0614 | | 2000 | 0.1 |
| Muon | spectral | 0.013235 | 0.010268 | 8 / 5 / 1 | 2000 | 0.1 |

SGDM uses momentum 0.9. Adam is `torch.optim.AdamW` with betas (0.9, 0.999) and eps 1e-8. Muon is `torch.optim.Muon` with momentum 0.9 on the 2-D weights except `wte`, `wpe` and `lm_head`. The remaining parameters use AdamW with betas (0.9, 0.99) and the same learning rate. The cosine schedule ends at update 2,000. All spectral runs of this part use `spectral.vector_norm=false`.

### Held-out set

The validation set is 15,036 blocks of 1,024 tokens (15,358,830 non-EOS targets) from the start of the FineWeb shard `sample/10BT/014_00000.parquet`. The 2B training tokens end before this shard. Download the shard at revision `9bb295ddab0e05d785b879661af7260fed5140fc` and pack it:

```bash
huggingface-cli download HuggingFaceFW/fineweb sample/10BT/014_00000.parquet --repo-type dataset \
    --revision 9bb295ddab0e05d785b879661af7260fed5140fc --local-dir data/fineweb_heldout_source
python experiments/gpt2_fineweb/final_runs/prepare_heldout.py \
    --parquet data/fineweb_heldout_source/sample/10BT/014_00000.parquet --output-dir data/fineweb_heldout
```

The script checks the SHA-256 of the shard and of the token file it writes against the files of the paper runs.

### Runs

`final_runs/run.py` trains one run with `train.py` and records the unrounded training loss and the elapsed time of every update in `training.jsonl`. Each run needs one GPU and its own new output folder.

SGDM and Adam save a model snapshot every 100 updates. The snapshots are scored afterwards on the whole held-out set in fp32:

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

Muon is scored after every update instead. The current weights are evaluated on one fixed batch of 128 held-out blocks, in eval mode under bf16 autocast. The batch of update t is the same for every arm and seed. The validation curve then has one point per update and is smoothed like the training loss. After training, the last weights are scored on the whole held-out set in fp32:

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

The 18 runs are independent and can run in parallel, one GPU each. On a cluster, put the two commands of one run into a job script that requests one GPU. On the GPU of the paper runs, 2,000 updates took about 28 minutes with norm clipping and about 36 minutes with spectral clipping at rank 64. `--smoke-updates 3` stops a run after three updates as a check of the installation.

Files of one run:

| file | content |
|---|---|
| `resolved_config.json` | the full configuration |
| `training.jsonl` | one row per update: `loss_raw_update`, `elapsed_seconds`, learning rates, and `heldout_loss` for `--validation per_update` |
| `hf_logs.jsonl` | the log entries of the HF Trainer |
| `completed.json` | written when all 2,000 updates are done |
| `grid_evaluation/grid_summary.json` | validation loss at updates 100, 200, ..., 2000 (SGDM, Adam) |
| `heldout_check.json` | validation loss of the last weights on the whole held-out set (Muon) |

### Figures and expected output

```bash
python experiments/gpt2_fineweb/final_runs/plot_figures.py --runs $RUNS --out outputs/gpt2_fineweb/figures
```

This writes the three training-loss panels of Figure 3 and the three validation-loss panels of Figure 9 as PDF and PNG. Lines are means over the three seeds and bands show the range over the seeds. The script also prints the validation loss after 2,000 updates. The runs of the paper gave (mean ± sample standard deviation over three seeds):

| optimizer | norm clipping | spectral clipping |
|---|---|---|
| SGDM | 6.314 ± 0.005 | 6.215 ± 0.001 |
| Adam | 4.134 ± 0.009 | 4.076 ± 0.005 |
| Muon | 4.241 ± 0.008 | 4.236 ± 0.002 |

Runs are not bitwise reproducible across hardware and library versions. Expect small deviations.

For Adam, the training-loss panel of the paper was drawn from a second set of runs with the same configurations and seeds that saved no snapshots. Here one set of runs gives both panels.

## Approximation diagnostic: Table 7

The diagnostic measures how well the truncated SVD (rank 64) reproduces exact spectral clipping during training. It repeats the SGDM spectral-clipping run (rank 64, oversampling 10, two power iterations, threshold 0.0043421663) with seeds 0, 1 and 2 and observes the clipping call. Training itself is unchanged. On updates 200, 400, ..., 2000 the gradients of the 48 attention and MLP weight matrices are copied to the CPU right before and right after the clipping call. The clipped gradient is then compared with exact clipping of the same gradient, computed with a full SVD in float64. Three runs give 1,440 matrix samples.

```bash
DIAG=outputs/gpt2_fineweb/diagnostic
for seed in 0 1 2; do
  python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=1 \
      experiments/gpt2_fineweb/rank_diagnostic/run.py --seed $seed --data $DATA --output $DIAG/seed${seed}
done
python experiments/gpt2_fineweb/rank_diagnostic/summarize.py --runs $DIAG
```

Each run writes `matrix_rows.jsonl` (one row per matrix sample), `steps.jsonl` (one row per update) and `completed.json`. No gradients and no model weights are saved. The exact SVDs run on the CPU and add a few minutes to a run. `summarize.py` prints the table. The runs of the paper gave:

| quantity | value |
|---|---|
| samples in which singular value 65 exceeds the threshold | 0 of 1,440 |
| largest number of singular values above the threshold in one sample | 39 |
| relative Frobenius error against exact clipping, median | 0.028% |
| relative Frobenius error against exact clipping, 95th percentile | 0.162% |
| relative Frobenius error against exact clipping, maximum | 0.327% |

## Matched tokens and matched wall-clock time

Every update processes the same number of token slots in both arms, so matched tokens means the validation loss after 2,000 updates. Matched time means the validation loss of the spectral run at the moment when the norm-clipping run with the same seed finishes its 2,000 updates. An update with spectral clipping takes longer, so fewer updates fit into that time.

**Note on the clippers.** The runs behind Figures 3 and 9 and the diagnostic used `FastSpectralClipperConst` (`spectral.vector_norm=false`). The matched-time values below come from repeated runs of the same configurations and seeds with `FastSpectralClipperConstVectorNorm` (`spectral.vector_norm=true`, option `--vector-norm` of `run.py`). The two clippers differ only for vector-shaped parameters, where the second one divides by the norm instead of calling the randomized SVD. The first clipper also draws random numbers for the vector SVDs, so the two kinds of runs do not see the same random test matrices and agree within seed-to-seed variation, not bitwise.

`matched_time/check_clippers.py` compares the two clippers on GPT-2 (124M) gradients and times one clipping call (one GPU, no data needed):

```bash
python experiments/gpt2_fineweb/matched_time/check_clippers.py --output outputs/gpt2_fineweb/check_clippers.json
```

In our run the clipped matrices were bitwise equal for the same random draws, and the clipped fp32 vectors agreed up to a relative difference below 1.5e-5. One clipping call took 284 ms with the first clipper and 215 ms with the second at rank 64, oversampling 10 and two power iterations. At rank 8, oversampling 5 and one power iteration it took 111 ms and 62 ms.

**Runs.** The spectral runs are repeated with the faster clipper and with a snapshot every 100 updates. The norm runs of SGDM and Adam are the runs of the previous part. The Muon runs of the previous part have no snapshots and their clock contains the scoring after every update, so Muon norm clipping is run again with snapshots.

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
```

Run `grid_evaluate.py` after training has finished, as above, so that the scoring is not part of the training clock. Runs that are compared should use the same kind of GPU.

**Comparison.**

```bash
python experiments/gpt2_fineweb/matched_time/compare_matched_time.py --optimizer sgdm --norm-runs $RUNS --spectral-runs $TIMING
python experiments/gpt2_fineweb/matched_time/compare_matched_time.py --optimizer adam --norm-runs $RUNS --spectral-runs $TIMING
python experiments/gpt2_fineweb/matched_time/compare_matched_time.py --optimizer muon --norm-runs $TIMING --spectral-runs $TIMING
```

`elapsed_seconds` starts right before training and is stamped at the end of every update, after a CUDA synchronize. It contains compilation and the writing of snapshots. The writing time depends on the file system and not on the method. The script therefore prints three clocks. `raw` is the recorded time. `nowrite` replaces the interval after every update that wrote a snapshot by the median update time of the run. `updates` also replaces the first update, which contains compilation. The validation loss at a time is interpolated linearly between the snapshots 100 updates apart.

The reported matched-time values use the `nowrite` clock. The runs of the paper gave (validation loss, mean ± sample standard deviation over three seeds):

| optimizer | norm clipping, 2,000 updates | spectral clipping, 2,000 updates | spectral clipping, matched time |
|---|---|---|---|
| SGDM | 6.314 ± 0.005 | 6.215 ± 0.001 | 6.221 ± 0.001 |
| Adam | 4.134 ± 0.009 | 4.080 ± 0.009 | 4.114 ± 0.011 |
| Muon | 4.240 ± 0.005 | 4.236 ± 0.003 | 4.258 ± 0.003 |

All spectral values of this table are from the repeated runs with the faster clipper. They differ from the table of the three-seed runs in the last digits because they are other runs. The Muon norm value is from the Muon norm runs with snapshots. Timings depend on the hardware.

## Files

- `train.py`, `utils.py`: training entry point (Hydra) and helpers.
- `clipping_fast.py`: the two spectral clippers.
- `prepare_dataset.py`: packs the training data.
- `configs/config.yaml`, `configs/experiment/norm.yaml`, `configs/experiment/spectral.yaml`: defaults and the two clipping types for the sweeps.
- `configs/experiment/final_*.yaml`: the six tuned configurations of the three-seed runs.
- `sweeps/`: the six sweep definitions.
- `final_runs/run.py`: one 2,000-update run with per-update logs and snapshots or per-update validation.
- `final_runs/prepare_heldout.py`: packs the held-out set.
- `final_runs/evaluation_core.py`, `final_runs/grid_evaluate.py`, `final_runs/check_heldout_scoring.py`: held-out evaluation.
- `final_runs/plot_figures.py`, `final_runs/plot_style.py`: the panels of Figures 3 and 9.
- `rank_diagnostic/run.py`, `rank_diagnostic/summarize.py`: the approximation diagnostic and its table.
- `matched_time/check_clippers.py`: comparison and timing of the two clippers.
- `matched_time/compare_matched_time.py`: validation loss at matched tokens and at matched time.
