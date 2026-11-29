"""One GPT-2 (124M) run of 2,000 updates with a tuned configuration. No tuning and no resume.

The run trains with `train.py` of the parent folder. The configuration is
`configs/experiment/final_<optimizer>_<arm>.yaml`. This driver adds what the training script
does not record:

- `training.jsonl`: one row per update with the unrounded training loss and the elapsed time.
- `--validation snapshots`: a model snapshot every 100 updates, scored later by `grid_evaluate.py`.
- `--validation per_update`: after every update the current weights are scored on one fixed batch
  of 128 held-out blocks. The snapshot of the last update is kept for `check_heldout_scoring.py`.

Launch (one GPU, one process):

    python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=1 \\
        experiments/gpt2_fineweb/final_runs/run.py --optimizer sgdm --arm spectral --seed 0 \\
        --data DATA_DIR --output runs/sgdm_spectral_seed0
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import sys
import time

HERE = Path(__file__).resolve().parent
EXPERIMENT_DIR = HERE.parent
STEPS, MICRO_BATCH, ACCUMULATION, SEQUENCE = 2000, 64, 2, 1024
SLOTS_PER_UPDATE = MICRO_BATCH * ACCUMULATION * SEQUENCE
TOTAL_SLOTS = STEPS * SLOTS_PER_UPDATE
SNAPSHOT_EVERY = 100
# Warmup updates of the tuned configurations. Muon warms up over the whole run.
WARMUP_UPDATES = {"sgdm": 200, "adam": 200, "muon": 2000}
# Held-out text: 15,036 blocks of 1,024 tokens written by prepare_heldout.py. The batch scored after
# update t is the same for every arm and seed: blocks order[(t-1)*128 : t*128] of fixed permutations,
# one permutation per pass.
HELDOUT_SHA256 = "cf1f74aec403285c0612b9a908feda1fa64f0bf84ee8979afd913dc5fb839a02"
HELDOUT_BLOCKS, HELDOUT_BATCH, HELDOUT_CHUNK, HELDOUT_ORDER_SEED, EOS = 15036, 128, 32, 20261114, 50256


def heldout_block_order():
    """Block indices for all updates. Uses its own generators, so no global RNG state is touched."""
    import numpy as np
    passes = math.ceil(STEPS * HELDOUT_BATCH / HELDOUT_BLOCKS)
    return np.concatenate([np.random.default_rng(HELDOUT_ORDER_SEED + index).permutation(HELDOUT_BLOCKS)
                           for index in range(passes)])


def heldout_blocks_for_update(order, step):
    import numpy as np
    return np.sort(order[(step - 1) * HELDOUT_BATCH: step * HELDOUT_BATCH])


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def clean_json(value):
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {str(key): clean_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(item) for item in value]
    return value


def write_json(path, value):
    Path(path).write_text(json.dumps(clean_json(value), indent=2, allow_nan=False) + "\n")


def make_config(optimizer, arm, seed, data, output, vector_norm):
    """Tuned configuration from configs/, with the seed and the paths of this run."""
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    with initialize_config_dir(config_dir=str(EXPERIMENT_DIR / "configs"), version_base=None):
        cfg = compose(config_name="config",
                      overrides=[f"experiment=final_{optimizer}_{arm}", f"training.seed={seed}"])
    cfg.training.output_dir = str(output / "trainer")
    cfg.data.tokenized_dataset_path = str(data)
    cfg.spectral.vector_norm = bool(vector_norm)
    resolved = OmegaConf.to_container(cfg, resolve=True)
    training = resolved["training"]
    if (resolved["optimizer"]["type"] != optimizer or resolved["clipping"]["mode"] != arm
            or training["max_steps"] != STEPS or training["max_train_tokens"] != TOTAL_SLOTS
            or training["per_device_train_batch_size"] != MICRO_BATCH
            or training["gradient_accumulation_steps"] != ACCUMULATION
            or training["warmup_steps"] != WARMUP_UPDATES[optimizer]
            or training["lr_scheduler_type"] != "cosine" or training["save_strategy"] != "no"
            or not training["bf16"] or not training["torch_compile"]
            or resolved["data"]["sequence_length"] != SEQUENCE or resolved["model"]["init_from_pretrained"]
            or resolved["wandb"]["enabled"]):
        raise RuntimeError("The composed configuration is not the fixed 2,000-update configuration")
    return cfg, resolved


class Recorder:
    def __init__(self, root):
        self.root, self.handles = root, {}

    def append(self, name, row):
        if name not in self.handles:
            self.handles[name] = (self.root / (name + ".jsonl")).open("x", buffering=1)
        self.handles[name].write(json.dumps(clean_json(row), allow_nan=False) + "\n")

    def close(self):
        for stream in self.handles.values():
            stream.flush()
            stream.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--optimizer", choices=("sgdm", "adam", "muon"), required=True)
    parser.add_argument("--arm", choices=("norm", "spectral"), required=True)
    parser.add_argument("--seed", type=int, choices=(0, 1, 2), required=True)
    parser.add_argument("--data", type=Path, required=True,
                        help="Tokenized training set written by prepare_dataset.py")
    parser.add_argument("--output", type=Path, required=True, help="New folder for this run")
    parser.add_argument("--validation", choices=("snapshots", "per_update"), default="snapshots")
    parser.add_argument("--heldout-tokens", type=Path,
                        help="heldout_tokens.uint16 written by prepare_heldout.py (needed for per_update)")
    parser.add_argument("--vector-norm", action="store_true",
                        help="Spectral arm only: use the faster clipper that clips vectors by their norm")
    parser.add_argument("--smoke-updates", type=int,
                        help="Integration check only. Stops after this many updates and keeps the 2,000-update schedule")
    options = parser.parse_args()
    if options.validation == "per_update" and options.heldout_tokens is None:
        parser.error("--validation per_update needs --heldout-tokens")
    if options.vector_norm and options.arm != "spectral":
        parser.error("--vector-norm applies to the spectral arm only")
    if options.smoke_updates is not None and not 1 <= options.smoke_updates < STEPS:
        parser.error("--smoke-updates must be between 1 and 1999")
    phase = "smoke" if options.smoke_updates else "benchmark"
    required_updates = options.smoke_updates or STEPS
    per_update = options.validation == "per_update"
    output = options.output.resolve()
    if output.exists():
        raise FileExistsError(f"No overwrite/resume allowed: {output}")
    output.mkdir(parents=True)
    recorder = Recorder(output)
    instance = {}
    try:
        sys.path.insert(0, str(EXPERIMENT_DIR))
        import numpy as np
        import torch
        import torch.nn.functional as F
        from transformers import TrainerCallback
        import train as training
        if int(os.environ.get("WORLD_SIZE", "1")) != 1:
            raise RuntimeError("Only WORLD_SIZE=1 is permitted")
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Exactly one visible CUDA GPU is required")
        os.environ["WANDB_DISABLED"] = "true"
        os.environ["WANDB_MODE"] = "disabled"
        cfg, resolved = make_config(options.optimizer, options.arm, options.seed, options.data.resolve(),
                                    output, options.vector_norm)
        write_json(output / "resolved_config.json", resolved)
        software = {name: importlib.metadata.version(name) for name in
                    ("torch", "transformers", "accelerate", "datasets", "hydra-core", "omegaconf", "numpy")}

        @contextmanager
        def preserve_rng():
            python_state, numpy_state = random.getstate(), np.random.get_state()
            cpu_state = torch.get_rng_state()
            cuda_states = torch.cuda.get_rng_state_all()
            try:
                yield
            finally:
                random.setstate(python_state)
                np.random.set_state(numpy_state)
                torch.set_rng_state(cpu_state)
                torch.cuda.set_rng_state_all(cuda_states)

        if per_update:
            if file_sha256(options.heldout_tokens) != HELDOUT_SHA256:
                raise RuntimeError("Held-out token file differs from the validation set of the paper runs")
            heldout_tokens = np.memmap(options.heldout_tokens, mode="r", dtype=np.uint16,
                                       shape=(HELDOUT_BLOCKS, SEQUENCE))
            heldout_order = heldout_block_order()

        def heldout_loss(trainer, step):
            """Summed NLL and number of non-EOS targets on the held-out batch assigned to this update.
            Weights are not changed. Dropout is off. No random numbers are drawn."""
            module = trainer.accelerator.unwrap_model(trainer.model, keep_torch_compile=False)
            blocks = heldout_blocks_for_update(heldout_order, step)
            if len(blocks) != HELDOUT_BATCH:
                raise RuntimeError("Held-out batch has an unexpected size")
            was_training = module.training
            module.eval()
            total = torch.zeros((), dtype=torch.float64, device="cuda")
            count = torch.zeros((), dtype=torch.int64, device="cuda")
            try:
                with torch.no_grad():
                    for begin in range(0, HELDOUT_BATCH, HELDOUT_CHUNK):
                        batch = np.asarray(heldout_tokens[blocks[begin:begin + HELDOUT_CHUNK]], dtype=np.int64)
                        ids = torch.from_numpy(batch).to("cuda")
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            logits = module(input_ids=ids, use_cache=False).logits[:, :-1]
                        target = ids[:, 1:].reshape(-1)
                        losses = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), target, reduction="none")
                        keep = target != EOS
                        total += losses[keep].double().sum()
                        count += keep.sum()
                        del logits, losses, ids, target, keep
            finally:
                module.train(was_training)
            return float(total.item()), int(count.item())

        class TimingCallback(TrainerCallback):
            def on_step_end(self, args, state, control, **kwargs):
                trainer = instance["trainer"]
                torch.cuda.synchronize()
                stamp = time.monotonic()
                elapsed = stamp - instance["start_monotonic"]
                step = int(state.global_step)
                if step != trainer._last_recorded_step + 1 or step > required_updates:
                    raise RuntimeError("Unexpected optimizer-update count/order")
                if trainer.accelerator.optimizer_step_was_skipped:
                    raise RuntimeError("An optimizer step was skipped. The token/update budget is not satisfied")
                if len(trainer._pending_losses) != ACCUMULATION or trainer._completed_microsteps != step*ACCUMULATION:
                    raise RuntimeError("Gradient accumulation did not produce exactly two microsteps per update")
                losses = [float(value.item()) for value in trainer._pending_losses]
                raw_loss = math.fsum(losses)
                if not all(math.isfinite(value) for value in losses) or not math.isfinite(raw_loss):
                    recorder.append("training", dict(step=step, elapsed_seconds=elapsed, loss_microstep_returns=losses, status="nonfinite_loss"))
                    raise FloatingPointError("Nonfinite raw training loss")
                trainer._pending_losses.clear()
                trainer._loss_ema = raw_loss if trainer._loss_ema is None else .01*raw_loss+.99*trainer._loss_ema
                trainer._last_recorded_step = step
                if trainer._token_slots_seen != step*SLOTS_PER_UPDATE:
                    raise RuntimeError("Token-slot count does not match completed updates")
                row = dict(step=step, elapsed_seconds=elapsed, monotonic_seconds=stamp,
                           completed_microsteps=trainer._completed_microsteps, token_slots_seen=trainer._token_slots_seen,
                           loss_raw_update=raw_loss, loss_microstep_returns=losses, loss_ema_alpha_0_01=trainer._loss_ema,
                           learning_rates=[group["lr"] for group in trainer.optimizer.param_groups])
                if per_update:
                    with preserve_rng():
                        heldout_sum, heldout_targets = heldout_loss(trainer, step)
                    if heldout_targets <= 0 or not math.isfinite(heldout_sum):
                        raise FloatingPointError("Nonfinite held-out loss")
                    row.update(heldout_loss=heldout_sum / heldout_targets, heldout_nll_sum=heldout_sum,
                               heldout_targets=heldout_targets)
                recorder.append("training", row)
                if per_update:
                    # The held-out loss is logged at every update. Only the last weights are saved.
                    if step == required_updates:
                        with preserve_rng():
                            trainer.save_model(str(output / "checkpoints" / f"update_{step:07d}"))
                elif phase == "benchmark" and step % SNAPSHOT_EVERY == 0:
                    # Model-only snapshot every 100 updates for the validation curve.
                    with preserve_rng():
                        trainer.save_model(str(output / "grid_checkpoints" / f"update_{step:07d}"))
                if step == required_updates:
                    control.should_training_stop = True
                    control.should_log = True
                return control

            def on_log(self, args, state, control, logs=None, **kwargs):
                if logs:
                    row = {**logs, "step": int(state.global_step),
                           "elapsed_seconds": time.monotonic()-instance["start_monotonic"]}
                    if "loss" in logs:
                        row["loss_raw_hf_logged"] = logs["loss"]
                    recorder.append("hf_logs", row)

        class BenchmarkTrainer(training.ClippingTrainer):
            def __init__(self, *args, **kwargs):
                kwargs["callbacks"] = list(kwargs.get("callbacks", [])) + [TimingCallback()]
                super().__init__(*args, **kwargs)
                instance["trainer"] = self
                self._completed_microsteps, self._token_slots_seen, self._last_recorded_step = 0, 0, 0
                self._pending_losses, self._loss_ema = [], None
                self.args.logging_nan_inf_filter = False
                if (self.args.max_steps != STEPS or self.args.per_device_train_batch_size != MICRO_BATCH
                        or self.args.gradient_accumulation_steps != ACCUMULATION or not self.args.bf16
                        or self.args.warmup_steps != WARMUP_UPDATES[options.optimizer]
                        or self.accelerator.num_processes != 1):
                    raise RuntimeError("Resolved Trainer settings differ from the fixed protocol")
                if (getattr(self.args.save_strategy, "value", self.args.save_strategy) != "no"
                        or getattr(self.args.lr_scheduler_type, "value", self.args.lr_scheduler_type) != "cosine"
                        or getattr(self.args.eval_strategy, "value", self.args.eval_strategy) != "no"
                        or self.args.load_best_model_at_end or self.args.auto_find_batch_size):
                    raise RuntimeError("Automatic checkpoint/model/batch selection is forbidden")
                if len(self.train_dataset) < MICRO_BATCH * ACCUMULATION * STEPS:
                    raise RuntimeError("Dataset is too small to ensure 2,000 complete fixed-size updates within its first pass")

            def training_step(self, model, inputs, *args, **kwargs):
                ids = inputs.get("input_ids")
                if ids is None or tuple(ids.shape) != (MICRO_BATCH, SEQUENCE):
                    raise RuntimeError("Every microbatch must contain exactly 64 x 1024 token slots")
                loss = super().training_step(model, inputs, *args, **kwargs)
                if not isinstance(loss, torch.Tensor) or loss.numel() != 1:
                    raise RuntimeError("Trainer.training_step returned an unexpected loss")
                self._completed_microsteps += 1
                self._token_slots_seen += ids.numel()
                self._pending_losses.append(loss.detach())
                return loss

            def train(self, *args, **kwargs):
                if args or kwargs.get("resume_from_checkpoint") not in (None, False):
                    raise RuntimeError("Resume/positional train overrides are not allowed")
                if self.state.global_step != 0:
                    raise RuntimeError("Training must start at update zero")
                # The clock starts here. It includes compilation, logging and snapshot writing.
                # It excludes model and data initialization and the offline evaluation.
                torch.cuda.synchronize()
                instance["start_monotonic"] = time.monotonic()
                result = super().train(*args, **kwargs)
                torch.cuda.synchronize()
                instance["train_end_elapsed"] = time.monotonic()-instance["start_monotonic"]
                if (self.state.global_step != required_updates or self._last_recorded_step != required_updates
                        or self._completed_microsteps != required_updates*ACCUMULATION
                        or self._token_slots_seen != required_updates*SLOTS_PER_UPDATE or self._pending_losses):
                    raise RuntimeError("Final optimizer/microstep/token-slot budget was not completed exactly")
                return result

        training.ClippingTrainer = BenchmarkTrainer
        training.main.__wrapped__(cfg)
        trainer = instance["trainer"]
        completed = dict(status="completed" if phase == "benchmark" else "smoke_completed", phase=phase,
                         optimizer=options.optimizer, arm=options.arm, seed=options.seed,
                         validation=options.validation, vector_norm_clipper=bool(options.vector_norm),
                         completed_updates=int(trainer.state.global_step), completed_microsteps=trainer._completed_microsteps,
                         token_slots_seen=trainer._token_slots_seen, token_slots_per_update=SLOTS_PER_UPDATE,
                         scheduler_horizon=STEPS, benchmark_elapsed_seconds=instance["train_end_elapsed"],
                         last_loss_ema_alpha_0_01=trainer._loss_ema, software=software,
                         gpu=torch.cuda.get_device_name(0))
        write_json(output / ("completed.json" if phase == "benchmark" else "smoke_completed.json"), completed)
        print(json.dumps(completed, indent=2), flush=True)
    finally:
        recorder.close()


if __name__ == "__main__":
    main()
