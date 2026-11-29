"""Approximation diagnostic for the truncated randomized SVD on GPT-2 (124M).

One additional run of the SGDM spectral-clipping configuration (2,000 updates, rank 64, oversampling 10,
two power iterations, fixed threshold) with a passive observer of the clipping call.

    python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=1 \\
        experiments/gpt2_fineweb/rank_diagnostic/run.py --seed 0 --data DATA_DIR --output diagnostic/seed0

The ClippingTrainer of train.py and FastSpectralClipperConst of clipping_fast.py are used unchanged. The observer
subclasses ClippingTrainer and, on updates 200,400,...,2000 only, copies the 48 attention/MLP weight-matrix
gradients to CPU immediately before and immediately after the single clipping call. It then compares the actual
clipped gradient with exact clipping of the same gradient (full SVD in float64).

Gradient tensors are never written to disk. Only shapes, dtypes and metrics are saved (matrix_rows.jsonl). No
model, checkpoint or optimizer state is saved.

Observer rules: no RNG draw, no RNG reseed, no RNG restore. RNG neutrality is established by comparing the
Python / NumPy / Torch-CPU / all-CUDA generator states before and after every observer operation. A
difference is a hard failure.
"""
from __future__ import annotations

import os

CPU_THREADS = 4
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = str(CPU_THREADS)

import argparse
import importlib.metadata
import importlib.util
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
EXPERIMENT_DIR = HERE.parent

SEEDS = (0, 1, 2)
STEPS, SAMPLE_EVERY, WARMUP = 2000, 200, 200
MICRO_BATCH, ACCUMULATION, SEQUENCE = 64, 2, 1024
SLOTS_PER_UPDATE = MICRO_BATCH * ACCUMULATION * SEQUENCE
LR, MOMENTUM, WEIGHT_DECAY = .09417821760781377, .9, 0.0
TAU, RANK, RAND_P, RAND_NITER = .0043421663449530095, 64, 10, 2
N_LAYERS = 12
MATRIX_KINDS = (("attn.c_attn", (768, 2304)), ("attn.c_proj", (768, 768)),
                ("mlp.c_fc", (768, 3072)), ("mlp.c_proj", (3072, 768)))
N_MATRICES = N_LAYERS * len(MATRIX_KINDS)


# ----------------------------------------------------------------------------- small utilities
def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def write_new_json(path, value):
    """Exclusive create: never overwrites."""
    with open(path, "x") as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False) + "\n")


class JsonlSink:
    """Append-only JSONL: exclusive create, unique keys."""

    def __init__(self, path):
        self.path, self.keys = Path(path), set()
        self.stream = open(self.path, "x")

    def append(self, key, row):
        if key in self.keys:
            raise RuntimeError(f"duplicate row key {key!r} in {self.path.name}")
        line = json.dumps(row, allow_nan=False)
        self.keys.add(key)
        self.stream.write(line + "\n")

    def sync(self):
        self.stream.flush()

    def close(self):
        if not self.stream.closed:
            self.sync()
            self.stream.close()


# ----------------------------------------------------------------------------- protocol
def expected_matrices(n_layers=N_LAYERS, kinds=MATRIX_KINDS):
    """Ordered {canonical parameter name: shape} of the diagnosed weight matrices (model order)."""
    return {f"transformer.h.{layer}.{kind}.weight": tuple(shape)
            for layer in range(n_layers) for kind, shape in kinds}


def sample_updates(smoke_updates=None):
    if smoke_updates:
        return tuple(range(1, int(smoke_updates) + 1))
    return tuple(range(SAMPLE_EVERY, STEPS + 1, SAMPLE_EVERY))


def canonical_name(name):
    """Strip torch.compile / DataParallel wrappers from a parameter name."""
    changed = True
    while changed:
        changed = False
        for prefix in ("_orig_mod.", "module."):
            if name.startswith(prefix):
                name, changed = name[len(prefix):], True
    return name


def load_benchmark():
    spec = importlib.util.spec_from_file_location("final_runs_run", EXPERIMENT_DIR / "final_runs" / "run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # import only. Its main is never called
    return module


def assert_protocol(cfg, seed, output, bench):
    t, c, s, o = cfg["training"], cfg["clipping"], cfg["spectral"], cfg["optimizer"]
    checks = {
        "benchmark constants": (bench.STEPS, bench.MICRO_BATCH, bench.ACCUMULATION, bench.SEQUENCE)
                               == (STEPS, MICRO_BATCH, ACCUMULATION, SEQUENCE),
        "seed": seed in SEEDS and t["seed"] == seed,
        "output_dir": t["output_dir"] == str(Path(output) / "trainer"),
        "lr": t["learning_rate"] == LR, "weight_decay": t["weight_decay"] == WEIGHT_DECAY,
        "optimizer": o["type"] == "sgdm" and o["sgdm"] == dict(momentum=MOMENTUM),
        "steps": t["max_steps"] == STEPS and t["max_train_tokens"] == STEPS * SLOTS_PER_UPDATE,
        "batch": t["per_device_train_batch_size"] == MICRO_BATCH and t["gradient_accumulation_steps"] == ACCUMULATION
                 and t["target_global_batch_size"] == MICRO_BATCH * ACCUMULATION,
        "schedule": t["warmup_steps"] == WARMUP and t["lr_scheduler_type"] == "cosine",
        "precision/compile": t["bf16"] is True and t["torch_compile"] is True
                             and t["gradient_checkpointing"] is False,
        "save": t["save_strategy"] == "no",
        "clipping": c["mode"] == "spectral" and c["max_grad_norm"] == 1.0,
        "spectral": (s["tau"], s["rank"], s["randomized_p"], s["randomized_n_iter"], s["vector_norm"])
                    == (TAU, RANK, RAND_P, RAND_NITER, False),
        "model": cfg["model"]["init_from_pretrained"] is False and cfg["model"]["base_config_name"] == "gpt2"
                 and cfg["model"]["tokenizer_name"] == "gpt2",
        "data": cfg["data"]["sequence_length"] == SEQUENCE and bool(cfg["data"]["tokenized_dataset_path"]),
        "distributed": all(cfg["distributed"][k] is None for k in ("fsdp", "fsdp_config", "deepspeed")),
        "wandb": cfg["wandb"]["enabled"] is False,
    }
    failed = [name for name, ok in checks.items() if not ok]
    require(not failed, f"resolved config violates the fixed protocol: {failed}")


def build_config(seed, data, output):
    """Configuration of the SGDM spectral-clipping runs: make_config of final_runs/run.py, then pinned asserts."""
    bench = load_benchmark()
    cfg, resolved = bench.make_config("sgdm", "spectral", seed, Path(data), Path(output), False)
    assert_protocol(resolved, seed, output, bench)
    return cfg, resolved, bench


# ----------------------------------------------------------------------------- RNG state comparison
def rng_capture():
    cuda = [s.clone() for s in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else []
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch_cpu=torch.get_rng_state().clone(),
                cuda=cuda)


def rng_bytes(state):
    name, keys, pos, has_gauss, cached = state["numpy"]
    return dict(python=repr(state["python"]).encode(),
                numpy=str(name).encode() + np.asarray(keys).tobytes() + repr((int(pos), int(has_gauss), float(cached))).encode(),
                torch_cpu=state["torch_cpu"].numpy().tobytes(),
                cuda=b"".join(len(b).to_bytes(8, "little") + b for b in (s.cpu().numpy().tobytes() for s in state["cuda"])))


def rng_equal(a, b):
    return len(a["cuda"]) == len(b["cuda"]) and rng_bytes(a) == rng_bytes(b)


class RngGuard:
    """Compares all generator states before/after an observer operation. Never restores anything."""
    checks = 0

    def __init__(self, label):
        self.label = label

    def __enter__(self):
        self.before = rng_capture()
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            if not rng_equal(self.before, rng_capture()):
                raise RuntimeError(f"observer changed an RNG state during: {self.label}")
            RngGuard.checks += 1
        return False


# ----------------------------------------------------------------------------- exact reference
def _rel(num, den):
    """num/den, defined as 0 only when both are exactly zero."""
    if den == 0.0:
        if num == 0.0:
            return 0.0
        raise ZeroDivisionError(f"zero denominator with nonzero numerator {num}")
    return num / den


def analyze_matrix(raw, post, tau=TAU, rank=RANK):
    """Compare the actual clipped gradient `post` with the exact float64 clip of `raw`.

    Reference: full SVD, (U * min(S, tau)) @ Vh.
    """
    require(raw.ndim == 2 and raw.shape == post.shape, "raw/post must be equal-shape matrices")
    G = raw.detach().to(device="cpu", dtype=torch.float64)
    P = post.detach().to(device="cpu", dtype=torch.float64)
    fro = lambda X: float(torch.linalg.norm(X))

    U, S, Vh = torch.linalg.svd(G, full_matrices=False)
    ref = (U * torch.clamp(S, max=tau)) @ Vh
    g_norm, ref_norm = fro(G), fro(ref)
    sigma_next = float(S[rank]) if S.numel() > rank else 0.0
    error_svd = _rel(fro(P - ref), ref_norm)
    residual = _rel(fro((U * S) @ Vh - G), g_norm)

    excess = int((S > tau).sum())
    metrics = dict(
        sigma1=float(S[0]), sigma1_over_tau=float(S[0]) / tau,
        sigma_rank_plus_1=sigma_next, sigma_rank_plus_1_over_tau=sigma_next / tau,
        violation=bool(sigma_next > tau), excess_count=excess, excess_beyond_rank=max(0, excess - rank),
        raw_fro=g_norm, post_fro=fro(P), reference_fro=ref_norm, native_change_rel=_rel(fro(P - G), g_norm),
        rel_error_svd=error_svd, reference_recon_residual=residual,
        nondegenerate=bool(g_norm > 0.0), reference_dtype=str(ref.dtype))
    metrics["finite"] = all(math.isfinite(v) for v in metrics.values() if isinstance(v, float))
    return metrics


# ----------------------------------------------------------------------------- passive observer
class PassiveObserver:
    """Wraps exactly one native clipping call per update. On sampled updates it copies the expected gradient
    matrices to CPU before and after that call and analyses them. It never touches GPU gradients or RNG."""

    def __init__(self, *, seed, sample_updates, expected, sink, tau=TAU, rank=RANK):
        self.seed, self.tau, self.rank = seed, float(tau), int(rank)
        self.schedule, self.expected, self.sink = tuple(sample_updates), dict(expected), sink
        require(len(set(self.schedule)) == len(self.schedule), "duplicate sample updates")
        self.hook_calls, self.sampled, self.rows_written = 0, [], 0
        self.observer_seconds, self.native_calls = 0.0, 0
        self.violations, self.max_rel_error = 0, 0.0

    def _copy_grads(self, named, label):
        require(set(named) == set(self.expected),
                f"{label}: gradient matrices differ from the {len(self.expected)} expected names")
        copies = {}
        for name, shape in self.expected.items():
            grad = named[name].grad
            require(grad is not None, f"{label}: missing gradient for {name}")
            require(tuple(grad.shape) == shape, f"{label}: {name} has shape {tuple(grad.shape)}, expected {shape}")
            require(grad.dtype == torch.float32, f"{label}: {name} gradient dtype {grad.dtype} is not float32")
            copy = grad.detach().to(device="cpu", copy=True).contiguous()  # exact bytes, no precision change
            require(bool(torch.isfinite(copy).all()), f"{label}: nonfinite gradient in {name}")
            copies[name] = copy
        return copies

    def run(self, update, get_named, native_call):
        update = int(update)
        require(update == self.hook_calls + 1, f"clip hook order: got update {update} after {self.hook_calls}")
        self.hook_calls = update
        if update not in self.schedule:
            self.native_calls += 1
            return native_call()
        require(update not in self.sampled, f"update {update} sampled twice")

        start = time.perf_counter()
        with RngGuard(f"raw copy at update {update}"):
            raw = self._copy_grads(get_named(), "raw")
        self.observer_seconds += time.perf_counter() - start

        self.native_calls += 1
        result = native_call()  # the one and only native clipping call. It consumes RNG normally

        start = time.perf_counter()
        bad = []
        with RngGuard(f"post copy/analysis at update {update}"):
            post = self._copy_grads(get_named(), "post")
            for index, (name, shape) in enumerate(self.expected.items()):
                t0 = time.perf_counter()
                g, p = raw.pop(name), post.pop(name)
                row = dict(seed=self.seed, update=update, matrix_index=index, name=name,
                           shape=list(shape), dtype=str(g.dtype), post_dtype=str(p.dtype), tau=self.tau,
                           rank=self.rank)
                row.update(analyze_matrix(g, p, self.tau, self.rank))
                self.violations += int(row["violation"])
                self.max_rel_error = max(self.max_rel_error, row["rel_error_svd"])
                if not row["finite"]:
                    bad.append(name)
                row["analysis_seconds"] = time.perf_counter() - t0
                self.sink.append((update, index), row)
                self.rows_written += 1
            self.sink.sync()
        self.observer_seconds += time.perf_counter() - start
        self.sampled.append(update)
        require(not bad, f"update {update}: nonfinite metrics for {bad[:4]} ({len(bad)} matrices). Rows were retained")
        return result


# ----------------------------------------------------------------------------- training run
def run_train(seed, data, output, smoke_updates=None):
    require(seed in SEEDS, f"seed must be one of {SEEDS}")
    phase = "smoke" if smoke_updates else "diagnostic"
    required = smoke_updates or STEPS
    schedule = sample_updates(smoke_updates)
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"No overwrite/resume/retry allowed: {output}")
    output.mkdir(parents=True)
    ctx, sinks = {}, []
    try:
        cfg, resolved, bench = build_config(seed, Path(data).resolve(), output)
        require(int(os.environ.get("WORLD_SIZE", "1")) == 1, "only WORLD_SIZE=1 is permitted")
        require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "exactly one visible CUDA GPU is required")
        os.environ["WANDB_DISABLED"] = "true"
        os.environ["WANDB_MODE"] = "disabled"
        torch.set_num_threads(CPU_THREADS)
        require(torch.get_num_threads() == CPU_THREADS, "could not set 4 CPU threads")
        software = {name: importlib.metadata.version(name) for name in
                    ("torch", "transformers", "accelerate", "datasets", "hydra-core", "omegaconf", "numpy")}
        from transformers import TrainerCallback
        if str(EXPERIMENT_DIR) not in sys.path:
            sys.path.insert(0, str(EXPERIMENT_DIR))
        import clipping_fast
        import train as training
        require(training.FastSpectralClipperConst is clipping_fast.FastSpectralClipperConst, "trainer uses a foreign clipper")
        expected = expected_matrices()
        require(len(expected) == N_MATRICES == 48, "expected-matrix table is not 48 entries")
        write_new_json(output / "resolved_config.json", resolved)

        rows_sink, steps_sink = JsonlSink(output / "matrix_rows.jsonl"), JsonlSink(output / "steps.jsonl")
        sinks += [rows_sink, steps_sink]
        observer = PassiveObserver(seed=seed, sample_updates=schedule, expected=expected, sink=rows_sink)
        ctx["observer"] = observer

        class StepCallback(TrainerCallback):
            def on_step_end(self, args, state, control, **kwargs):
                trainer = ctx["trainer"]
                torch.cuda.synchronize()
                elapsed = time.monotonic() - ctx["start"]
                step = int(state.global_step)
                require(step == trainer._diag_last_step + 1 and step <= required, "unexpected update count/order")
                require(not trainer.accelerator.optimizer_step_was_skipped, "an optimizer step was skipped")
                require(len(trainer._diag_pending) == ACCUMULATION and trainer._diag_microsteps == step * ACCUMULATION,
                        "accumulation did not produce exactly two microsteps per update")
                require(trainer._diag_slots == step * SLOTS_PER_UPDATE, "token-slot count mismatch")
                require(observer.hook_calls == step and observer.native_calls == step,
                        f"native clip hook ran {observer.native_calls} times for {step} updates")
                due = [u for u in schedule if u <= step]
                require(observer.sampled == due and observer.rows_written == len(due) * N_MATRICES,
                        "sampled-update/row count does not match the fixed schedule")
                losses = [float(loss.item()) for loss in trainer._diag_pending]
                row = dict(step=step, elapsed_seconds=elapsed, observer_seconds_cumulative=observer.observer_seconds,
                           elapsed_minus_observer_seconds=elapsed - observer.observer_seconds,
                           completed_microsteps=trainer._diag_microsteps, token_slots_seen=trainer._diag_slots,
                           loss_microstep_returns=losses, loss_raw_update=math.fsum(losses),
                           learning_rates=[group["lr"] for group in trainer.optimizer.param_groups],
                           sampled=step in schedule, sampled_updates_done=len(due),
                           matrix_rows_written=observer.rows_written, rng_guard_checks=RngGuard.checks)
                finite = all(math.isfinite(v) for v in losses)
                if not finite:
                    row.update(loss_microstep_returns=[repr(v) for v in losses], loss_raw_update=None,
                               status="nonfinite_loss")
                steps_sink.append(step, row)
                steps_sink.sync()
                require(finite, "nonfinite training loss. The partial run is retained as failure")
                trainer._diag_pending.clear()
                trainer._diag_last_step = step
                if step == required:
                    control.should_training_stop = True
                return control

        class DiagnosticTrainer(training.ClippingTrainer):
            def __init__(self, *args, **kwargs):
                kwargs["callbacks"] = list(kwargs.get("callbacks", [])) + [StepCallback()]
                super().__init__(*args, **kwargs)
                require("trainer" not in ctx, "more than one trainer was constructed")
                ctx["trainer"] = self
                self._diag_microsteps, self._diag_slots, self._diag_last_step, self._diag_pending = 0, 0, 0, []
                a, value = self.args, lambda x: getattr(x, "value", x)
                require(a.max_steps == STEPS and a.per_device_train_batch_size == MICRO_BATCH
                        and a.gradient_accumulation_steps == ACCUMULATION and a.bf16 and a.warmup_steps == WARMUP
                        and a.seed == seed and a.data_seed == seed and a.torch_compile
                        and a.max_grad_norm == 1.0 and self.accelerator.num_processes == 1,
                        "resolved Trainer settings differ from the fixed protocol")
                require(value(a.save_strategy) == "no" and value(a.lr_scheduler_type) == "cosine"
                        and value(getattr(a, "eval_strategy", "no")) == "no" and not a.load_best_model_at_end
                        and not a.auto_find_batch_size and self.eval_dataset is None,
                        "evaluation / saving / automatic batch sizing is forbidden")
                require((self.clipping_mode, self.spectral_tau, self.spectral_rank, self.spectral_randomized_p,
                         self.spectral_randomized_n_iter, self.spectral_vector_norm)
                        == ("spectral", TAU, RANK, RAND_P, RAND_NITER, False),
                        "native clipping settings differ from the fixed protocol")
                opt = self.optimizer
                require(type(opt) is torch.optim.SGD and len(opt.param_groups) == 1, "optimizer is not plain SGD")
                d = opt.defaults
                require((d["lr"], d["momentum"], d["weight_decay"], d["dampening"], d["nesterov"])
                        == (LR, MOMENTUM, WEIGHT_DECAY, 0, False), "SGDM hyperparameters differ from the protocol")

            def _diag_named(self):
                named = {}
                for raw_name, param in self._model_for_clipper().named_parameters():
                    name = canonical_name(raw_name)
                    if name in expected:
                        require(name not in named, f"ambiguous parameter name {name}")
                        named[name] = param
                return named

            def _diag_scope(self):
                """Once, after the first native call: the native scope still covers everything it should."""
                clipper = self._spectral_clipper
                require(clipper is not None, "native spectral clipper was not constructed")
                require(type(clipper) is clipping_fast.FastSpectralClipperConst, "unexpected clipper class")
                params = {canonical_name(n): p for n, p in self._model_for_clipper().named_parameters()}
                scope = {canonical_name(n) for n in clipper.param_names}
                require(len(scope) == len(clipper.param_names), "clipper scope names collide")
                excluded = sorted(set(params) - scope)
                require(all(any(tag in n for tag in ("wte", "wpe", "lm_head")) for n in excluded)
                        and not any(tag in n for n in scope for tag in ("wte", "wpe", "lm_head")),
                        "native clipping scope is not 'all non-embedding tensors'")
                big = [n for n in params if n in scope and params[n].ndim == 2 and min(params[n].shape) > RANK]
                require(big == list(expected), "the 48 diagnosed matrices are not exactly the clipped matrices "
                                               "with min dimension > 64")
                write_new_json(output / "clip_scope.json", dict(
                    clipped_tensors=len(scope), clipped_vectors=sum(params[n].ndim == 1 for n in scope),
                    clipped_matrices=sum(params[n].ndim == 2 for n in scope), diagnosed_matrices=len(big),
                    excluded=excluded, clipper_class=type(clipper).__name__))

            def _clip_hook(self, parameters, max_norm, *args, **kwargs):
                native = super()._clip_hook
                update = int(self.state.global_step) + 1
                result = observer.run(update, self._diag_named, lambda: native(parameters, max_norm, *args, **kwargs))
                if update == 1:
                    self._diag_scope()
                return result

            def training_step(self, model, inputs, *args, **kwargs):
                ids = inputs.get("input_ids")
                require(ids is not None and tuple(ids.shape) == (MICRO_BATCH, SEQUENCE),
                        "every microbatch must contain exactly 64 x 1024 token slots")
                loss = super().training_step(model, inputs, *args, **kwargs)
                require(isinstance(loss, torch.Tensor) and loss.numel() == 1, "unexpected training_step return")
                self._diag_microsteps += 1
                self._diag_slots += ids.numel()
                self._diag_pending.append(loss.detach())
                return loss

            def train(self, *args, **kwargs):
                require(not args and kwargs.get("resume_from_checkpoint") in (None, False), "resume is not allowed")
                require(self.state.global_step == 0, "training must start at update zero")
                count = sum(p.numel() for p in self.model.parameters())
                require(all(p.dtype == torch.float32 and p.requires_grad for p in self.model.parameters()),
                        "parameters must be trainable FP32")
                require(count == 124439808 and self.model.config.n_layer == N_LAYERS,
                        "model is not the 124,439,808-parameter GPT-2")
                require(len(self.train_dataset) >= MICRO_BATCH * ACCUMULATION * STEPS,
                        "dataset is too small for 2,000 complete updates within its first pass")
                torch.cuda.synchronize()
                ctx["start"] = time.monotonic()
                result = super().train(*args, **kwargs)
                torch.cuda.synchronize()
                ctx["train_seconds"] = time.monotonic() - ctx["start"]
                require(self.state.global_step == required and self._diag_last_step == required
                        and self._diag_microsteps == required * ACCUMULATION
                        and self._diag_slots == required * SLOTS_PER_UPDATE and not self._diag_pending,
                        "final update/microstep/token-slot budget was not completed exactly")
                return result

        training.ClippingTrainer = DiagnosticTrainer  # module attribute only. The training source is untouched
        training.main.__wrapped__(cfg)  # set_seed, model, optimizer, data, train

        trainer = ctx["trainer"]
        require(observer.sampled == list(schedule) and observer.hook_calls == required
                and observer.native_calls == required and observer.rows_written == len(schedule) * N_MATRICES
                and len(rows_sink.keys) == observer.rows_written and len(steps_sink.keys) == required,
                "final sampling coverage is incomplete")
        for sink in sinks:
            sink.close()
        completed = dict(
            status="completed" if phase == "diagnostic" else "smoke_completed", phase=phase, seed=seed,
            completed_updates=int(trainer.state.global_step),
            completed_microsteps=trainer._diag_microsteps, token_slots_seen=trainer._diag_slots,
            scheduler_horizon=STEPS, sampled_updates=observer.sampled, matrix_rows=observer.rows_written,
            native_clip_calls=observer.native_calls, violations=observer.violations,
            violation_denominator=observer.rows_written, max_rel_error_svd=observer.max_rel_error,
            rng_guard_checks=RngGuard.checks, train_seconds_including_observer=ctx["train_seconds"],
            observer_seconds=observer.observer_seconds,
            train_seconds_minus_observer=ctx["train_seconds"] - observer.observer_seconds,
            gradient_tensors_persisted=False, software=software, gpu=torch.cuda.get_device_name(0))
        write_new_json(output / ("completed.json" if phase == "diagnostic" else "smoke_completed.json"), completed)
        print(json.dumps(completed, indent=2), flush=True)
        return completed
    finally:
        for sink in sinks:
            sink.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--data", type=Path, required=True, help="Tokenized training set written by prepare_dataset.py")
    parser.add_argument("--output", type=Path, required=True, help="New folder for this run")
    parser.add_argument("--smoke-updates", type=int, choices=(2,),
                        help="Integration check only. Stops after 2 updates and keeps the 2,000-update schedule")
    options = parser.parse_args(argv)
    run_train(options.seed, options.data, options.output, options.smoke_updates)


if __name__ == "__main__":
    main()
