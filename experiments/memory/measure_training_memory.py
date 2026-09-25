"""Peak GPU memory of one AdamW training step of GPT-2, norm vs spectral clipping."""

import argparse
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, GPT2Config

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from clipping_fast import FastSpectralClipperConst  # noqa: E402

GLOBAL_BATCH = 128
SEQ_LEN = 1024

# (n_layer, n_head, n_embd, microbatch). Microbatch is reduced with model size;
# gradient accumulation keeps the global batch at GLOBAL_BATCH.
MODELS = {
    "gpt2": (12, 12, 768, 64),           # 124M
    "gpt2-medium": (24, 16, 1024, 16),   # 355M
    "gpt2-large": (36, 20, 1280, 8),     # 774M
    "gpt2-xl": (48, 25, 1600, 4),        # 1.56B
}

parser = argparse.ArgumentParser()
parser.add_argument("--model", choices=MODELS, required=True)
parser.add_argument("--mode", choices=["norm", "spectral"], required=True)
parser.add_argument("--rank", type=int, default=64)
parser.add_argument("--no-compile", action="store_true")
args = parser.parse_args()

torch.manual_seed(42)
layers, heads, width, microbatch = MODELS[args.model]
accumulation = GLOBAL_BATCH // microbatch

config = GPT2Config(n_layer=layers, n_head=heads, n_embd=width, use_cache=False)
model = AutoModelForCausalLM.from_config(
    config, attn_implementation="sdpa"
).cuda().train()
if not args.no_compile:
    model = torch.compile(model)

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
clipper = FastSpectralClipperConst(
    model,
    threshold=0.01,
    r_max=args.rank,
    randomized_p=10,
    randomized_n_iter=2,
)

# Random tokens: memory does not depend on the data.
input_ids = torch.randint(
    config.vocab_size, (microbatch, SEQ_LEN), device="cuda"
)
labels = input_ids.clone()
attention_mask = torch.ones_like(input_ids)


def microstep():
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        ).loss / accumulation
    loss.backward()


def clip():
    if args.mode == "norm":
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    else:
        clipper.clip(model)


# Warm up compilation, AdamW state allocation, and the clipping implementation.
microstep()
clip()
optimizer.step()
optimizer.zero_grad(set_to_none=True)
torch.cuda.synchronize()

# Measure one complete optimization step.
torch.cuda.reset_peak_memory_stats()
for _ in range(accumulation):
    microstep()
torch.cuda.synchronize()
forward_backward_peak = torch.cuda.max_memory_allocated()

before_clip = torch.cuda.memory_allocated()
torch.cuda.reset_peak_memory_stats()
clip()
torch.cuda.synchronize()
clip_peak = torch.cuda.max_memory_allocated()

torch.cuda.reset_peak_memory_stats()
optimizer.step()
torch.cuda.synchronize()
optimizer_peak = torch.cuda.max_memory_allocated()

MiB = 1024**2
full_peak = max(forward_backward_peak, clip_peak, optimizer_peak)
print(
    f"RESULT model={args.model} mode={args.mode} rank={args.rank} "
    f"microbatch={microbatch} accumulation={accumulation} "
    f"parameters={sum(p.numel() for p in model.parameters())} "
    f"forward_backward_peak_MiB={forward_backward_peak / MiB:.2f} "
    f"before_clip_MiB={before_clip / MiB:.2f} "
    f"clip_peak_MiB={clip_peak / MiB:.2f} "
    f"clip_workspace_MiB={(clip_peak - before_clip) / MiB:.2f} "
    f"optimizer_peak_MiB={optimizer_peak / MiB:.2f} "
    f"training_peak_MiB={full_peak / MiB:.2f}"
)
