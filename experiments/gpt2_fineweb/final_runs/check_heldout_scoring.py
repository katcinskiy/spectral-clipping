"""Final validation loss of a run made with --validation per_update. Writes heldout_check.json.

Reloads the snapshot saved at the last recorded update of the run. First it scores, offline in
float32 with the protocol of evaluation_core.score, the same held-out blocks that were scored
in-loop after that update. The two values must agree up to bf16 rounding. With --full it also
scores the whole held-out set on that snapshot. This is the number comparable with the validation
loss at update 2,000 of the runs with snapshots.

    python experiments/gpt2_fineweb/final_runs/check_heldout_scoring.py \
        --run-dir runs/muon_spectral_seed0 --heldout-tokens HELDOUT_DIR/heldout_tokens.uint16 --full
"""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run as B  # noqa: E402
import evaluation_core as E  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--heldout-tokens", type=Path, required=True)
    parser.add_argument("--full", action="store_true")
    options = parser.parse_args()
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM

    run = options.run_dir.resolve()
    rows = [json.loads(line) for line in open(run / "training.jsonl")]
    last = rows[-1]
    step = int(last["step"])
    checkpoint = run / "checkpoints" / f"update_{step:07d}"
    if not checkpoint.is_dir():
        raise FileNotFoundError(checkpoint)
    tokens = E.prepared_validation(options.heldout_tokens)
    blocks = B.heldout_blocks_for_update(B.heldout_block_order(), step)

    model = AutoModelForCausalLM.from_pretrained(str(checkpoint), local_files_only=True, dtype=torch.float32,
                                                 attn_implementation="sdpa").eval().to("cuda")
    total, count = 0.0, 0
    with torch.inference_mode():
        for begin in range(0, len(blocks), 8):
            batch = np.asarray(tokens[blocks[begin:begin + 8]], dtype=np.int64)
            ids = torch.from_numpy(batch).to("cuda")
            logits = model(input_ids=ids, use_cache=False).logits[:, :-1]
            target = ids[:, 1:]
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1), reduction="none").reshape_as(target)
            mask = target != B.EOS
            total += float(loss[mask].double().sum().item())
            count += int(mask.sum().item())
    del model
    torch.cuda.empty_cache()
    offline = total / count
    difference = last["heldout_loss"] - offline
    result = dict(step=step, blocks=len(blocks), in_loop_bf16=last["heldout_loss"], offline_fp32=offline,
                  difference=difference, targets_in_loop=last["heldout_targets"], targets_offline=count,
                  agree=bool(count == last["heldout_targets"] and abs(difference) < 0.01))
    if options.full:
        output = run / "final_full_heldout"
        output.mkdir(exist_ok=True)
        full, _, _ = E.score(checkpoint, tokens, 8, output, f"update_{step:07d}")
        result["full_heldout"] = dict(validation_nll=full["validation_nll"], validation_perplexity=full["validation_perplexity"],
                                      blocks=full["blocks"], non_eos_causal_targets=full["non_eos_causal_targets"], status=full["status"])
    (run / "heldout_check.json").write_text(json.dumps(result, indent=2) + "\n")
    print("HELDOUT_CHECK", json.dumps(result), flush=True)
    if not result["agree"]:
        print("HELDOUT_CHECK MISMATCH: in-loop and offline held-out losses differ", flush=True)


if __name__ == "__main__":
    main()
