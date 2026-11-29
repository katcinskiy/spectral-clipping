"""Held-out scorer of the GPT-2 runs. Shared by grid_evaluate.py and check_heldout_scoring.py.

The validation loss is the mean negative log-likelihood over all non-EOS targets of the held-out
set written by prepare_heldout.py. Weights and computation are float32 without autocast. The
first position of every 1,024-token block has no target.

No executable main. Model imports are lazy.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
from pathlib import Path
import time


TOKEN_HASH = 'cf1f74aec403285c0612b9a908feda1fa64f0bf84ee8979afd913dc5fb839a02'
BLOCK = 1024
EOS = 50256
EXPECTED_BLOCKS = 15036
EXPECTED_TARGETS = 15358830


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for piece in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(piece)
    return h.hexdigest()


def clean(obj):
    if isinstance(obj, float) and not math.isfinite(obj):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (tuple, list)):
        return [clean(v) for v in obj]
    return obj


def dump(path, obj):
    Path(path).write_text(json.dumps(clean(obj), indent=2, allow_nan=False) + '\n')


def prepared_validation(token_file):
    """Memory map of the held-out tokens, after a check that it is the set of the paper runs."""
    import numpy as np
    token_file = Path(token_file)
    if digest(token_file) != TOKEN_HASH:
        raise ValueError(f'{token_file} is not the held-out token file of the paper runs')
    if token_file.stat().st_size != EXPECTED_BLOCKS * BLOCK * 2:
        raise ValueError('Unexpected size of the held-out token file')
    return np.memmap(token_file, mode='r', dtype=np.uint16, shape=(EXPECTED_BLOCKS, BLOCK))


def score(checkpoint, tokens, batch_size, output, label):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM

    started = time.monotonic()
    model = AutoModelForCausalLM.from_pretrained(
        str(checkpoint), local_files_only=True, dtype=torch.float32,
        attn_implementation='sdpa',
    ).eval().to('cuda')
    model.config.use_cache = False
    if model.config.model_type != 'gpt2' or model.config.vocab_size != 50257:
        raise ValueError('Probe checkpoint is not the expected GPT-2 vocabulary/model')
    if model.config.n_positions != BLOCK or model.config.eos_token_id != EOS:
        raise ValueError('Checkpoint context length or EOS is incompatible with prepared validation')
    n = len(tokens)
    block_sum = np.zeros(n, dtype=np.float64)
    block_count = np.zeros(n, dtype=np.int64)
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            stop = min(start + batch_size, n)
            batch = np.array(tokens[start:stop], dtype=np.int64, copy=True)
            input_ids = torch.from_numpy(batch).to('cuda')
            logits = model(input_ids=input_ids, use_cache=False).logits[:, :-1]
            target = input_ids[:, 1:]
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                   target.reshape(-1), reduction='none').reshape_as(target)
            loss_np = loss.double().cpu().numpy()
            target_np = batch[:, 1:]
            mask = target_np != EOS
            block_sum[start:stop] = np.where(mask, loss_np, 0).sum(axis=1)
            block_count[start:stop] = mask.sum(axis=1)
            if (stop % (batch_size * 50) == 0) or stop == n:
                print(json.dumps({'arm': label, 'blocks_scored': stop, 'blocks_total': n,
                                  'elapsed_seconds': time.monotonic() - started}), flush=True)
            del logits, loss, input_ids, target
    np.savez(output / f'{label}_per_block.npz', nll_sum=block_sum, count=block_count)
    mean = float(block_sum.sum() / block_count.sum())
    result = {'status': 'ok' if np.isfinite(block_sum).all() else 'nonfinite_nll',
              'checkpoint': str(checkpoint), 'validation_nll': mean,
              'validation_perplexity': math.exp(mean) if mean < 700 else math.inf,
              'blocks': n, 'non_eos_causal_targets': int(block_count.sum()),
              'elapsed_seconds': time.monotonic() - started}
    dump(output / f'{label}_metrics.json', result)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return result, block_sum, block_count
