"""Score every 100-update snapshot of one run on the held-out set. Writes grid_summary.json.

    python experiments/gpt2_fineweb/final_runs/grid_evaluate.py \
        --run-dir runs/sgdm_spectral_seed0 --heldout-tokens HELDOUT_DIR/heldout_tokens.uint16

The default output folder is RUN_DIR/grid_evaluation. With --delete-snapshots the model snapshots
of the run are removed after all 20 have been scored (they take about 10 GB per run).
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from evaluation_core import dump, prepared_validation, score  # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--run-dir", type=Path, required=True)
p.add_argument("--heldout-tokens", type=Path, required=True)
p.add_argument("--output-dir", type=Path)
p.add_argument("--delete-snapshots", action="store_true")
a = p.parse_args()
output_dir = a.output_dir if a.output_dir is not None else a.run_dir / "grid_evaluation"
completed = json.loads((a.run_dir / "completed.json").read_text())
assert completed["status"] == "completed" and completed["completed_updates"] == 2000
ckpts = sorted((a.run_dir / "grid_checkpoints").glob("update_*"))
assert len(ckpts) == 20, ckpts
output_dir.mkdir(parents=True)
import torch  # noqa: E402

torch.set_num_threads(8)
tokens = prepared_validation(a.heldout_tokens)
rows = []
for c in ckpts:
    r, _, _ = score(c, tokens, 8, output_dir, c.name)
    assert r["status"] == "ok" and r["blocks"] == 15036 and r["non_eos_causal_targets"] == 15358830
    rows.append(dict(step=int(c.name.split("_")[1]), validation_nll=r["validation_nll"], validation_perplexity=r["validation_perplexity"]))
    dump(output_dir / "grid_summary.json", dict(optimizer=completed["optimizer"], arm=completed["arm"], seed=completed["seed"],
                                                complete=len(rows) == 20, points=rows))
if a.delete_snapshots:
    shutil.rmtree(a.run_dir / "grid_checkpoints")
