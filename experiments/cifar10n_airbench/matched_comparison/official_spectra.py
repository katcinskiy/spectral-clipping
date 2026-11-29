"""Construction of the unmodified SPECTRA wrapper from experiments/third_party/spectra_vendor/.

The vendored files are the SPECTRA authors' implementation (see spectra_vendor/PROVENANCE.json).
The wrapper is built with two explicit arguments only, clip_c and apply_to="all". Every other
option keeps the authors' default: post-processing of the optimizer update with their soft
clipping operator, 10 Newton-Schulz iterations, no threshold warmup or decay.
"""

import hashlib
import math
import sys
from pathlib import Path

VENDOR = Path(__file__).resolve().parents[2] / "third_party" / "spectra_vendor"
SOURCE_HASHES = {
    "spectra.py": "eedd4d8ec8a0aae992579c3cf8d42cd5dfb4d83522bbea86e136f37d420de7c9",
    "post_process.py": "e3f0ffea117f7c0b635b65d9426f718595c8831a1888e147b2913f8873b43cce",
}
DEFAULT_STATE = dict(post_process_mode="clip", ns_steps=10, ns_float32=False,
    warmup_steps=0, base_lr=1e-3, disable_dynamic_clip=False,
    clip_decay_type="constant", clip_decay_fract=0.1, clip_final_scale=0.0, total_steps=0)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def verify_upstream_bytes():
    for name, expected in SOURCE_HASHES.items():
        require(hashlib.sha256((VENDOR/name).read_bytes()).hexdigest()==expected,
                "Pinned official SPECTRA source changed: "+name)
    return dict(SOURCE_HASHES)


def wrap_official_spectra(base_optimizer, threshold):
    import torch
    if str(VENDOR.parent) not in sys.path:
        sys.path.insert(0, str(VENDOR.parent))
    from spectra_vendor.spectra import SPECTRA
    require(type(base_optimizer) is torch.optim.SGD, "Existing native filter SGD required")
    require(math.isfinite(float(threshold)) and threshold>0, "Positive finite direct clip_c required")
    require(all(g["weight_decay"]==0 and g["fused"] is False for g in base_optimizer.param_groups),
            "Filter SGD must preserve zero decay and fused=False")
    verify_upstream_bytes()
    # These are the ONLY explicit author-wrapper arguments in the experiment.
    result = SPECTRA(base_optimizer, clip_c=threshold, apply_to="all")
    state={key:getattr(result,key) for key in DEFAULT_STATE}
    require(state==DEFAULT_STATE and result.apply_to=="all", "Official constructor defaults changed")
    return result
