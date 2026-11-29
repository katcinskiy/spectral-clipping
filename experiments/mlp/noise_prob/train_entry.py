#!/usr/bin/env python
"""Runs the unchanged experiments/mlp/train.py with the optimizer wrapped in the SPECTRA class of its authors
(experiments/third_party/spectra_vendor/). This is their default mode: post-spectral clipping of the optimizer update.
Raw gradients are not touched.

Settings arrive as hydra "append" overrides, so they are stored in the config of the run:
    +spectra.clip_c=FLOAT     level c of the post-operator
    +spectra.ns_steps=INT     Newton-Schulz iterations of the operator (default 10, the default of SPECTRA)

The operator is clip_sigvals as released, in float32 (the ns_float32 flag of SPECTRA, CPU run).

train.py builds its optimizer with torch.optim.SGD(...) / torch.optim.Adam(...). Those two names are replaced here by
factories that build the same optimizer and wrap it in the SPECTRA class. Nothing else in the run differs. All four
weight matrices of the MLP are 2-D, so the default apply_to="2d" covers every parameter (the same scope as our
spectral clipping in this experiment).
"""
import runpy
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
TRAIN = HERE.parent / "train.py"
sys.path.insert(0, str(HERE.parents[1] / "third_party"))
from spectra_vendor.spectra import SPECTRA  # noqa: E402


def spectra_settings(argv):
    found = {}
    for arg in argv:
        if arg.startswith("+spectra."):
            key, value = arg[len("+spectra."):].split("=", 1)
            found[key] = value
    return float(found["clip_c"]), int(found.get("ns_steps", 10))


def main():
    clip_c, ns_steps = spectra_settings(sys.argv[1:])

    def wrapped(constructor):
        def build(params, **kwargs):
            return SPECTRA(constructor(params, **kwargs), post_process="clip", clip_c=clip_c, ns_steps=ns_steps,
                           apply_to="2d", ns_float32=True)
        return build

    torch.optim.SGD, torch.optim.Adam = wrapped(torch.optim.SGD), wrapped(torch.optim.Adam)
    sys.argv[0] = str(TRAIN)
    sys.path.insert(0, str(TRAIN.parent))   # as when train.py is started directly ("from noise import ...")
    runpy.run_path(str(TRAIN), run_name="__main__")


if __name__ == "__main__":
    main()
