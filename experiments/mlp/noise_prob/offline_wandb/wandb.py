"""Offline stand-in for the four wandb calls used by experiments/mlp/train.py.

train.py is run unchanged. This module only replaces the logging backend. It records every
wandb.log call and writes the history to the JSON file named by WANDB_STUB_OUT when the run
finishes. If the process dies before wandb.finish (for example on a NaN loss), the partial
history is written to "<WANDB_STUB_OUT>.partial" instead, so a crashed run never looks complete.
"""
import atexit
import json
import os

summary = {}
_history = []
_config = None
_finished = False


def _dump(path):
    temporary = path + ".tmp"
    with open(temporary, "w") as stream:
        json.dump({"config": _config, "summary": dict(summary), "history": _history,
                   "finished": _finished}, stream)
    os.replace(temporary, path)


def init(project=None, entity=None, config=None, **kwargs):
    global _config
    _config = config


def log(data, step=None, **kwargs):
    row = dict(data)
    row["_step"] = step
    _history.append(row)


def finish(**kwargs):
    global _finished
    _finished = True
    out = os.environ.get("WANDB_STUB_OUT")
    if out:
        _dump(out)


@atexit.register
def _on_exit():
    out = os.environ.get("WANDB_STUB_OUT")
    if out and not _finished:
        _dump(out + ".partial")
