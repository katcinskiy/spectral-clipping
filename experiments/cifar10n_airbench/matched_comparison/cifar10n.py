"""Utilities for overlaying official CIFAR-10N labels on CIFAR-10."""

from __future__ import annotations

import os
from pathlib import Path

import torch


LABEL_KEYS = {
    "clean": "clean_label",
    "aggre": "aggre_label",
    "worst": "worse_label",
    "rand1": "random_label1",
    "rand2": "random_label2",
    "rand3": "random_label3",
}


def normalize_train_labels(train_labels: str) -> str:
    """Return a validated CIFAR-10/CIFAR-10N label-set name."""
    name = str(train_labels).strip().lower()
    if name not in LABEL_KEYS:
        choices = ", ".join(LABEL_KEYS)
        raise ValueError(f"Unknown data.train_labels={train_labels!r}. Choose one of: {choices}")
    return name


def load_cifar10n_train_labels(
    clean_labels: torch.Tensor,
    train_labels: str = "clean",
    noise_path: str | os.PathLike[str] | None = None,
) -> torch.Tensor:
    """Load one official CIFAR-10N label set, preserving the clean-label device.

    The official ``CIFAR-10_human.pt`` file contains NumPy arrays serialized
    with pickle, so it must come from a trusted source. Its ``clean_label``
    field is checked against the torchvision-order labels before the noisy
    targets are accepted.
    """
    label_set = normalize_train_labels(train_labels)
    if label_set == "clean":
        return clean_labels

    if noise_path is None:
        raise ValueError(
            f"data.noise_path is required when data.train_labels={label_set!r}"
        )
    path = Path(os.path.expanduser(os.fspath(noise_path)))
    if not path.is_file():
        raise FileNotFoundError(f"CIFAR-10N label file not found: {path}")

    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a dictionary in CIFAR-10N label file: {path}")

    selected_key = LABEL_KEYS[label_set]
    missing = [key for key in ("clean_label", selected_key) if key not in payload]
    if missing:
        raise ValueError(f"CIFAR-10N label file is missing keys {missing}: {path}")

    expected_clean = clean_labels.detach().to(device="cpu", dtype=torch.long)
    source_clean = _validate_label_vector(
        payload["clean_label"], "clean_label", len(expected_clean), path
    )
    selected = _validate_label_vector(
        payload[selected_key], selected_key, len(expected_clean), path
    )

    if not torch.equal(source_clean, expected_clean):
        mismatch_count = int((source_clean != expected_clean).sum().item())
        raise ValueError(
            "CIFAR-10N clean_label does not match the cached CIFAR-10 training "
            f"labels ({mismatch_count} mismatches). Check the dataset ordering."
        )

    return selected.to(device=clean_labels.device)


def _validate_label_vector(values, key: str, expected_size: int, path: Path) -> torch.Tensor:
    labels = torch.as_tensor(values)
    if labels.ndim != 1 or labels.numel() != expected_size:
        raise ValueError(
            f"{key} in {path} must have shape ({expected_size},), "
            f"got {tuple(labels.shape)}"
        )

    integer_labels = labels.to(dtype=torch.long)
    if torch.is_floating_point(labels) and not torch.equal(
        labels, integer_labels.to(dtype=labels.dtype)
    ):
        raise ValueError(f"{key} in {path} contains non-integer labels")
    if integer_labels.numel() and (
        int(integer_labels.min().item()) < 0 or int(integer_labels.max().item()) > 9
    ):
        raise ValueError(f"{key} in {path} contains labels outside [0, 9]")
    return integer_labels
