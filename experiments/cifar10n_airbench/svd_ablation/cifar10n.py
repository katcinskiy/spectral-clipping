"""CIFAR-10 cache, official CIFAR-10N labels and the fixed 45k/5k train/validation split."""

import argparse
import hashlib
import json
import os

import torch

LABEL_KEYS = {
    "clean": "clean_label",
    "aggre": "aggre_label",
    "worst": "worse_label",
    "rand1": "random_label1",
    "rand2": "random_label2",
    "rand3": "random_label3",
}

# SHA-256 of the CIFAR-10N label file (CIFAR-10_human.pt) used for the paper.
CIFAR10N_SHA256 = "873e69c39cb9b5e97fb6bae2d60bb59b38a5cbc31d2b868f7903dcb2b9dd2310"

# The split: per class, rank the original indices by sha256("seed:label:index") and hold out the lowest 500.
SPLIT_SEED = 20260921
TRAIN_INDICES_SHA256 = "7f92269260ccb44a6dd2e3748cdf391ba40a2e97bf39674e2041eb42cb730f40"
VAL_INDICES_SHA256 = "4a2d75e948c7a2ce283fbd83bea1783895f17e849e5a97c65c72f821cc2a6df9"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def digest_indices(indices):
    return hashlib.sha256(json.dumps(indices, separators=(",", ":")).encode()).hexdigest()


def load_cifar10(path, train=True):
    """AirBench CIFAR-10 cache: uint8 NHWC images and int64 labels, created on first use."""
    file = os.path.join(path, "train.pt" if train else "test.pt")
    if not os.path.exists(file):
        import torchvision
        dset = torchvision.datasets.CIFAR10(path, download=True, train=train)
        tmp = f"{file}.{os.getpid()}.tmp"
        torch.save({
            "images": torch.tensor(dset.data),
            "labels": torch.tensor(dset.targets),
            "classes": dset.classes,
        }, tmp)
        os.replace(tmp, file)
    data = torch.load(file, map_location="cpu", weights_only=True)
    n = 50000 if train else 10000
    assert tuple(data["images"].shape) == (n, 32, 32, 3) and data["images"].dtype == torch.uint8
    assert tuple(data["labels"].shape) == (n,) and data["labels"].dtype == torch.int64
    return data


def load_cifar10n_labels(clean_labels, label_set, noise_path, check_sha256=True):
    """One CIFAR-10N label set in CIFAR-10 training order.

    CIFAR-10_human.pt stores pickled NumPy arrays, so only load a trusted copy of the official file.
    """
    if label_set == "clean":
        return clean_labels
    if check_sha256 and sha256_file(noise_path) != CIFAR10N_SHA256:
        raise ValueError(f"{noise_path} differs from the CIFAR-10N file used for the paper")
    payload = torch.load(noise_path, map_location="cpu", weights_only=False)
    source_clean = torch.as_tensor(payload["clean_label"]).long()
    if not torch.equal(source_clean, clean_labels.long()):
        raise ValueError("CIFAR-10N clean_label does not match the CIFAR-10 training labels")
    labels = torch.as_tensor(payload[LABEL_KEYS[label_set]]).long()
    assert labels.shape == clean_labels.shape and 0 <= int(labels.min()) and int(labels.max()) <= 9
    return labels


def make_split(labels):
    """Stratified split of the 50k training images into 45k train / 5k clean validation (500 per class)."""
    labels = [int(x) for x in labels]
    validation = []
    for label in range(10):
        members = [i for i, target in enumerate(labels) if target == label]
        members.sort(key=lambda i: hashlib.sha256(f"{SPLIT_SEED}:{label}:{i}".encode()).digest())
        validation.extend(members[:500])
    validation.sort()
    held_out = set(validation)
    train = [i for i in range(len(labels)) if i not in held_out]
    if digest_indices(train) != TRAIN_INDICES_SHA256 or digest_indices(validation) != VAL_INDICES_SHA256:
        raise ValueError("Train/validation split differs from the one used for the paper")
    return train, validation


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Prepare the CIFAR-10 cache and check the CIFAR-10N labels.")
    p.add_argument("--path", default="cifar10")
    p.add_argument("--noise-path", default="cifar10/CIFAR-10_human.pt")
    p.add_argument("--labels", default="aggre", choices=sorted(LABEL_KEYS))
    args = p.parse_args()

    train_data = load_cifar10(args.path, train=True)
    load_cifar10(args.path, train=False)
    clean = train_data["labels"]
    noisy = load_cifar10n_labels(clean, args.labels, args.noise_path)
    idx = torch.tensor(make_split(clean)[0])
    rate = (noisy[idx] != clean[idx]).float().mean().item()
    print(f"{args.labels}: label noise on the 45k training split = {100 * rate:.2f}%")
