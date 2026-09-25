# CIFAR-10N (human noisy labels) on the airbench CifarNet with SGDM and no / norm / spectral clipping.
# Model, augmentation and test-time augmentation derived from https://github.com/KellerJordan/cifar10-airbench.

import hashlib
import json
import math
import os
import random
import sys
import time

import hydra
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
from torch import nn

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from clipping import clip_singular_values_randomized_svd  # noqa: E402

torch.backends.cudnn.benchmark = True

CIFAR_MEAN = torch.tensor((0.4914, 0.4822, 0.4465))
CIFAR_STD = torch.tensor((0.2470, 0.2435, 0.2616))
CIFAR10N_KEYS = {"aggre": "aggre_label", "rand1": "random_label1", "worst": "worse_label"}


def load_cifar10(path, train):
    """uint8 images (N, 32, 32, 3) and int64 labels in torchvision order, cached as train.pt / test.pt."""
    cache = os.path.join(path, "train.pt" if train else "test.pt")
    if not os.path.exists(cache):
        dset = torchvision.datasets.CIFAR10(path, download=True, train=train)
        tmp = f"{cache}.{os.getpid()}.tmp"
        torch.save({
            "images": torch.tensor(dset.data),
            "labels": torch.tensor(dset.targets),
            "classes": dset.classes,
        }, tmp)
        os.replace(tmp, cache)
    data = torch.load(cache, map_location="cpu", weights_only=True)
    n = 50000 if train else 10000
    assert data["images"].shape == (n, 32, 32, 3) and data["images"].dtype == torch.uint8
    assert data["labels"].shape == (n,) and data["labels"].dtype == torch.int64
    return data["images"], data["labels"]


def make_split(labels, seed, val_per_class):
    """Class-stratified train / validation split of the CIFAR-10 training set.

    Within each class, images are ranked by SHA256 of "seed:class:index" and the first
    `val_per_class` are held out. Both index lists are returned in the original order.
    """
    labels = [int(y) for y in labels]
    val = []
    for c in range(10):
        members = [i for i, y in enumerate(labels) if y == c]
        members.sort(key=lambda i: hashlib.sha256(f"{seed}:{c}:{i}".encode()).digest())
        val.extend(members[:val_per_class])
    val.sort()
    held_out = set(val)
    train = [i for i in range(len(labels)) if i not in held_out]
    return train, val


def load_cifar10n_labels(path, label_set, clean_labels, expected_sha256=None):
    """One label set of the official CIFAR-10N file, checked against the clean CIFAR-10 labels."""
    if expected_sha256:
        with open(path, "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        if digest != expected_sha256:
            raise ValueError(f"{path} has sha256 {digest}, expected the official CIFAR-10N file "
                             f"{expected_sha256}; set data.noise_sha256=null to skip this check")
    payload = torch.load(path, map_location="cpu", weights_only=False)  # dict of NumPy arrays
    if not torch.equal(torch.as_tensor(payload["clean_label"]).long(), clean_labels):
        raise ValueError("CIFAR-10N clean_label does not match the CIFAR-10 training labels")
    noisy = torch.as_tensor(payload[CIFAR10N_KEYS[label_set]]).long()
    assert noisy.shape == clean_labels.shape and 0 <= int(noisy.min()) and int(noisy.max()) <= 9
    return noisy


def batch_flip_lr(inputs):
    flip_mask = (torch.rand(len(inputs), device=inputs.device) < 0.5).view(-1, 1, 1, 1)
    return torch.where(flip_mask, inputs.flip(-1), inputs)


def batch_crop(images, crop_size):
    r = (images.size(-1) - crop_size) // 2
    shifts = torch.randint(-r, r + 1, size=(len(images), 2), device=images.device)
    images_out = torch.empty((len(images), 3, crop_size, crop_size), device=images.device, dtype=images.dtype)
    if r <= 2:
        for sy in range(-r, r + 1):
            for sx in range(-r, r + 1):
                mask = (shifts[:, 0] == sy) & (shifts[:, 1] == sx)
                images_out[mask] = images[mask, :, r + sy: r + sy + crop_size, r + sx: r + sx + crop_size]
    else:
        images_tmp = torch.empty((len(images), 3, crop_size, crop_size + 2 * r), device=images.device, dtype=images.dtype)
        for s in range(-r, r + 1):
            mask = shifts[:, 0] == s
            images_tmp[mask] = images[mask, :, r + s: r + s + crop_size, :]
        for s in range(-r, r + 1):
            mask = shifts[:, 1] == s
            images_out[mask] = images_tmp[mask, :, :, r + s: r + s + crop_size]
    return images_out


class Loader:
    """In-memory GPU loader with the airbench augmentation and batching."""

    def __init__(self, images, labels, batch_size, train=False, aug=None):
        self.images = (images.cuda().half() / 255).permute(0, 3, 1, 2).to(memory_format=torch.channels_last)
        self.labels = labels.cuda()
        self.normalize = T.Normalize(CIFAR_MEAN, CIFAR_STD)
        self.proc_images = {}
        self.epoch = 0
        self.aug = aug or {}
        self.batch_size = batch_size
        self.drop_last = train
        self.shuffle = train

    def __len__(self):
        return len(self.images) // self.batch_size if self.drop_last else math.ceil(len(self.images) / self.batch_size)

    def __iter__(self):
        if self.epoch == 0:
            images = self.proc_images["norm"] = self.normalize(self.images)
            if self.aug.get("flip", False):
                images = self.proc_images["flip"] = batch_flip_lr(images)
            pad = self.aug.get("translate", 0)
            if pad > 0:
                self.proc_images["pad"] = F.pad(images, (pad,) * 4, "reflect")

        if self.aug.get("translate", 0) > 0:
            images = batch_crop(self.proc_images["pad"], self.images.shape[-2])
        elif self.aug.get("flip", False):
            images = self.proc_images["flip"]
        else:
            images = self.proc_images["norm"]
        if self.aug.get("flip", False) and self.epoch % 2 == 1:
            images = images.flip(-1)

        self.epoch += 1
        indices = (torch.randperm if self.shuffle else torch.arange)(len(images), device=images.device)
        for i in range(len(self)):
            idxs = indices[i * self.batch_size: (i + 1) * self.batch_size]
            yield images[idxs], self.labels[idxs]


class BatchNorm(nn.BatchNorm2d):
    def __init__(self, num_features, momentum=0.6, eps=1e-12):
        super().__init__(num_features, eps=eps, momentum=1 - momentum)
        self.weight.requires_grad = False


class Conv(nn.Conv2d):
    def __init__(self, in_channels, out_channels):
        super().__init__(in_channels, out_channels, kernel_size=3, padding="same", bias=False)

    def reset_parameters(self):
        super().reset_parameters()
        torch.nn.init.dirac_(self.weight.data[: self.weight.size(1)])


class ConvGroup(nn.Module):
    def __init__(self, channels_in, channels_out):
        super().__init__()
        self.conv1 = Conv(channels_in, channels_out)
        self.pool = nn.MaxPool2d(2)
        self.norm1 = BatchNorm(channels_out)
        self.conv2 = Conv(channels_out, channels_out)
        self.norm2 = BatchNorm(channels_out)
        self.activ = nn.GELU()

    def forward(self, x):
        x = self.activ(self.norm1(self.pool(self.conv1(x))))
        return self.activ(self.norm2(self.conv2(x)))


class CifarNet(nn.Module):
    def __init__(self):
        super().__init__()
        widths = (64, 256, 256)
        whiten_kernel_size = 2
        whiten_width = 2 * 3 * whiten_kernel_size ** 2
        self.whiten = nn.Conv2d(3, whiten_width, whiten_kernel_size, padding=0, bias=True)
        self.whiten.weight.requires_grad = False
        self.layers = nn.Sequential(
            nn.GELU(),
            ConvGroup(whiten_width, widths[0]),
            ConvGroup(widths[0], widths[1]),
            ConvGroup(widths[1], widths[2]),
            nn.MaxPool2d(3),
        )
        self.head = nn.Linear(widths[2], 10, bias=False)
        for mod in self.modules():
            if isinstance(mod, BatchNorm):
                mod.float()
            else:
                mod.half()

    def reset(self):
        for m in self.modules():
            if type(m) in (nn.Conv2d, Conv, BatchNorm, nn.Linear):
                m.reset_parameters()
        w = self.head.weight.data
        w *= 1 / w.std()

    def init_whiten(self, train_images, eps=5e-4):
        c, (h, w) = train_images.shape[1], self.whiten.weight.shape[2:]
        patches = train_images.unfold(2, h, 1).unfold(3, w, 1).transpose(1, 3).reshape(-1, c, h, w).float()
        flat = patches.view(len(patches), -1)
        eigvals, eigvecs = torch.linalg.eigh((flat.T @ flat) / len(flat), UPLO="U")
        scaled = eigvecs.T.reshape(-1, c, h, w) / torch.sqrt(eigvals.view(-1, 1, 1, 1) + eps)
        self.whiten.weight.data[:] = torch.cat((scaled, -scaled))

    def forward(self, x, whiten_bias_grad=True):
        b = self.whiten.bias
        x = F.conv2d(x, self.whiten.weight, b if whiten_bias_grad else b.detach())
        x = self.layers(x).view(len(x), -1)
        return self.head(x) / x.size(-1)


class Diverged(RuntimeError):
    pass


def infer(model, loader, tta_level=0):
    def basic(x): return model(x).clone()
    def mirror(x): return 0.5 * model(x) + 0.5 * model(x.flip(-1))

    def mirror_translate(x):
        logits = mirror(x)
        padded = F.pad(x, (1,) * 4, "reflect")
        logits_t = torch.stack([mirror(padded[:, :, 0:32, 0:32]),
                                mirror(padded[:, :, 2:34, 2:34])]).mean(0)
        return 0.5 * logits + 0.5 * logits_t

    fn = [basic, mirror, mirror_translate][tta_level]
    model.eval()
    with torch.no_grad():
        return torch.cat([fn(x) for x in loader.normalize(loader.images).split(2000)])


def evaluate(model, loader, tta_level=0):
    # tta_level=2 averages six views: {identity, mirror} x {no shift, shift up-left, shift down-right}.
    if not all(bool(torch.isfinite(p).all()) for p in model.parameters()):
        raise Diverged("non-finite parameters")
    logits = infer(model, loader, tta_level)
    if not bool(torch.isfinite(logits).all()):
        raise Diverged("non-finite logits")
    return float((logits.argmax(1) == loader.labels).float().mean().item())


def grad_norm(params):
    total = 0.0
    for p in params:
        if p.grad is not None:
            g = p.grad.detach().float()
            total += float(torch.sum(g * g).item())
    return total ** 0.5


def build_clipper(cfg, filter_params):
    """Clips the gradients of the conv filters only (head and biases are left unclipped)."""
    if not cfg.clipping.enabled:
        return None
    if cfg.clipping.type == "norm_clip":
        max_norm = float(cfg.clipping.max_norm)
        return lambda: torch.nn.utils.clip_grad_norm_(filter_params, max_norm)
    if cfg.clipping.type == "spectral_clip":
        if cfg.clipping.spectral_clip_mode != "const" or cfg.clipping.spectral_clip_method != "randomized_svd":
            raise ValueError("Only constant-threshold spectral clipping with randomized_svd is supported here.")
        threshold = float(cfg.clipping.threshold)
        rank = int(cfg.clipping.r_max)
        rp, ri = int(cfg.clipping.randomized_p), int(cfg.clipping.randomized_n_iter)

        @torch.no_grad()
        def _clip():
            for p in filter_params:
                if p.grad is None:
                    continue
                grad = p.grad.data
                clipped, _ = clip_singular_values_randomized_svd(
                    grad.reshape(grad.shape[0], -1), threshold, rank=rank, p=rp, n_iter=ri,
                )
                p.grad.data = clipped.reshape(grad.shape)
        return _clip
    raise ValueError(f"Unknown clipping.type={cfg.clipping.type}")


def train(cfg: DictConfig, wandb_run=None):
    seed = int(cfg.experiment.seed)
    phase = str(cfg.experiment.phase)
    label_set = str(cfg.data.train_labels)
    if phase not in ("tune", "final"):
        raise ValueError(f"experiment.phase must be 'tune' or 'final', got {phase!r}")
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    device_index = torch.cuda.current_device()

    # Data: 45k/5k split of the CIFAR-10 training set; noisy labels for training, clean labels for validation.
    images, clean = load_cifar10(str(cfg.data.path), train=True)
    train_idx, val_idx = make_split(clean.tolist(), int(cfg.data.split_seed), int(cfg.data.val_per_class))
    noisy = load_cifar10n_labels(str(cfg.data.noise_path), label_set, clean, cfg.data.noise_sha256)
    train_idx, val_idx = torch.tensor(train_idx), torch.tensor(val_idx)
    batch_size = int(cfg.training.batch_size)
    eval_batch_size = int(cfg.evaluation.batch_size)
    train_loader = Loader(images[train_idx], noisy[train_idx], batch_size, train=True,
                          aug=OmegaConf.to_container(cfg.training.augmentation))
    val_loader = Loader(images[val_idx], clean[val_idx], eval_batch_size)
    test_loader = None
    if phase == "final":
        test_images, test_labels = load_cifar10(str(cfg.data.path), train=False)
        test_loader = Loader(test_images, test_labels, eval_batch_size)
    train_noise_rate = float((noisy[train_idx] != clean[train_idx]).float().mean())
    del images, noisy

    model = CifarNet().cuda().to(memory_format=torch.channels_last)
    model.reset()

    bias_lr = float(cfg.optimizer.bias_lr)
    head_lr = float(cfg.optimizer.head_lr)
    wd = float(cfg.optimizer.wd_base) * batch_size
    filter_params = [p for p in model.parameters() if len(p.shape) == 4 and p.requires_grad]
    norm_biases = [p for n, p in model.named_parameters() if "norm" in n and p.requires_grad]
    assert len(filter_params) == 6
    head_opt = torch.optim.SGD(
        [
            dict(params=[model.whiten.bias], lr=bias_lr, weight_decay=wd / bias_lr),
            dict(params=norm_biases, lr=bias_lr, weight_decay=wd / bias_lr),
            dict(params=[model.head.weight], lr=head_lr, weight_decay=wd / head_lr),
        ],
        momentum=float(cfg.optimizer.sgd_head_momentum),
        nesterov=bool(cfg.optimizer.sgd_head_nesterov),
        fused=bool(cfg.optimizer.fused),
    )
    filter_opt = torch.optim.SGD(
        filter_params,
        lr=float(cfg.optimizer.filter_lr),
        momentum=float(cfg.optimizer.filter_momentum),
        nesterov=bool(cfg.optimizer.filter_nesterov),
        fused=bool(cfg.optimizer.fused),
    )
    optimizers = [head_opt, filter_opt]
    for opt in optimizers:
        for group in opt.param_groups:
            group["initial_lr"] = group["lr"]
    clip = build_clipper(cfg, filter_params)

    epochs = int(cfg.training.total_train_epochs)
    total_steps = math.ceil(epochs * len(train_loader))
    whiten_bias_steps = math.ceil(float(cfg.training.whiten_bias_epochs) * len(train_loader))
    result = {
        "status": "running",
        "phase": phase,
        "seed": seed,
        "labels": label_set,
        "config": {k: v for k, v in OmegaConf.to_container(cfg, resolve=True).items() if k != "search"},
        "train_size": len(train_idx),
        "validation_size": len(val_idx),
        "train_noise_rate": train_noise_rate,
        "steps_per_epoch": len(train_loader),
        "epoch_validation_accuracy": [],
    }
    if test_loader is not None:
        result["epoch_test_accuracy"] = []

    started = time.perf_counter()
    model.init_whiten(train_loader.normalize(train_loader.images[:5000]))
    step = 0
    failure = None
    for epoch in range(epochs):
        model.train()
        for inputs, labels in train_loader:
            outputs = model(inputs, whiten_bias_grad=step < whiten_bias_steps)
            loss = F.cross_entropy(outputs, labels, label_smoothing=float(cfg.training.label_smoothing), reduction="sum")
            if not bool(torch.isfinite(loss)):
                failure = f"non-finite loss at step {step}"
                break
            loss.backward()
            if not all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None):
                failure = f"non-finite gradient at step {step}"
                break

            if clip is not None:
                if cfg.clipping.type == "spectral_clip":
                    # The randomized SVD draws from its own step-seeded CUDA stream, so clipping does not
                    # change the augmentation and shuffling randomness (paired runs across methods).
                    with torch.random.fork_rng(devices=[device_index]):
                        torch.cuda.manual_seed((seed * 1000003 + step + 1) % (2**63 - 1))
                        clip()
                else:
                    clip()
            if not math.isfinite(grad_norm(filter_params)):
                failure = f"non-finite gradient after clipping at step {step}"
                break

            for group in head_opt.param_groups[:1]:
                group["lr"] = group["initial_lr"] * (1 - step / max(1, whiten_bias_steps))
            for group in head_opt.param_groups[1:] + filter_opt.param_groups:
                group["lr"] = group["initial_lr"] * (1 - step / max(1, total_steps))
            for opt in optimizers:
                opt.step()
            model.zero_grad(set_to_none=True)
            step += 1
        if failure:
            break

        try:
            val_acc = evaluate(model, val_loader, tta_level=int(cfg.evaluation.val_tta_level))
            if test_loader is not None:
                test_acc = evaluate(model, test_loader, tta_level=int(cfg.evaluation.val_tta_level))
        except Diverged as err:
            failure = f"epoch {epoch + 1}: {err}"
            break
        train_acc = (outputs.detach().argmax(1) == labels).float().mean().item()
        result["epoch_validation_accuracy"].append(val_acc)
        log = {"epoch": epoch + 1, "train_acc": train_acc, "val_acc": val_acc}
        if test_loader is not None:
            result["epoch_test_accuracy"].append(test_acc)
            log["test_acc"] = test_acc
        print("  ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in log.items()), flush=True)
        if wandb_run is not None:
            wandb_run.log(log)

    result["completed_steps"] = step
    if failure is None:
        try:
            result["validation_accuracy"] = result["epoch_validation_accuracy"][-1]
            result["validation_tta_accuracy"] = evaluate(model, val_loader, tta_level=int(cfg.evaluation.final_tta_level))
            if test_loader is not None:
                result["test_accuracy"] = result["epoch_test_accuracy"][-1]
                result["test_tta_accuracy"] = evaluate(model, test_loader, tta_level=int(cfg.evaluation.final_tta_level))
        except Diverged as err:
            failure = f"final evaluation: {err}"
    if failure is None:
        result["status"] = "complete"
        assert step == total_steps
    else:
        # A diverged run makes its configuration ineligible during tuning.
        result.update(status="diverged", failure=failure, validation_accuracy=None, validation_tta_accuracy=None)
        if test_loader is not None:
            result.update(test_accuracy=None, test_tta_accuracy=None)
    result["time_seconds"] = time.perf_counter() - started
    return result


def write_json(path, payload):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


@hydra.main(config_path="configs", config_name="sgdm_no_clip", version_base=None)
def main(cfg: DictConfig):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required.")

    wandb_run = None
    if bool(cfg.wandb.enabled):
        import wandb
        kwargs = dict(project=str(cfg.wandb.project), config=OmegaConf.to_container(cfg, resolve=True))
        if cfg.wandb.entity is not None:
            kwargs["entity"] = str(cfg.wandb.entity)
        if cfg.wandb.run_name:
            kwargs["name"] = str(cfg.wandb.run_name).strip()
        if cfg.wandb.tags:
            kwargs["tags"] = [str(t) for t in cfg.wandb.tags]
        wandb_run = wandb.init(**kwargs)

    result = train(cfg, wandb_run)
    output = cfg.experiment.output or os.path.join(HydraConfig.get().runtime.output_dir, "result.json")
    write_json(str(output), result)
    summary = {k: result.get(k) for k in ("status", "validation_tta_accuracy", "test_tta_accuracy") if k in result}
    print(json.dumps({**summary, "output": str(output)}), flush=True)

    if wandb_run is not None:
        wandb_run.summary.update(summary)
        wandb_run.finish()


if __name__ == "__main__":
    main()
