# CIFAR-10N (human noisy labels) on the airbench CifarNet with SGDM: matched comparison of
# global norm clipping, layer-wise norm clipping, constant spectral clipping and SPECTRA.
# Model, loader, augmentation and test-time augmentation derived from
# https://github.com/KellerJordan/cifar10-airbench.
#
# One training per call, from experiments/cifar10n_airbench/:
#
#   python matched_comparison/train.py --config-name=spectral experiment.seed=1201 data.train_labels=worst
#
# tuning/run_plan.py runs many trainings in one process and reuses the compiled model.

import argparse
import copy
import hashlib
import json
import math
import os
import random
import sys
import time
from math import ceil

import torch
import torch.nn.functional as F
import torchvision.transforms as T
from omegaconf import DictConfig, OmegaConf
from torch import nn

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
if EXP_DIR not in sys.path:
    sys.path.insert(0, EXP_DIR)

from cifar10n import load_cifar10n_train_labels, normalize_train_labels  # noqa: E402
from clippers import build_clipper  # noqa: E402

torch.backends.cudnn.benchmark = True

METHODS = ("global_norm", "layerwise_norm", "spectral", "spectra")

# SHA-256 fingerprints of the data used for the paper, checked when data.check_fingerprints is true.
# The index and label fingerprints hash the int64 tensors. They hold for split_seed 20261106.
CIFAR10N_SHA256 = "873e69c39cb9b5e97fb6bae2d60bb59b38a5cbc31d2b868f7903dcb2b9dd2310"
PAPER_SPLIT_SEED = 20261106
PAPER_FINGERPRINTS = {
    "clean_labels": "f5cfe00b0f00968c0cc5ff3b1d2de51b10e33efa277c2986f4e0fa63e58c9f4f",
    "train_indices": "1c6a9758b6c3794d8646d8dc8f8dd315b4c93a506963965d6ac5130183eccfde",
    "validation_indices": "20464499bc629fd8d80fdde360ebe27ff33b2e43853532f55c645dcec7cb5f82",
    "train_labels": {
        "aggre": "e6d4a833d8281096eda797994849cadf0629dafed0d4c4e5fc90e4e16240d219",
        "rand1": "e0781de5c5180729a568401754090c0409b85f2425ff33fddf1079f444b70a60",
        "worst": "387f3502e832cd59a13553c4ca13ce1c3b65c63f8e6c8d11a5fe22443bff2816",
    },
}
_VERIFIED_NOISE_FILES = set()


#############################################
#                DataLoader                 #
#############################################

CIFAR_MEAN = torch.tensor((0.4914, 0.4822, 0.4465))
CIFAR_STD = torch.tensor((0.2470, 0.2435, 0.2616))


def batch_flip_lr(inputs):
    flip_mask = (torch.rand(len(inputs), device=inputs.device) < 0.5).view(-1, 1, 1, 1)
    return torch.where(flip_mask, inputs.flip(-1), inputs)


def batch_crop(images, crop_size):
    r = (images.size(-1) - crop_size) // 2
    shifts = torch.randint(-r, r + 1, size=(len(images), 2), device=images.device)
    images_out = torch.empty((len(images), 3, crop_size, crop_size), device=images.device, dtype=images.dtype)
    # The two cropping methods in this if-else produce equivalent results, but the second is faster for r > 2.
    if r <= 2:
        for sy in range(-r, r + 1):
            for sx in range(-r, r + 1):
                mask = (shifts[:, 0] == sy) & (shifts[:, 1] == sx)
                images_out[mask] = images[mask, :, r + sy : r + sy + crop_size, r + sx : r + sx + crop_size]
    else:
        images_tmp = torch.empty((len(images), 3, crop_size, crop_size + 2 * r), device=images.device, dtype=images.dtype)
        for s in range(-r, r + 1):
            mask = shifts[:, 0] == s
            images_tmp[mask] = images[mask, :, r + s : r + s + crop_size, :]
        for s in range(-r, r + 1):
            mask = shifts[:, 1] == s
            images_out[mask] = images_tmp[mask, :, :, r + s : r + s + crop_size]
    return images_out


class CifarLoader:
    def __init__(self, path, train=True, batch_size=500, aug=None):
        data_path = os.path.join(path, "train.pt" if train else "test.pt")
        if not os.path.exists(data_path):
            # Same cache as the parent experiment: uint8 images and int64 labels in torchvision order.
            import torchvision
            dset = torchvision.datasets.CIFAR10(path, download=True, train=train)
            tmp = f"{data_path}.{os.getpid()}.tmp"
            torch.save({
                "images": torch.tensor(dset.data),
                "labels": torch.tensor(dset.targets),
                "classes": dset.classes,
            }, tmp)
            os.replace(tmp, data_path)
        data = torch.load(data_path, map_location=torch.device("cuda"), weights_only=True)
        self.images, self.labels, self.classes = data["images"], data["labels"], data["classes"]
        # It's faster to load+process uint8 data than to load preprocessed fp16 data
        self.images = (self.images.half() / 255).permute(0, 3, 1, 2).to(memory_format=torch.channels_last)

        self.normalize = T.Normalize(CIFAR_MEAN, CIFAR_STD)
        self.proc_images = {}  # Saved results of image processing to be done on the first epoch
        self.epoch = 0

        self.aug = aug or {}
        for k in self.aug.keys():
            assert k in ["flip", "translate"], "Unrecognized key: %s" % k

        self.batch_size = batch_size
        self.drop_last = train
        self.shuffle = train

    def __len__(self):
        return len(self.images) // self.batch_size if self.drop_last else ceil(len(self.images) / self.batch_size)

    def __iter__(self):
        if self.epoch == 0:
            images = self.proc_images["norm"] = self.normalize(self.images)
            # Pre-flip images in order to do every-other epoch flipping scheme
            if self.aug.get("flip", False):
                images = self.proc_images["flip"] = batch_flip_lr(images)
            # Pre-pad images to save time when doing random translation
            pad = self.aug.get("translate", 0)
            if pad > 0:
                self.proc_images["pad"] = F.pad(images, (pad,) * 4, "reflect")

        if self.aug.get("translate", 0) > 0:
            images = batch_crop(self.proc_images["pad"], self.images.shape[-2])
        elif self.aug.get("flip", False):
            images = self.proc_images["flip"]
        else:
            images = self.proc_images["norm"]
        # Flip all images together every other epoch. This increases diversity relative to random flipping
        if self.aug.get("flip", False):
            if self.epoch % 2 == 1:
                images = images.flip(-1)

        self.epoch += 1

        indices = (torch.randperm if self.shuffle else torch.arange)(len(images), device=images.device)
        for i in range(len(self)):
            idxs = indices[i * self.batch_size : (i + 1) * self.batch_size]
            yield (images[idxs], self.labels[idxs])


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def tensor_sha(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def check_noise_file(noise_path):
    """The official CIFAR-10N label file, by SHA-256. Checked once per process."""
    key = os.path.abspath(str(noise_path))
    if key not in _VERIFIED_NOISE_FILES:
        if sha256_file(key) != CIFAR10N_SHA256:
            raise RuntimeError(f"{noise_path} differs from the CIFAR-10N label file used for the paper. "
                               "Set data.check_fingerprints=false to skip this check.")
        _VERIFIED_NOISE_FILES.add(key)


def check_split(cfg, clean_labels, train_labels, train_idx, val_idx):
    """Compare labels and the train/validation split with the ones used for the paper."""
    if int(cfg.data.split_seed) != PAPER_SPLIT_SEED or int(cfg.data.val_size) != 5000:
        return
    expected = PAPER_FINGERPRINTS
    actual = {"clean_labels": clean_labels, "train_indices": train_idx, "validation_indices": val_idx}
    for key, tensor in actual.items():
        if tensor_sha(tensor) != expected[key]:
            raise RuntimeError(f"{key} differ from the ones used for the paper. "
                               "Set data.check_fingerprints=false to skip this check.")
    label_set = normalize_train_labels(cfg.data.train_labels)
    if label_set in expected["train_labels"] and tensor_sha(train_labels) != expected["train_labels"][label_set]:
        raise RuntimeError(f"The {label_set} training labels differ from the ones used for the paper. "
                           "Set data.check_fingerprints=false to skip this check.")


#############################################
#            Network Definition             #
#############################################


# note the use of low BatchNorm stats momentum
class BatchNorm(nn.BatchNorm2d):
    def __init__(self, num_features, momentum=0.6, eps=1e-12):
        super().__init__(num_features, eps=eps, momentum=1 - momentum)
        self.weight.requires_grad = False
        # Note that PyTorch already initializes the weights to one and bias to zero


class Conv(nn.Conv2d):
    def __init__(self, in_channels, out_channels):
        super().__init__(in_channels, out_channels, kernel_size=3, padding="same", bias=False)

    def reset_parameters(self):
        super().reset_parameters()
        w = self.weight.data
        torch.nn.init.dirac_(w[: w.size(1)])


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
        x = self.conv1(x)
        x = self.pool(x)
        x = self.norm1(x)
        x = self.activ(x)
        x = self.conv2(x)
        x = self.norm2(x)
        x = self.activ(x)
        return x


class CifarNet(nn.Module):
    def __init__(self):
        super().__init__()
        widths = dict(block1=64, block2=256, block3=256)
        whiten_kernel_size = 2
        whiten_width = 2 * 3 * whiten_kernel_size**2
        self.whiten = nn.Conv2d(3, whiten_width, whiten_kernel_size, padding=0, bias=True)
        self.whiten.weight.requires_grad = False
        self.layers = nn.Sequential(
            nn.GELU(),
            ConvGroup(whiten_width, widths["block1"]),
            ConvGroup(widths["block1"], widths["block2"]),
            ConvGroup(widths["block2"], widths["block3"]),
            nn.MaxPool2d(3),
        )
        self.head = nn.Linear(widths["block3"], 10, bias=False)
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
        patches_flat = patches.view(len(patches), -1)
        est_patch_covariance = (patches_flat.T @ patches_flat) / len(patches_flat)
        eigenvalues, eigenvectors = torch.linalg.eigh(est_patch_covariance, UPLO="U")
        eigenvectors_scaled = eigenvectors.T.reshape(-1, c, h, w) / torch.sqrt(eigenvalues.view(-1, 1, 1, 1) + eps)
        self.whiten.weight.data[:] = torch.cat((eigenvectors_scaled, -eigenvectors_scaled))

    def forward(self, x, whiten_bias_grad=True):
        b = self.whiten.bias
        x = F.conv2d(x, self.whiten.weight, b if whiten_bias_grad else b.detach())
        x = self.layers(x)
        x = x.view(len(x), -1)
        return self.head(x) / x.size(-1)


############################################
#                 Logging                  #
############################################


def print_columns(columns_list, is_head=False, is_final_entry=False):
    print_string = ""
    for col in columns_list:
        print_string += "|  %s  " % col
    print_string += "|"
    if is_head:
        print("-" * len(print_string))
    print(print_string)
    if is_head or is_final_entry:
        print("-" * len(print_string))


logging_columns_list = ["run   ", "epoch", "train_acc", "val_acc", "tta_val_acc", "time_seconds"]


def print_training_details(variables, is_final_entry):
    formatted = []
    for col in logging_columns_list:
        var = variables.get(col.strip(), None)
        if type(var) in (int, str):
            res = str(var)
        elif type(var) is float:
            res = "{:0.4f}".format(var)
        else:
            assert var is None
            res = ""
        formatted.append(res.rjust(len(col)))
    print_columns(formatted, is_final_entry=is_final_entry)


############################################
#               Evaluation                 #
############################################


def infer(model, loader, tta_level=0):
    # Test-time augmentation strategy (for tta_level=2):
    # 1. Flip/mirror the image left-to-right (50% of the time).
    # 2. Translate the image by one pixel either up-and-left or down-and-right (50% of the time,
    #    i.e. both happen 25% of the time).
    #
    # This creates 6 views per image (left/right times the two translations and no-translation),
    # which we evaluate and then weight according to the given probabilities.

    def infer_basic(inputs, net):
        return net(inputs).clone()

    def infer_mirror(inputs, net):
        return 0.5 * net(inputs) + 0.5 * net(inputs.flip(-1))

    def infer_mirror_translate(inputs, net):
        logits = infer_mirror(inputs, net)
        pad = 1
        padded_inputs = F.pad(inputs, (pad,) * 4, "reflect")
        inputs_translate_list = [
            padded_inputs[:, :, 0:32, 0:32],
            padded_inputs[:, :, 2:34, 2:34],
        ]
        logits_translate_list = [infer_mirror(inputs_translate, net) for inputs_translate in inputs_translate_list]
        logits_translate = torch.stack(logits_translate_list).mean(0)
        return 0.5 * logits + 0.5 * logits_translate

    model.eval()
    test_images = loader.normalize(loader.images)
    infer_fn = [infer_basic, infer_mirror, infer_mirror_translate][tta_level]
    with torch.no_grad():
        return torch.cat([infer_fn(inputs, model) for inputs in test_images.split(2000)])


def evaluate(model, loader, tta_level=0):
    logits = infer(model, loader, tta_level)
    if not torch.isfinite(logits).all().item():
        raise FloatingPointError("Nonfinite evaluation logits")
    return (logits.argmax(1) == loader.labels).float().mean().item()


############################################
#                Training                  #
############################################


def build_filter_optimizer(filter_params, cfg: DictConfig, fused):
    lr = float(cfg.optimizer.filter_lr)
    momentum = float(cfg.optimizer.filter_momentum)
    nesterov = bool(cfg.optimizer.filter_nesterov)
    base = torch.optim.SGD(filter_params, lr=lr, momentum=momentum, nesterov=nesterov, fused=fused)
    if str(cfg.clipping.type) == "spectra":
        from official_spectra import wrap_official_spectra
        return wrap_official_spectra(base, cfg.clipping.threshold)
    return base


def compute_grad_norm(params):
    total_sq = 0.0
    for p in params:
        if p.grad is None:
            continue
        g = p.grad.detach()
        total_sq += float(torch.sum(g.float() * g.float()).item())
    return total_sq ** 0.5


def train_one_run(run, model, cfg: DictConfig):
    """One training of an already built model. Returns the airbench metrics.

    The evaluation split is the clean validation split in the tuning phase and the CIFAR-10 test
    set in the final phase. The metric names keep the airbench convention for both phases:
    `val_acc` and `tta_val_acc` are the accuracies on the evaluation split.
    """
    phase = str(cfg.experiment.phase)
    if phase not in ("tune", "final"):
        raise ValueError(f"experiment.phase must be 'tune' or 'final', got {phase!r}")
    if str(cfg.clipping.type) not in METHODS:
        raise ValueError(f"clipping.type must be one of {METHODS}, got {cfg.clipping.type!r}")
    batch_size = int(cfg.training.batch_size)
    bias_lr = float(cfg.optimizer.bias_lr)
    head_lr = float(cfg.optimizer.head_lr)
    wd = float(cfg.optimizer.wd_base) * batch_size
    use_fused = bool(cfg.optimizer.fused)
    check = bool(cfg.data.check_fingerprints)

    train_loader = CifarLoader(
        cfg.data.path,
        train=True,
        batch_size=batch_size,
        aug=dict(
            flip=bool(cfg.training.augmentation.flip),
            translate=int(cfg.training.augmentation.translate),
        ),
    )
    clean_labels = train_loader.labels.clone()
    if check and normalize_train_labels(cfg.data.train_labels) != "clean":
        check_noise_file(cfg.data.noise_path)
    train_loader.labels = load_cifar10n_train_labels(
        train_loader.labels,
        train_labels=cfg.data.train_labels,
        noise_path=cfg.data.noise_path,
    )
    # Fixed clean holdout, excluded from both optimization and whitening.
    split_gen = torch.Generator(device="cpu").manual_seed(int(cfg.data.split_seed))
    permutation = torch.randperm(len(clean_labels), generator=split_gen)
    val_idx = permutation[:int(cfg.data.val_size)].to(train_loader.images.device)
    train_idx = permutation[int(cfg.data.val_size):].to(train_loader.images.device)
    if phase == "tune":
        test_loader = copy.copy(train_loader)
        test_loader.images = train_loader.images[val_idx]
        test_loader.labels = clean_labels[val_idx]
        test_loader.proc_images = {}
        test_loader.aug = {}
        test_loader.shuffle = False
        test_loader.drop_last = False
        test_loader.batch_size = int(cfg.evaluation.batch_size)
    else:
        test_loader = CifarLoader(cfg.data.path, train=False, batch_size=int(cfg.evaluation.batch_size))
    train_loader.images = train_loader.images[train_idx]
    train_loader.labels = train_loader.labels[train_idx]
    assert len(train_loader.images) == 45000 and len(val_idx) == 5000
    if check:
        check_split(cfg, clean_labels, train_loader.labels, train_idx, val_idx)

    total_train_steps = ceil(float(cfg.training.total_train_epochs) * len(train_loader))
    whiten_bias_train_steps = ceil(float(cfg.training.whiten_bias_epochs) * len(train_loader))

    # Create optimizers and learning rate schedulers
    filter_params = [p for p in model.parameters() if len(p.shape) == 4 and p.requires_grad]
    norm_biases = [p for n, p in model.named_parameters() if "norm" in n and p.requires_grad]
    param_configs = [
        dict(params=[model.whiten.bias], lr=bias_lr, weight_decay=wd / bias_lr),
        dict(params=norm_biases, lr=bias_lr, weight_decay=wd / bias_lr),
        dict(params=[model.head.weight], lr=head_lr, weight_decay=wd / head_lr),
    ]
    optimizer1 = torch.optim.SGD(
        param_configs,
        momentum=float(cfg.optimizer.sgd_head_momentum),
        nesterov=bool(cfg.optimizer.sgd_head_nesterov),
        fused=use_fused,
    )
    optimizer2 = build_filter_optimizer(filter_params, cfg, fused=use_fused)
    filter_param_ids = {id(p) for p in filter_params}
    filter_param_names = [name for name, p in model.named_parameters() if id(p) in filter_param_ids]
    optimizers = [optimizer1, optimizer2]
    for opt in optimizers:
        for group in opt.param_groups:
            group["initial_lr"] = group["lr"]

    # Gradient clipper for the six filters. None for SPECTRA, which wraps the filter optimizer instead.
    clipper = build_clipper(cfg, filter_params, filter_param_names)
    if str(cfg.clipping.type) == "spectra":
        # The head and bias optimizer stays outside the SPECTRA wrapper.
        filter_ids = {id(p) for p in filter_params}
        other_ids = {id(p) for g in optimizer1.param_groups for p in g["params"]}
        trainable_ids = {id(p) for p in model.parameters() if p.requires_grad}
        if filter_ids & other_ids or filter_ids | other_ids != trainable_ids:
            raise RuntimeError("SPECTRA/head-bias optimizers do not form a disjoint training scope")

    # For accurately timing GPU code
    starter = torch.cuda.Event(enable_timing=True)
    ender = torch.cuda.Event(enable_timing=True)
    time_seconds = 0.0

    def start_timer():
        starter.record()

    def stop_timer():
        ender.record()
        torch.cuda.synchronize()
        nonlocal time_seconds
        time_seconds += 1e-3 * starter.elapsed_time(ender)

    model.zero_grad(set_to_none=True)
    model.reset()
    step = 0
    epoch_train_accs = []
    epoch_val_accs = []
    epoch_grad_norms = []

    # Initialize the whitening layer using training images
    start_timer()
    train_images = train_loader.normalize(train_loader.images[:5000])
    model.init_whiten(train_images)
    stop_timer()

    for epoch in range(ceil(total_train_steps / len(train_loader))):
        ####################
        #     Training     #
        ####################

        start_timer()
        model.train()
        grad_norm_sum = 0.0
        grad_norm_steps = 0
        for inputs, labels in train_loader:
            outputs = model(inputs, whiten_bias_grad=(step < whiten_bias_train_steps))
            loss = F.cross_entropy(
                outputs,
                labels,
                label_smoothing=float(cfg.training.label_smoothing),
                reduction="sum",
            )
            if not torch.isfinite(loss).item():
                raise FloatingPointError(f"Nonfinite training loss at step {step}")
            loss.backward()

            if not bool(torch.stack([torch.isfinite(p.grad).all() for p in model.parameters()
                                     if p.grad is not None]).all().item()):
                raise FloatingPointError(f"Nonfinite model gradient before clipping at step {step}")
            if clipper is not None:
                clipper.clip(model)
            step_grad_norm = compute_grad_norm(filter_params)
            if not math.isfinite(step_grad_norm):
                raise FloatingPointError(f"Nonfinite filter gradient norm at step {step}")
            grad_norm_sum += step_grad_norm
            grad_norm_steps += 1

            for group in optimizer1.param_groups[:1]:
                group["lr"] = group["initial_lr"] * (1 - step / max(1, whiten_bias_train_steps))
            for group in optimizer1.param_groups[1:] + optimizer2.param_groups:
                group["lr"] = group["initial_lr"] * (1 - step / max(1, total_train_steps))

            for opt in optimizers:
                opt.step()
            finite_tensors = [p.detach() for p in model.parameters()]
            finite_tensors += [v for opt in optimizers for state in opt.state.values()
                               for v in state.values() if isinstance(v, torch.Tensor)]
            if not bool(torch.stack([torch.isfinite(v).all() for v in finite_tensors]).all().item()):
                raise FloatingPointError(f"Nonfinite model/optimizer state at step {step}")
            model.zero_grad(set_to_none=True)
            step += 1
            if step >= total_train_steps:
                break
        stop_timer()

        ####################
        #    Evaluation    #
        ####################

        # Save the accuracy from the last training batch of the epoch
        train_acc = (outputs.detach().argmax(1) == labels).float().mean().item()
        val_acc = evaluate(model, test_loader, tta_level=int(cfg.evaluation.val_tta_level))
        grad_norm = grad_norm_sum / max(1, grad_norm_steps)
        epoch_train_accs.append(float(train_acc))
        epoch_val_accs.append(float(val_acc))
        epoch_grad_norms.append(float(grad_norm))
        print_training_details(locals(), is_final_entry=False)
        run = None  # Only print the run number once

    ####################
    #  TTA Evaluation  #
    ####################

    start_timer()
    tta_val_acc = evaluate(model, test_loader, tta_level=int(cfg.evaluation.final_tta_level))
    stop_timer()
    epoch = "eval"
    print_training_details(locals(), is_final_entry=True)

    if step != total_train_steps or (clipper is not None and clipper.steps != step):
        raise RuntimeError("Incomplete training or clipping coverage")
    return {
        "updates": step,
        "eval_split": "validation" if phase == "tune" else "test",
        "tta_val_acc": float(tta_val_acc),
        "val_acc": float(val_acc),
        "time_seconds": float(time_seconds),
        "epoch_train_accs": epoch_train_accs,
        "epoch_val_accs": epoch_val_accs,
        "epoch_grad_norms": epoch_grad_norms,
    }


############################################
#          One run and its record          #
############################################


def load_config(name, overrides=()):
    """configs/base.yaml, then configs/<name>.yaml, then key=value overrides."""
    config_dir = os.path.join(EXP_DIR, "configs")
    return OmegaConf.merge(
        OmegaConf.load(os.path.join(config_dir, "base.yaml")),
        OmegaConf.load(os.path.join(config_dir, f"{name}.yaml")),
        OmegaConf.from_dotlist(list(overrides)),
    )


def build_model(cfg):
    model = CifarNet().to("cuda").to(memory_format=torch.channels_last)
    if bool(cfg.experiment.compile_model):
        model.compile(mode=str(cfg.experiment.compile_mode))
    return model


def is_numerical(exc):
    if isinstance(exc, (FloatingPointError, torch.linalg.LinAlgError)):
        return True
    msg = str(exc).lower()
    return isinstance(exc, RuntimeError) and any(s in msg for s in (
        "algorithm failed to converge", "input matrix contained non-finite",
        "input matrix contains non-finite", "linalg.svd: the algorithm failed"))


def finite_metrics(value):
    if isinstance(value, dict):
        for v in value.values():
            finite_metrics(v)
    elif isinstance(value, (tuple, list)):
        for v in value:
            finite_metrics(v)
    elif isinstance(value, float) and not math.isfinite(value):
        raise FloatingPointError("Nonfinite completed metrics")


def reset_attempt_rng(model, seed):
    model.zero_grad(set_to_none=True)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_training(model, cfg):
    """Train once and return the result record.

    The model is built and compiled before the seeds are set, so every training starts from the
    same RNG stream. A numerical failure (non-finite loss, gradient, state or logits, or a failed
    SVD) is recorded with status `failed_numerical`. Any other error is raised.
    """
    seed = int(cfg.experiment.seed)
    reset_attempt_rng(model, seed)
    torch.cuda.reset_peak_memory_stats()
    record = dict(
        status="running",
        phase=str(cfg.experiment.phase),
        method=str(cfg.clipping.type),
        candidate_id=cfg.candidate_id,
        seed=seed,
        labels=normalize_train_labels(cfg.data.train_labels),
        config=OmegaConf.to_container(cfg, resolve=True),
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
    )
    began = time.monotonic()
    try:
        metrics = train_one_run(seed, model, cfg)
        torch.cuda.synchronize()
        finite_metrics(metrics)
        if not 0 <= metrics["tta_val_acc"] <= 1:
            raise RuntimeError("Accuracy outside [0, 1]")
        record.update(status="ok", metrics=metrics)
    except Exception as exc:
        if not is_numerical(exc):
            raise
        record.update(status="failed_numerical", metrics=None, error_type=type(exc).__name__, error=str(exc))
    finally:
        model.zero_grad(set_to_none=True)
    record.update(wall_seconds=time.monotonic() - began,
                  gpu_peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30)
    return record


def write_json(path, payload):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=2, allow_nan=False)
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser(description="One CIFAR-10N training of the matched comparison.")
    parser.add_argument("--config-name", required=True, choices=METHODS, help="configs/<name>.yaml")
    parser.add_argument("overrides", nargs="*",
                        help="key=value overrides, e.g. experiment.seed=1202 data.train_labels=worst")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required.")

    cfg = load_config(args.config_name, args.overrides)
    model = build_model(cfg)
    print_columns(logging_columns_list, is_head=True)
    record = run_training(model, cfg)
    output = cfg.experiment.output or os.path.join(
        "results", "matched_comparison", "single",
        f"{record['method']}_{record['labels']}_{record['phase']}_{record['seed']}.json")
    write_json(str(output), record)
    summary = {"status": record["status"], "eval_split": "validation" if record["phase"] == "tune" else "test"}
    if record["metrics"] is not None:
        summary["tta_val_acc"] = record["metrics"]["tta_val_acc"]
    print(json.dumps({**summary, "output": str(output)}), flush=True)


if __name__ == "__main__":
    main()
