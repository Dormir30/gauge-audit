"""Probe batches.

The earlier draft probed with random images, which a reviewer can fairly call
uninformative for a proxy that is supposed to rank architectures on real data.
We default to REAL images and fall back to random noise only if the download is
unavailable -- and the run record always states which was used, so the two are
never silently mixed.
"""
from __future__ import annotations

import numpy as np
import torch

__all__ = ["make_probe"]

_CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
_CIFAR_STD = (0.2470, 0.2435, 0.2616)


def _normalize(x):
    mean = torch.tensor(_CIFAR_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(_CIFAR_STD).view(1, 3, 1, 1)
    return (x - mean) / std


def _real_cifar(m, img, num_classes, seed, cache_dir):
    """Real CIFAR images via HuggingFace datasets (the compute nodes can reach
    huggingface.co). Raises on any failure; the caller falls back."""
    from datasets import load_dataset
    name = "uoft-cs/cifar100" if num_classes == 100 else "uoft-cs/cifar10"
    label_key = "fine_label" if num_classes == 100 else "label"
    ds = load_dataset(name, split="test", cache_dir=cache_dir)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(ds), size=m, replace=False)
    xs, ys = [], []
    for i in idx:
        rec = ds[int(i)]
        arr = np.asarray(rec["img"], dtype=np.float32) / 255.0     # (32,32,3)
        xs.append(torch.from_numpy(arr).permute(2, 0, 1))
        ys.append(int(rec[label_key]))
    x = _normalize(torch.stack(xs))
    if img != x.shape[-1]:
        x = torch.nn.functional.interpolate(x, size=(img, img),
                                            mode="bilinear", align_corners=False)
    y = torch.tensor(ys, dtype=torch.long)
    if num_classes == 120:                       # ImageNet16-120 stand-in labels
        y = y % 120
    return x, y


def make_probe(m, img, num_classes, seed=0, kind="real", cache_dir=None,
               device="cpu", dtype=torch.float32):
    """Returns (X, y, source) where source in {"real", "random"}."""
    source = "random"
    if kind == "real":
        try:
            x, y = _real_cifar(m, img, num_classes, seed, cache_dir)
            source = "real"
        except Exception as e:                   # noqa: BLE001 - record and fall back
            print(f"  [probe] real images unavailable ({type(e).__name__}: "
                  f"{str(e)[:120]}); falling back to random", flush=True)
            kind = "random"
    if source == "random":
        g = torch.Generator().manual_seed(int(seed))
        x = torch.randn(m, 3, img, img, generator=g)
        y = torch.randint(0, num_classes, (m,), generator=g)
    return (x.to(device=device, dtype=dtype), y.to(device=device), source)
