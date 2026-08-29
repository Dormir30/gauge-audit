"""Arithmetic precision control -- not a detail, a correctness requirement here.

The same-architecture gauge writes  W + gamma * 1_C a^T  into the head. At a gauge
ratio of 10 on ViT-L/16 the added term has entries around 8, while the original head
weights are around 0.03 -- a dynamic range of ~270. The class-dependent signal we
measure lives entirely in those small entries, so every bit of mantissa the matmul
gives up is taken directly out of the quantity under test:

    mantissa      quantisation of W_gauged     resulting error in Q_C z
    fp64 (53b)              9e-16                     1e-15
    fp32 (24b)              5e-07                     6e-07
    TF32 (11b)              4e-03                     5e-03
    bf16  (8b)              3e-02                     4e-02

The first ViT pilot on this machine measured 3.9e-02 -- bf16-level, not fp32 -- so
the container's matmul was silently running at reduced precision. NVIDIA NGC builds
enable TF32/bf16 reductions by default, and on Blackwell torch 2.9 also exposes
`fp32_precision`. None of that is wrong in general; it is wrong for THIS
measurement, where a 4% error in Q_C z would be reported as a violation of a theorem
that is actually exact.

`strict()` forces IEEE fp32 through every path we can reach, and `report()` records
what the flags actually were -- which belongs in the paper's reproducibility record,
because "we ran in fp32" is not a complete statement on modern hardware.
"""
from __future__ import annotations

import warnings

import torch

__all__ = ["strict", "report", "as_dict"]

_FLAGS = [
    ("torch.backends.cuda.matmul.allow_tf32", False),
    ("torch.backends.cudnn.allow_tf32", False),
    ("torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction", False),
    ("torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction", False),
    ("torch.backends.cuda.matmul.fp32_precision", "ieee"),      # torch >= 2.9
    ("torch.backends.cudnn.conv.fp32_precision", "ieee"),       # torch >= 2.9
    ("torch.backends.cudnn.rnn.fp32_precision", "ieee"),
    ("torch.backends.mkldnn.matmul.fp32_precision", "ieee"),
]


def _get(path):
    # torch 2.9 warns whenever the pre-2.9 allow_tf32 flags are read or written.
    # We deliberately set BOTH the old and the new API so the code keeps working
    # across versions, so the warning is expected and would otherwise appear in
    # every log; silence just this one.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*new API settings.*")
        warnings.filterwarnings("ignore", message=".*allow_tf32.*")
        obj = torch
        for part in path.split(".")[1:]:
            obj = getattr(obj, part, None)
            if obj is None:
                return None
        return obj


def _set(path, value):
    parts = path.split(".")[1:]
    obj = torch
    for part in parts[:-1]:
        obj = getattr(obj, part, None)
        if obj is None:
            return False
    if not hasattr(obj, parts[-1]):
        return False
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*new API settings.*")
            warnings.filterwarnings("ignore", message=".*allow_tf32.*")
            setattr(obj, parts[-1], value)
        return True
    except Exception:                                  # noqa: BLE001
        return False


def as_dict():
    """Every precision-relevant flag we can read, for the run record."""
    out = {}
    for path, _ in _FLAGS:
        v = _get(path)
        if v is not None:
            out[path.replace("torch.backends.", "")] = v
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out["float32_matmul_precision"] = torch.get_float32_matmul_precision()
    except Exception:                                  # noqa: BLE001
        pass
    return out


def strict(verbose=True):
    """Force IEEE fp32 everywhere. Returns (before, after) flag dicts."""
    before = as_dict()
    try:
        torch.set_float32_matmul_precision("highest")
    except Exception:                                  # noqa: BLE001
        pass
    for path, value in _FLAGS:
        _set(path, value)
    after = as_dict()
    if verbose:
        changed = {k: (before.get(k), after.get(k))
                   for k in after if before.get(k) != after.get(k)}
        if changed:
            print("  [precision] forced IEEE fp32; changed: "
                  + ", ".join(f"{k}: {v0} -> {v1}" for k, (v0, v1) in changed.items()),
                  flush=True)
        else:
            print(f"  [precision] already IEEE fp32 ({after})", flush=True)
    return before, after


def report():
    return {"flags": as_dict()}
