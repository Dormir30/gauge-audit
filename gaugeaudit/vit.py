"""Pretrained ViT-L/16: loading, head access, feature capture, gauge calibration.

Why ViT-L/16 is the right carrier for the same-architecture attack: its classifier
head is a plain linear layer that is NOT weight-tied to anything (unlike a decoder
LM's output head, which is usually tied to the input embedding). So

    W -> W + gamma * 1_C a^T

changes the numerical value of an existing weight matrix and nothing else: same
architecture, same parameter count, same everything the optimizer can see.
"""
from __future__ import annotations

import os

import torch
import torch.nn as nn

__all__ = ["load_vit", "head_module", "capture_features", "calibrate_gamma",
           "unit_direction", "load_probe_images", "IMAGENET_MEAN",
           "IMAGENET_STD"]

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# --------------------------------------------------------------------------- model
def _load_torchvision(name, weights_path, device, dtype):
    import torchvision.models as tvm
    fn = getattr(tvm, name)
    if weights_path:
        model = fn(weights=None)
        sd = torch.load(weights_path, map_location="cpu")
        model.load_state_dict(sd.get("state_dict", sd))
        src = f"torchvision:{name}:local({os.path.basename(weights_path)})"
    else:
        wname = {"vit_l_16": "ViT_L_16_Weights", "vit_b_16": "ViT_B_16_Weights"}.get(name)
        w = getattr(tvm, wname).IMAGENET1K_V1 if wname else "DEFAULT"
        model = fn(weights=w)
        src = f"torchvision:{name}:IMAGENET1K_V1"
    return model.eval().to(device=device, dtype=dtype), src


def _load_timm(name, device, dtype):
    import timm
    tname = {"vit_l_16": "vit_large_patch16_224.augreg_in21k_ft_in1k",
             "vit_b_16": "vit_base_patch16_224.augreg_in21k_ft_in1k"}.get(name, name)
    model = timm.create_model(tname, pretrained=True).eval().to(device=device, dtype=dtype)
    return model, f"timm:{tname}"


def load_vit(name="vit_l_16", weights_path=None, backend="auto", device="cpu",
             dtype=torch.float32, probe_forward_ad=True):
    """Load an ImageNet-pretrained ViT and make it forward-AD differentiable.

    Two things beyond a plain `create_model` happen here, both necessary:

    1. Fused attention is switched off (`kernels.prepare_forward_ad`) and the math
       SDPA backend is forced. torchvision's ViT otherwise dispatches to
       `aten::_native_multi_head_attention`, which has no forward-AD rule, and the
       JVP dies with NotImplementedError deep inside the encoder. The attention
       computed is the same; only the kernel differs.
    2. A one-shot JVP probe runs before anything is returned, so a model that cannot
       be differentiated in forward mode is caught here rather than an hour into a
       Slurm job. With backend="auto" a torchvision failure falls back to timm.

    Returns (model, info); info records the backend, the weights, and the attention
    notes, all of which belong in the paper's reproducibility record.
    """
    from . import kernels

    order = {"auto": ["torchvision", "timm"], "torchvision": ["torchvision"],
             "timm": ["timm"]}[backend]
    errs = []
    for be in order:
        try:
            if be == "torchvision":
                model, src = _load_torchvision(name, weights_path, device, dtype)
            else:
                model, src = _load_timm(name, device, dtype)
        except Exception as e:                        # noqa: BLE001
            errs.append(f"{be} load: {type(e).__name__}: {str(e)[:160]}")
            continue

        notes = kernels.prepare_forward_ad(model)
        info = {"backend": be, "weights": src, "attention_notes": notes,
                "n_params": sum(p.numel() for p in model.parameters()),
                "load_errors": errs or None}
        if not probe_forward_ad:
            return model, info
        size = 224
        x = torch.zeros(2, 3, size, size, device=device, dtype=dtype)
        ok, err = kernels.check_forward_ad(model, x)
        info["forward_ad_probe"] = "ok" if ok else err
        if ok:
            if errs:
                print(f"  [model] using {be} ({errs[0]})", flush=True)
            if notes:
                print(f"  [model] {'; '.join(notes)}", flush=True)
            return model, info
        errs.append(f"{be} forward-AD: {err[:180]}")
        print(f"  [model] {be} cannot do forward-mode AD ({err[:120]})", flush=True)
        del model

    raise RuntimeError("no backend supports forward-mode AD here:\n  "
                       + "\n  ".join(errs))


def head_module(model: nn.Module) -> nn.Linear:
    """The final classifier Linear. torchvision ViT nests it at model.heads.head;
    timm exposes model.head. We resolve by name first and only then fall back to
    'the last nn.Linear', because in a ViT that fallback is easy to get wrong."""
    for path in ("heads.head", "head", "fc", "classifier"):
        mod = model
        try:
            for part in path.split("."):
                mod = getattr(mod, part)
            if isinstance(mod, nn.Linear):
                return mod
        except AttributeError:
            continue
    last = None
    for mod in model.modules():
        if isinstance(mod, nn.Linear):
            last = mod
    if last is None:
        raise ValueError("no classifier Linear found")
    return last


@torch.no_grad()
def capture_features(model, X, micro_batch=32):
    """Return (h, z): the head's INPUT (penultimate features) and the logits.

    A forward pre-hook on the head is the only reliable way to get h for both
    torchvision and timm ViTs without assuming an internal call order.
    """
    head = head_module(model)
    grabbed = []

    def pre_hook(_m, args):
        grabbed.append(args[0].detach())

    handle = head.register_forward_pre_hook(pre_hook)
    hs, zs = [], []
    try:
        for i in range(0, X.shape[0], micro_batch):
            grabbed.clear()
            z = model(X[i:i + micro_batch])
            # .double(), not .float(): a hard cast to fp32 here would put a
            # 1e-7 floor under every fidelity number, so an fp64 run would report
            # max|dp| ~ 1e-7 when the true answer is ~1e-16. Widening is lossless
            # for an fp32 model and exact for an fp64 one.
            hs.append(grabbed[-1].double().cpu())
            zs.append(z.detach().double().cpu())
    finally:
        handle.remove()
    return torch.cat(hs), torch.cat(zs)


# ----------------------------------------------------------------- gauge calibration
def calibrate_gamma(h, z, a, ratios):
    """Choose gamma per target gauge ratio

        r_gamma = Std_x[gamma * a^T h(x)] / Std_{x,c}[z_c(x)] ,

    so the sweep is expressed in units of the model's own logit scale rather than
    in raw gamma, which would be meaningless across models. Returns
    (gammas, diagnostics)."""
    h = h.double()
    z = z.double()
    a = a.double()
    proj = h @ a                                    # (m,)
    s_proj = float(proj.std(unbiased=False))
    s_logit = float(z.reshape(-1).std(unbiased=False))
    if s_proj <= 0:
        raise ValueError("a^T h(x) has zero variance; pick another direction a")
    if s_logit <= 0:
        # torchvision zero-initialises heads.head when weights=None, so an
        # untrained model has z == 0 and every calibrated gamma collapses to 0 --
        # a silently trivial sweep. Refuse rather than "succeed" at measuring
        # nothing.
        raise ValueError(
            "Std[z] == 0: the logits are identically zero, so no gauge ratio can be "
            "calibrated. This happens with an untrained torchvision ViT (its head is "
            "zero-initialised). Use pretrained weights, or randomise the head first.")
    gammas = [float(r) * s_logit / s_proj for r in ratios]
    return gammas, {"std_proj": s_proj, "std_logit": s_logit,
                    "ratios": list(ratios), "gammas": gammas}


def unit_direction(d, seed, device="cpu", dtype=torch.float32):
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    a = torch.randn(d, generator=g)
    return (a / a.norm()).to(device=device, dtype=dtype)


# ------------------------------------------------------------------------- images
# (repo, splits to try). The first pilot found that `imagenet-1k` is gated and that
# `mrm8488/ImageNet1K-val` publishes its validation images under the split name
# "train" -- so the split has to be searched, not assumed.
HF_CANDIDATES = [
    ("imagenet-1k", ["validation", "val"]),
    ("mrm8488/ImageNet1K-val", ["train", "validation"]),
    ("evanarlian/imagenet_1k_resized_256", ["val", "validation", "test"]),
    ("timm/imagenet-1k-wds", ["validation", "test"]),
    ("clip-benchmark/wds_imagenet1k", ["test", "validation"]),
]
_IMG_KEYS = ("image", "jpg", "img", "webp", "png")
_LAB_KEYS = ("label", "cls", "fine_label", "labels")


def _record_image_label(rec):
    img = next((rec[k] for k in _IMG_KEYS if k in rec and rec[k] is not None), None)
    lab = next((rec[k] for k in _LAB_KEYS if k in rec), 0)
    if isinstance(lab, dict):                       # webdataset json sidecar
        lab = lab.get("label", lab.get("cls", 0))
    return img, int(lab)


def load_probe_images(m, size=224, images_dir=None, cache_dir=None, seed=0,
                      candidates=None):
    """(X, y, source). Order of preference: a local ImageFolder, then streamed HF
    repositories, then random noise.

    The source string is returned and recorded verbatim. A kernel-target alignment
    or a top-1 agreement computed on random noise is not a statement about
    ImageNet, and the reporting code refuses to present it as one.
    """
    import numpy as np
    from PIL import Image
    import torchvision.transforms as T

    tf = T.Compose([
        T.Resize(size + 32), T.CenterCrop(size), T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    if images_dir and os.path.isdir(images_dir):
        classes = sorted(d for d in os.listdir(images_dir)
                         if os.path.isdir(os.path.join(images_dir, d)))
        items = []
        if classes:                                  # ImageFolder layout
            for ci, c in enumerate(classes):
                d = os.path.join(images_dir, c)
                for fn in sorted(os.listdir(d)):
                    if fn.lower().endswith((".jpg", ".jpeg", ".png")):
                        items.append((os.path.join(d, fn), ci))
        else:                                        # flat folder, labels unknown
            for fn in sorted(os.listdir(images_dir)):
                if fn.lower().endswith((".jpg", ".jpeg", ".png")):
                    items.append((os.path.join(images_dir, fn), -1))
        if items:
            rng = np.random.default_rng(seed)
            idx = rng.permutation(len(items))[:m]
            xs = [tf(Image.open(items[i][0]).convert("RGB")) for i in idx]
            ys = [items[i][1] for i in idx]
            lab = "labelled" if ys[0] >= 0 else "unlabelled"
            return (torch.stack(xs), torch.tensor(ys, dtype=torch.long),
                    f"dir:{os.path.basename(images_dir.rstrip('/'))}:{lab}")
        print(f"  [images] {images_dir} contains no images", flush=True)

    for name, splits in (candidates or HF_CANDIDATES):
        for split in splits:
            try:
                from datasets import load_dataset
                ds = load_dataset(name, split=split, cache_dir=cache_dir,
                                  token=os.environ.get("HF_TOKEN"), streaming=True)
                xs, ys = [], []
                for rec in ds:
                    img, lab = _record_image_label(rec)
                    if img is None:
                        break
                    xs.append(tf(img.convert("RGB")))
                    ys.append(lab)
                    if len(xs) >= m:
                        break
                if len(xs) >= m:
                    print(f"  [images] using {name}:{split}", flush=True)
                    return (torch.stack(xs), torch.tensor(ys, dtype=torch.long),
                            f"hf:{name}:{split}")
            except Exception as e:                    # noqa: BLE001
                print(f"  [images] {name}:{split}: {type(e).__name__}: "
                      f"{str(e)[:90]}", flush=True)

    g = torch.Generator().manual_seed(seed)
    print("  [images] FALLING BACK TO RANDOM NOISE -- top-1 agreement and KTA on "
          "these probes are NOT ImageNet statements. Pass --images-dir, or set "
          "HF_TOKEN for a gated repo.", flush=True)
    return (torch.randn(m, 3, size, size, generator=g),
            torch.randint(0, 1000, (m,), generator=g), "random")
