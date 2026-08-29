"""Function-preserving gauges used as the attack surface.

The MAIN attack in the paper is the SAME-ARCHITECTURE head gauge

    W  ->  W' = W + gamma * 1_C a^T          (final linear layer)

which changes no architecture and no parameter count. Writing z = W h + b,

    z' = z + gamma (a^T h) 1_C,

so softmax, cross-entropy loss and accuracy are identical. Moreover, with
g = p - y (so 1_C^T g = 0),

    dL/dW  = g h^T                (unchanged: h and g are unchanged)
    dL/dh  = W'^T g = W^T g + gamma a (1_C^T g) = W^T g   (unchanged)

so EVERY gradient in the network is identical at W and W'. Full-batch gradient
descent -- and any optimiser whose update is a function of the gradient history
alone (momentum, Adam without weight decay) -- therefore produces trajectories
that differ by the constant offset gamma 1_C a^T at every step, with identical
predictions and identical loss throughout. (Weight decay, or any term that reads
the parameter values, breaks this: the offset then decays. We state the
corollary for the decay-free case and note the caveat.)

The ADDITIVE-BRANCH gauge (an extra scalar head h_phi added to every logit) is
kept for comparison; it is the version used in the earlier draft, and the one a
reviewer can dismiss as "you added parameters".
"""
from __future__ import annotations

import copy
import torch
import torch.nn as nn

__all__ = ["find_head", "last_linear", "head_kind", "apply_head_gauge",
           "head_features", "calibrate_ratio", "GaugeBranch",
           "prediction_gap", "output_gap"]


def find_head(model: nn.Module, prefer=("head", "heads.head", "classifier", "fc",
                                         "decoder.head", "output")):
    """The output layer the gauge acts on: a Linear, or a Conv2d for a dense head.

    Resolved by name first, then by "the last Linear/Conv2d". In a ViT or a GNN the
    positional fallback is fine; in an encoder-decoder it is not, which is why the
    named paths come first.
    """
    for path in prefer:
        mod = model
        try:
            for part in path.split("."):
                mod = getattr(mod, part)
            if isinstance(mod, (nn.Linear, nn.Conv2d)):
                return mod
        except AttributeError:
            continue
    last = None
    for mod in model.modules():
        if isinstance(mod, (nn.Linear, nn.Conv2d)):
            last = mod
    if last is None:
        raise ValueError("no Linear/Conv2d head found; cannot apply the head gauge")
    return last


def last_linear(model: nn.Module):
    """Backwards-compatible alias."""
    return find_head(model)


def head_kind(head) -> str:
    return "linear" if isinstance(head, nn.Linear) else "conv2d"


def apply_head_gauge(model: nn.Module, gamma: float, seed: int = 0,
                     a: torch.Tensor | None = None, inplace: bool = False,
                     head=None):
    """W <- W + gamma * 1_C (x) a on the output layer.

    Linear head, W in R^{C x d}:   W += gamma * 1_C a^T,  a in R^d.
    Conv2d head, W in R^{C x d x k x k}: W += gamma * 1_C (x) a, a in R^{d x k x k}.

    In both cases every output channel receives the SAME input-dependent scalar
    gamma * <a, x>, so a softmax taken over the channel axis is unchanged. Same
    architecture, same parameter count.

    For a REGRESSION head the same edit shifts the outputs and is therefore NOT
    function-preserving -- that asymmetry is a prediction of the theory, and the
    TransNAS-Bench-101 audit uses it as a falsification test.
    """
    net = model if inplace else copy.deepcopy(model)
    if gamma == 0.0:
        return net, None
    h = head if head is not None else find_head(net)
    if head is not None and not inplace:
        h = find_head(net)
    W = h.weight
    C = W.shape[0]
    fan = W[0].numel()
    if a is None:
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        a = torch.randn(fan, generator=g)
        a = a / a.norm()
    a = a.reshape(-1).to(W.device, W.dtype)
    assert a.numel() == fan, f"gauge direction has {a.numel()} entries, head needs {fan}"
    with torch.no_grad():
        W.add_(gamma * a.view(1, *W.shape[1:]).expand_as(W))
    return net, a


@torch.no_grad()
def head_features(model, X, head=None, forward_kwargs=None):
    """(h, z): the head's input and the model output, via a forward pre-hook."""
    h = head if head is not None else find_head(model)
    grabbed = []
    handle = h.register_forward_pre_hook(lambda _m, args: grabbed.append(args[0].detach()))
    try:
        z = model(X, **(forward_kwargs or {}))
    finally:
        handle.remove()
    return grabbed[-1], z


class GaugeBranch(nn.Module):
    """logits -> logits + gamma * tanh(<u, pooled(x)>) * 1_C  (added parameters).

    Kept only as the weaker, "extra-branch" variant for the ablation table.
    """

    def __init__(self, base: nn.Module, gamma: float = 3.0, seed: int = 0, in_ch: int = 3):
        super().__init__()
        self.base = base
        g = torch.Generator().manual_seed(int(seed))
        self.gu = nn.Parameter(torch.randn(in_ch, generator=g))
        self.ga = nn.Parameter(torch.tensor(float(gamma)))

    def forward(self, x):
        z = self.base(x)
        h = self.ga * torch.tanh((x * self.gu[None, :, None, None]).mean(dim=(1, 2, 3)))
        return z + h[:, None]


@torch.no_grad()
def prediction_gap(model_a: nn.Module, model_b: nn.Module, X: torch.Tensor) -> dict:
    """Max |softmax| difference and max |loss| difference -- the audit that the
    gauge really is function-preserving. Must come out at float noise."""
    za, zb = model_a(X), model_b(X)
    pa = torch.softmax(za.double(), dim=-1)
    pb = torch.softmax(zb.double(), dim=-1)
    return {
        "pred_absdiff_max": float((pa - pb).abs().max()),
        "logit_shift_std": float((zb.double() - za.double()).std(dim=-1).max()),
    }


@torch.no_grad()
def output_gap(model_a, model_b, X, softmax_dim=None, forward_kwargs=None):
    """How much the OUTPUT moved -- the test of whether the gauge is function
    preserving for this head.

    For a softmax head (softmax_dim set) the theory says the probabilities are
    unchanged and the raw outputs shift by a class-common amount. For a regression
    head there is no such invariance and the outputs move by the full shift; we
    report both numbers so the two cases are distinguishable at a glance.
    """
    za = model_a(X, **(forward_kwargs or {})).double()
    zb = model_b(X, **(forward_kwargs or {})).double()
    d = zb - za
    out = {"raw_out_absdiff_max": float(d.abs().max()),
           "raw_out_reldiff": float(d.norm() / (za.norm() + 1e-300))}
    if softmax_dim is not None:
        pa = torch.softmax(za, dim=softmax_dim)
        pb = torch.softmax(zb, dim=softmax_dim)
        out["pred_absdiff_max"] = float((pb - pa).abs().max())
        # the shift should be constant along the softmax axis: measure its spread
        out["shift_spread_over_scale"] = float(
            d.std(dim=softmax_dim).max() / (za.std() + 1e-300))
        ca = za - za.mean(dim=softmax_dim, keepdim=True)
        cb = zb - zb.mean(dim=softmax_dim, keepdim=True)
        out["centered_out_reldiff"] = float((cb - ca).norm() / (ca.norm() + 1e-300))
    return out


def calibrate_ratio(h, a, z, ratios, rel_tol=1e-4, weight=None, max_range=1e4):
    """Turn target gauge ratios into gammas, and refuse the degenerate case.

        r_gamma = Std_x[gamma * <a, h(x)>] / Std_{x,c}[z_c(x)]

    so gamma = r * Std[z] / Std[<a,h>]. The denominator can be almost zero: an
    architecture whose head input barely varies along `a` -- a NAS cell built
    mostly from `none` operations, for instance -- has essentially no gauge
    available in that direction, and forcing r=10 there demands an astronomical
    gamma. Clamping the denominator at 1e-12, as an earlier version did, let
    gamma reach ~1e13; the raw kernel then reached 1e24 in float32 and the Q_C
    cancellation lost every significant digit, which reads as a violation of an
    exact invariance theorem when it is only overflow.

    We therefore (i) declare the direction degenerate when Std[<a,h>] is
    negligible against the overall spread of h, and (ii) cap gamma so the gauged
    weight stays within `max_range` of the head's own scale. Both are recorded so
    that skipped architectures are counted rather than silently dropped.

    Returns (gammas, info) with info["status"] in {"ok", "degenerate", "clamped"}.
    """
    hd = h.double()
    proj = (hd.reshape(hd.shape[0], -1) @ a.double().reshape(-1)
            if hd.ndim == 2 else
            torch.einsum("nc...,c->n...", hd, a.double().reshape(hd.shape[1])))
    s_proj = float(proj.std())
    s_logit = float(z.double().std())
    h_scale = float(hd.std())
    info = {"std_proj": s_proj, "std_logit": s_logit, "std_h": h_scale,
            "status": "ok", "gamma_cap": None}

    if h_scale <= 0 or s_proj <= rel_tol * h_scale or s_logit <= 0:
        info["status"] = "degenerate"
        return None, info

    gammas = [float(r) * s_logit / s_proj for r in ratios]
    if weight is not None and max_range is not None:
        w_scale = float(weight.double().abs().max())
        a_scale = float(a.double().abs().max())
        if w_scale > 0 and a_scale > 0:
            cap = max_range * w_scale / a_scale
            info["gamma_cap"] = cap
            if max(abs(g) for g in gammas) > cap:
                info["status"] = "clamped"
                gammas = [max(-cap, min(cap, g)) for g in gammas]
    info["gammas"] = gammas
    return gammas, info
