"""Tangent-kernel estimators: exact (torch.func) and forward-mode JVP sketch.

The raw trace NTK on a probe set X = (x_1,...,x_m) is

    K_raw[i,j] = sum_c <grad_theta z_ic, grad_theta z_jc>,

and the class-quotient (gauge-invariant) kernel is the same expression with each
per-example logit tangent projected by Q_C = I_C - (1/C) 1 1^T.

Materialising the (m*C, P) Jacobian is impossible for a large model. Instead draw
Rademacher vectors v_s in {-1,+1}^P (E[v v^T] = I_P) and take forward-mode JVPs

    dz^(s) = J v_s   in R^{m x C}      (one jvp call, roughly 2x a forward pass)

so that

    Khat_raw[i,j] = (1/S) sum_s <dz_i^(s), dz_j^(s)>

is an UNBIASED estimator of K_raw, and the same expression applied to Q_C dz^(s)
is unbiased for the quotient kernel.

Why the sketch does not weaken the invariance theorem: the additive softmax gauge
contributes a class-common tangent, i.e. a component along 1_C in EVERY sampled
direction. Q_C annihilates it sample-by-sample, so quotient invariance holds for
each individual sketch draw, not merely in expectation. Only the RAW estimate
carries the injected variance -- which is exactly the effect we are auditing.
"""
from __future__ import annotations

import contextlib
import torch
from torch.func import functional_call, jacrev, jvp, vmap

__all__ = ["sketch_kernels", "sketch_kernels_shared", "exact_kernels",
           "quotient_", "center_kernel", "n_params",
           "prepare_forward_ad", "forward_ad_backend", "check_forward_ad"]


def n_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


def quotient_(dz: torch.Tensor) -> torch.Tensor:
    """Apply Q_C = I - (1/C) 1 1^T along the class axis (last dim)."""
    return dz - dz.mean(dim=-1, keepdim=True)


def _rademacher_like(t: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    r = torch.randint(0, 2, t.shape, generator=gen, device=t.device, dtype=torch.int64)
    return r.to(t.dtype).mul_(2).sub_(1)


@contextlib.contextmanager
def _autocast(device: str, dtype):
    if dtype is None or device == "cpu":
        yield
    else:
        with torch.autocast(device_type=device, dtype=dtype):
            yield


# --------------------------------------------------------------------------- forward AD
# Attention is where forward-mode AD breaks, and it breaks silently differently in
# each implementation:
#   * torchvision's ViT uses nn.MultiheadAttention, which in eval mode takes a fused
#     fast path (aten::_native_multi_head_attention) that has NO forward-AD rule ->
#     NotImplementedError.
#   * timm's ViT uses F.scaled_dot_product_attention, whose flash and mem-efficient
#     backends likewise have no forward-AD rule.
# Both are fixable without touching the mathematics: disable the fused paths and force
# the math backend, which decomposes into matmul/softmax and does support forward AD.
# The result is numerically the same attention, just not the fused kernel.

def prepare_forward_ad(model):
    """Turn off every fused attention path in `model`. Returns a list of notes for
    the run record -- the paper should state that attention ran unfused."""
    notes = []
    try:
        import torch.backends.mha as _mha
        if _mha.get_fastpath_enabled():
            _mha.set_fastpath_enabled(False)
            notes.append("nn.MultiheadAttention fastpath disabled")
    except Exception:                                  # noqa: BLE001
        pass
    n = 0
    for mod in model.modules():
        if getattr(mod, "fused_attn", False):          # timm Attention blocks
            mod.fused_attn = False
            n += 1
        if getattr(mod, "need_weights", None) is False:
            mod.need_weights = True                    # also defeats the fast path
    if n:
        notes.append(f"timm fused_attn disabled on {n} blocks")
    return notes


@contextlib.contextmanager
def forward_ad_backend():
    """Force the math SDPA backend for the duration of a JVP."""
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        with sdpa_kernel(SDPBackend.MATH):
            yield
        return
    except Exception:                                  # noqa: BLE001
        pass
    try:                                               # older API
        prev = (torch.backends.cuda.flash_sdp_enabled(),
                torch.backends.cuda.mem_efficient_sdp_enabled(),
                torch.backends.cuda.math_sdp_enabled())
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        try:
            yield
        finally:
            torch.backends.cuda.enable_flash_sdp(prev[0])
            torch.backends.cuda.enable_mem_efficient_sdp(prev[1])
            torch.backends.cuda.enable_math_sdp(prev[2])
        return
    except Exception:                                  # noqa: BLE001
        pass
    yield


def check_forward_ad(model, x):
    """Probe one JVP. Returns (ok, error_string). Call this BEFORE queueing hours of
    work: the failure mode is an exception deep inside attention, and it is much
    cheaper to discover it here."""
    params = {k: v.detach() for k, v in model.named_parameters()}
    buffers = {k: v.detach() for k, v in model.named_buffers()}
    tang = {k: torch.zeros_like(v) for k, v in params.items()}
    try:
        with forward_ad_backend():
            jvp(lambda p: functional_call(model, (p, buffers), (x,)),
                (params,), (tang,))
        return True, None
    except Exception as e:                             # noqa: BLE001
        return False, f"{type(e).__name__}: {e}"


def sketch_kernels(model, X, n_sketch=32, seed=0, accum_dtype=torch.float64,
                   fwd_dtype=None, want=("raw", "quot")):
    """Rademacher-JVP sketch of the raw and quotient trace kernels.

    Args:
        model:      nn.Module in eval mode; a pure function of its parameters
                    (BatchNorm must be in eval mode).
        X:          (m, ...) probe batch, already on the right device.
        n_sketch:   S, the number of Rademacher directions.
        accum_dtype: dtype the Gram is accumulated in (float64 recommended).
        fwd_dtype:  torch.bfloat16 to run the forward in bf16 (large models);
                    None keeps the model's own dtype.
        want:       which kernels to return.

    Returns:
        dict with "raw" and/or "quot": (m, m) tensors on the accumulation dtype,
        plus "n_sketch" and "logit_scale" (mean |dz|, useful as a sanity check).
    """
    params = {k: v.detach() for k, v in model.named_parameters()}
    buffers = {k: v.detach() for k, v in model.named_buffers()}
    dev = X.device
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    m = X.shape[0]

    def fwd(p):
        return functional_call(model, (p, buffers), (X,))

    acc = {k: torch.zeros(m, m, dtype=accum_dtype, device=dev) for k in want}
    scale = torch.zeros((), dtype=accum_dtype, device=dev)

    for _ in range(n_sketch):
        tangents = {k: _rademacher_like(v, gen) for k, v in params.items()}
        with forward_ad_backend(), _autocast(
                "cuda" if dev.type == "cuda" else "cpu", fwd_dtype):
            _, dz = jvp(fwd, (params,), (tangents,))
        dz = dz.to(accum_dtype)                       # (m, C)
        if dz.ndim != 2:
            dz = dz.reshape(m, -1)
        scale += dz.abs().mean()
        if "raw" in acc:
            acc["raw"] += dz @ dz.T
        if "quot" in acc:
            q = quotient_(dz)
            acc["quot"] += q @ q.T

    out = {k: v / n_sketch for k, v in acc.items()}
    out["n_sketch"] = n_sketch
    out["logit_scale"] = float(scale / n_sketch)
    return out


def exact_kernels(model, X, dtype=torch.float64, want=("raw", "quot")):
    """Exact trace kernels via torch.func (reference for validating the sketch).

    Only for small models: builds the full (m, C, P) Jacobian.
    """
    model = model.to(dtype)
    X = X.to(dtype)
    params = {k: v.detach() for k, v in model.named_parameters()}
    buffers = {k: v.detach() for k, v in model.named_buffers()}

    def one(p, x):
        return functional_call(model, (p, buffers), (x.unsqueeze(0),)).reshape(-1)

    jac = vmap(jacrev(one), (None, 0))(params, X)
    J = torch.cat([j.reshape(X.shape[0], j.shape[1], -1) for j in jac.values()], dim=-1)
    out = {}
    if "raw" in want:
        out["raw"] = torch.einsum("icp,jcp->ij", J, J)
    if "quot" in want:
        Jq = J - J.mean(dim=1, keepdim=True)          # Q_C along the class axis
        out["quot"] = torch.einsum("icp,jcp->ij", Jq, Jq)
    return out


# =====================================================================================
# Shared-direction, micro-batched sketch.
#
# For the same-architecture gauge the base and gauged models have identical parameter
# names and shapes, so they can be driven by the SAME Rademacher directions. That is
# worth doing deliberately: the Monte-Carlo error then cancels between the two, and
# the quotient kernel's invariance is verified far more precisely than the sketch's
# own accuracy would allow. It also makes the strongest per-draw check available --
#     Q_C J_gamma r_s  ==  Q_C J_0 r_s   for every single s,
# which is an identity, not a statistical statement, and so is the right thing to
# assert in a pilot before spending GPU-hours.
# =====================================================================================

def _jvp_chunked(model, X, params, buffers, tangents, micro_batch, accum_dtype,
                 fwd_dtype, select=None):
    """J(X) r for one tangent r, evaluated in chunks over the probe batch.

    A ViT-L forward over 256 images at 224x224 in forward-mode does not fit
    comfortably; the map is per-example independent, so chunking is exact, not an
    approximation.
    """
    outs = []
    dev = X.device
    for i in range(0, X.shape[0], micro_batch):
        xb = X[i:i + micro_batch]

        def fwd(p):
            return functional_call(model, (p, buffers), (xb,))

        with forward_ad_backend(), _autocast(
                "cuda" if dev.type == "cuda" else "cpu", fwd_dtype):
            _, dz = jvp(fwd, (params,), (tangents,))
        outs.append(dz.detach().to(accum_dtype))
    dz = torch.cat(outs, dim=0)
    # `select` picks the probe rows AFTER the forward. For a graph the rows are
    # nodes and message passing couples them, so the forward must see the whole
    # graph (micro_batch >= N) and only then be subsetted.
    return dz if select is None else dz.index_select(0, select)


def sketch_kernels_shared(models, X, n_sketch=32, seed=0, micro_batch=32,
                          accum_dtype=torch.float64, fwd_dtype=None,
                          reference=None, progress=0, select=None, flatten=None):
    """Sketch the raw and quotient kernels for several models on shared directions.

    Args:
        models: ordered dict {tag: nn.Module}; all must share parameter names/shapes.
        reference: tag whose Q_C dz the others are compared against per draw
                   (default: the first key).
    Returns:
        {tag: {"raw": (m,m), "quot": (m,m), "trace_raw":, "trace_quot":}},
        plus "_agreement": {tag: {"quot_reldiff_max":, "quot_reldiff_mean":,
                                  "raw_reldiff_max":}} measured per draw.
    """
    tags = list(models.keys())
    ref = reference or tags[0]
    p0 = {k: v.detach() for k, v in models[ref].named_parameters()}
    for t in tags:                      # the shared-direction trick requires this
        pk = {k: tuple(v.shape) for k, v in models[t].named_parameters()}
        assert pk == {k: tuple(v.shape) for k, v in p0.items()}, \
            f"model '{t}' has a different parameter signature than '{ref}'"

    dev = X.device
    m = X.shape[0] if select is None else int(select.numel())
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    if flatten is not None:                # size is decided by the first draw
        acc = None
    else:
        acc = {t: {"raw": torch.zeros(m, m, dtype=accum_dtype, device=dev),
                   "quot": torch.zeros(m, m, dtype=accum_dtype, device=dev)}
               for t in tags}
    agree = {t: {"quot": [], "raw": []} for t in tags if t != ref}

    params = {t: {k: v.detach() for k, v in models[t].named_parameters()} for t in tags}
    buffers = {t: {k: v.detach() for k, v in models[t].named_buffers()} for t in tags}

    for s in range(n_sketch):
        tangents = {k: _rademacher_like(v, gen) for k, v in p0.items()}
        dzs = {}
        for t in tags:
            dz = _jvp_chunked(models[t], X, params[t], buffers[t], tangents,
                              micro_batch, accum_dtype, fwd_dtype, select=select)
            if flatten is not None:
                dz = flatten(dz)          # dense heads: (n,C,H,W) -> (n*H*W, C)
            dzs[t] = dz
        if acc is None:
            mm = dzs[ref].shape[0]
            acc = {t: {"raw": torch.zeros(mm, mm, dtype=accum_dtype, device=dev),
                       "quot": torch.zeros(mm, mm, dtype=accum_dtype, device=dev)}
                   for t in tags}
        for t in tags:
            d = dzs[t]
            q = quotient_(d)
            acc[t]["raw"] += d @ d.T
            acc[t]["quot"] += q @ q.T
        qref = quotient_(dzs[ref])
        nref_q = qref.norm() + 1e-300
        nref_r = dzs[ref].norm() + 1e-300
        for t in tags:
            if t == ref:
                continue
            agree[t]["quot"].append(float((quotient_(dzs[t]) - qref).norm() / nref_q))
            agree[t]["raw"].append(float((dzs[t] - dzs[ref]).norm() / nref_r))
        del dzs, tangents
        if progress and (s + 1) % progress == 0:
            print(f"    sketch {s+1}/{n_sketch}", flush=True)

    out = {}
    for t in tags:
        K = {k: v / n_sketch for k, v in acc[t].items()}
        K["trace_raw"] = float(torch.diagonal(K["raw"]).sum())
        K["trace_quot"] = float(torch.diagonal(K["quot"]).sum())
        out[t] = K
    out["_agreement"] = {
        t: {"quot_reldiff_max": max(v["quot"]), "quot_reldiff_mean": sum(v["quot"]) / len(v["quot"]),
            "raw_reldiff_max": max(v["raw"]), "raw_reldiff_mean": sum(v["raw"]) / len(v["raw"])}
        for t, v in agree.items() if v["quot"]
    }
    out["_n_sketch"] = n_sketch
    return out


def center_kernel(K: torch.Tensor) -> torch.Tensor:
    """H K H with H = I - (1/m) 1 1^T -- the SAMPLE centering, which acts on the
    example axis and is a different operation from the class quotient Q_C."""
    m = K.shape[0]
    H = torch.eye(m, dtype=K.dtype, device=K.device) - 1.0 / m
    return H @ K @ H
