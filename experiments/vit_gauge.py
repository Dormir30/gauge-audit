"""Scale validation: same-architecture softmax gauge on a pretrained ViT-L/16.

The claim this experiment carries, in one sentence:

    On a real 300M-parameter model, the predictions, the cross-entropy loss and the
    training trajectory can be held fixed while the raw trace-NTK spectral summaries
    move a lot -- and the Quotient NTK does not move at all.

The gauge is  W -> W + gamma 1_C a^T  on the classifier head. Same architecture,
same parameter count. ViT-L/16 is the right carrier because its head is a plain
untied Linear (a decoder LM's output head is usually tied to the input embedding,
so the same edit there would change the function).

Stages, in the order they should be run:

  pilot   32 images, S=4, one strong gauge. Asserts the identity Q_C J_gamma r =
          Q_C J_0 r for EVERY shared direction. If this fails, the head location,
          the functional_call, or the parameter ordering is wrong -- and no amount
          of GPU time will fix it. Also measures s/sketch and peak memory.
  sketch  S in {8,16,32,64} convergence of the kernel and of the proxies.
  main    the measurement: gauge-ratio sweep x probe subsets x gauge seeds,
          reporting functional fidelity (A), raw/sample-centered/quotient spectra
          (B, C).
  traj    CE-only SGD for a few steps, checking that the two trajectories stay
          identical up to the constant head offset (D).

  python experiments/vit_gauge.py --stage pilot
  python experiments/vit_gauge.py --stage main --m 256 --n-sketch 32
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gaugeaudit import gauge, kernels, precision, proxies, vit  # noqa: E402

RATIOS_DEFAULT = "0,0.1,0.3,1,3,10"


# --------------------------------------------------------------------------- helpers
def build_gauged(base, gammas, a):
    """{tag: model} with tag "r0", "r0.1", ... -- deep copies, same architecture."""
    out = {}
    for tag, gm in gammas.items():
        if gm == 0.0:
            continue                 # ratio 0 IS the base model; do not copy 300M params
        mdl, _ = gauge.apply_head_gauge(base, gm, a=a)
        kernels.prepare_forward_ad(mdl)
        out[tag] = mdl.eval()
    return out


def head_and_body(model):
    head = vit.head_module(model)
    hp = {id(p) for p in head.parameters()}
    body = [(n, p) for n, p in model.named_parameters() if id(p) not in hp]
    return head, body


def body_grads(model, X, y, micro_batch):
    """Mean-CE gradient w.r.t. every non-head parameter, accumulated in chunks.

    Returned as a dict of per-parameter tensors, not one flat vector: for ViT-L a
    flat float64 copy is 2.4 GB, and we need two of them at once to compare.
    """
    _, body = head_and_body(model)
    for _, p in model.named_parameters():
        p.grad = None
        p.requires_grad_(True)
    n = X.shape[0]
    for i in range(0, n, micro_batch):
        xb, yb = X[i:i + micro_batch], y[i:i + micro_batch]
        (F.cross_entropy(model(xb), yb) * (xb.shape[0] / n)).backward()
    out = {name: (p.grad.detach().clone() if p.grad is not None
                  else torch.zeros_like(p)) for name, p in body}
    for _, p in model.named_parameters():
        p.grad = None
    return out


def rel_diff_dicts(A, B):
    """||A - B||_F / ||B||_F over matching keys, without materialising either."""
    num = den = 0.0
    for k in B:
        b = B[k].double()
        d = (A[k].double() - b)
        num += float((d * d).sum())
        den += float((b * b).sum())
    return (num ** 0.5) / (den ** 0.5 + 1e-300)


def rel_diff_params(pa, pb):
    num = den = 0.0
    for (_, x), (_, r) in zip(pa, pb):
        xr = x.detach().double()
        rr = r.detach().double()
        d = xr - rr
        num += float((d * d).sum())
        den += float((rr * rr).sum())
    return (num ** 0.5) / (den ** 0.5 + 1e-300)


@torch.no_grad()
def fidelity(base, gauged, X, y, micro_batch):
    """(A) Everything that must NOT move."""
    _, z0 = vit.capture_features(base, X, micro_batch)
    _, zg = vit.capture_features(gauged, X, micro_batch)
    z0, zg = z0.double(), zg.double()
    p0, pg = torch.softmax(z0, -1), torch.softmax(zg, -1)
    q0 = z0 - z0.mean(-1, keepdim=True)
    qg = zg - zg.mean(-1, keepdim=True)
    return {
        "pred_absdiff_max": float((pg - p0).abs().max()),
        "top1_agreement": float((zg.argmax(-1) == z0.argmax(-1)).double().mean()),
        "ce_diff": abs(float(F.cross_entropy(zg, y.cpu())) - float(F.cross_entropy(z0, y.cpu()))),
        "centered_logit_reldiff": float((qg - q0).norm() / (q0.norm() + 1e-300)),
        "logit_shift_std_over_logit_std": float(
            (zg - z0).mean(-1).std() / (z0.reshape(-1).std() + 1e-300)),
    }


def spectra(K, y):
    """(B, C) raw / sample-centered / quotient on the same kernel estimate."""
    out = {}
    for name, M in (("raw", K["raw"]),
                    ("centered", kernels.center_kernel(K["raw"])),
                    ("quot", K["quot"])):
        out[name] = proxies.all_proxies(M, y.to(M.device))
        out[name]["trace"] = float(torch.diagonal(M).sum())
    return out


def drift(cur, ref):
    return {k: {p: abs(cur[k][p] - ref[k][p]) / (abs(ref[k][p]) + 1e-300)
                for p in cur[k]} for k in cur}


# ----------------------------------------------------------------------------- stages
def _identity_check(base, adir, gamma, X, y, n_sketch, micro_batch, dtype,
                    fwd_dtype=None):
    """One rung of the precision ladder: build the gauged copy, run the shared-
    direction sketch, and return the identity residuals."""
    b = base.to(dtype)
    Xd = X.to(dtype)
    g, _ = gauge.apply_head_gauge(b, gamma, a=adir.to(dtype))
    kernels.prepare_forward_ad(g)
    g = g.eval()
    K = kernels.sketch_kernels_shared({"r0": b, "strong": g}, Xd, n_sketch=n_sketch,
                                      seed=0, micro_batch=micro_batch,
                                      fwd_dtype=fwd_dtype)
    ag = K["_agreement"]["strong"]
    fid = fidelity(b, g, Xd, y, micro_batch)
    qd = float((K["strong"]["quot"] - K["r0"]["quot"]).norm()
               / (K["r0"]["quot"].norm() + 1e-300))
    rd = float((K["strong"]["raw"] - K["r0"]["raw"]).norm()
               / (K["r0"]["raw"].norm() + 1e-300))
    del g, K
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"quot_dz_reldiff_max": ag["quot_reldiff_max"],
            "quot_dz_reldiff_mean": ag["quot_reldiff_mean"],
            "raw_dz_reldiff_max": ag["raw_reldiff_max"],
            "quot_kernel_drift": qd, "raw_kernel_drift": rd,
            "pred_absdiff_max": fid["pred_absdiff_max"],
            "top1_agreement": fid["top1_agreement"],
            "ce_diff": fid["ce_diff"]}


def stage_pilot(a, dev, model, info, X, y, adir, gammas, cal, as_found_flags):
    """Precision ladder on the per-direction identity  Q_C J_gamma r == Q_C J_0 r.

    This identity is exact in exact arithmetic, so any residual is arithmetic, and
    its SIZE says which arithmetic ran. The gauge writes entries of order
    gamma*|a_j| into a head whose own weights are ~0.03, and the signal under test
    lives in those small entries -- so a reduced-precision matmul destroys it:

        mantissa   expected residual in Q_C z
        fp64 53b            1e-15
        fp32 24b            6e-07
        TF32 11b            5e-03
        bf16  8b            4e-02

    Running all three rungs turns "the pilot failed" into a diagnosis.
    """
    print("\n=== PILOT: precision ladder on  Q_C J_gamma r == Q_C J_0 r ===", flush=True)
    strong = gammas[list(gammas)[-1]]
    rungs, t0 = [], time.time()

    ladder = [("reduced (as found)", as_found_flags, torch.float32),
              ("strict fp32", None, torch.float32),
              ("strict fp64", None, torch.float64)]
    for label, restore, dtype in ladder:
        if restore is not None:
            for k, v in restore.items():
                precision._set("torch.backends." + k, v)     # noqa: SLF001
        else:
            precision.strict(verbose=False)
        try:
            r = _identity_check(model, adir, strong, X, y, a.n_sketch,
                                a.micro_batch, dtype)
            r.update({"rung": label, "dtype": str(dtype),
                      "flags": precision.as_dict()})
        except Exception as e:                                # noqa: BLE001
            r = {"rung": label, "dtype": str(dtype),
                 "error": f"{type(e).__name__}: {str(e)[:200]}"}
            print(f"  {label:20} FAILED: {r['error']}", flush=True)
            rungs.append(r)
            continue
        rungs.append(r)
        print(f"  {label:20} Q_C dz {r['quot_dz_reldiff_max']:.2e}   "
              f"quot kernel {r['quot_kernel_drift']:.2e}   "
              f"max|dp| {r['pred_absdiff_max']:.2e}   "
              f"(raw dz {r['raw_dz_reldiff_max']:.2e})", flush=True)
    precision.strict(verbose=False)

    ok_rungs = [r for r in rungs if "error" not in r]
    tol = {"strict fp32": 1e-4, "strict fp64": 1e-10}
    verdict, passed = {}, False
    for r in ok_rungs:
        if r["rung"] in tol:
            good = r["quot_dz_reldiff_max"] < tol[r["rung"]]
            verdict[r["rung"]] = {"tolerance": tol[r["rung"]], "passed": bool(good)}
            passed = passed or (good and r["rung"] == "strict fp32")
    fp64 = next((r for r in ok_rungs if r["rung"] == "strict fp64"), None)
    if fp64 and fp64["quot_dz_reldiff_max"] < 1e-10:
        passed = True

    print()
    if passed:
        print("  ==> PASS. The identity holds; the earlier failure was arithmetic,")
        print("      not the implementation. The main run forces IEEE fp32.")
    else:
        print("  ==> FAIL even at strict precision -- this is an implementation bug,")
        print("      not a rounding effect. Send this log on.")
    res = {"stage": "pilot", "model": info, "calibration": cal,
           "gamma_strong": strong, "ladder": rungs, "verdict": verdict,
           "passed": bool(passed), "wall_clock_s": round(time.time() - t0, 1),
           "s_per_sketch": round((time.time() - t0) / max(a.n_sketch, 1) / 6, 2),
           "peak_mem_gb": (round(torch.cuda.max_memory_allocated() / 2**30, 3)
                           if dev.type == "cuda" else None)}
    return res


def stage_sketch(a, dev, model, info, X, y, adir, gammas, cal):
    print("\n=== SKETCH CONVERGENCE ===", flush=True)
    Ss = [int(s) for s in a.sketches.split(",")]
    strong = list(gammas)[-1]
    smdl = gauge.apply_head_gauge(model, gammas[strong], a=adir)[0]
    kernels.prepare_forward_ad(smdl)
    models = {"r0": model, strong: smdl.eval()}
    rows, prev = [], {}
    for S in Ss:
        K = kernels.sketch_kernels_shared(models, X, n_sketch=S, seed=0,
                                          micro_batch=a.micro_batch,
                                          fwd_dtype=torch.bfloat16 if a.bf16 else None)
        row = {"n_sketch": S}
        for t in ("r0", strong):
            row[t] = spectra(K[t], y)
            if t in prev:
                row[f"{t}_relfro_vs_prev"] = float(
                    (K[t]["raw"] - prev[t]).norm() / (prev[t].norm() + 1e-300))
            prev[t] = K[t]["raw"].clone()
        row["quot_agreement"] = K["_agreement"][strong]
        rows.append(row)
        print(f"  S={S:>3}  raw erank {row['r0']['raw']['erank']:.3f} -> "
              f"{row[strong]['raw']['erank']:.3f}   quot erank "
              f"{row['r0']['quot']['erank']:.3f} / {row[strong]['quot']['erank']:.3f}"
              f"   dK/K vs prev "
              f"{row.get('r0_relfro_vs_prev', float('nan')):.4f}", flush=True)
    return {"stage": "sketch", "model": info, "calibration": cal, "rows": rows}


def stage_main(a, dev, model, info, X_sets, y_sets, src, adir_seeds, ratios):
    print("\n=== MAIN: gauge-ratio sweep x probe subsets x gauge seeds ===", flush=True)
    records = []
    for pi, (X, y) in enumerate(zip(X_sets, y_sets)):
        h, z = vit.capture_features(model, X, a.micro_batch)
        for gs, adir in adir_seeds:
            gammas_l, cal = vit.calibrate_gamma(h, z, adir.double().cpu(), ratios)
            gammas = {f"r{r:g}": g for r, g in zip(ratios, gammas_l)}
            models = build_gauged(model, gammas, adir)
            models["r0"] = model                      # ratio 0 is the base itself
            t0 = time.time()
            K = kernels.sketch_kernels_shared(
                models, X, n_sketch=a.n_sketch, seed=1000 + a.probe_offset + pi,
                micro_batch=a.micro_batch, reference="r0",
                fwd_dtype=torch.bfloat16 if a.bf16 else None)
            ref = spectra(K["r0"], y)
            rec = {"probe_set": a.probe_offset + pi, "probe_source": src,
                   "gauge_seed": gs,
                   "calibration": cal, "m": int(X.shape[0]), "n_sketch": a.n_sketch,
                   "wall_clock_s": round(time.time() - t0, 1), "by_ratio": {}}
            for r, tag in zip(ratios, [f"r{r:g}" for r in ratios]):
                sp = spectra(K[tag], y)
                entry = {"gamma": gammas[tag], "spectra": sp, "drift": drift(sp, ref)}
                entry["kernel_reldrift"] = {
                    "raw": float((K[tag]["raw"] - K["r0"]["raw"]).norm()
                                 / (K["r0"]["raw"].norm() + 1e-300)),
                    "quot": float((K[tag]["quot"] - K["r0"]["quot"]).norm()
                                  / (K["r0"]["quot"].norm() + 1e-300)),
                }
                if tag != "r0":
                    entry["fidelity"] = fidelity(model, models[tag], X, y, a.micro_batch)
                    entry["per_direction_agreement"] = K["_agreement"][tag]
                    if a.body_grads:
                        g0 = body_grads(model, X, y, a.micro_batch)
                        gg = body_grads(models[tag], X, y, a.micro_batch)
                        entry["body_grad_reldiff"] = rel_diff_dicts(gg, g0)
                        del g0, gg
                        if dev.type == "cuda":
                            torch.cuda.empty_cache()
                rec["by_ratio"][tag] = entry
                print(f"  probe{pi} seed{gs} r={r:<5g} raw erank "
                      f"{sp['raw']['erank']:.3f}  centered {sp['centered']['erank']:.3f}"
                      f"  quot {sp['quot']['erank']:.3f}  Kdrift raw "
                      f"{entry['kernel_reldrift']['raw']:.3e} quot "
                      f"{entry['kernel_reldrift']['quot']:.3e}", flush=True)
            records.append(rec)
            for t in list(models):
                if t != "r0":
                    del models[t]
            del K, models
            if dev.type == "cuda":
                torch.cuda.empty_cache()
    return {"stage": "main", "model": info, "ratios": ratios, "records": records}


def stage_traj(a, dev, model, info, X, y, adir, gammas, cal):
    """(D) CE-only SGD: no weight decay, no momentum, no augmentation, eval mode
    (so dropout is off and the step is deterministic). Under those conditions the
    theory says the two runs differ by exactly the constant head offset, forever."""
    print("\n=== TRAJECTORY: CE-only SGD ===", flush=True)
    strong = list(gammas)[-1]
    gm = gammas[strong]
    base = copy.deepcopy(model).eval()
    gau = gauge.apply_head_gauge(model, gm, a=adir)[0]
    kernels.prepare_forward_ad(gau)
    gau = gau.eval()
    C = vit.head_module(base).weight.shape[0]
    offset = gm * torch.ones(C, 1, device=adir.device, dtype=adir.dtype) * adir[None, :]

    opt0 = torch.optim.SGD(base.parameters(), lr=a.lr, momentum=0.0, weight_decay=0.0)
    optg = torch.optim.SGD(gau.parameters(), lr=a.lr, momentum=0.0, weight_decay=0.0)
    _, bbody = head_and_body(base)
    _, gbody = head_and_body(gau)
    rows = []
    for t in range(a.steps + 1):
        with torch.no_grad():
            z0 = torch.cat([base(X[i:i + a.micro_batch])
                            for i in range(0, X.shape[0], a.micro_batch)]).double()
            zg = torch.cat([gau(X[i:i + a.micro_batch])
                            for i in range(0, X.shape[0], a.micro_batch)]).double()
            q0 = z0 - z0.mean(-1, keepdim=True)
            qg = zg - zg.mean(-1, keepdim=True)
            L0 = float(F.cross_entropy(z0, y.cpu() if z0.device.type == "cpu" else y))
            Lg = float(F.cross_entropy(zg, y.cpu() if zg.device.type == "cpu" else y))
            body_rel = rel_diff_params(gbody, bbody)
            dW = (vit.head_module(gau).weight.detach()
                  - vit.head_module(base).weight.detach()).double()
        rows.append({
            "step": t,
            "centered_logit_reldiff": float((qg - q0).norm() / (q0.norm() + 1e-300)),
            "loss_base": L0, "loss_gauged": Lg, "loss_absdiff": abs(Lg - L0),
            "body_param_reldiff": body_rel,
            "head_offset_reldiff": float((dW - offset.double()).norm()
                                         / (offset.double().norm() + 1e-300)),
        })
        print(f"  step {t:>2}  L {L0:.6f}/{Lg:.6f} (|d|={abs(Lg-L0):.2e})  "
              f"Qz reldiff {rows[-1]['centered_logit_reldiff']:.3e}  "
              f"body {rows[-1]['body_param_reldiff']:.3e}  "
              f"head-offset {rows[-1]['head_offset_reldiff']:.3e}", flush=True)
        if t == a.steps:
            break
        for mdl, opt in ((base, opt0), (gau, optg)):
            opt.zero_grad(set_to_none=True)
            n = X.shape[0]
            for i in range(0, n, a.micro_batch):
                xb, yb = X[i:i + a.micro_batch], y[i:i + a.micro_batch]
                (F.cross_entropy(mdl(xb), yb) * (xb.shape[0] / n)).backward()
            opt.step()
    return {"stage": "traj", "model": info, "calibration": cal, "gamma": gm,
            "lr": a.lr, "steps": a.steps, "rows": rows}


# ------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="main",
                    choices=["pilot", "sketch", "main", "traj"])
    ap.add_argument("--model", default="vit_l_16")
    ap.add_argument("--backend", default="auto",
                    choices=["auto", "torchvision", "timm"])
    ap.add_argument("--weights-path", default=None)
    ap.add_argument("--m", type=int, default=128)
    ap.add_argument("--probe-sets", type=int, default=1)
    ap.add_argument("--probe-offset", type=int, default=0,
                    help="shift the probe-set seeds; lets a Slurm array "
                         "split the probe subsets across GPUs")
    ap.add_argument("--gauge-seeds", type=int, default=1)
    ap.add_argument("--n-sketch", type=int, default=32)
    ap.add_argument("--sketches", default="8,16,32,64")
    ap.add_argument("--ratios", default=RATIOS_DEFAULT)
    ap.add_argument("--micro-batch", type=int, default=16)
    ap.add_argument("--bf16", action="store_true",
                    help="bf16 forward. NOT recommended: the gauge needs mantissa "
                         "bits (see gaugeaudit/precision.py)")
    ap.add_argument("--dtype", default="float32", choices=["float32", "float64"],
                    help="model/probe dtype. float64 makes the identity exact to "
                         "1e-15 and costs memory, not correctness")
    ap.add_argument("--no-strict-precision", dest="strict_precision",
                    action="store_false", default=True,
                    help="do NOT force IEEE fp32 (for diagnosing the difference)")
    ap.add_argument("--body-grads", action="store_true", default=True)
    ap.add_argument("--no-body-grads", dest="body_grads", action="store_false")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--images-dir", default=os.environ.get("IMAGENET_VAL_DIR"))
    ap.add_argument("--cache-dir", default=os.environ.get("HF_HOME"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    dev = torch.device(a.device)
    as_found_flags = precision.as_dict()
    if a.strict_precision:
        precision.strict()
    mdtype = getattr(torch, a.dtype)
    ratios = [float(r) for r in a.ratios.split(",")]
    assert ratios[0] == 0.0, "the first gauge ratio must be 0 (the clean reference)"
    t0 = time.time()

    model, info = vit.load_vit(a.model, a.weights_path, a.backend, dev, mdtype)
    info['precision_flags_as_found'] = as_found_flags
    info['precision_flags_used'] = precision.as_dict()
    print(f"[model] {info['weights']}  {info['n_params']/1e6:.1f}M params  "
          f"forward-AD={info.get('forward_ad_probe')}", flush=True)
    if info.get("attention_notes"):
        print(f"[model] attention: {'; '.join(info['attention_notes'])} "
              f"(same attention, unfused kernel -- required for forward-mode AD)",
          flush=True)

    m = 32 if a.stage == "pilot" else a.m
    n_sets = 1 if a.stage in ("pilot", "sketch", "traj") else a.probe_sets
    X_sets, y_sets, src = [], [], None
    for pi in range(n_sets):
        X, y, src = vit.load_probe_images(m, 224, a.images_dir, a.cache_dir,
                                          seed=a.probe_offset + pi)
        X_sets.append(X.to(device=dev, dtype=mdtype))
        y_sets.append(y.to(dev))
    print(f"[probe] source={src}  m={m}  sets={n_sets}", flush=True)
    if src == "random":
        print("  [warn] random probes: kernel-target alignment and top-1 agreement "
              "are NOT ImageNet statements. Pass --images-dir for real images.",
              flush=True)

    d = vit.head_module(model).weight.shape[1]
    n_seeds = a.gauge_seeds if a.stage == "main" else 1
    adir_seeds = [(s, vit.unit_direction(d, seed=s, device=dev, dtype=mdtype))
                  for s in range(n_seeds)]

    if a.stage == "main":
        res = stage_main(a, dev, model, info, X_sets, y_sets, src, adir_seeds, ratios)
    else:
        X, y = X_sets[0], y_sets[0]
        adir = adir_seeds[0][1]
        h, z = vit.capture_features(model, X, a.micro_batch)
        gl, cal = vit.calibrate_gamma(h, z, adir.double().cpu(), ratios)
        gammas = {f"r{r:g}": g for r, g in zip(ratios, gl)}
        print(f"[calibration] std(a^T h)={cal['std_proj']:.4f}  "
              f"std(z)={cal['std_logit']:.4f}  gammas={[f'{g:.4g}' for g in gl]}",
              flush=True)
        if a.stage == "pilot":
            res = stage_pilot(a, dev, model, info, X, y, adir, gammas, cal,
                              as_found_flags)
        else:
            fn = {"sketch": stage_sketch, "traj": stage_traj}[a.stage]
            res = fn(a, dev, model, info, X, y, adir, gammas, cal)

    res.update({"config": vars(a), "probe_source": src, "torch": torch.__version__,
                "device_name": (torch.cuda.get_device_name(0) if dev.type == "cuda"
                                else "cpu"),
                "precision": (f"{a.dtype}-fwd/fp64-accum"
                              + ("+bf16-autocast" if a.bf16 else "")),
                "precision_flags": precision.as_dict(),
                "wall_clock_s": round(time.time() - t0, 1),
                "peak_mem_gb": (round(torch.cuda.max_memory_allocated() / 2**30, 3)
                                if dev.type == "cuda" else None)})
    suffix = f"_p{a.probe_offset}" if (a.stage == "main" and a.probe_offset) else ""
    out = a.out or f"results/vit_{a.stage}{suffix}.json"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(f"\n[done] {a.stage} -> {out}  ({res['wall_clock_s']:.0f}s, "
          f"peak {res['peak_mem_gb']} GB)", flush=True)
    if a.stage == "pilot" and not res.get("passed"):
        sys.exit(2)


if __name__ == "__main__":
    main()
