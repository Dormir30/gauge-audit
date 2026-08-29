"""TransNAS-Bench-101 audit -- including the falsification test.

Two things are measured over the benchmark's micro search space.

(1) FALSIFICATION. The same parameter edit W -> W + gamma 1_C (x) a is applied to
    all seven tasks. The theory predicts a split, and the split is the result:

      softmax head (jigsaw, class_object, class_scene, segmentsemantic)
        predictions unchanged, raw NTK proxies move, quotient proxies do not
      regression head (room_layout, normal, autoencoder)
        the outputs move -- the gauge is simply not available

    This needs no accuracy data: it is a statement about the forward map. If the
    "attack" appeared to work on room_layout as well, we would be looking at a
    numerical artifact rather than the softmax symmetry, and the paper's central
    claim would be wrong. Running it is how we find out.

(2) The usual gauge-robustness audit on the softmax tasks, with accuracy
    correlation when the official benchmark file is available.

  python experiments/transnas_audit.py --stage falsify
  python experiments/transnas_audit.py --stage audit --task class_object --n-arch 256
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gaugeaudit import (gauge, kernels, metrics, precision,  # noqa: E402
                        proxies, transnas101 as tnb)


def make_probe(m, img, seed, device, dtype):
    g = torch.Generator().manual_seed(int(seed))
    return torch.randn(m, 3, img, img, generator=g).to(device=device, dtype=dtype)


def make_flatten(kernel_rows, seed=0):
    """Flatten a dense head's tangent to one row per PIXEL, then cap the number of
    rows.

    For a dense head each pixel is an example and the softmax runs over channels,
    so (n, C, H, W) becomes (n*H*W, C). With 16 probes at 16x16 that is 4096 rows,
    and a 4096x4096 float64 Gram is 134 MB per model per gauge strength -- four of
    which are held at once. Capping HERE, before the Gram is formed, keeps the
    kernel small and, crucially, uses the SAME pixel subset for every sketch draw
    and every model, which the shared-direction argument requires.
    """
    cache = {}

    def flatten(dz):
        if dz.ndim != 4:
            return dz
        n, C, H, W = dz.shape
        flat = dz.permute(0, 2, 3, 1).reshape(n * H * W, C)
        if flat.shape[0] <= kernel_rows:
            return flat
        key = (flat.shape[0], flat.device)
        if key not in cache:
            g = torch.Generator(device="cpu").manual_seed(int(seed))
            cache[key] = torch.randperm(flat.shape[0],
                                        generator=g)[:kernel_rows].to(flat.device)
        return flat.index_select(0, cache[key])

    return flatten


def stage_falsify(a, dev, mdtype):
    """The control experiment: one architecture, all seven tasks."""
    print("\n=== FALSIFICATION: does the gauge preserve the function on each head? ===",
          flush=True)
    arch = a.arch
    rows = []
    for task in tnb.TASKS:
        spec = tnb.task_spec(task)
        try:
            base = tnb.build(arch, task, width=a.width, img=a.img, seed=0,
                             device=dev, dtype=mdtype)
            X = make_probe(a.m, a.img, 0, dev, mdtype)
            head = gauge.find_head(base)
            h, z = gauge.head_features(base, X, head=head)
            # calibrate gamma against the model's own output scale
            fan = head.weight[0].numel()
            g0 = torch.Generator(device="cpu").manual_seed(0)
            avec = torch.randn(fan, generator=g0)
            avec = (avec / avec.norm()).to(dev, mdtype)
            hflat = h.reshape(h.shape[0], -1) if h.ndim == 2 else h
            if isinstance(head, torch.nn.Conv2d):
                proj = torch.einsum("nchw,c->nhw", h.double(),
                                    avec.double().reshape(head.weight.shape[1]))
            else:
                proj = h.double() @ avec.double()
            s_proj = float(proj.std())
            s_out = float(z.double().std())
            gam = a.ratio * s_out / max(s_proj, 1e-12)
            gauged, _ = gauge.apply_head_gauge(base, gam, a=avec)
            gauged.eval()
            gap = gauge.output_gap(base, gauged, X, softmax_dim=spec["softmax_dim"])
            row = {"task": task, "head": gauge.head_kind(head),
                   "out_dim": spec["out"], "dense": spec["dense"],
                   "has_softmax": spec["softmax_dim"] is not None,
                   "gauge_ratio": a.ratio, "gamma": gam, **gap}
            row["function_preserved"] = bool(
                spec["softmax_dim"] is not None
                and gap.get("pred_absdiff_max", 1.0) < 1e-4)
            rows.append(row)
            print(f"  {task:16} head={row['head']:6} softmax={str(row['has_softmax']):5} "
                  f"|dout|max={gap['raw_out_absdiff_max']:.3e} "
                  f"rel={gap['raw_out_reldiff']:.3e}"
                  + (f"  max|dp|={gap['pred_absdiff_max']:.3e}"
                     if "pred_absdiff_max" in gap else "  (no softmax)"), flush=True)
            del base, gauged, X
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        except Exception as e:                          # noqa: BLE001
            print(f"  {task:16} FAILED: {type(e).__name__}: {str(e)[:140]}", flush=True)
            rows.append({"task": task, "error": f"{type(e).__name__}: {str(e)[:200]}"})

    soft = [r for r in rows if r.get("has_softmax") and "error" not in r]
    regr = [r for r in rows if r.get("has_softmax") is False and "error" not in r]
    verdict = {
        "softmax_tasks_preserved": all(r["function_preserved"] for r in soft) if soft else None,
        "regression_tasks_moved": (all(r["raw_out_reldiff"] > 1e-3 for r in regr)
                                   if regr else None),
        "max_pred_diff_softmax": max((r.get("pred_absdiff_max", 0) for r in soft),
                                     default=None),
        "min_out_reldiff_regression": min((r["raw_out_reldiff"] for r in regr),
                                          default=None),
    }
    verdict["prediction_confirmed"] = bool(verdict["softmax_tasks_preserved"]
                                           and verdict["regression_tasks_moved"])
    print()
    if verdict["prediction_confirmed"]:
        print("  ==> CONFIRMED. The gauge preserves the function exactly where the")
        print("      head has a softmax and moves the output where it does not.")
        print(f"      softmax tasks: max|dp| <= {verdict['max_pred_diff_softmax']:.2e}")
        print(f"      regression   : output rel. change >= "
              f"{verdict['min_out_reldiff_regression']:.2e}")
    else:
        print("  ==> NOT CONFIRMED -- read the rows above before using this result.")
        print("      This is the outcome that would contradict the theory, so it")
        print("      must not be reported as anything else.")
    return {"stage": "falsify", "arch": arch, "rows": rows, "verdict": verdict}


def stage_audit(a, dev, mdtype, api, api_note):
    """Gauge-robustness audit on one (softmax) task."""
    spec = tnb.task_spec(a.task)
    if spec["softmax_dim"] is None:
        raise SystemExit(f"[ERROR] --task {a.task} has no softmax; the additive gauge "
                         f"does not exist for it. Use --stage falsify to measure that.")
    archs = tnb.enumerate_micro(base_channel=64, skeleton=a.skeleton)
    if a.n_arch and a.n_arch < len(archs):
        step = len(archs) // a.n_arch
        archs = archs[::step][:a.n_arch]
    print(f"    enumerating {len(archs)} cells "
          f"({'full micro space' if len(archs) == 4096 else 'subsample'})", flush=True)
    gammas_ratio = [float(r) for r in a.ratios.split(",")]
    assert gammas_ratio[0] == 0.0
    print(f"\n=== AUDIT: {a.task} ({spec['head']} head, {spec['out']} outputs), "
          f"{len(archs)} architectures ===", flush=True)
    print(f"    benchmark: {api_note}", flush=True)

    X = make_probe(a.m, a.img, 0, dev, mdtype)
    rows, t0 = [], time.time()
    n_degenerate = n_clamped = 0
    for i, arch in enumerate(archs):
        try:
            base = tnb.build(arch, a.task, width=a.width, img=a.img, seed=0,
                             device=dev, dtype=mdtype)
            head = gauge.find_head(base)
            fan = head.weight[0].numel()
            g0 = torch.Generator(device="cpu").manual_seed(i)
            avec = torch.randn(fan, generator=g0)
            avec = (avec / avec.norm()).to(dev, mdtype)
            h, z = gauge.head_features(base, X, head=head)

            gl, cal = gauge.calibrate_ratio(h, avec, z, gammas_ratio,
                                            weight=head.weight)
            if gl is None:
                n_degenerate += 1
                continue                 # no gauge available along a: record, skip
            if cal["status"] == "clamped":
                n_clamped += 1
            models = {"r0": base}
            for r, gam in zip(gammas_ratio[1:], gl[1:]):
                mdl, _ = gauge.apply_head_gauge(base, gam, a=avec)
                models[f"r{r:g}"] = mdl.eval()
            K = kernels.sketch_kernels_shared(
                models, X, n_sketch=a.n_sketch, seed=100 + i,
                micro_batch=a.micro_batch, reference="r0",
                flatten=make_flatten(a.kernel_rows, seed=i) if spec["dense"] else None)
            rec = {"arch": arch, "task": a.task, "calibration": cal, "gauge": {}}
            if api is not None:
                try:
                    rec["metric"] = float(api.get_single_metric(
                        arch, a.task, a.metric, mode="best"))
                except Exception:                       # noqa: BLE001
                    rec["metric"] = None
            for tag in models:
                ent = {}
                for name, M in (("raw", K[tag]["raw"]),
                                ("centered", kernels.center_kernel(K[tag]["raw"])),
                                ("quot", K[tag]["quot"])):
                    ent[name] = proxies.all_proxies(M)
                ent["kernel_reldrift"] = {
                    "raw": float((K[tag]["raw"] - K["r0"]["raw"]).norm()
                                 / (K["r0"]["raw"].norm() + 1e-300)),
                    "quot": float((K[tag]["quot"] - K["r0"]["quot"]).norm()
                                  / (K["r0"]["quot"].norm() + 1e-300))}
                if tag != "r0":
                    ent["agreement"] = K["_agreement"][tag]
                    ent["fidelity"] = gauge.output_gap(base, models[tag], X,
                                                       softmax_dim=spec["softmax_dim"])
                rec["gauge"][tag] = ent
            rows.append(rec)
            del models, K, base
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        except Exception as e:                          # noqa: BLE001
            print(f"  [FAIL] {arch}: {type(e).__name__}: {str(e)[:160]}", flush=True)
        if (i + 1) % 20 == 0:
            el = time.time() - t0
            print(f"  [{i+1}/{len(archs)}] {el/60:.1f} min, "
                  f"{el/max(len(rows),1):.2f} s/arch", flush=True)

    summary = []
    have_metric = [r for r in rows if r.get("metric") is not None]
    for pk in ("erank", "logcond", "top_eig_frac"):
        for kern in ("raw", "centered", "quot"):
            clean = [r["gauge"]["r0"][kern][pk] for r in rows]
            strong = [r["gauge"][f"r{gammas_ratio[-1]:g}"][kern][pk] for r in rows]
            s = {"proxy": pk, "kernel": kern,
                 "rel_drift": metrics.relative_drift(clean, strong),
                 "n_arch": len(rows)}
            if have_metric:
                acc = [r["metric"] for r in have_metric]
                c = [r["gauge"]["r0"][kern][pk] for r in have_metric]
                sp = [r["gauge"][f"r{gammas_ratio[-1]:g}"][kern][pk] for r in have_metric]
                s.update({"rho_clean": metrics.spearman(c, acc),
                          "rho_spoof": metrics.spearman(sp, acc),
                          "tau_clean": metrics.kendall_tau(c, acc)})
            summary.append(s)
    print(f"\n{'proxy':14}{'kernel':10}{'rel_drift':>12}{'rho_clean':>11}{'rho_spoof':>11}")
    for s in summary:
        print(f"{s['proxy']:14}{s['kernel']:10}{s['rel_drift']:>12.3g}"
              f"{s.get('rho_clean', float('nan')):>11.3f}"
              f"{s.get('rho_spoof', float('nan')):>11.3f}")
    print(f"\n[calibration] {n_degenerate} architectures had no gauge available "
          f"along the sampled direction and were skipped; {n_clamped} had gamma "
          f"clamped to the numeric-range cap.", flush=True)
    return {"stage": "audit", "task": a.task, "api_note": api_note,
            "n_arch": len(rows), "n_degenerate": n_degenerate,
            "n_clamped": n_clamped, "summary": summary, "rows": rows,
            "wall_clock_s": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="falsify", choices=["falsify", "audit"])
    ap.add_argument("--task", default="class_object")
    ap.add_argument("--arch", default="64-41414-1_02_333")
    ap.add_argument("--skeleton", default="41414")
    ap.add_argument("--n-arch", type=int, default=0,
                    help="0 = the full micro space (4,096 cells)")
    ap.add_argument("--m", type=int, default=16)
    ap.add_argument("--img", type=int, default=64)
    ap.add_argument("--width", type=int, default=16)
    ap.add_argument("--n-sketch", type=int, default=32)
    ap.add_argument("--micro-batch", type=int, default=16)
    ap.add_argument("--kernel-rows", type=int, default=256,
                    help="cap on kernel size (dense heads make one row per pixel)")
    ap.add_argument("--ratios", default="0,0.1,1,10")
    ap.add_argument("--ratio", type=float, default=10.0, help="falsify: gauge ratio")
    ap.add_argument("--metric", default="valid_top1")
    ap.add_argument("--api-path", default=None)
    ap.add_argument("--dtype", default="float64", choices=["float32", "float64"],
                    help="float64 by default: these nets are small and the "
                         "quotient claim is cleaner without fp32 rounding")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    as_found = precision.as_dict()
    precision.strict()
    dev = torch.device(a.device)
    mdtype = getattr(torch, a.dtype)
    api, api_note = tnb.load_api(a.api_path)
    print(f"[transnas] {api_note}", flush=True)

    if a.stage == "falsify":
        res = stage_falsify(a, dev, mdtype)
    else:
        res = stage_audit(a, dev, mdtype, api, api_note)
    res.update({"config": vars(a), "api_note": api_note,
                "precision_flags_as_found": as_found,
                "precision_flags_used": precision.as_dict(),
                "torch": torch.__version__,
                "device_name": (torch.cuda.get_device_name(0) if dev.type == "cuda"
                                else "cpu"),
                "peak_mem_gb": (round(torch.cuda.max_memory_allocated() / 2**30, 3)
                                if dev.type == "cuda" else None)})
    out = a.out or (f"results/transnas_{a.stage}"
                    + (f"_{a.task}" if a.stage == "audit" else "") + ".json")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\n[done] -> {out}", flush=True)
    if a.stage == "falsify" and not res["verdict"]["prediction_confirmed"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
