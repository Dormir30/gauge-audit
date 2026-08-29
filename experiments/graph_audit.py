"""NAS-Bench-Graph audit: the same gauge, on graph neural networks.

This moves the claim off images entirely. The task is node classification on a
single graph, so the kernel's "examples" are nodes and message passing couples
them -- which changes one thing about the procedure and nothing about the theory:

  * the forward must see the WHOLE graph. Chunking over nodes the way one chunks
    over images would compute a different function, so the sketch runs un-chunked
    and selects the probe nodes afterwards (`select=`).
  * the head is still a single Linear producing per-node class logits, so
    W -> W + gamma 1_C a^T still adds the same input-dependent scalar to every
    class logit of every node, and per-node softmax is still unchanged.

If the raw proxies move here too and the quotient proxies do not, the phenomenon
is a property of the softmax and not of convnets.

  python experiments/graph_audit.py --dataset cora --n-arch 200
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gaugeaudit import (gauge, kernels, metrics, nasbenchgraph as nbg,  # noqa: E402
                        precision, proxies)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cora", choices=nbg.DATASETS)
    ap.add_argument("--n-arch", type=int, default=200)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--m", type=int, default=64, help="probe nodes for the kernel")
    ap.add_argument("--n-sketch", type=int, default=32)
    ap.add_argument("--ratios", default="0,0.1,1,10")
    ap.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    ap.add_argument("--pyg-root", default=os.environ.get("PYG_ROOT", "/tmp/pyg"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    as_found = precision.as_dict()
    precision.strict()
    dev = torch.device(a.device)
    mdtype = getattr(torch, a.dtype)
    ratios = [float(r) for r in a.ratios.split(",")]
    assert ratios[0] == 0.0, "the first gauge ratio must be 0"

    x, edge_index, y, n_cls, gsrc = nbg.load_graph(a.dataset, root=a.pyg_root,
                                                   device=dev, dtype=mdtype)
    N = x.shape[0]
    print(f"[graph] {gsrc}  nodes={N}  features={x.shape[1]}  classes={n_cls}  "
          f"edges={edge_index.shape[1]}", flush=True)
    if gsrc == "synthetic":
        print("  [warn] synthetic graph -- structural results only, no accuracy link",
              flush=True)

    bench, bnote = nbg.load_bench(a.dataset)
    print(f"[bench] {bnote}", flush=True)

    g = torch.Generator(device="cpu").manual_seed(0)
    probe = torch.randperm(N, generator=g)[:a.m].to(dev)

    archs = nbg.enumerate_archs(limit=a.n_arch, seed=0)
    rows, t0 = [], time.time()
    for i, (links, ops) in enumerate(archs):
        try:
            base = nbg.build(links, ops, x.shape[1], n_cls, edge_index,
                             hidden=a.hidden, seed=0, device=dev, dtype=mdtype)
            head = base.head
            d = head.weight.shape[1]
            g0 = torch.Generator(device="cpu").manual_seed(i)
            avec = torch.randn(d, generator=g0)
            avec = (avec / avec.norm()).to(dev, mdtype)
            h, z = gauge.head_features(base, x, head=head)
            s_out = float(z.double().std())
            s_proj = max(float((h.double() @ avec.double()).std()), 1e-12)

            models = {"r0": base}
            for r in ratios[1:]:
                mdl, _ = gauge.apply_head_gauge(base, r * s_out / s_proj, a=avec)
                models[f"r{r:g}"] = mdl.eval()

            # micro_batch = N: the graph must be seen whole, never chunked
            K = kernels.sketch_kernels_shared(models, x, n_sketch=a.n_sketch,
                                              seed=1000 + i, micro_batch=N,
                                              reference="r0", select=probe)
            rec = {"links": list(links), "ops": list(ops), "gauge": {}}
            m = nbg.bench_lookup(bench, links, ops)
            if isinstance(m, dict):
                rec["metric"] = m.get("perf", m.get("valid_perf"))
            for tag in models:
                ent = {}
                for name, M in (("raw", K[tag]["raw"]),
                                ("centered", kernels.center_kernel(K[tag]["raw"])),
                                ("quot", K[tag]["quot"])):
                    ent[name] = proxies.all_proxies(M, y.index_select(0, probe))
                ent["kernel_reldrift"] = {
                    "raw": float((K[tag]["raw"] - K["r0"]["raw"]).norm()
                                 / (K["r0"]["raw"].norm() + 1e-300)),
                    "quot": float((K[tag]["quot"] - K["r0"]["quot"]).norm()
                                  / (K["r0"]["quot"].norm() + 1e-300))}
                if tag != "r0":
                    ent["agreement"] = K["_agreement"][tag]
                    ent["fidelity"] = gauge.output_gap(base, models[tag], x,
                                                       softmax_dim=-1)
                rec["gauge"][tag] = ent
            rows.append(rec)
            del models, K, base
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        except Exception as e:                          # noqa: BLE001
            print(f"  [FAIL] {links} {ops}: {type(e).__name__}: {str(e)[:150]}",
                  flush=True)
        if (i + 1) % 20 == 0:
            el = time.time() - t0
            print(f"  [{i+1}/{len(archs)}] {el/60:.1f} min, "
                  f"{el/max(len(rows),1):.2f} s/arch", flush=True)

    if not rows:
        raise SystemExit("[ERROR] every architecture failed; see the log above")

    strong = f"r{ratios[-1]:g}"
    fid = [r["gauge"][strong]["fidelity"]["pred_absdiff_max"] for r in rows]
    print(f"\n[fidelity] max |dp| over all architectures at ratio {ratios[-1]:g}: "
          f"{max(fid):.3e}  (must be at arithmetic noise)", flush=True)

    have = [r for r in rows if r.get("metric") is not None]
    summary = []
    for pk in ("erank", "logcond", "kta", "top_eig_frac"):
        for kern in ("raw", "centered", "quot"):
            clean = [r["gauge"]["r0"][kern][pk] for r in rows]
            sp = [r["gauge"][strong][kern][pk] for r in rows]
            s = {"proxy": pk, "kernel": kern, "n_arch": len(rows),
                 "rel_drift": metrics.relative_drift(clean, sp)}
            if have:
                acc = [r["metric"] for r in have]
                c = [r["gauge"]["r0"][kern][pk] for r in have]
                q = [r["gauge"][strong][kern][pk] for r in have]
                s.update({"rho_clean": metrics.spearman(c, acc),
                          "rho_spoof": metrics.spearman(q, acc),
                          "tau_clean": metrics.kendall_tau(c, acc),
                          "top10_overlap": metrics.topk_overlap(
                              c, q, 10, proxies.PROXY_HIGHER_IS_BETTER.get(pk, True))})
            summary.append(s)

    print(f"\n{'proxy':14}{'kernel':10}{'rel_drift':>12}{'rho_clean':>11}"
          f"{'rho_spoof':>11}{'top10':>8}")
    for s in summary:
        print(f"{s['proxy']:14}{s['kernel']:10}{s['rel_drift']:>12.3g}"
              f"{s.get('rho_clean', float('nan')):>11.3f}"
              f"{s.get('rho_spoof', float('nan')):>11.3f}"
              f"{s.get('top10_overlap', float('nan')):>8.2f}")

    res = {"stage": "graph_audit", "dataset": a.dataset, "graph_source": gsrc,
           "bench_note": bnote, "n_arch": len(rows), "n_nodes": N,
           "probe_nodes": a.m, "summary": summary, "rows": rows,
           "max_pred_absdiff": max(fid), "config": vars(a),
           "precision_flags_as_found": as_found,
           "precision_flags_used": precision.as_dict(),
           "torch": torch.__version__,
           "device_name": (torch.cuda.get_device_name(0) if dev.type == "cuda"
                           else "cpu"),
           "wall_clock_s": round(time.time() - t0, 1),
           "peak_mem_gb": (round(torch.cuda.max_memory_allocated() / 2**30, 3)
                           if dev.type == "cuda" else None)}
    out = a.out or f"results/graph_audit_{a.dataset}.json"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\n[done] -> {out}", flush=True)


if __name__ == "__main__":
    main()
