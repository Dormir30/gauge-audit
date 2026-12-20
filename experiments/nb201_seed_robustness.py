"""Seed / probe-batch / gauge-direction robustness on a fixed NAS-Bench-201 subset.

Added for the rebuttal revision (Reviewers 1ixS Q2, Gfpr Q2, VDaA W4). The full-
space audit used one initialisation, one probe batch, one gauge direction and one
sketch per cell. Here a fixed random subset of CIFAR-10 cells is re-measured while
ONE factor at a time is changed away from that baseline:

    baseline    init 0, probe batch 0, direction 0      (= the full-space setting)
    init k      initialisation seed k                    (probe 0, direction 0)
    probe k     probe batch k (seed 1000+k)              (init 0, direction 0)
    direction k gauge direction k                        (init 0, probe 0)

Within a setting the gauged and clean networks are driven by the SAME sketch
directions; the sketch seed (arch*131) is held fixed across settings so that only
the named factor changes. Seeds of the baseline setting coincide with those of
experiments/nas_full_audit.py (init 0, probe 0), so the baseline re-measures the
submitted records on the subset.

Run (one process per setting; several can share one GPU, peak ~0.06 GB each):
  python experiments/nb201_seed_robustness.py run --rows results/nas_full \
      --setting init:1 --out results/nb201_robust
Analyse:
  python experiments/nb201_seed_robustness.py analyse --out results/nb201_robust
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DIR_STRIDE = 1_000_003          # separates direction seeds of different levels


def subset_rows(rows_dir, dataset, n, seed):
    """Cell strings and benchmark accuracies come from the submitted records, so
    the subset needs no benchmark download and is identical on every machine."""
    import numpy as np
    recs = {}
    for path in sorted(glob.glob(os.path.join(rows_dir, f"rows_{dataset}_*.jsonl"))):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except Exception:          # noqa: BLE001
                    continue
                recs.setdefault(r["arch"], r)
    if len(recs) < n:
        raise SystemExit(f"found {len(recs)} records under {os.path.abspath(rows_dir)} "
                         f"(pattern rows_{dataset}_*.jsonl), need at least {n}")
    archs = sorted(recs)
    pick = sorted(np.random.default_rng(seed).choice(len(archs), size=n, replace=False))
    return [recs[archs[i]] for i in pick]


def parse_setting(s):
    factor, _, level = s.partition(":")
    level = int(level or 0)
    assert factor in ("baseline", "init", "probe", "direction"), s
    init = level if factor == "init" else 0
    probe = level if factor == "probe" else 0
    direction = level if factor == "direction" else 0
    name = "baseline" if factor == "baseline" else f"{factor}{level}"
    return name, init, probe, direction


def run(a):
    import torch
    from gaugeaudit import gauge, kernels, nasbench201 as nb, precision, probes, proxies

    as_found = precision.as_dict()
    precision.strict()
    name, init, probe, direction = parse_setting(a.setting)
    dev = torch.device(a.device)
    img, n_cls = nb.dataset_spec(a.dataset)
    cells = subset_rows(a.rows, a.dataset, a.n_cells, a.subset_seed)
    if a.probe_dir:
        # Probe batches saved by `save-probes` on a machine with dataset access,
        # for compute nodes without internet. Same images as make_probe.
        d = torch.load(os.path.join(a.probe_dir,
                                    f"probe_{a.dataset}_seed{1000 + probe}_m{a.m}.pt"))
        X, y, src = d["X"].to(dev), d["y"].to(dev), d["source"]
    else:
        X, y, src = probes.make_probe(a.m, img, n_cls, seed=1000 + probe, kind="real",
                                      cache_dir=a.cache_dir, device=dev)
    assert src == "real", "real CIFAR probes are required for this experiment"
    gammas = [float(g) for g in a.gammas.split(",")]
    assert gammas[0] == 0.0

    os.makedirs(a.out, exist_ok=True)
    rows_path = os.path.join(a.out, f"rows_{a.dataset}_{name}.jsonl")
    seen = set()
    if os.path.exists(rows_path):
        for line in open(rows_path, encoding="utf-8"):
            try:
                seen.add(json.loads(line)["arch"])
            except Exception:              # noqa: BLE001
                pass
    meta = {"setting": name, "init": init, "probe": probe, "direction": direction,
            "dataset": a.dataset, "n_cells": a.n_cells, "subset_seed": a.subset_seed,
            "m": a.m, "n_sketch": a.n_sketch, "gammas": gammas, "probe_source": src,
            "precision_flags_as_found": as_found,
            "precision_flags_used": precision.as_dict(), "torch": torch.__version__,
            "device_name": (torch.cuda.get_device_name(0) if dev.type == "cuda"
                            else "cpu"),
            "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    print(json.dumps(meta, indent=1), flush=True)

    t0, n_done, n_fail = time.time(), 0, 0
    with open(rows_path, "a", encoding="utf-8") as fout:
        for pos, c in enumerate(cells):
            arch = c["arch"]
            if arch in seen:
                continue
            try:
                base = nb.build(c["cellstr"], num_classes=n_cls, seed=init, device=dev)
                rec = {"arch": arch, "acc": c["acc"], "setting": name, "init": init,
                       "probe": probe, "direction": direction, "gauge": {}}
                for gm in gammas:
                    net, _ = gauge.apply_head_gauge(
                        base, gm, seed=arch * 7 + DIR_STRIDE * direction)
                    net.eval()
                    K = kernels.sketch_kernels(net, X, n_sketch=a.n_sketch,
                                               seed=arch * 131)
                    entry = {k: proxies.all_proxies(K[k], y) for k in ("raw", "quot")}
                    if gm != 0.0:
                        entry["fidelity"] = gauge.prediction_gap(base, net, X)
                    rec["gauge"][f"{gm:g}"] = entry
                    del net, K
                fout.write(json.dumps(rec) + "\n")
                fout.flush()
                n_done += 1
            except Exception as e:         # noqa: BLE001
                n_fail += 1
                print(f"  [FAIL] arch={arch}: {type(e).__name__}: {str(e)[:200]}",
                      flush=True)
            if (pos + 1) % 50 == 0:
                el = time.time() - t0
                print(f"  [{name}] {pos+1}/{len(cells)}  {el/max(n_done,1):.2f} s/cell",
                      flush=True)
    meta.update({"finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                 "wall_clock_s": round(time.time() - t0, 1),
                 "records_written": n_done, "records_failed": n_fail,
                 "peak_mem_gb": (round(torch.cuda.max_memory_allocated() / 2**30, 3)
                                 if dev.type == "cuda" else None)})
    with open(os.path.join(a.out, f"meta_{a.dataset}_{name}.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"[done] {name}: {n_done} written, {n_fail} failed", flush=True)


def analyse(a):
    import importlib.util
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    spec = importlib.util.spec_from_file_location(
        "ga_metrics", os.path.join(here, "gaugeaudit", "metrics.py"))
    metrics = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(metrics)
    hib = {"erank": True, "logcond": False, "kta": True, "logdet": True}

    data = {}
    for path in sorted(glob.glob(os.path.join(a.out, f"rows_{a.dataset}_*.jsonl"))):
        name = os.path.basename(path)[len(f"rows_{a.dataset}_"):-len(".jsonl")]
        recs = {}
        for line in open(path, encoding="utf-8"):
            try:
                r = json.loads(line)
                recs[r["arch"]] = r
            except Exception:              # noqa: BLE001
                pass
        data[name] = recs
    if not data:
        raise SystemExit("no rows found")
    common = sorted(set.intersection(*[set(d) for d in data.values()]))
    print(f"{len(common)} cells measured in all {len(data)} settings")
    g = a.gamma
    out = []
    base = data.get("baseline")
    for name in sorted(data, key=lambda s: (s != "baseline", s)):
        rs = [data[name][k] for k in common]
        acc = [r["acc"] for r in rs]
        maxdp = max(r["gauge"][g]["fidelity"]["pred_absdiff_max"] for r in rs)
        for pk in ("erank", "logcond", "kta", "logdet"):
            for kern in ("raw", "quot"):
                s0 = [r["gauge"]["0"][kern][pk] for r in rs]
                s1 = [r["gauge"][g][kern][pk] for r in rs]
                sign = 1.0 if hib[pk] else -1.0
                row = {"setting": name, "proxy": pk, "kernel": kern, "gamma": g,
                       "n_cells": len(rs),
                       "tau_b_pre_post": metrics.kendall_tau(s0, s1),
                       "top10_pre_post": metrics.topk_overlap(s0, s1, 10, hib[pk]),
                       "max_dp": maxdp,
                       "tau_b_acc_clean": metrics.kendall_tau([sign * v for v in s0], acc)}
                if base is not None:
                    b0 = [base[k]["gauge"]["0"][kern][pk] for k in common]
                    row["tau_b_clean_vs_baseline"] = metrics.kendall_tau(b0, s0)
                    row["top10_clean_vs_baseline"] = metrics.topk_overlap(
                        b0, s0, 10, hib[pk])
                out.append(row)
    path = os.path.join(a.out, f"nb201_robust_summary_{a.dataset}.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(f"{r['setting']:11}{r['proxy']:8}{r['kernel']:5}"
              f" tau_b={r['tau_b_pre_post']:.4f} top10={r['top10_pre_post']:.2f}"
              f" maxdp={r['max_dp']:.1e} tauAcc={r['tau_b_acc_clean']:+.4f}"
              + (f" tauVsBase={r.get('tau_b_clean_vs_baseline', float('nan')):.4f}"
                 f" top10VsBase={r.get('top10_clean_vs_baseline', float('nan')):.2f}"))
    print("[written]", path)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--rows", default="results/nas_full")
    r.add_argument("--dataset", default="cifar10-test")
    r.add_argument("--setting", default="baseline",
                   help="baseline | init:K | probe:K | direction:K")
    r.add_argument("--n-cells", type=int, default=1000)
    r.add_argument("--subset-seed", type=int, default=0)
    r.add_argument("--m", type=int, default=32)
    r.add_argument("--n-sketch", type=int, default=32)
    r.add_argument("--gammas", default="0,1")
    r.add_argument("--out", default="results/nb201_robust")
    r.add_argument("--device", default="cuda")
    r.add_argument("--cache-dir", default=os.environ.get("HF_HOME"))
    r.add_argument("--probe-dir", default=None,
                   help="directory of probe files written by `save-probes`")
    s = sub.add_parser("analyse")
    s.add_argument("--dataset", default="cifar10-test")
    s.add_argument("--gamma", default="1")
    s.add_argument("--out", default="results/nb201_robust")
    p = sub.add_parser("save-probes")
    p.add_argument("--dataset", default="cifar10-test")
    p.add_argument("--m", type=int, default=32)
    p.add_argument("--probes", default="0,1,2")
    p.add_argument("--out", default="results/nb201_probes")
    p.add_argument("--cache-dir", default=os.environ.get("HF_HOME"))
    a = ap.parse_args()
    if a.cmd == "run":
        run(a)
    elif a.cmd == "analyse":
        analyse(a)
    else:
        save_probes(a)


def save_probes(a):
    import torch
    from gaugeaudit import nasbench201 as nb, probes
    img, n_cls = nb.dataset_spec(a.dataset)
    os.makedirs(a.out, exist_ok=True)
    for k in (int(s) for s in a.probes.split(",")):
        X, y, src = probes.make_probe(a.m, img, n_cls, seed=1000 + k, kind="real",
                                      cache_dir=a.cache_dir)
        assert src == "real"
        path = os.path.join(a.out, f"probe_{a.dataset}_seed{1000 + k}_m{a.m}.pt")
        torch.save({"X": X.cpu(), "y": y.cpu(), "source": src}, path)
        print("[saved]", path, tuple(X.shape))


if __name__ == "__main__":
    main()
