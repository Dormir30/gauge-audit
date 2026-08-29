"""Validate the Rademacher-JVP sketch against the exact torch.func kernel.

Before trusting the sketch on all 15,625 architectures we check, on a down-scaled
macro where the exact (m*C, P) Jacobian still fits, that for S in {8,16,32,64}:

  * relative Frobenius error   ||Khat - K||_F / ||K||_F
  * relative eigenvalue error  ||lam(Khat) - lam(K)||_2 / ||lam(K)||_2
  * proxy RANKING agreement    Spearman between exact and sketched proxies
                               across the architecture sample

The ranking agreement is the one that matters: the audit's conclusions are about
orderings, not kernel entries, so a sketch that reproduces the ranking is enough
even where the entrywise error is a few percent.

  python experiments/sketch_validation.py --n-arch 200 --out results/sketch_val.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gaugeaudit import (kernels, metrics, nasbench201 as nb, precision,  # noqa: E402
                        probes, proxies)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-arch", type=int, default=200)
    ap.add_argument("--dataset", default="cifar10-test")
    ap.add_argument("--C", type=int, default=8, help="down-scaled so exact is feasible")
    ap.add_argument("--N", type=int, default=1)
    ap.add_argument("--m", type=int, default=16)
    ap.add_argument("--sketches", default="8,16,32,64")
    ap.add_argument("--probe-kind", default="real", choices=["real", "random"])
    ap.add_argument("--out", default="results/sketch_val.json")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--cache-dir", default=os.environ.get("HF_HOME"))
    a = ap.parse_args()

    precision.strict()
    Ss = [int(s) for s in a.sketches.split(",")]
    img, n_cls = nb.dataset_spec(a.dataset)
    dev = torch.device(a.device)
    mb = nb.load_minibench()
    step = max(len(mb) // a.n_arch, 1)
    idx = list(range(0, len(mb), step))[:a.n_arch]

    X, y, src = probes.make_probe(a.m, img, n_cls, seed=7, kind=a.probe_kind,
                                  cache_dir=a.cache_dir, device=dev)
    print(f"[probe] source={src} m={a.m} img={img} classes={n_cls}", flush=True)

    per_arch = []
    t0 = time.time()
    for k, i in enumerate(idx):
        cellstr = mb.iloc[i]["cellstr"]
        net = nb.build(cellstr, C=a.C, N=a.N, num_classes=n_cls, seed=0, device=dev)
        ex = kernels.exact_kernels(net.to(torch.float64), X.to(torch.float64))
        rec = {"arch": int(mb.iloc[i]["arch"]), "acc": float(mb.iloc[i][a.dataset]),
               "exact": {kn: proxies.all_proxies(ex[kn], y) for kn in ("raw", "quot")},
               "sketch": {}}
        net32 = nb.build(cellstr, C=a.C, N=a.N, num_classes=n_cls, seed=0, device=dev)
        for S in Ss:
            sk = kernels.sketch_kernels(net32, X, n_sketch=S, seed=1234 + k)
            entry = {}
            for kn in ("raw", "quot"):
                Ke, Ks = ex[kn].to(torch.float64), sk[kn].to(torch.float64)
                le = torch.linalg.eigvalsh(0.5 * (Ke + Ke.T)).clamp_min(0)
                ls = torch.linalg.eigvalsh(0.5 * (Ks + Ks.T)).clamp_min(0)
                entry[kn] = {
                    "fro_relerr": float((Ks - Ke).norm() / (Ke.norm() + 1e-300)),
                    "eig_relerr": float((ls - le).norm() / (le.norm() + 1e-300)),
                    **{f"proxy_{pk}": pv for pk, pv in proxies.all_proxies(Ks, y).items()},
                }
            rec["sketch"][str(S)] = entry
        per_arch.append(rec)
        if (k + 1) % 20 == 0:
            print(f"  [{k+1}/{len(idx)}] {(time.time()-t0)/60:.1f} min", flush=True)

    summary = []
    for S in Ss:
        for kn in ("raw", "quot"):
            fro = [r["sketch"][str(S)][kn]["fro_relerr"] for r in per_arch]
            eig = [r["sketch"][str(S)][kn]["eig_relerr"] for r in per_arch]
            row = {"n_sketch": S, "kernel": kn,
                   "fro_relerr_mean": sum(fro) / len(fro),
                   "fro_relerr_max": max(fro),
                   "eig_relerr_mean": sum(eig) / len(eig)}
            for pk in proxies.PROXY_NAMES:
                e = [r["exact"][kn][pk] for r in per_arch]
                s = [r["sketch"][str(S)][kn][f"proxy_{pk}"] for r in per_arch]
                if any(x != x for x in e + s):          # NaN guard (kta without labels)
                    continue
                row[f"spearman_exact_vs_sketch_{pk}"] = metrics.spearman(e, s)
                row[f"kendall_exact_vs_sketch_{pk}"] = metrics.kendall_tau(e, s)
            summary.append(row)

    out = {"config": vars(a) | {"probe_source": src, "torch": torch.__version__,
                                "wall_clock_s": round(time.time() - t0, 1)},
           "summary": summary, "per_arch": per_arch}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"\n{'S':>4} {'kern':>5} {'froRelErr':>11} {'eigRelErr':>11} "
          f"{'rho(erank)':>11} {'rho(logcond)':>13}")
    for r in summary:
        print(f"{r['n_sketch']:>4} {r['kernel']:>5} {r['fro_relerr_mean']:>11.4f} "
              f"{r['eig_relerr_mean']:>11.4f} "
              f"{r.get('spearman_exact_vs_sketch_erank', float('nan')):>11.4f} "
              f"{r.get('spearman_exact_vs_sketch_logcond', float('nan')):>13.4f}")
    print(f"[done] -> {a.out}")


if __name__ == "__main__":
    main()
