"""Selection under four intervention regimes, from the NAS-Bench-201 records.

Added for the rebuttal revision. It reads the same per-architecture JSONL rows as
aggregate.py (no GPU, no re-measurement) and separates four things that the
submitted Table 3 mixed:

  (1) clean        gamma = 0 for every candidate
  (2) common       one gamma (default 1) applied to EVERY candidate -- the edit a
                   fixed evaluation protocol would see; we report the accuracy and
                   regret of the model the proxy actually selects
  (3) restricted   per-candidate gamma chosen from the H1-verified band
                   {0, 0.01, 0.1, 1}; we report the WORST reachable selection
  (4) full grid    per-candidate gamma from {0, ..., 100}, the stress test of the
                   submitted Table 3 (reproduces 23 / 52.94 / 34.63 on CIFAR-10)

It also writes the pre-intervention comparison of raw and quotient scores against
benchmark accuracy (Kendall tau_b and the accuracy of the selected model), using
the gamma = 0 entries of the same records, i.e. the same initialisation, probe
batch and sketch for both kernels.

Score direction and ties follow aggregate.py exactly: "better" is larger for
erank / kta / logdet and smaller for logcond; top-k lists come from a stable sort
(ties broken by benchmark index); clean winners within a relative 1e-12 are all
counted in the regret baseline.

  python experiments/selection_regimes.py --rows results/nas_full --out results
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# metrics.py is pure Python; load it by path so that this script needs neither
# torch nor the rest of the package.
_spec = importlib.util.spec_from_file_location(
    "ga_metrics", os.path.join(HERE, "gaugeaudit", "metrics.py"))
metrics = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(metrics)

PROXIES = ["erank", "logcond", "kta", "logdet"]
HIB = {"erank": True, "logcond": False, "kta": True, "logdet": True}
H1_TOL = 1e-3


def load_rows(rows_dir, dataset):
    import glob
    recs = {}
    for path in sorted(glob.glob(os.path.join(rows_dir, f"rows_{dataset}_*.jsonl"))):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except Exception:          # noqa: BLE001 -- truncated tail line
                    continue
                recs.setdefault(r["arch"], r)   # one record per arch in this run
    return [recs[a] for a in sorted(recs)]


def top1(score, hib):
    return metrics._top_indices(score, 1, hib)[0]


def selection(rows, gammas, kern, pk):
    """Promote-only and full-control attacker restricted to `gammas`."""
    hib = HIB[pk]
    acc = [r["acc"] for r in rows]
    best_acc = max(acc)
    n = len(rows)
    clean = [r["gauge"]["0"][kern][pk] for r in rows]
    hi, lo, arg_hi, arg_lo = [], [], [], []
    for r in rows:
        vals = [(r["gauge"][g][kern][pk], g) for g in gammas]
        mx, mn = max(vals), min(vals)
        hi.append(mx[0]); lo.append(mn[0]); arg_hi.append(mx[1]); arg_lo.append(mn[1])
    best_self = hi if hib else lo
    best_self_g = arg_hi if hib else arg_lo
    worst_other = lo if hib else hi

    def better(a, b):
        return a > b if hib else a < b

    order = sorted(range(n), key=lambda i: clean[i], reverse=hib)
    t1, t2 = order[0], order[1]
    worder = sorted(range(n), key=lambda i: worst_other[i], reverse=hib)
    w1, w2 = worder[0], worder[1]
    promo, full = [], []
    for v in range(n):
        rival = clean[t2] if v == t1 else clean[t1]
        if not better(rival, best_self[v]):
            promo.append(v)
        rival_f = worst_other[w2] if v == w1 else worst_other[w1]
        if not better(rival_f, best_self[v]):
            full.append(v)
    tie = 1e-12 * max(1.0, max(abs(c) for c in clean))
    clean_win = [i for i in range(n) if abs(clean[i] - clean[t1]) <= tie]

    def worst(idx):
        i = min(idx, key=lambda j: acc[j])
        g = best_self_g[i]
        dp = rows[i]["gauge"][g].get("fidelity", {}).get("pred_absdiff_max", 0.0)
        return i, best_acc - acc[i], g, dp

    wi, wreg, wg, wdp = worst(promo)
    fi, freg, fg, fdp = worst(full)
    bi, breg, _, _ = worst(clean_win)
    # H1 at the strengths the attacker actually used on its promotable set
    dps = [rows[i]["gauge"][best_self_g[i]].get("fidelity", {}).get("pred_absdiff_max", 0.0)
           for i in promo]
    return {
        "n_promotable": len(promo),
        "worst_acc": acc[wi], "worst_regret": wreg, "worst_arch": rows[wi]["arch"],
        "worst_gamma": wg, "worst_dp": wdp,
        "n_promo_over_tol": sum(d > H1_TOL for d in dps),
        "baseline_regret": breg, "regret_gain": wreg - breg,
        "n_promotable_full": len(full), "worst_acc_full": acc[fi],
        "worst_regret_full": freg, "worst_gamma_full": fg, "worst_dp_full": fdp,
        "regret_gain_full": freg - breg,
    }


def analyse(rows, dataset, common_gamma, restricted):
    acc = [r["acc"] for r in rows]
    best_acc = max(acc)
    grid = sorted(rows[0]["gauge"].keys(), key=float)
    out = []
    for pk in PROXIES:
        hib = HIB[pk]
        sign = 1.0 if hib else -1.0
        for kern in ("raw", "quot"):
            clean = [r["gauge"]["0"][kern][pk] for r in rows]
            com = [r["gauge"][common_gamma][kern][pk] for r in rows]
            i0, ic = top1(clean, hib), top1(com, hib)
            dp_common = max(r["gauge"][common_gamma]["fidelity"]["pred_absdiff_max"]
                            for r in rows)
            row = {
                "dataset": dataset, "proxy": pk, "kernel": kern, "n_arch": len(rows),
                "best_acc": best_acc,
                # (1) clean / pre-intervention
                "tau_b_oriented": metrics.kendall_tau([sign * s for s in clean], acc),
                "clean_sel_arch": rows[i0]["arch"], "clean_sel_acc": acc[i0],
                "clean_regret": best_acc - acc[i0],
                # (2) common gamma for every candidate
                "common_gamma": common_gamma,
                "common_top10": metrics.topk_overlap(clean, com, 10, hib),
                "common_tau_b_rank": metrics.kendall_tau(clean, com),
                "common_sel_arch": rows[ic]["arch"], "common_sel_acc": acc[ic],
                "common_regret": best_acc - acc[ic],
                "common_max_dp": dp_common,
            }
            for tag, gs in (("restricted", restricted), ("fullgrid", grid)):
                for k, v in selection(rows, gs, kern, pk).items():
                    row[f"{tag}_{k}"] = v
            out.append(row)
    return out


def write(out, out_dir, tag):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"nb201_selection_regimes{tag}.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="results/nas_full")
    ap.add_argument("--datasets", default="cifar10-test,cifar100-test")
    ap.add_argument("--out", default="results")
    ap.add_argument("--common-gamma", default="1")
    ap.add_argument("--restricted", default="0,0.01,0.1,1",
                    help="per-candidate gammas of the restricted attacker")
    ap.add_argument("--tag", default="")
    ap.add_argument("--exclude-large-logit", type=float, default=None,
                    help="drop cells whose recorded across-class std of the logit "
                         "shift already exceeds this value at the smallest gamma "
                         "(float32 cannot resolve their logits; softmax saturated)")
    a = ap.parse_args()
    restricted = [f"{float(g):g}" for g in a.restricted.split(",")]
    allrows = []
    for ds in a.datasets.split(","):
        rows = load_rows(a.rows, ds)
        if not rows:
            print(f"[skip] {ds}: no rows")
            continue
        if a.exclude_large_logit is not None:
            gmin = sorted((g for g in rows[0]["gauge"] if g != "0"), key=float)[0]
            keep = [r for r in rows
                    if r["gauge"][gmin]["fidelity"]["logit_shift_std"]
                    <= a.exclude_large_logit]
            print(f"[{ds}] excluding {len(rows) - len(keep)} large-logit cells "
                  f"(shift std > {a.exclude_large_logit:g} at gamma={gmin})")
            rows = keep
        print(f"[{ds}] {len(rows)} architectures")
        allrows += analyse(rows, ds, a.common_gamma, restricted)
    path = write(allrows, a.out, a.tag)
    keys = ["dataset", "proxy", "kernel", "tau_b_oriented", "clean_sel_acc",
            "clean_regret", "common_top10", "common_sel_acc", "common_regret",
            "common_max_dp", "restricted_n_promotable", "restricted_worst_regret",
            "restricted_regret_gain", "fullgrid_n_promotable",
            "fullgrid_worst_regret", "fullgrid_regret_gain"]
    print("\t".join(keys))
    for r in allrows:
        print("\t".join(f"{r[k]:.4g}" if isinstance(r[k], float) else str(r[k])
                        for k in keys))
    print("[written]", path)


if __name__ == "__main__":
    main()
