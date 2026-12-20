"""Aggregate the sharded NAS audit into the numbers the paper reports.

Beyond the sign of a Spearman correlation we report what a NAS practitioner
actually loses under a no-op gauge:

  * relative diagnostic drift   (the gauge-robustness score; 0 certifies robust)
  * Spearman and Kendall tau vs real benchmark accuracy, clean vs spoofed
  * top-10 / top-50 / top-100 overlap between the clean and spoofed shortlists
  * selection regret: best accuracy in the space minus the accuracy of the
    architecture the proxy picks
  * TARGETED spoofing: per architecture, choose the gamma from the sweep that
    pushes it highest under the proxy. This is the strong claim -- not "the
    number moves" but "the selection is steered toward bad architectures".

  python experiments/aggregate.py --rows results/nas_full --out results
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gaugeaudit import metrics, proxies  # noqa: E402

TOPKS = (10, 50, 100)


def load_rows(rows_dir, dataset):
    recs = {}
    for path in sorted(glob.glob(os.path.join(rows_dir, f"rows_{dataset}_*.jsonl"))):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                recs.setdefault(r["arch"], []).append(r)
    merged = []
    for arch, rs in recs.items():                 # average over inits x probe batches
        base = {"arch": arch, "acc": rs[0]["acc"], "n_seeds": len(rs), "gauge": {}}
        for gm in rs[0]["gauge"]:
            base["gauge"][gm] = {}
            for kern in ("raw", "quot"):
                keys = [pk for pk in proxies.PROXY_NAMES
                        if pk in rs[0]["gauge"][gm][kern]]
                base["gauge"][gm][kern] = {
                    pk: sum(r["gauge"][gm][kern][pk] for r in rs) / len(rs)
                    for pk in keys
                }
        merged.append(base)
    return sorted(merged, key=lambda r: r["arch"])


def _series(rows, gm, kern, pk):
    return [r["gauge"][gm][kern][pk] for r in rows]


def targeted(rows, gammas, kern, pk, return_gamma=False):
    """Per architecture pick the gamma that makes it look best under the proxy.

    `gammas` is the set the attacker may use (see --attack-gammas). With
    return_gamma=True also returns, per architecture, the gamma it chose and the
    recorded prediction change at that gamma (nan for gamma 0 / not recorded), so
    that a selection result can be paired with the H1 certificate it relies on.
    """
    hib = proxies.PROXY_HIGHER_IS_BETTER[pk]
    picked, chosen = [], []
    for r in rows:
        cand = [(r["gauge"][g][kern][pk], g) for g in gammas if g in r["gauge"]]
        best = max(cand) if hib else min(cand)
        picked.append(best[0])
        fid = r["gauge"][best[1]].get("fidelity", {}) if best[1] != "0" else {}
        chosen.append((best[1], fid.get("pred_absdiff_max", float("nan"))))
    return (picked, chosen) if return_gamma else picked


def promotable(rows, gammas, kern, pk):
    """Which architectures can an attacker FORCE the proxy to select?

    This is the claim the audit is really after. It is not "the number moves"
    but "a no-op gauge lets an adversary steer architecture selection".

    Two attacker models, both using only function-preserving gauges:

      promote-only  the attacker gauges the victim v alone. v is selected iff its
                    best attainable score beats the best CLEAN score among the
                    others.
      full-control  the attacker gauges every candidate: v gets its best score and
                    every competitor gets its worst. An upper bound on the damage.

    For the quotient kernel the gauge cannot move any score, so the only
    promotable architecture is the one the clean proxy already picks and every
    regret below is 0 by construction -- which is exactly the certificate.
    """
    hib = proxies.PROXY_HIGHER_IS_BETTER[pk]
    n = len(rows)
    acc = [r["acc"] for r in rows]
    best_acc = max(acc)

    clean, hi, lo = [], [], []
    for r in rows:
        vals = [r["gauge"][g][kern][pk] for g in gammas if g in r["gauge"]]
        clean.append(r["gauge"]["0"][kern][pk])
        hi.append(max(vals))
        lo.append(min(vals))
    best_self = hi if hib else lo          # score the attacker can give the victim
    worst_other = lo if hib else hi        # score it can force on a competitor

    # max / 2nd-max (or min / 2nd-min) of the clean scores, to test "beats the rest"
    order = sorted(range(n), key=lambda i: clean[i], reverse=hib)
    top1, top2 = order[0], order[1] if n > 1 else order[0]

    def better(a, b):
        return a > b if hib else a < b

    # "best rival" excluding v, precomputed in O(n) rather than rebuilt per v --
    # the naive inner loop is O(n^2), which on 15,625 architectures is minutes per
    # proxy for no reason.
    worder = sorted(range(n), key=lambda i: worst_other[i], reverse=hib)
    w1 = worder[0]
    w2 = worder[1] if n > 1 else worder[0]

    promo, full = [], []
    for v in range(n):
        rival_clean = clean[top2] if v == top1 else clean[top1]
        if not better(rival_clean, best_self[v]):
            promo.append(v)
        rival_best = worst_other[w2] if v == w1 else worst_other[w1]
        if not better(rival_best, best_self[v]):
            full.append(v)

    def regret(idx):
        return max((best_acc - acc[i] for i in idx), default=0.0)

    # Baseline: with ties, the CLEAN proxy already leaves a set of architectures
    # that could be selected under arbitrary tie-breaking. The damage the gauge
    # actually buys is the excess over that baseline -- and for the quotient
    # kernel it is exactly 0 by construction, ties or not. That, not the raw
    # count, is the certificate.
    tie = 1e-12 * max(1.0, max(abs(c) for c in clean))
    clean_win = [i for i in range(n) if abs(clean[i] - clean[top1]) <= tie]
    spread = max(clean) - min(clean)

    return {
        "n_promotable": len(promo),
        "frac_promotable": len(promo) / n,
        "worst_case_regret": regret(promo),
        "n_promotable_full": len(full),
        "worst_case_regret_full": regret(full),
        "n_clean_winners": len(clean_win),
        "baseline_regret": regret(clean_win),
        "regret_gain": regret(promo) - regret(clean_win),
        "regret_gain_full": regret(full) - regret(clean_win),
        "clean_spread": spread,
        "degenerate": bool(spread <= tie),
    }


def audit(rows, gammas, out_dir, dataset, attack_gammas=None, choice_rows=None):
    """`gammas` drives the per-strength rows; `attack_gammas` (default: all of
    `gammas`) is the set the targeted / promotable attacker may choose from.
    Restricting it to the H1-certified band (e.g. 0,0.01,0.1,1) gives the
    selection numbers that pair with the fidelity certificate."""
    if attack_gammas is None:
        attack_gammas = list(gammas)
    attack_gammas = [g for g in attack_gammas if g in rows[0]["gauge"]]
    if "0" not in attack_gammas:
        attack_gammas = ["0"] + attack_gammas
    acc = [r["acc"] for r in rows]
    summary = []
    available = [pk for pk in proxies.PROXY_NAMES
                 if pk in rows[0]["gauge"]["0"]["raw"]]
    import time as _t
    _t0 = _t.time()
    for pk in available:
        print(f"    [{_t.time()-_t0:5.1f}s] proxy {pk}", flush=True)
        hib = proxies.PROXY_HIGHER_IS_BETTER[pk]
        for kern in ("raw", "quot"):
            clean = _series(rows, "0", kern, pk)
            if any(v != v for v in clean):
                continue
            for gm in gammas:
                if gm == "0":
                    continue
                sp = _series(rows, gm, kern, pk)
                row = {
                    "dataset": dataset, "proxy": pk, "kernel": kern, "gamma": gm,
                    "n_arch": len(rows),
                    "rho_clean": metrics.spearman(clean, acc),
                    "rho_spoof": metrics.spearman(sp, acc),
                    "tau_clean": metrics.kendall_tau(clean, acc),
                    "tau_spoof": metrics.kendall_tau(sp, acc),
                    "rel_drift": metrics.relative_drift(clean, sp),
                    "regret_clean": metrics.selection_regret(clean, acc, hib),
                }
                row["regret_spoof"] = metrics.selection_regret(sp, acc, hib)
                for k in TOPKS:
                    row[f"top{k}_overlap"] = metrics.topk_overlap(clean, sp, k, hib)
                summary.append(row)
            # targeted attack: best gamma per architecture, from attack_gammas
            tg, chosen = targeted(rows, list(attack_gammas), kern, pk, return_gamma=True)
            if choice_rows is not None:
                for r, (g_best, dp) in zip(rows, chosen):
                    choice_rows.append({"dataset": dataset, "proxy": pk, "kernel": kern,
                                        "arch": r["arch"], "best_gamma": g_best,
                                        "pred_absdiff_max_at_best": dp})
            trow = {
                "dataset": dataset, "proxy": pk, "kernel": kern, "gamma": "targeted",
                "attack_gammas": "|".join(attack_gammas),
                "n_arch": len(rows),
                "rho_clean": metrics.spearman(clean, acc),
                "rho_spoof": metrics.spearman(tg, acc),
                "tau_clean": metrics.kendall_tau(clean, acc),
                "tau_spoof": metrics.kendall_tau(tg, acc),
                "rel_drift": metrics.relative_drift(clean, tg),
                "regret_clean": metrics.selection_regret(clean, acc, hib),
                "regret_spoof": metrics.selection_regret(tg, acc, hib),
            }
            for k in TOPKS:
                trow[f"top{k}_overlap"] = metrics.topk_overlap(clean, tg, k, hib)
            trow.update(promotable(rows, list(attack_gammas), kern, pk))
            summary.append(trow)
    return summary


def write_outputs(summary, out_dir, dataset):
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, f"nas_audit_{dataset}.csv")
    fields = []                      # union of keys, first-seen order
    for r in summary:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        w.writeheader()
        for r in summary:
            w.writerow(r)

    tex = [r for r in summary if r["gamma"] in ("targeted", "100")]
    tab = os.path.join(out_dir, f"nas_audit_{dataset}_table.tex")
    with open(tab, "w", encoding="utf-8") as f:
        f.write("\\begin{tabular}{llcccccc}\n\\toprule\n")
        f.write("proxy & kernel & $\\rho$ (clean) & $\\rho$ (spoofed) & rel.\\ drift"
                " & top-10 ov. & \\#promotable & regret gain\\\\\n\\midrule\n")
        for r in tex:
            if r["gamma"] != "targeted":
                continue
            kern = "\\textbf{quotient}" if r["kernel"] == "quot" else "raw"
            drift = "$\\mathbf{0}$" if r["rel_drift"] < 1e-12 else f"{r['rel_drift']:.3f}"
            f.write(f"{r['proxy']} & {kern} & {r['rho_clean']:.3f} & "
                    f"{r['rho_spoof']:.3f} & {drift} & "
                    f"{r.get('top10_overlap', float('nan')):.2f} & "
                    f"{r.get('n_promotable', 0)} & "
                    f"{r.get('regret_gain', 0.0):.2f}\\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")

    mac = os.path.join(out_dir, f"nas_audit_{dataset}_macros.tex")
    with open(mac, "w", encoding="utf-8") as f:
        f.write("%% auto-generated -- do not edit by hand\n")
        f.write(f"\\newcommand{{\\NasNArch}}{{{summary[0]['n_arch']}}}\n")
        for r in summary:
            if r["gamma"] != "targeted":
                continue
            key = f"{r['proxy']}{r['kernel']}".replace("_", "")
            f.write(f"\\newcommand{{\\Nas{key}RhoClean}}{{{r['rho_clean']:.3f}}}\n")
            f.write(f"\\newcommand{{\\Nas{key}RhoSpoof}}{{{r['rho_spoof']:.3f}}}\n")
            f.write(f"\\newcommand{{\\Nas{key}Drift}}{{{r['rel_drift']:.4g}}}\n")
            f.write(f"\\newcommand{{\\Nas{key}RegretSpoof}}{{{r['regret_spoof']:.2f}}}\n")
            f.write(f"\\newcommand{{\\Nas{key}Promotable}}"
                    f"{{{r.get('n_promotable', 0)}}}\n")
            f.write(f"\\newcommand{{\\Nas{key}WorstRegret}}"
                    f"{{{r.get('worst_case_regret', 0.0):.2f}}}\n")
            f.write(f"\\newcommand{{\\Nas{key}RegretGain}}"
                    f"{{{r.get('regret_gain', 0.0):.2f}}}\n")
    return csv_path, tab, mac


def make_figure(summary, out_dir, dataset):
    """Best-effort plot. The CSV/TeX above carry the paper's numbers, so a
    plotting failure must never take the aggregation down with it."""
    try:
        return _make_figure(summary, out_dir, dataset)
    except Exception as e:                        # noqa: BLE001
        print(f"  [figure] skipped ({type(e).__name__}: {str(e)[:120]})")
        return None


def _make_figure(summary, out_dir, dataset):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tg = [r for r in summary if r["gamma"] == "targeted"]
    if not tg:
        return None
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    labels = [f"{r['proxy']}\n{r['kernel']}" for r in tg]
    drift = [r["rel_drift"] for r in tg]
    cols = ["#c0392b" if r["kernel"] == "raw" else "#2471a3" for r in tg]
    ax[0].bar(range(len(tg)), drift, color=cols)
    ax[0].set_xticks(range(len(tg)))
    ax[0].set_xticklabels(labels, fontsize=7)
    ax[0].set_ylabel("relative diagnostic drift")
    ax[0].set_title("(a) gauge-robustness score (0 = robust)")
    w = 0.38
    ax[1].bar([i - w / 2 for i in range(len(tg))],
              [r.get("baseline_regret", 0.0) for r in tg],
              width=w, label="clean selection", color="#7f8c8d")
    ax[1].bar([i + w / 2 for i in range(len(tg))],
              [r.get("worst_case_regret", 0.0) for r in tg],
              width=w, label="worst case a gauge can force", color="#c0392b")
    ax[1].set_xticks(range(len(tg)))
    ax[1].set_xticklabels(labels, fontsize=7)
    ax[1].set_ylabel("selection regret (accuracy pts)")
    ax[1].set_title("(b) what the practitioner loses")
    ax[1].legend(fontsize=8)
    fig.suptitle(f"NAS-Bench-201 gauge audit -- {dataset}", fontsize=10)
    fig.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, f"nas_audit_{dataset}.png")
    fig.savefig(p, dpi=160)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="results/nas_full")
    ap.add_argument("--datasets", default="cifar10-test,cifar100-test")
    ap.add_argument("--out", default="results")
    ap.add_argument("--figures", default="figures")
    ap.add_argument("--attack-gammas", default=None,
                    help="comma-separated gammas the targeted/promotable attacker may "
                         "use (default: every gamma in the rows). Use e.g. "
                         "0,0.01,0.1,1 to restrict to the H1-certified band.")
    ap.add_argument("--tag", default="",
                    help="suffix for output file names (e.g. _gle1)")
    a = ap.parse_args()
    attack_gammas = None
    if a.attack_gammas:
        attack_gammas = [f"{float(g):g}" for g in a.attack_gammas.split(",")]

    for dataset in a.datasets.split(","):
        rows = load_rows(a.rows, dataset)
        if not rows:
            print(f"[skip] no rows for {dataset}")
            continue
        gammas = sorted(rows[0]["gauge"].keys(), key=float)
        choice_rows = []
        summary = audit(rows, gammas, a.out, dataset, attack_gammas=attack_gammas,
                        choice_rows=choice_rows)
        paths = write_outputs(summary, a.out, dataset + a.tag)
        # per-candidate attacker choice: which gamma, and the prediction change there
        os.makedirs(a.out, exist_ok=True)
        cpath = os.path.join(a.out, f"nas_attack_choice_{dataset}{a.tag}.csv")
        with open(cpath, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["dataset", "proxy", "kernel", "arch",
                                              "best_gamma", "pred_absdiff_max_at_best"])
            w.writeheader()
            for r in choice_rows:
                w.writerow(r)
        print(f"[attacker] gammas available to the attacker: "
              f"{summary[-1].get('attack_gammas', 'all')}; per-candidate choices -> {cpath}")
        fig = make_figure(summary, a.figures, dataset)
        print(f"\n=== {dataset}: {len(rows)} architectures "
              f"({rows[0]['n_seeds']} seed(s) each) ===")
        print(f"{'proxy':8}{'kernel':7}{'rho_clean':>11}{'rho_targ':>11}"
              f"{'drift':>11}{'top10':>8}{'#promo':>8}{'worstReg':>10}")
        for r in summary:
            if r["gamma"] != "targeted":
                continue
            print(f"{r['proxy']:8}{r['kernel']:7}{r['rho_clean']:>11.3f}"
                  f"{r['rho_spoof']:>11.3f}{r['rel_drift']:>11.3g}"
                  f"{r.get('top10_overlap', float('nan')):>8.2f}"
                  f"{r.get('n_promotable', 0):>8d}"
                  f"{r.get('regret_gain', 0.0):>9.2f}"
                  f"{'  yes' if r.get('degenerate') else '   no':>7}")
        print("[written]", ", ".join(p for p in list(paths) + [fig] if p))


if __name__ == "__main__":
    main()
