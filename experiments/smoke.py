"""End-to-end smoke test -- runs on CPU in ~1 minute, no GPU and no downloads.

Checks the three things the whole audit rests on, so that a bug shows up here
rather than after eight hours of Slurm:

  1. the head gauge is function-preserving      (prediction diff at float noise)
  2. the quotient kernel is EXACTLY invariant   (relative drift == 0)
  3. the raw kernel is not                      (drift grows with gamma)
  4. the JVP sketch is unbiased for both        (agrees with the exact kernel)

  python experiments/smoke.py
"""
from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gaugeaudit import gauge, kernels, nasbench201 as nb, probes, proxies  # noqa: E402

CELLS = [
    "|nor_conv_3x3~0|+|nor_conv_3x3~0|nor_conv_3x3~1|+|skip_connect~0|nor_conv_1x1~1|avg_pool_3x3~2|",
    "|skip_connect~0|+|none~0|nor_conv_1x1~1|+|nor_conv_3x3~0|skip_connect~1|none~2|",
]
FAIL = []


def check(name, cond, detail=""):
    print(f"  [{'OK' if cond else '--'}] {name} {detail}", flush=True)
    if not cond:
        FAIL.append(name)


def main():
    torch.manual_seed(0)
    m, C, N, n_cls, img = 6, 4, 1, 5, 16
    X, y, src = probes.make_probe(m, img, n_cls, seed=0, kind="random")
    print(f"[smoke] probe={src} m={m} img={img} classes={n_cls}\n")

    for ci, cellstr in enumerate(CELLS):
        print(f"--- cell {ci} ---")
        base = nb.build(cellstr, C=C, N=N, num_classes=n_cls, seed=0)
        base = base.double()
        Xd = X.double()

        ex0 = kernels.exact_kernels(base, Xd)
        sk0 = kernels.sketch_kernels(base, Xd, n_sketch=256, seed=0)

        # 4) sketch unbiasedness (256 draws on a 6x6 Gram: a few % is expected)
        for kern in ("raw", "quot"):
            rel = float((sk0[kern] - ex0[kern]).norm() / ex0[kern].norm())
            check(f"sketch~exact [{kern}]", rel < 0.35, f"relFro={rel:.3f}")

        drift_raw, drift_quot, preds = [], [], []
        for gm in (0.0, 1.0, 10.0, 100.0):
            net, _ = gauge.apply_head_gauge(base, gm, seed=ci)
            net.eval()
            fid = gauge.prediction_gap(base, net, Xd)
            preds.append(fid["pred_absdiff_max"])
            ex = kernels.exact_kernels(net, Xd)
            drift_raw.append(float((ex["raw"] - ex0["raw"]).norm() / ex0["raw"].norm()))
            drift_quot.append(float((ex["quot"] - ex0["quot"]).norm() / ex0["quot"].norm()))

        # 1) function preservation
        check("gauge preserves predictions", max(preds) < 1e-12,
              f"max |dp| = {max(preds):.2e}")
        # 2) quotient exactly invariant
        check("quotient kernel invariant", max(drift_quot) < 1e-12,
              f"max rel drift = {max(drift_quot):.2e}")
        # 3) raw kernel is not
        check("raw kernel contaminated", drift_raw[-1] > 1.0,
              f"rel drift at gamma=100: {drift_raw[-1]:.3g}")

        e_raw = [proxies.effective_rank(kernels.exact_kernels(
            gauge.apply_head_gauge(base, gm, seed=ci)[0].eval(), Xd)["raw"])
            for gm in (0.0, 100.0)]
        e_q = proxies.effective_rank(ex0["quot"])
        # The gauge can move the raw effective rank in EITHER direction: the head
        # gauge W -> W + gamma 1_C a^T injects h(x) = a^T h_theta(x), which is
        # input-dependent, so the added kernel is not rank-one. Do not label the
        # move a "collapse" -- report the direction that was measured.
        arrow = "down" if e_raw[1] < e_raw[0] else "up"
        print(f"  raw erank: {e_raw[0]:.3f} -> {e_raw[1]:.3f} ({arrow} under a "
              f"no-op gauge)   quotient erank: {e_q:.3f} (fixed)")
        if e_raw[0] < 1.2:
            print("  note: this toy net's raw kernel is already near rank one at "
                  "baseline\n        (GAP + biased linear head -- Prop. 1); the "
                  "magnitude of the move\n        is not meaningful at this scale, "
                  "only its non-zero-ness is.\n")
        else:
            print()

    print("=" * 60)
    if FAIL:
        print("SMOKE FAILED:", ", ".join(FAIL))
        sys.exit(1)
    print("smoke test passed")


if __name__ == "__main__":
    main()
