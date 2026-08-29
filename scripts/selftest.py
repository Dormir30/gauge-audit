"""Unit checks for the pieces the audit's conclusions rest on, CPU-only, ~10 s.

Every check here exists because something went wrong once:

  * kendall_tau was a pure-Python O(n^2) loop; on 15,625 architectures the
    aggregation step took 49 minutes. It is now O(n log n) with a SciPy fast
    path, so it is checked against SciPy AND against a brute-force reference.
  * calibrate_ratio used to clamp Std[a^T h] at 1e-12, which let gamma reach
    1e13 on near-degenerate cells and produced a raw drift of 6e23 -- a FALSE
    counterexample to Theorem 2. It now reports a status instead of clamping.
  * precision.strict() must actually flip the reduced-precision matmul flags,
    on both the pre- and post-2.5 torch APIs.

  python scripts/selftest.py
"""
from __future__ import annotations

import itertools
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from gaugeaudit import gauge, metrics, precision, proxies  # noqa: E402

FAIL = []


def check(name, cond, detail=""):
    print(f"  [{'OK' if cond else '--'}] {name} {detail}", flush=True)
    if not cond:
        FAIL.append(name)


def brute_tau(x, y):
    """O(n^2) tau-b, the definition, used only as a reference here."""
    n, conc, disc, tx, ty = len(x), 0, 0, 0, 0
    for i, j in itertools.combinations(range(n), 2):
        dx, dy = x[i] - x[j], y[i] - y[j]
        if dx == 0 and dy == 0:
            tx += 1; ty += 1
        elif dx == 0:
            tx += 1
        elif dy == 0:
            ty += 1
        elif dx * dy > 0:
            conc += 1
        else:
            disc += 1
    n0 = n * (n - 1) / 2
    den = ((n0 - tx) * (n0 - ty)) ** 0.5
    return (conc - disc) / den if den > 0 else float("nan")


def test_kendall():
    rng = random.Random(0)
    worst = 0.0
    for trial in range(40):
        n = rng.randint(2, 120)
        # include heavy ties: tau-b is where a naive implementation breaks
        x = [rng.choice([0, 1, 2, 3]) if trial % 3 == 0 else rng.random()
             for _ in range(n)]
        y = [rng.choice([0, 1]) if trial % 4 == 0 else rng.random()
             for _ in range(n)]
        a, b = metrics.kendall_tau(x, y), brute_tau(x, y)
        if a != a and b != b:            # both NaN
            continue
        worst = max(worst, abs(a - b))
    check("kendall_tau == brute-force tau-b", worst < 1e-9, f"max |diff| = {worst:.2e}")

    try:
        from scipy.stats import kendalltau
    except ImportError:
        print("       (scipy absent -- SciPy cross-check skipped)")
        return
    rng = random.Random(1)
    worst = 0.0
    for _ in range(20):
        n = rng.randint(3, 400)
        x = [rng.random() for _ in range(n)]
        y = [rng.random() for _ in range(n)]
        worst = max(worst, abs(metrics.kendall_tau(x, y) - kendalltau(x, y).correlation))
    check("kendall_tau == scipy.stats.kendalltau", worst < 1e-9,
          f"max |diff| = {worst:.2e}")


def test_calibrate_ratio():
    torch.manual_seed(0)
    h = torch.randn(64, 32, dtype=torch.float64)
    a = torch.randn(32, dtype=torch.float64)
    a = a / a.norm()
    z = torch.randn(64, 10, dtype=torch.float64)
    ratios = [0.0, 0.1, 1.0, 10.0]

    gs, info = gauge.calibrate_ratio(h, a, z, ratios)
    check("calibrate_ratio: healthy case reports ok", info["status"] == "ok",
          f"status={info['status']}")
    # the calibrated gamma must reproduce the requested ratio
    err = 0.0
    for g, r in zip(gs, ratios):
        got = float((g * (h @ a)).std() / z.std())
        err = max(err, abs(got - r))
    check("calibrate_ratio: achieves the requested gauge ratio", err < 1e-6,
          f"max |r_got - r_asked| = {err:.2e}")

    # degenerate cell: a^T h is (near) constant, so no finite gamma gives r=10.
    # The old clamp silently returned gamma ~ 1e13 here.
    h_deg = torch.ones(64, 32, dtype=torch.float64)
    gs_d, info_d = gauge.calibrate_ratio(h_deg, a, z, ratios)
    check("calibrate_ratio: reports a degenerate direction",
          info_d["status"] == "degenerate" and gs_d is None,
          f"status={info_d['status']} gammas={'None' if gs_d is None else 'list'}")

    # and the gamma cap: a head with tiny weights must not receive a gauge that
    # dwarfs it by more than max_range, even when the direction is non-degenerate.
    W = torch.full((10, 32), 1e-6, dtype=torch.float64)
    h_small = h * 1e-6
    gs_c, info_c = gauge.calibrate_ratio(h_small, a, z, ratios,
                                         weight=W, max_range=1e4)
    ok_cap = info_c["status"] in ("ok", "clamped")
    if info_c["gamma_cap"] is not None and gs_c is not None:
        ok_cap = ok_cap and max(abs(float(g)) for g in gs_c) <= info_c["gamma_cap"] * (1 + 1e-9)
    check("calibrate_ratio: respects the gamma cap", ok_cap,
          f"status={info_c['status']} cap={info_c['gamma_cap']}")


def test_precision():
    before = precision.as_dict()
    precision.strict(verbose=False)
    after = precision.as_dict()
    tf32 = [k for k, v in after.items() if "tf32" in k.lower() and v is True]
    check("precision.strict() leaves no tf32 flag enabled", not tf32,
          f"still on: {tf32}" if tf32 else "")
    check("precision.as_dict() records the flags it can see", len(after) > 0,
          f"{len(before)} flags before, {len(after)} after")


def test_erank():
    # participation ratio, not regularised effective dimension:
    # a rank-r projector must give exactly r.
    for r in (1, 3, 7):
        K = torch.zeros(10, 10, dtype=torch.float64)
        K[:r, :r] = torch.eye(r, dtype=torch.float64)
        check(f"erank(rank-{r} projector) == {r}",
              abs(proxies.effective_rank(K) - r) < 1e-10,
              f"got {proxies.effective_rank(K):.6f}")


if __name__ == "__main__":
    print("--- ranking metrics ---");      test_kendall()
    print("--- gauge calibration ---");    test_calibrate_ratio()
    print("--- precision flags ---");      test_precision()
    print("--- effective rank ---");       test_erank()
    print("=" * 60)
    if FAIL:
        print("SELFTEST FAILED:", ", ".join(FAIL)); sys.exit(1)
    print("selftest passed")
