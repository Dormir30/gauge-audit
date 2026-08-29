"""Ranking metrics for the audit.

Beyond the sign of a Spearman correlation we report what a practitioner would
actually lose: how much the ranking moves (Kendall tau), whether the shortlist
survives (top-k overlap), and what the selected architecture costs in real
accuracy (selection regret).
"""
from __future__ import annotations

import math

__all__ = ["rankdata", "spearman", "kendall_tau", "topk_overlap",
           "selection_regret", "relative_drift"]


def rankdata(x):
    """Average ranks, ties shared."""
    n = len(x)
    order = sorted(range(n), key=lambda i: x[i])
    r = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and x[order[j + 1]] == x[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            r[order[k]] = avg
        i = j + 1
    return r


def _pearson(a, b):
    n = len(a)
    if n < 2:
        return float("nan")
    ma, mb = sum(a) / n, sum(b) / n
    va = sum((x - ma) ** 2 for x in a)
    vb = sum((x - mb) ** 2 for x in b)
    if va <= 0 or vb <= 0:
        return float("nan")
    cov = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    return cov / math.sqrt(va * vb)


def spearman(x, y):
    return _pearson(rankdata(x), rankdata(y))


def _merge_sort_inversions(a):
    """Number of inversions in `a`, in O(n log n)."""
    n = len(a)
    if n < 2:
        return 0, a
    buf = list(a)
    tmp = [0] * n
    inv = 0
    width = 1
    while width < n:
        for lo in range(0, n, 2 * width):
            mid = min(lo + width, n)
            hi = min(lo + 2 * width, n)
            i, j, k = lo, mid, lo
            while i < mid and j < hi:
                if buf[i] <= buf[j]:
                    tmp[k] = buf[i]; i += 1
                else:
                    tmp[k] = buf[j]; j += 1
                    inv += mid - i          # buf[i..mid) all beat buf[j]
                k += 1
            while i < mid:
                tmp[k] = buf[i]; i += 1; k += 1
            while j < hi:
                tmp[k] = buf[j]; j += 1; k += 1
        buf, tmp = tmp, buf
        width *= 2
    return inv, buf


def _tie_pairs(sorted_vals):
    """Number of pairs tied within a sorted sequence."""
    n = len(sorted_vals)
    t = i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        k = j - i + 1
        t += k * (k - 1) // 2
        i = j + 1
    return t


def kendall_tau(x, y):
    """Tau-b, computed in O(n log n).

    The obvious double loop is O(n^2); on a full 15,625-architecture search space
    that is 1.2e8 pairs per call and roughly an hour over the whole audit, so it is
    not an option here. We use SciPy when it is available and otherwise the standard
    merge-sort formulation, which agrees with it to floating point.
    """
    n = len(x)
    if n < 2:
        return float("nan")
    try:
        from scipy.stats import kendalltau as _sp
        return float(_sp(x, y, variant="b").statistic)
    except Exception:                                  # noqa: BLE001
        pass

    order = sorted(range(n), key=lambda i: (x[i], y[i]))
    xs = [x[i] for i in order]
    ys = [y[i] for i in order]

    n0 = n * (n - 1) // 2
    xtie = _tie_pairs(xs)
    ytie = _tie_pairs(sorted(ys))

    ntie = 0                                            # pairs tied in BOTH
    i = 0
    while i < n:
        j = i
        while j + 1 < n and xs[j + 1] == xs[i] and ys[j + 1] == ys[i]:
            j += 1
        k = j - i + 1
        ntie += k * (k - 1) // 2
        i = j + 1

    dis, _ = _merge_sort_inversions(ys)
    con_minus_dis = n0 - xtie - ytie + ntie - 2 * dis
    den = math.sqrt(max(n0 - xtie, 0)) * math.sqrt(max(n0 - ytie, 0))
    return con_minus_dis / den if den > 0 else float("nan")


def _top_indices(score, k, higher_is_better):
    idx = sorted(range(len(score)), key=lambda i: score[i], reverse=higher_is_better)
    return idx[:k]


def topk_overlap(score_a, score_b, k, higher_is_better=True):
    """|top-k(a) intersect top-k(b)| / k -- does the shortlist survive the gauge?"""
    k = min(k, len(score_a))
    A = set(_top_indices(score_a, k, higher_is_better))
    B = set(_top_indices(score_b, k, higher_is_better))
    return len(A & B) / k


def selection_regret(score, acc, higher_is_better=True, k=1):
    """best achievable accuracy minus the accuracy the proxy's top-k actually
    contains. This is the number a NAS practitioner pays."""
    idx = _top_indices(score, k, higher_is_better)
    picked = max(acc[i] for i in idx)
    return max(acc) - picked


def relative_drift(clean, spoofed):
    """mean |spoofed - clean| / mean |clean| -- the gauge-robustness score.
    Exactly 0 certifies a robust diagnostic."""
    n = len(clean)
    den = sum(abs(c) for c in clean) / n + 1e-30
    return sum(abs(s - c) for s, c in zip(spoofed, clean)) / n / den
