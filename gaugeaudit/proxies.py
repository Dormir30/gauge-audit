"""Training-free NTK proxies, computed on either the raw or the quotient kernel.

Every proxy here is a scalar summary of a PSD Gram K in R^{m x m}.

Terminology (deliberate): `erank` is the PARTICIPATION-RATIO effective rank
    erank(K) = (Tr K)^2 / Tr(K^2),
which is NOT the regularised effective dimension d_eff(lambda) =
Tr[K (K + lambda I)^{-1}] used in kernel-ridge analyses. The paper uses the
participation ratio throughout and never calls it an "effective dimension".
"""
from __future__ import annotations

import math
import torch

__all__ = ["effective_rank", "log_cond_ridge", "kta", "logdet_ridge",
           "top_eig_fraction", "all_proxies", "PROXY_NAMES",
           "PROXY_HIGHER_IS_BETTER"]

PROXY_NAMES = ["erank", "logcond", "kta", "logdet"]
# sign convention used by the selection experiments: does a LARGER value mean a
# BETTER architecture under the proxy's usual reading?
PROXY_HIGHER_IS_BETTER = {"erank": True, "logcond": False, "kta": True, "logdet": True}


def _eigvals(K: torch.Tensor) -> torch.Tensor:
    K = 0.5 * (K + K.T)
    lam = torch.linalg.eigvalsh(K.to(torch.float64))
    return lam.clamp_min(0.0)


def effective_rank(K: torch.Tensor) -> float:
    K = K.to(torch.float64)
    tr = torch.diagonal(K).sum()
    tr2 = (K * K).sum()
    return float(tr * tr / (tr2 + 1e-300))


def log_cond_ridge(K: torch.Tensor, rel_eps: float = 1e-6) -> float:
    """log((lam_max + eps) / (lam_min + eps)) with eps = rel_eps * lam_max.

    The unregularised condition number of an empirical NTK is numerically
    meaningless (lam_min is at machine noise once m > rank). The ridge makes the
    proxy finite and reproducible; rel_eps is reported alongside the number.
    """
    lam = _eigvals(K)
    eps = rel_eps * float(lam.max()) + 1e-300
    return float(torch.log((lam.max() + eps) / (lam.min() + eps)))


def kta(K: torch.Tensor, y: torch.Tensor, center: bool = True) -> float:
    """Centered kernel-target alignment against the one-hot label Gram."""
    K = K.to(torch.float64)
    m = K.shape[0]
    Y = torch.nn.functional.one_hot(y.to(torch.long), int(y.max()) + 1).to(torch.float64)
    T = Y @ Y.T
    if center:
        H = torch.eye(m, dtype=torch.float64, device=K.device) - 1.0 / m
        K, T = H @ K @ H, H @ T @ H
    num = (K * T).sum()
    den = K.norm() * T.norm() + 1e-300
    return float(num / den)


def logdet_ridge(K: torch.Tensor, rel_eps: float = 1e-6) -> float:
    lam = _eigvals(K)
    eps = rel_eps * float(lam.max()) + 1e-300
    return float(torch.log(lam + eps).sum())


def top_eig_fraction(K: torch.Tensor) -> float:
    """lambda_max / sum(lambda) -- how much of the kernel one direction holds.
    A constant-mode gauge drives this toward 1."""
    lam = _eigvals(K)
    return float(lam.max() / (lam.sum() + 1e-300))


def all_proxies(K: torch.Tensor, y=None, rel_eps: float = 1e-6) -> dict:
    out = {
        "erank": effective_rank(K),
        "top_eig_frac": top_eig_fraction(K),
        "logcond": log_cond_ridge(K, rel_eps),
        "logdet": logdet_ridge(K, rel_eps),
    }
    out["kta"] = kta(K, y) if y is not None else float("nan")
    return out
