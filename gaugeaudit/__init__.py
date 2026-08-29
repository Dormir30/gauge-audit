"""gaugeaudit -- gauge-robustness audit of tangent-kernel diagnostics.

Modules
    kernels     exact (torch.func) and Rademacher-JVP sketch trace kernels
    proxies     erank / ridge log-condition / KTA / log-determinant
    gauge       the same-architecture head gauge and the added-branch variant
    metrics     Spearman, Kendall tau, top-k overlap, selection regret, drift
    nasbench201 the genuine cell space at the official macro scale
    probes      real-image (or random) probe batches
"""
__version__ = "0.1.0"
