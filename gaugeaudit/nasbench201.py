"""The genuine NAS-Bench-201 cell search space, built at the OFFICIAL macro scale.

NAS-Bench-201 cells are DAGs with 4 nodes and 5 candidate operations per edge
(none, skip_connect, nor_conv_1x1, nor_conv_3x3, avg_pool_3x3): 5^6 = 15,625
architectures. The official macro skeleton is

    stem(3 -> C) -> N cells @C -> reduction -> N cells @2C -> reduction
                 -> N cells @4C -> BN-ReLU-GAP-Linear

with C = 16 and N = 5. The earlier draft used a down-scaled C = 8, N = 1 to stay
cheap on CPU; on a GPU we can afford the real thing, which removes the "your
macro is not the benchmark's" objection.

BatchNorm runs in eval mode with its initialisation running statistics, so the
network is a clean per-example function of its parameters -- required both for
torch.func and for the JVP sketch.

Accuracies come from the lightweight `mini-nasbench-201` table (cellstr + real
CIFAR-10 / CIFAR-100 / ImageNet16-120 accuracy for all 15,625 architectures).
"""
from __future__ import annotations

import os
import urllib.request

import torch
import torch.nn as nn
import torch.nn.functional as F

OPS = ["none", "skip_connect", "nor_conv_1x1", "nor_conv_3x3", "avg_pool_3x3"]
MINIBENCH_URL = ("https://raw.githubusercontent.com/BayesWatch/mini-nasbench-201/"
                 "main/mini-bench-arch-cell-accs.pd")

# (image size, number of classes) per benchmark dataset.
# NOTE: the mini-nasbench-201 accuracy table only carries the CIFAR columns; the
# ImageNet16-120 entries below describe the network shape, not an available label
# column. nas_full_audit.py checks the table before running.
DATASETS = {
    "cifar10-test": (32, 10), "cifar10-valid": (32, 10),
    "cifar100-test": (32, 100), "cifar100-valid": (32, 100),
    "ImageNet16-120-test": (16, 120), "ImageNet16-120-valid": (16, 120),
}


def load_minibench(path=None):
    import pandas as pd
    path = path or os.environ.get("MINIBENCH_PATH", "/tmp/minibench.pd")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if not os.path.exists(path):
        urllib.request.urlretrieve(MINIBENCH_URL, path)
    return pd.read_pickle(path)


def dataset_spec(name: str):
    for key, spec in DATASETS.items():
        if name == key or name == key.split("-")[0]:
            return spec
    raise KeyError(f"unknown dataset {name}; known: {sorted(DATASETS)}")


# ------------------------------------------------------------------- operations
class ReLUConvBN(nn.Module):
    def __init__(self, Cin, Cout, k, pad, stride=1):
        super().__init__()
        self.op = nn.Sequential(
            nn.ReLU(),
            nn.Conv2d(Cin, Cout, k, stride, pad, bias=False),
            nn.BatchNorm2d(Cout, affine=True, track_running_stats=True))

    def forward(self, x):
        return self.op(x)


class Zero(nn.Module):
    def forward(self, x):
        return torch.zeros_like(x)


def make_op(name, C):
    if name == "none":
        return Zero()
    if name == "skip_connect":
        return nn.Identity()
    if name == "avg_pool_3x3":
        return nn.AvgPool2d(3, 1, 1)
    if name == "nor_conv_1x1":
        return ReLUConvBN(C, C, 1, 0)
    if name == "nor_conv_3x3":
        return ReLUConvBN(C, C, 3, 1)
    raise ValueError(name)


def parse_cellstr(cellstr):
    """'|op~src|+|op~src|op~src|+...' -> per destination node, [(op, src), ...]."""
    nodes = []
    for chunk in cellstr.split("+"):
        edges = [e for e in chunk.strip("|").split("|") if e]
        nodes.append([(e.split("~")[0], int(e.split("~")[1])) for e in edges])
    return nodes


class Cell(nn.Module):
    def __init__(self, cellstr, C):
        super().__init__()
        self.spec = parse_cellstr(cellstr)
        self.edges = nn.ModuleList()
        self.meta = []
        for dst, ins in enumerate(self.spec, start=1):
            for (op, src) in ins:
                self.meta.append((dst, src, len(self.edges)))
                self.edges.append(make_op(op, C))

    def forward(self, x):
        feats = [x]
        for dst in range(1, len(self.spec) + 1):
            acc = 0
            for (d, src, ei) in self.meta:
                if d == dst:
                    acc = acc + self.edges[ei](feats[src])
            feats.append(acc)
        return feats[-1]


class Reduction(nn.Module):
    """NAS-Bench-201 ResNet basic reduction block: halve spatial, double channels."""

    def __init__(self, Cin, Cout):
        super().__init__()
        self.conv_a = ReLUConvBN(Cin, Cout, 3, 1, stride=2)
        self.conv_b = ReLUConvBN(Cout, Cout, 3, 1, stride=1)
        self.downsample = nn.Sequential(nn.AvgPool2d(2, 2, 0),
                                        nn.Conv2d(Cin, Cout, 1, 1, 0, bias=False))

    def forward(self, x):
        return self.conv_b(self.conv_a(x)) + self.downsample(x)


class NB201Network(nn.Module):
    def __init__(self, cellstr, C=16, N=5, num_classes=10):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, C, 3, 1, 1, bias=False),
                                  nn.BatchNorm2d(C))
        layers, widths = [], [C, 2 * C, 4 * C]
        for s, w in enumerate(widths):
            for _ in range(N):
                layers.append(Cell(cellstr, w))
            if s < len(widths) - 1:
                layers.append(Reduction(w, widths[s + 1]))
        self.layers = nn.ModuleList(layers)
        self.head = nn.Sequential(nn.BatchNorm2d(widths[-1]), nn.ReLU())
        self.classifier = nn.Linear(widths[-1], num_classes)

    def forward(self, x):
        x = self.stem(x)
        for l in self.layers:
            x = l(x)
        x = self.head(x)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.classifier(x)


def build(cellstr, C=16, N=5, num_classes=10, seed=0, device="cpu", dtype=torch.float32):
    """Official-scale NAS-Bench-201 network at initialisation, in eval mode."""
    torch.manual_seed(int(seed))
    net = NB201Network(cellstr, C=C, N=N, num_classes=num_classes)
    net.eval()                       # BN uses its init running stats -> pure function
    return net.to(device=device, dtype=dtype)
