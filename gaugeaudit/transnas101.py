"""TransNAS-Bench-101: the search space, and the seven tasks split by head type.

Why this benchmark earns a place in the paper. Its seven tasks do not all have a
softmax. Four of them do:

    jigsaw            1000-way classification
    class_object      75-way classification
    class_scene       47-way classification
    segmentsemantic   dense 17-way classification (softmax over channels)

and three of them do not:

    room_layout       9-dim regression
    normal            dense 3-channel regression
    autoencoder       dense 3-channel reconstruction

The additive gauge exists *because* softmax is invariant to a class-common shift of
its input. A regression head has no such invariance, so the identical parameter edit
W -> W + gamma 1_C (x) a must MOVE the outputs there. The theory therefore makes a
falsifiable prediction across a single benchmark, holding the backbone, the search
space and the code path fixed and varying only the head:

    softmax tasks     predictions unchanged, raw NTK proxies spoofable,
                      quotient proxies invariant
    regression tasks  outputs change -- the attack is not available at all

If the "attack" appeared to work on room_layout too, we would be measuring a
numerical artifact rather than the symmetry we claim. That control is the point.

Two things are reconstructions and are labelled as such wherever they are used:
the backbone (built from the published encoding on a ResNet-style skeleton) and,
when the official benchmark file is absent, the absence of accuracies. The
falsification test above needs NO accuracy data -- it is a statement about the
forward map -- so it runs either way.

Benchmark file: `transnas-bench_v10141024.pth`, distributed through the authors'
Google Drive / VEGA rather than a direct URL. Put it somewhere and pass
--api-path, or run without it in kernel-only mode.
"""
from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["TASKS", "task_spec", "micro_cellstr_to_ops", "enumerate_micro",
           "build", "load_api", "SOFTMAX_TASKS", "REGRESSION_TASKS"]

# name -> (head kind, output channels/classes, dense?, softmax axis or None)
TASKS = {
    "jigsaw":          {"head": "linear", "out": 1000, "dense": False, "softmax_dim": -1},
    "class_object":    {"head": "linear", "out": 75,   "dense": False, "softmax_dim": -1},
    "class_scene":     {"head": "linear", "out": 47,   "dense": False, "softmax_dim": -1},
    "segmentsemantic": {"head": "conv2d", "out": 17,   "dense": True,  "softmax_dim": 1},
    "room_layout":     {"head": "linear", "out": 9,    "dense": False, "softmax_dim": None},
    "normal":          {"head": "conv2d", "out": 3,    "dense": True,  "softmax_dim": None},
    "autoencoder":     {"head": "conv2d", "out": 3,    "dense": True,  "softmax_dim": None},
}
SOFTMAX_TASKS = [k for k, v in TASKS.items() if v["softmax_dim"] is not None]
REGRESSION_TASKS = [k for k, v in TASKS.items() if v["softmax_dim"] is None]

MICRO_OPS = ["none", "skip_connect", "conv1x1", "conv3x3"]     # op ids 0..3


def task_spec(name):
    if name not in TASKS:
        raise KeyError(f"unknown task {name}; known: {sorted(TASKS)}")
    return TASKS[name]


# ------------------------------------------------------------------ cell encoding
def micro_cellstr_to_ops(cell: str):
    """'1_02_333' -> [[1], [0, 2], [3, 3, 3]]  (op ids per destination node).

    Node i (1-indexed) takes one edge from each earlier node, so the string has
    1 + 2 + 3 = 6 digits and the space has 4^6 = 4096 cells.
    """
    groups = cell.split("_")
    if len(groups) != 3 or [len(g) for g in groups] != [1, 2, 3]:
        raise ValueError(f"bad micro cell string {cell!r}; expected d_dd_ddd")
    return [[int(c) for c in g] for g in groups]


def enumerate_micro(base_channel=64, skeleton="41414"):
    """All 4096 micro architecture strings, in the benchmark's own encoding."""
    out = []
    for a in range(4):
        for b in range(4):
            for c in range(4):
                for d in range(4):
                    for e in range(4):
                        for f in range(4):
                            cell = f"{a}_{b}{c}_{d}{e}{f}"
                            out.append(f"{base_channel}-{skeleton}-{cell}")
    return out


def parse_arch(arch: str):
    """'64-41414-1_02_333' -> (64, '41414', [[1],[0,2],[3,3,3]])."""
    parts = arch.split("-")
    if len(parts) != 3:
        raise ValueError(f"bad architecture string {arch!r}")
    base, skeleton, cell = parts
    return int(base), skeleton, micro_cellstr_to_ops(cell)


# ---------------------------------------------------------------------- operations
def _op(op_id, C):
    if op_id == 0:
        return Zero()
    if op_id == 1:
        return nn.Identity()
    if op_id == 2:
        return ConvBNReLU(C, C, 1, 0)
    if op_id == 3:
        return ConvBNReLU(C, C, 3, 1)
    raise ValueError(op_id)


class Zero(nn.Module):
    def forward(self, x):
        return torch.zeros_like(x)


class ConvBNReLU(nn.Module):
    def __init__(self, Cin, Cout, k, pad, stride=1):
        super().__init__()
        self.op = nn.Sequential(
            nn.ReLU(),
            nn.Conv2d(Cin, Cout, k, stride, pad, bias=False),
            nn.BatchNorm2d(Cout, affine=True, track_running_stats=True))

    def forward(self, x):
        return self.op(x)


class MicroCell(nn.Module):
    """4-node DAG, one edge from each earlier node, outputs the last node."""

    def __init__(self, ops, C):
        super().__init__()
        self.spec = ops
        self.edges = nn.ModuleList()
        self.meta = []
        for dst, ins in enumerate(ops, start=1):
            for src, op_id in enumerate(ins):
                self.meta.append((dst, src, len(self.edges)))
                self.edges.append(_op(op_id, C))

    def forward(self, x):
        feats = [x]
        for dst in range(1, len(self.spec) + 1):
            acc = 0
            for (d, src, ei) in self.meta:
                if d == dst:
                    acc = acc + self.edges[ei](feats[src])
            feats.append(acc)
        return feats[-1]


class Downsample(nn.Module):
    def __init__(self, Cin, Cout, stride=2):
        super().__init__()
        self.op = ConvBNReLU(Cin, Cout, 3, 1, stride=stride)
        self.skip = nn.Sequential(nn.AvgPool2d(stride, stride, 0),
                                  nn.Conv2d(Cin, Cout, 1, 1, 0, bias=False))

    def forward(self, x):
        return self.op(x) + self.skip(x)


# ------------------------------------------------------------------------ networks
class TransNASNet(nn.Module):
    """Reconstructed TransNAS-Bench-101 micro-space network.

    The CELL is the benchmark's, parsed from the architecture string. The skeleton
    is a ResNet-style stack whose stage widths and downsampling follow the encoded
    skeleton digits. This is a reconstruction at a chosen width, not the authors'
    trained network; every result computed from it is a statement about the cell
    topology and the head, which is what the audit is about.
    """

    def __init__(self, arch, task, width=32, img=128, cells_per_stage=1):
        super().__init__()
        base, skeleton, ops = parse_arch(arch)
        spec = task_spec(task)
        self.task, self.spec, self.img = task, spec, img
        self.stem = nn.Sequential(nn.Conv2d(3, width, 3, 2, 1, bias=False),
                                  nn.BatchNorm2d(width))
        layers, C = [], width
        for digit in skeleton:
            d = int(digit)
            widen, down = d in (2, 4), d in (3, 4)
            if widen or down:
                layers.append(Downsample(C, C * 2 if widen else C, 2 if down else 1))
                C = C * 2 if widen else C
            for _ in range(cells_per_stage):
                layers.append(MicroCell(ops, C))
        self.encoder = nn.ModuleList(layers)
        self.post = nn.Sequential(nn.BatchNorm2d(C), nn.ReLU())
        self.C_enc = C

        if spec["dense"]:
            # light decoder: two upsampling stages then a 1x1 conv head, so the
            # head is a Conv2d and the gauge acts per pixel
            self.decoder = nn.Sequential(
                nn.Upsample(scale_factor=2, mode="nearest"),
                ConvBNReLU(C, C // 2, 3, 1),
                nn.Upsample(scale_factor=2, mode="nearest"),
                ConvBNReLU(C // 2, C // 4, 3, 1))
            self.head = nn.Conv2d(C // 4, spec["out"], 1, 1, 0, bias=True)
        else:
            self.decoder = None
            self.head = nn.Linear(C, spec["out"])

    def forward(self, x):
        x = self.stem(x)
        for l in self.encoder:
            x = l(x)
        x = self.post(x)
        if self.decoder is not None:
            return self.head(self.decoder(x))
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.head(x)


def build(arch, task, width=32, img=128, cells_per_stage=1, seed=0,
          device="cpu", dtype=torch.float32):
    torch.manual_seed(int(seed))
    net = TransNASNet(arch, task, width=width, img=img, cells_per_stage=cells_per_stage)
    net.eval()                                # BN frozen -> a pure function of params
    return net.to(device=device, dtype=dtype)


# ------------------------------------------------------------------- benchmark API
def load_api(path=None):
    """The official TransNASBenchAPI, if the .pth is available.

    Returns (api, note). The file is distributed through the authors' Google Drive
    / VEGA rather than a direct URL, so this is allowed to fail: the falsification
    test and the gauge-robustness contrast need no accuracies, and the run record
    states which mode was used.
    """
    path = path or os.environ.get("TRANSNAS_API_PATH", "")
    if not path or not os.path.exists(path):
        return None, (f"benchmark file not found at {path!r}: running kernel-only "
                      f"(no accuracy correlation). Set --api-path or "
                      f"TRANSNAS_API_PATH to enable it.")
    try:
        try:
            from api import TransNASBenchAPI            # official layout
        except ImportError:
            from transnas_bench.api import TransNASBenchAPI
        return TransNASBenchAPI(path), f"loaded {os.path.basename(path)}"
    except Exception as e:                              # noqa: BLE001
        return None, f"could not load {path}: {type(e).__name__}: {str(e)[:150]}"
