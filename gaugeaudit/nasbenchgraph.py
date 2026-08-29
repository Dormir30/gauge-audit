"""NAS-Bench-Graph: the same audit on graph neural networks.

Why this benchmark. Everything measured so far is a convnet or a ViT on images.
NAS-Bench-Graph moves the phenomenon to a different modality, a different
architecture family, and a different task shape: node classification on a single
graph, where the "examples" of the kernel are NODES and message passing couples
them. If the softmax gauge is a property of the softmax rather than of vision
models, it must appear here unchanged -- and the class quotient must remove it
just as exactly.

The coupling has one practical consequence, and it is easy to get wrong: the
forward must see the WHOLE graph. Chunking over nodes the way one chunks over
images would silently compute a different function. The audit therefore runs one
un-chunked forward and selects the probe nodes afterwards (`select=` in
kernels.sketch_kernels_shared).

Search space (per the benchmark): four computing nodes; each takes its input from
one earlier node (or the raw input) and applies one operation from a nine-element
set; leaf nodes are concatenated into the output. 26,206 architectures over nine
datasets.

  arch = Arch([0, 1, 2, 1], ['gcn', 'gin', 'fc', 'cheb'])

Benchmark metrics come from `nas_bench_graph.lightread(dataset)` when the package
and its data files are present; without them the audit still runs in kernel-only
mode, since the gauge-robustness contrast needs no accuracies.
"""
from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["OPS", "DATASETS", "build", "load_bench", "load_graph",
           "enumerate_archs", "GNN"]

# the benchmark's operation set
OPS = ["gat", "gcn", "gin", "cheb", "sage", "arma", "graph", "fc", "skip"]
DATASETS = ["cora", "citeseer", "pubmed", "cs", "physics", "photo", "computers",
            "arxiv", "proteins"]


# ------------------------------------------------------------------- graph loading
def load_graph(name="cora", root=None, device="cpu", dtype=torch.float32):
    """(x, edge_index, y, n_classes, source). Planetoid/Coauthor/Amazon come from
    the PyG mirrors on github, which the compute nodes can reach."""
    root = root or os.environ.get("PYG_ROOT", "/tmp/pyg")
    name = name.lower()
    try:
        if name in ("cora", "citeseer", "pubmed"):
            from torch_geometric.datasets import Planetoid
            ds = Planetoid(root=root, name=name.capitalize())
        elif name in ("cs", "physics"):
            from torch_geometric.datasets import Coauthor
            ds = Coauthor(root=root, name=name.upper() if name == "cs" else "Physics")
        elif name in ("photo", "computers"):
            from torch_geometric.datasets import Amazon
            ds = Amazon(root=root, name=name.capitalize())
        else:
            from ogb.nodeproppred import PygNodePropPredDataset
            ds = PygNodePropPredDataset(name=f"ogbn-{name}", root=root)
        d = ds[0]
        y = d.y.reshape(-1).long()
        return (d.x.to(device=device, dtype=dtype), d.edge_index.to(device),
                y.to(device), int(y.max()) + 1, f"pyg:{name}")
    except Exception as e:                              # noqa: BLE001
        print(f"  [graph] {name} unavailable ({type(e).__name__}: {str(e)[:110]}); "
              f"falling back to a synthetic graph -- accuracy-linked numbers are "
              f"NOT valid on it", flush=True)
        g = torch.Generator().manual_seed(0)
        n, f_in, c = 1024, 64, 7
        x = torch.randn(n, f_in, generator=g)
        src = torch.randint(0, n, (2, 8 * n), generator=g)
        return (x.to(device=device, dtype=dtype), src.to(device),
                torch.randint(0, c, (n,), generator=g).to(device), c, "synthetic")


# ---------------------------------------------------------------------- operations
def make_op(name, din, dout):
    """One search-space operation. Falls back to GraphConv if a layer type is not
    available in the installed torch_geometric, and says so."""
    import torch_geometric.nn as gnn
    name = name.lower()
    if name == "skip":
        return nn.Identity() if din == dout else nn.Linear(din, dout)
    if name == "fc":
        return nn.Linear(din, dout)
    table = {"gcn": lambda: gnn.GCNConv(din, dout),
             "gat": lambda: gnn.GATConv(din, dout, heads=1),
             "sage": lambda: gnn.SAGEConv(din, dout),
             "cheb": lambda: gnn.ChebConv(din, dout, K=2),
             "arma": lambda: gnn.ARMAConv(din, dout),
             "graph": lambda: gnn.GraphConv(din, dout),
             "gin": lambda: gnn.GINConv(
                 nn.Sequential(nn.Linear(din, dout), nn.ReLU(), nn.Linear(dout, dout)))}
    if name not in table:
        raise ValueError(f"unknown op {name}")
    try:
        return table[name]()
    except Exception as e:                              # noqa: BLE001
        print(f"  [op] {name} unavailable ({type(e).__name__}); using GraphConv",
              flush=True)
        return gnn.GraphConv(din, dout)


def _is_message_passing(mod):
    return not isinstance(mod, (nn.Linear, nn.Identity))


class GNN(nn.Module):
    """A NAS-Bench-Graph architecture: 4 computing nodes with a link list and ops.

    links[i] gives the input of node i (0 = raw input after the input projection,
    j>=1 = the output of node j). Nodes that feed nothing are leaves and are summed
    into the output representation, then a single Linear head produces the class
    logits -- that head is where the gauge acts.
    """

    def __init__(self, links, ops, d_in, n_classes, hidden=64, dropout=0.0):
        super().__init__()
        assert len(links) == len(ops), "links and ops must have the same length"
        self.links = list(links)
        self.op_names = list(ops)
        self.inp = nn.Linear(d_in, hidden)
        self.ops = nn.ModuleList([make_op(o, hidden, hidden) for o in ops])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in ops])
        self.dropout = dropout
        used = set(self.links)
        self.leaves = [i for i in range(1, len(ops) + 1) if i not in used]
        self.head = nn.Linear(hidden, n_classes)

    def forward(self, x, edge_index):
        h = [F.relu(self.inp(x))]
        for i, (src, op) in enumerate(zip(self.links, self.ops)):
            z = h[src]
            z = op(z, edge_index) if _is_message_passing(op) else op(z)
            h.append(F.relu(self.norms[i](z)))
        out = sum(h[i] for i in self.leaves) if self.leaves else h[-1]
        return self.head(out)


class GNNFixedGraph(nn.Module):
    """Wraps a GNN so that forward takes only x, with edge_index carried as a
    buffer. torch.func.jvp differentiates w.r.t. parameters only, and edge_index is
    integer topology, not a parameter -- keeping it in a buffer states that."""

    def __init__(self, gnn: GNN, edge_index: torch.Tensor):
        super().__init__()
        self.gnn = gnn
        self.register_buffer("edge_index", edge_index, persistent=False)

    def forward(self, x):
        return self.gnn(x, self.edge_index)

    @property
    def head(self):
        return self.gnn.head


def build(links, ops, d_in, n_classes, edge_index, hidden=64, seed=0,
          device="cpu", dtype=torch.float32):
    torch.manual_seed(int(seed))
    net = GNNFixedGraph(GNN(links, ops, d_in, n_classes, hidden=hidden),
                        edge_index.to(device))
    net.eval()
    return net.to(device=device, dtype=dtype)


# ------------------------------------------------------------------ architectures
def enumerate_archs(n_nodes=4, ops=None, limit=None, seed=0):
    """(links, ops) pairs over the RAW product space: 4! link patterns x 9^4 op
    assignments = 157,464.

    The benchmark itself reports 26,206 architectures because it removes
    isomorphic duplicates (different encodings of the same computation graph).
    This function does NOT deduplicate, so use it only for kernel-only sampling.
    When the benchmark data is present, iterate its own architecture list instead
    -- that is both the deduplicated set and the one carrying accuracies.
    """
    import itertools
    import random
    ops = ops or OPS
    link_space = list(itertools.product(*[range(i + 1) for i in range(n_nodes)]))
    op_space = list(itertools.product(ops, repeat=n_nodes))
    all_pairs = [(l, o) for l in link_space for o in op_space]
    if limit and limit < len(all_pairs):
        rng = random.Random(seed)
        all_pairs = rng.sample(all_pairs, limit)
    return [(list(l), list(o)) for l, o in all_pairs]


def load_bench(dataset="cora"):
    """(bench, note) from nas_bench_graph.lightread, if installed with its data."""
    try:
        from nas_bench_graph import lightread
        return lightread(dataset), f"lightread({dataset})"
    except Exception as e:                              # noqa: BLE001
        return None, (f"nas_bench_graph unavailable ({type(e).__name__}: "
                      f"{str(e)[:110]}); kernel-only mode, no accuracy correlation")


def bench_lookup(bench, links, ops):
    """Benchmark metrics for one architecture, or None."""
    if bench is None:
        return None
    try:
        from nas_bench_graph import Arch
        h = Arch(list(links), list(ops)).valid_hash()
        return bench.get(h)
    except Exception:                                   # noqa: BLE001
        return None
