"""Full NAS-Bench-201 gauge-robustness audit (sharded).

For every architecture in the genuine 15,625-cell search space, at the OFFICIAL
macro scale, we compute training-free NTK proxies at initialisation on the raw
trace kernel and on the class-quotient kernel, then re-compute them after a
SAME-ARCHITECTURE, function-preserving head gauge  W -> W + gamma 1_C a^T  over a
sweep of gamma. Predictions are verified unchanged at every point.

The raw proxies are expected to move (and their accuracy ranking with them); the
quotient proxies are expected to have EXACTLY zero drift. Nothing here is
hard-coded to that outcome -- the drift is measured and written out.

Sharding:  --shard k --num-shards S   partitions architecture ids by k mod S.
Resumable: rows are appended as JSONL and already-finished (arch, init, probe)
           triples are skipped on restart.

  python experiments/nas_full_audit.py --dataset cifar10-test \
      --shard 0 --num-shards 8 --n-sketch 32 --out results/nas_full
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gaugeaudit import (gauge, kernels, nasbench201 as nb, precision,  # noqa: E402
                        probes, proxies)


def code_revision():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        import hashlib
        h = hashlib.sha256()
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        for dirpath, _, files in sorted(os.walk(os.path.join(root, "gaugeaudit"))):
            for fn in sorted(files):
                if fn.endswith(".py"):
                    h.update(open(os.path.join(dirpath, fn), "rb").read())
        return "sha256:" + h.hexdigest()[:12]


def done_keys(path):
    seen = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                    seen.add((r["arch"], r["init"], r["probe"]))
                except Exception:
                    continue
    return seen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cifar10-test")
    ap.add_argument("--C", type=int, default=16, help="official macro width")
    ap.add_argument("--N", type=int, default=5, help="cells per stage (official = 5)")
    ap.add_argument("--m", type=int, default=32, help="probe batch size")
    ap.add_argument("--n-sketch", type=int, default=32)
    ap.add_argument("--gammas", default="0,0.01,0.1,1,10,100")
    ap.add_argument("--inits", type=int, default=1, help="init seeds per architecture")
    ap.add_argument("--probe-batches", type=int, default=1)
    ap.add_argument("--probe-kind", default="real", choices=["real", "random"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="pilot: only this many archs")
    ap.add_argument("--exact", action="store_true",
                    help="use the exact torch.func kernel (tiny nets only)")
    ap.add_argument("--bf16", action="store_true",
                    help="bf16 forward. NOT recommended -- the gauge needs mantissa "
                         "bits; see gaugeaudit/precision.py")
    ap.add_argument("--dtype", default="float32", choices=["float32", "float64"],
                    help="model/probe dtype. float64 makes the quotient drift a true "
                         "1e-15 instead of an fp32 1e-6, and these nets are small "
                         "enough that it is nearly free")
    ap.add_argument("--out", default="results/nas_full")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--cache-dir", default=os.environ.get("HF_HOME"))
    a = ap.parse_args()

    gammas = [float(g) for g in a.gammas.split(",")]
    assert gammas[0] == 0.0, "the first gamma must be 0 (the clean reference)"
    # The gauge writes entries of order gamma*|a_j| into a head whose own weights
    # are ~1/sqrt(d); the signal under test lives in the small entries, so a
    # reduced-precision matmul eats it. Force IEEE fp32 and record the flags.
    as_found = precision.as_dict()
    precision.strict()
    mdtype = getattr(torch, a.dtype)
    img, n_cls = nb.dataset_spec(a.dataset)
    dev = torch.device(a.device)

    os.makedirs(a.out, exist_ok=True)
    tag = f"{a.dataset}_s{a.shard}of{a.num_shards}"
    rows_path = os.path.join(a.out, f"rows_{tag}.jsonl")
    meta_path = os.path.join(a.out, f"meta_{tag}.json")
    seen = done_keys(rows_path)

    mb = nb.load_minibench()
    # The mini-nasbench-201 table does NOT carry every NAS-Bench-201 dataset --
    # it ships CIFAR-10 and CIFAR-100 only. Fail here with the available columns
    # rather than KeyError-ing once per architecture for fifteen thousand rows.
    if a.dataset not in mb.columns:
        have = [c for c in mb.columns if c not in ("arch", "cellstr")]
        raise SystemExit(
            f"[ERROR] dataset '{a.dataset}' is not in the accuracy table.\n"
            f"        available: {', '.join(have)}\n"
            f"        (ImageNet16-120 is part of NAS-Bench-201 but not of the\n"
            f"         mini-nasbench-201 table this script downloads; it needs the\n"
            f"         full benchmark file.)")
    all_idx = [i for i in range(len(mb)) if i % a.num_shards == a.shard]
    if a.limit:
        all_idx = all_idx[:a.limit]

    probe_sets = []
    for pb in range(a.probe_batches):
        X, y, src = probes.make_probe(a.m, img, n_cls, seed=1000 + pb, kind=a.probe_kind,
                                      cache_dir=a.cache_dir, device=dev, dtype=mdtype)
        probe_sets.append((X, y, src))

    meta = {
        "dataset": a.dataset, "macro": {"C": a.C, "N": a.N}, "m": a.m,
        "n_sketch": a.n_sketch, "gammas": gammas, "inits": a.inits,
        "probe_batches": a.probe_batches, "probe_source": [p[2] for p in probe_sets],
        "exact": a.exact,
        "precision": f"{a.dtype}-fwd/fp64-accum" + ("+bf16-autocast" if a.bf16 else ""),
        "precision_flags_as_found": as_found,
        "precision_flags_used": precision.as_dict(),
        "shard": a.shard, "num_shards": a.num_shards, "n_arch_this_shard": len(all_idx),
        "code_revision": code_revision(), "torch": torch.__version__,
        "device_name": torch.cuda.get_device_name(0) if dev.type == "cuda" else platform.processor(),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    print(json.dumps(meta, ensure_ascii=False, indent=2), flush=True)

    fwd_dtype = torch.bfloat16 if a.bf16 else None
    t0 = time.time()
    n_done = n_fail = 0
    fout = open(rows_path, "a", encoding="utf-8")

    for pos, i in enumerate(all_idx):
        cellstr = mb.iloc[i]["cellstr"]
        arch = int(mb.iloc[i]["arch"])
        acc = float(mb.iloc[i][a.dataset])
        for init in range(a.inits):
            for pb, (X, y, _src) in enumerate(probe_sets):
                if (arch, init, pb) in seen:
                    continue
                try:
                    base = nb.build(cellstr, C=a.C, N=a.N, num_classes=n_cls,
                                    seed=init, device=dev, dtype=mdtype)
                    rec = {"arch": arch, "cellstr": cellstr, "acc": acc,
                           "init": init, "probe": pb,
                           "n_params": kernels.n_params(base), "gauge": {}}
                    for gm in gammas:
                        net, _a_vec = gauge.apply_head_gauge(base, gm, seed=arch * 7 + init)
                        net.eval()
                        if a.exact:
                            K = kernels.exact_kernels(net, X)
                        else:
                            K = kernels.sketch_kernels(net, X, n_sketch=a.n_sketch,
                                                       seed=arch * 131 + init * 17 + pb,
                                                       fwd_dtype=fwd_dtype)
                        entry = {}
                        for kern in ("raw", "quot"):
                            entry[kern] = proxies.all_proxies(K[kern], y)
                        if gm != 0.0:
                            entry["fidelity"] = gauge.prediction_gap(base, net, X)
                        rec["gauge"][f"{gm:g}"] = entry
                        del net, K
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    n_done += 1
                except Exception as e:                       # noqa: BLE001
                    n_fail += 1
                    print(f"  [FAIL] arch={arch} init={init} probe={pb} "
                          f"{type(e).__name__}: {str(e)[:200]}", flush=True)
        if (pos + 1) % 20 == 0:
            el = time.time() - t0
            per = el / max(n_done, 1)
            print(f"  [{pos+1}/{len(all_idx)}] {el/60:.1f} min elapsed, "
                  f"{per:.2f} s/record, eta {per*(len(all_idx)-pos-1)*a.inits*a.probe_batches/3600:.2f} h",
                  flush=True)

    fout.close()
    meta.update({
        "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "wall_clock_s": round(time.time() - t0, 1),
        "records_written": n_done, "records_failed": n_fail,
        "seconds_per_record": round((time.time() - t0) / max(n_done, 1), 3),
        "peak_mem_gb": (round(torch.cuda.max_memory_allocated() / 2**30, 3)
                        if dev.type == "cuda" else None),
    })
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"[done] {n_done} records ({n_fail} failed) -> {rows_path}", flush=True)
    print(json.dumps({k: meta[k] for k in ("wall_clock_s", "seconds_per_record",
                                           "peak_mem_gb", "records_failed")}), flush=True)


if __name__ == "__main__":
    main()
