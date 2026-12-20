# Tangent Kernels Measure the Gauge

Code for the paper *"Tangent Kernels Measure the Gauge: Non-Identifiability and
Full-Space Audits of Training-Free NAS Proxies"*, published as a conference paper
at ICLR 2027.

For a softmax classifier there is a behaviour-preserving edit of one existing
weight matrix

    W  ->  W + gamma * 1_C a^T

that changes no prediction, no loss, no accuracy and no gradient anywhere in the
network -- and yet moves every spectral summary of the trace NTK by an arbitrary
amount. Training-free NAS proxies read exactly those summaries. This repository
contains the audit that measures the damage on two fully enumerated NAS search
spaces, a 3e8-parameter pretrained transformer and a graph domain, together with
the one-line fix (the **Quotient NTK**, `Theta_Q = (I (x) Q_C) Theta (I (x) Q_C)`)
and a pre-specified falsification test that bounds the claim.

---

## 1. Verify the core claim in one minute (CPU, no downloads)

```bash
pip install torch numpy            # nothing else is needed for this step
python experiments/smoke.py
```

This builds two real NAS-Bench-201 cells in float64, applies the gauge, and
checks the four things the whole paper rests on:

```
  [OK] sketch~exact [raw]              relFro=0.018
  [OK] sketch~exact [quot]             relFro=0.016
  [OK] gauge preserves predictions     max |dp| = 1.67e-16
  [OK] quotient kernel invariant       max rel drift = 5.74e-16
  [OK] raw kernel contaminated         rel drift at gamma=100: 8.77e+03
```

`8.77e+03` against `5.74e-16`, from an edit that changes no prediction, is the
whole paper in one line. Then run the unit checks:

```bash
python scripts/selftest.py           # ~10 s, CPU
```

These are not decorative: each check exists because a specific bug once produced
a wrong number (a false counterexample to Theorem 2 from an unguarded gauge
calibration, a 49-minute `O(n^2)` Kendall tau, silently-enabled TF32).

---

## 2. Install

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

Requires **torch >= 2.0** for forward-mode AD (`torch.func.jvp`). The graph
stress test additionally needs `torch-geometric`, which must be installed
following PyG's own instructions for your torch/CUDA build; it is imported only
by `experiments/graph_audit.py`.

Everything else -- CIFAR probes, the NAS-Bench-201 accuracy table, the ViT-L/16
checkpoint, the citation graphs -- downloads automatically from public sources
on first use. See section 6 for the one asset that does not.

---

## 3. Layout

```
gaugeaudit/            the library
  precision.py         forces IEEE fp32 across every reachable torch flag (read this first)
  gauge.py             the head gauge, gauge-ratio calibration, fidelity checks
  kernels.py           exact and JVP-sketched raw / centered / quotient kernels
  proxies.py           effective rank, log cond, KTA, top-eigenvalue fraction
  metrics.py           Kendall tau, top-k overlap, selection regret
  probes.py            real-image probes, with an explicit random-noise fallback
  nasbench201.py       the 15,625-cell space at the official macro scale (C=16, N=5)
  transnas101.py       the 4,096-cell TransNAS-Bench-101 micro space, all 7 heads
  nasbenchgraph.py     the NAS-Bench-Graph space over Cora / CiteSeer / PubMed
  vit.py               ViT-L/16 loading, unfused attention, forward-AD pre-flight

experiments/           one entry point per audit
slurm/                 cluster-agnostic sbatch templates (see slurm/env.sh)
scripts/               selftest.py, check_anonymity.sh
artifacts/             the small tables the paper quotes directly (see below)
```

`artifacts/` holds the exact numbers behind the appendix tables, so they can be
checked without a cluster:

| file | what it backs |
|---|---|
| `gauge_invariance.csv` | the 30-row exact small-model sweep (App. D): quotient constant to the bit, GGN constant at a different value, centered column moved only by the input-dependent gauge |
| `natural_charlm_gauge.csv` | the character-level LM check in App. D |
| `dynamics_eta_sweep.csv` | the one-step dynamics limits in App. E |
| `gauge_zoo_norm.csv` | the Euclidean-projection control in App. C |
| `nb201_topk.csv` | shortlist survival and Kendall tau, NAS-Bench-201 |
| `transnas_med.csv` | per-task median drifts, TransNAS-Bench-101 |
| `falsify.csv` | the seven-head boundary control (H5) |

## 4. Reproducing each result

Set up the cluster templates once by exporting `GA_PY` (and any site variables)
or by writing them into `slurm/site.sh`, which is git-ignored:

```bash
cat > slurm/site.sh <<'EOF'
export GA_PY="$HOME/venv/bin/python"      # or: apptainer exec --nv image.sif python
export GA_SCRATCH="/scratch/$USER/gaugeaudit"
EOF
```

Then, **in this order** -- the first two are gates, and a failure there means the
later numbers would be measuring arithmetic rather than the theorem:

| # | Paper section | Command | What it produces |
|---|---|---|---|
| 0 | Smoke / Appendix "Exact small-model tables" | `python experiments/smoke.py` | exact float64 invariance on two real cells |
| 1 | Appendix "JVP sketch convergence" | `sbatch slurm/validate.sbatch` | sketch vs exact `torch.func` kernel, S = 8/16/32/64 |
| 2 | S3 "Arithmetic precision is part of the claim" | `sbatch slurm/vit_pilot.sbatch` | the three-rung precision ladder; **exit 2 = do not proceed** |
| 3 | S4 cost line | `sbatch slurm/nas_pilot.sbatch` | measured s/record and peak memory (we set the array width from this) |
| 4 | S4 "Full-space audit: all 15,625 NAS-Bench-201 cells" | `PARALLEL=4 sbatch slurm/nas_full.sbatch`<br>`DATASET=cifar100-test PARALLEL=4 sbatch slurm/nas_full.sbatch` | `results/nas_full/*.jsonl`, one record per (arch, gauge ratio) |
| 5 | S5 "Falsification test (H5)" + full micro audit | `sbatch slurm/transnas.sbatch` | `results/transnas_falsify.json` (runs first and aborts the array if it fails), then per-task audits over all 4,096 cells |
| 6 | S6.1 "ViT-L/16" | `sbatch slurm/vit_main.sbatch`<br>`sbatch slurm/vit_extras.sbatch` | gauge-ratio sweep x probe subset x gauge seed; sketch convergence and a 10-step CE-only trajectory |
| 7 | S6.2 "Graph neural architectures" | `sbatch slurm/graph.sbatch` | Cora / CiteSeer / PubMed drift for four proxies |
| 8 | Tables and figures | `python experiments/aggregate.py --rows results/nas_full`<br>`python experiments/vit_report.py --results results` | the summary CSV/JSON the paper's tables are cut from |

Without a scheduler, every sbatch file is an ordinary bash script: read the
`run_py` line inside it and run that command directly.

### The falsification test is a gate, not a result

`slurm/transnas.sbatch` array task 0 runs H5 across all seven TransNAS heads
*before* any spectral measurement, and aborts the submission if it does not come
out CONFIRMED. The four softmax heads must not move (we measure a maximum
probability change of `3.30e-17` on object classification and `1.39e-16` on
semantic segmentation, in float64) and the three regression heads must move
(`24.3x` and `14.7x` their own output scale on room layout and surface normals).
If the regression heads *also* held still, the effect would be a numerical
artifact rather than the softmax symmetry, and the theorem as stated would be
false. Reproduce this before believing anything else in the repository.

## 5. Arithmetic precision: read this before reporting a number

The gauge writes entries of order `gamma * |a_j|` into a head whose own weights
are `O(1/sqrt(d))`, and the signal under test lives in those small entries. Every
mantissa bit the matmul gives up is taken directly out of the measured quantity.
Predicted error in `Q_C z` for the ViT setting: `1e-15` at fp64, `6e-7` at fp32,
`5e-3` at TF32, `4e-2` at bf16.

This is not hypothetical. On a stock NVIDIA NGC container our first run measured
`3.9e-2` on an identity that is exact in real arithmetic, because the image
enables `allow_tf32`, the bf16/fp16 reduced-precision reductions and
`fp32_precision=tf32` by default. `gaugeaudit/precision.py:strict()` forces IEEE
fp32 through every reachable flag on both the pre- and post-2.5 torch APIs, and
every run records the flag set as found and as used. On the same hardware and
probes the per-direction residual then reads

| setting | residual on an exact identity |
|---|---|
| container defaults (TF32 + bf16 reductions) | `3.21e-3` |
| enforced IEEE fp32 | `3.54e-6` |
| float64 | `1.00e-14` |
| *(raw-kernel drift for comparison)* | `26` |

The residual tracks the mantissa, as an exact identity should. **"We computed it
in fp32" is not a complete description of an experiment on current hardware.**

For the same reason `slurm/transnas.sbatch` defaults to float64: a near-degenerate
cell can otherwise push the gauge calibration to `gamma ~ 1e13`, at which point
the `Q_C` cancellation loses every significant digit and reads as a violation of
Theorem 2. `gaugeaudit/gauge.py:calibrate_ratio` now reports
`status in {ok, degenerate, clamped}` instead of clamping silently, and skipped
architectures are counted rather than dropped.

## 6. Data and assets

| asset | how it is obtained |
|---|---|
| CIFAR-10 / CIFAR-100 test probes | `datasets` (HuggingFace), automatic. If unavailable the run falls back to random-noise probes and **records that it did**; the two are never silently mixed. |
| NAS-Bench-201 accuracies | `mini-nasbench-201` accuracy table, downloaded automatically. It carries the CIFAR columns only; `nas_full_audit.py` validates the columns and fails fast rather than inventing an ImageNet16-120 number. |
| ViT-L/16 weights | `torchvision` `IMAGENET1K_V1`, automatic. The `timm` backend is used as a fallback when torchvision's fused attention blocks forward-mode AD. |
| ImageNet validation probes | optional, `IMAGENET_VAL_DIR`. Without it the ViT audit uses a public streaming subset, and falls back to noise with a record if that is unreachable. |
| Cora / CiteSeer / PubMed | `torch-geometric`, automatic. |
| TransNAS-Bench-101 accuracies | **manual.** The benchmark file is distributed by request from its authors; point `TRANSNAS_API_PATH` at it. Everything in the paper's TransNAS section except the accuracy correlation runs without it, because the backbone is reconstructed from the published cell encoding. |

## 7. Measured cost

| run | cost |
|---|---|
| NAS-Bench-201, 15,625 cells x 6 gauge ratios, one dataset | 9.10 s/record, peak 0.053 GB, 39.5 GPU-h; `PARALLEL=4` on an 8-way array gives ~1.2 h per array task |
| TransNAS-Bench-101 micro, per task | 2.41 s/arch at fp32 on 256 cells; float64 over all 4,096 cells is 3-5 h per task |
| ViT-L/16 sweep | see `slurm/vit_main.sbatch`; peak memory and GPU-hours are recorded in every result file |

Peak memory for the NAS runs is 53 MB, so the bottleneck is kernel launch and
Python rather than GPU arithmetic -- co-locating processes on one GPU shortens
wall-clock close to linearly. The NAS output is append-only JSONL, so a job
killed by a time limit can simply be resubmitted.

## 8. What is deliberately not here

* Raw result archives (~23 GB). The commands above regenerate them; the summary
  CSV/JSON that the paper's tables are cut from are produced by step 8. The small
  tables the paper quotes number-for-number are in `artifacts/`.
* Site-specific submission wrappers, container images and credentials.
* The paper source.

## 9. Anonymity

This repository is prepared for double-blind review. Before pushing:

```bash
bash scripts/check_anonymity.sh
```

It checks the tracked files for institution paths, emails, tokens and keys, warns
on non-ASCII text (a native-language comment narrows authorship considerably),
and -- the part that is easy to forget -- checks the **git identity and the
existing commit history**, because a correctly scrubbed tree pushed under a real
name is still de-anonymised.

## 10. License

MIT. See `LICENSE`.
