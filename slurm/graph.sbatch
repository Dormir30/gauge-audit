#!/bin/bash
#SBATCH --job-name=ga-graph
#SBATCH --time=06:00:00
#SBATCH --gpus=1
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
## Uncomment and fill in if your site requires an allocation:
##SBATCH --account=YOUR_ALLOCATION
##SBATCH --partition=YOUR_PARTITION
#
# NAS-Bench-Graph cross-domain stress test. Node classification couples the
# examples: message passing means the forward pass must see the whole graph and
# the probe nodes must be selected AFTER it. Chunking over nodes the way one
# chunks over images computes a different function -- see graph_audit.py.
#
#   sbatch slurm/graph.sbatch
#
. "$(dirname "$0")/env.sh"; banner
for DS in ${DATASETS:-cora citeseer pubmed}; do
  echo; echo "=== $DS ==="
  run_py experiments/graph_audit.py --dataset "$DS" \
      --n-arch "${NARCH:-200}" --n-sketch "${NSKETCH:-32}" \
      --m "${M:-64}" --hidden "${HIDDEN:-64}" \
      --ratios "${RATIOS:-0,0.1,1,10}" --pyg-root "$PYG_ROOT" \
      --out "results/graph_audit_${DS}.json"
done
collect "results/graph_audit_*.json"
echo "[graph] done $(date -Is)"
