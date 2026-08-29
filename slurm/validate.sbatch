#!/bin/bash
#SBATCH --job-name=ga-val
#SBATCH --time=04:00:00
#SBATCH --gpus=1
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
## Uncomment and fill in if your site requires an allocation:
##SBATCH --account=YOUR_ALLOCATION
##SBATCH --partition=YOUR_PARTITION
#
# Sketch validation. The Monte-Carlo JVP kernel must reproduce the exact
# torch.func kernel before any swept result is believed. Run this first.
#
#   sbatch slurm/validate.sbatch
#
. "$(dirname "$0")/env.sh"; banner
NARCH=${NARCH:-200}
echo; echo "=== exact vs sketch ($NARCH archs, S=${SKETCHES:-8,16,32,64}) ==="
run_py experiments/sketch_validation.py \
    --n-arch "$NARCH" --sketches "${SKETCHES:-8,16,32,64}" \
    --C "${CW:-8}" --N "${NCELL:-1}" --m "${M:-16}" \
    --out results/sketch_val.json
rc=$?; echo "[validate] exit=$rc $(date -Is)"
collect results/sketch_val.json
exit $rc
