#!/bin/bash
#SBATCH --job-name=ga-pilot
#SBATCH --time=01:00:00
#SBATCH --gpus=1
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
## Uncomment and fill in if your site requires an allocation:
##SBATCH --account=YOUR_ALLOCATION
##SBATCH --partition=YOUR_PARTITION
#
# Pilot: 100 architectures, to MEASURE seconds/record and peak memory before
# committing to the full sweep. The paper reports measured cost, not estimates,
# and the --array width and --time of nas_full.sbatch are chosen from this run.
#
#   sbatch slurm/nas_pilot.sbatch
#
. "$(dirname "$0")/env.sh"; banner
run_py experiments/nas_full_audit.py \
    --dataset "${DATASET:-cifar10-test}" --limit "${LIMIT:-100}" \
    --C "${CW:-16}" --N "${NCELL:-5}" --m "${M:-32}" \
    --n-sketch "${NSKETCH:-32}" --dtype "${DTYPE:-float32}" \
    --out results/nas_pilot
rc=$?; echo "[pilot] exit=$rc $(date -Is)"
exit $rc
