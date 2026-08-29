#!/bin/bash
#SBATCH --job-name=ga-vit
#SBATCH --time=06:00:00
#SBATCH --gpus=1
#SBATCH --array=0-2
#SBATCH --output=%x-%A_%a.out
#SBATCH --error=%x-%A_%a.err
## Uncomment and fill in if your site requires an allocation:
##SBATCH --account=YOUR_ALLOCATION
##SBATCH --partition=YOUR_PARTITION
#
# ViT-L/16 main sweep: gauge ratio x probe subset x gauge direction seed.
# Each array task owns one probe subset (--probe-offset). Run vit_pilot.sbatch
# first.
#
#   sbatch slurm/vit_main.sbatch
#   M=256 NSKETCH=64 sbatch slurm/vit_main.sbatch
#
. "$(dirname "$0")/env.sh"; banner
OFF=${SLURM_ARRAY_TASK_ID:-0}
echo
echo "=== ViT main: probe subset $OFF, m=${M:-128}, S=${NSKETCH:-32},"
echo "    ratios=${RATIOS:-0,0.1,0.3,1,3,10}, gauge seeds=${SEEDS:-3} ==="
run_py experiments/vit_gauge.py --stage main \
    --model "${MODEL:-vit_l_16}" --backend "${BACKEND:-auto}" \
    --m "${M:-128}" --probe-sets 1 --probe-offset "$OFF" \
    --gauge-seeds "${SEEDS:-3}" \
    --n-sketch "${NSKETCH:-32}" --ratios "${RATIOS:-0,0.1,0.3,1,3,10}" \
    --micro-batch "${MB:-16}" \
    ${IMAGENET_VAL_DIR:+--images-dir "$IMAGENET_VAL_DIR"}
rc=$?; echo "[vit main $OFF] exit=$rc $(date -Is)"
collect "results/vit_main*.json"
exit $rc
