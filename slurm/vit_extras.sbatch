#!/bin/bash
#SBATCH --job-name=ga-vit-x
#SBATCH --time=04:00:00
#SBATCH --gpus=1
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
## Uncomment and fill in if your site requires an allocation:
##SBATCH --account=YOUR_ALLOCATION
##SBATCH --partition=YOUR_PARTITION
#
# Sketch convergence (S = 8/16/32/64) and a short CE-only SGD trajectory
# (no weight decay, no momentum, eval mode -- the conditions under which
# Corollary 1(ii) preserves the trajectory). Can run alongside vit_main.
#
#   sbatch slurm/vit_extras.sbatch
#
. "$(dirname "$0")/env.sh"; banner
echo; echo "=== (1) sketch convergence ==="
run_py experiments/vit_gauge.py --stage sketch \
    --model "${MODEL:-vit_l_16}" --m "${M:-128}" \
    --sketches "${SKETCHES:-8,16,32,64}" --micro-batch "${MB:-16}" \
    ${IMAGENET_VAL_DIR:+--images-dir "$IMAGENET_VAL_DIR"} \
    --out results/vit_sketch.json
r1=$?
echo; echo "=== (2) CE-only SGD trajectory ==="
run_py experiments/vit_gauge.py --stage traj \
    --model "${MODEL:-vit_l_16}" --m "${TRAJ_M:-32}" \
    --steps "${STEPS:-10}" --lr "${LR:-1e-3}" --micro-batch "${MB:-16}" \
    ${IMAGENET_VAL_DIR:+--images-dir "$IMAGENET_VAL_DIR"} \
    --out results/vit_traj.json
r2=$?
echo "[vit extras] sketch=$r1 traj=$r2 $(date -Is)"
collect results/vit_sketch.json results/vit_traj.json
exit $(( r1 || r2 ))
