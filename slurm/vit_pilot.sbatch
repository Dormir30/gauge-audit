#!/bin/bash
#SBATCH --job-name=ga-vit-pilot
#SBATCH --time=01:00:00
#SBATCH --gpus=1
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
## Uncomment and fill in if your site requires an allocation:
##SBATCH --account=YOUR_ALLOCATION
##SBATCH --partition=YOUR_PARTITION
#
# GATE. Run this before vit_main.sbatch and do not proceed if it fails.
#
# It walks a three-rung precision ladder on an identity that is EXACT in real
# arithmetic (Q_C J_gamma v = Q_C J_0 v) and reports the residual at the
# container's default matmul settings, at enforced IEEE fp32, and at fp64.
# Exit 2 means the identity did not hold: on a stock NVIDIA NGC container our
# first attempt measured 3.9e-2 on this identity, purely because the image
# enables allow_tf32, the bf16/fp16 reduced-precision reductions and
# fp32_precision=tf32 by default. That is a measurement bug, not a result.
#
#   sbatch slurm/vit_pilot.sbatch
#
. "$(dirname "$0")/env.sh"; banner
echo; echo "=== ViT pilot (32 images, S=${NSKETCH:-4}) ==="
run_py experiments/vit_gauge.py --stage pilot \
    --model "${MODEL:-vit_l_16}" --backend "${BACKEND:-auto}" \
    --n-sketch "${NSKETCH:-4}" --micro-batch "${MB:-16}" \
    ${IMAGENET_VAL_DIR:+--images-dir "$IMAGENET_VAL_DIR"} \
    --out results/vit_pilot.json
rc=$?
echo "[vit pilot] exit=$rc  (0 = PASS, 2 = identity did not hold) $(date -Is)"
collect results/vit_pilot.json
exit $rc
