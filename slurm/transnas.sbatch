#!/bin/bash
#SBATCH --job-name=ga-tnb
#SBATCH --time=10:00:00
#SBATCH --gpus=1
#SBATCH --array=0-3
#SBATCH --output=%x-%A_%a.out
#SBATCH --error=%x-%A_%a.err
## Uncomment and fill in if your site requires an allocation:
##SBATCH --account=YOUR_ALLOCATION
##SBATCH --partition=YOUR_PARTITION
#
# Full TransNAS-Bench-101 micro (cell) space: one array task per softmax task,
# 4,096 cells each. Array task 0 additionally runs the pre-specified
# falsification test (H5) across all seven tasks FIRST, and aborts the whole
# submission if it does not come out CONFIRMED -- the spectral results are only
# meaningful if the boundary test separates softmax heads from regression heads.
#
# Measured: 2.41 s/arch at fp32 on 256 cells. float64 is the default here because
# a near-degenerate cell can otherwise turn the gauge calibration into a false
# counterexample to Theorem 2; see gaugeaudit/gauge.py:calibrate_ratio.
#
#   sbatch slurm/transnas.sbatch                  # full 4,096 cells per task
#   NARCH=1024 sbatch slurm/transnas.sbatch       # subsample, for a quick check
#
. "$(dirname "$0")/env.sh"; banner
API=${TRANSNAS_API_PATH:-}
TASKS=(class_object class_scene jigsaw segmentsemantic)
IDX=${SLURM_ARRAY_TASK_ID:-0}
TASK=${TASKS[$IDX]}
DTYPE=${DTYPE:-float64}

if [ "$IDX" -eq 0 ]; then
  echo; echo "=== falsification test (H5): all seven tasks, float64 ==="
  run_py experiments/transnas_audit.py --stage falsify \
      --arch "${ARCH:-64-41414-1_02_333}" --ratio "${RATIO:-10}" \
      --m "${M:-16}" --img "${IMG:-64}" --width "${WIDTH:-16}" \
      --dtype float64 ${API:+--api-path "$API"} \
      --out results/transnas_falsify.json
  rc=$?
  if [ $rc -ne 0 ]; then
    echo "[abort] H5 did not come out CONFIRMED; not running the audit."
    exit $rc
  fi
fi

echo; echo "=== audit: $TASK (dtype=$DTYPE, n_arch=${NARCH:-full 4096}) ==="
run_py experiments/transnas_audit.py --stage audit --task "$TASK" \
    --n-arch "${NARCH:-0}" --n-sketch "${NSKETCH:-32}" \
    --m "${M:-16}" --img "${IMG:-64}" --width "${WIDTH:-16}" \
    --ratios "${RATIOS:-0,0.1,1,10}" --dtype "$DTYPE" \
    --kernel-rows "${KROWS:-256}" ${API:+--api-path "$API"} \
    --out "results/transnas_audit_${TASK}.json"
rc=$?; echo "[transnas $TASK] exit=$rc $(date -Is)"
collect "results/transnas_*.json"
exit $rc
