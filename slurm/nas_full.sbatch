#!/bin/bash
#SBATCH --job-name=ga-nas
#SBATCH --time=06:00:00
#SBATCH --gpus=1
#SBATCH --array=0-7
#SBATCH --output=%x-%A_%a.out
#SBATCH --error=%x-%A_%a.err
## Uncomment and fill in if your site requires an allocation:
##SBATCH --account=YOUR_ALLOCATION
##SBATCH --partition=YOUR_PARTITION
#
# Main run: all 15,625 NAS-Bench-201 cells in the official macro skeleton
# (C=16, N=5), one dataset per submission.
#
# Cost we measured on one modern data-centre GPU: 9.10 s/record, peak 0.053 GB,
# zero failed runs -> 39.5 GPU-h per dataset. Because peak memory is only 53 MB,
# the bottleneck is kernel launch and Python, not GPU arithmetic: co-locating
# PARALLEL processes on one GPU shortens wall-clock close to linearly.
#   PARALLEL=4 with --array=0-7 gives 32 shards, ~1.2 h per array task.
#
# Output JSONL is append-only, so a job killed by the time limit can simply be
# resubmitted and will continue where it stopped.
#
#   PARALLEL=4 sbatch slurm/nas_full.sbatch
#   DATASET=cifar100-test PARALLEL=4 sbatch slurm/nas_full.sbatch
#
. "$(dirname "$0")/env.sh"; banner

TASK=${SLURM_ARRAY_TASK_ID:-0}
NTASK=${NTASK:-8}                 # keep in sync with --array
PARALLEL=${PARALLEL:-4}           # processes co-located on one GPU
NSHARD=$(( NTASK * PARALLEL ))
DATASET=${DATASET:-cifar10-test}
DTYPE=${DTYPE:-float32}           # float64 drives quotient drift to ~1e-15

echo
echo "=== task $TASK/$NTASK x PARALLEL=$PARALLEL -> shards $(( TASK*PARALLEL ))..$(( TASK*PARALLEL+PARALLEL-1 )) of $NSHARD ==="
echo "    dataset=$DATASET S=${NSKETCH:-32} m=${M:-32} C=${CW:-16} N=${NCELL:-5} dtype=$DTYPE"

mkdir -p "$GA_WORK/logs"
pids=()
for k in $(seq 0 $(( PARALLEL - 1 ))); do
    SH=$(( TASK * PARALLEL + k ))
    ( run_py experiments/nas_full_audit.py \
        --dataset "$DATASET" \
        --C "${CW:-16}" --N "${NCELL:-5}" --m "${M:-32}" \
        --n-sketch "${NSKETCH:-32}" --gammas "${GAMMAS:-0,0.01,0.1,1,10,100}" \
        --inits "${INITS:-1}" --probe-batches "${PROBES:-1}" \
        --shard "$SH" --num-shards "$NSHARD" \
        --dtype "$DTYPE" --out results/nas_full \
        > "$GA_WORK/logs/shard_${DATASET}_${SH}.log" 2>&1 ; \
      echo "[shard $SH] exit=$? $(date -Is)" ) &
    pids+=($!); sleep 2
done

rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
echo
for k in $(seq 0 $(( PARALLEL - 1 ))); do
    SH=$(( TASK * PARALLEL + k ))
    echo "--- shard $SH (tail) ---"; tail -4 "$GA_WORK/logs/shard_${DATASET}_${SH}.log" 2>/dev/null
done
echo "[nas task $TASK] exit=$rc $(date -Is)"
collect "results/nas_full/*_${DATASET}_s*of${NSHARD}.*"
exit $rc
