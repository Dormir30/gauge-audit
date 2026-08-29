# Cluster-agnostic environment for the sbatch scripts.
#
# Everything site-specific is a variable you set once, either by exporting it
# before `sbatch` or by writing it into slurm/site.sh (git-ignored). Nothing in
# this file names a machine, an allocation or a filesystem.
#
#   GA_PY        python to run with. Default: `python`.
#                  venv:      export GA_PY="$HOME/venv/bin/python"
#                  container: export GA_PY="apptainer exec --nv IMG.sif python"
#   GA_WORK      repository root.            Default: directory of this file's parent.
#   GA_SCRATCH   large writable directory for caches and result copies.
#                                            Default: $GA_WORK/scratch
#   HF_HOME      HuggingFace cache.          Default: $GA_SCRATCH/hf
#   IMAGENET_VAL_DIR   optional ImageNet val images for the ViT audit.
#   TRANSNAS_API_PATH  optional TransNAS-Bench-101 api file (accuracy columns only).
#   PYG_ROOT     PyTorch Geometric dataset root. Default: $GA_SCRATCH/pyg

set -uo pipefail

GA_WORK=${GA_WORK:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
GA_SCRATCH=${GA_SCRATCH:-$GA_WORK/scratch}
export GA_WORK GA_SCRATCH
mkdir -p "$GA_SCRATCH"

[ -f "$GA_WORK/slurm/site.sh" ] && . "$GA_WORK/slurm/site.sh"

GA_PY=${GA_PY:-python}
export HF_HOME=${HF_HOME:-$GA_SCRATCH/hf}
export PYG_ROOT=${PYG_ROOT:-$GA_SCRATCH/pyg}
export HF_HUB_DISABLE_PROGRESS_BARS=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
mkdir -p "$HF_HOME" "$PYG_ROOT"

run_py() {                       # run_py experiments/foo.py --flag ...
    ( cd "$GA_WORK" && $GA_PY "$@" )
}

banner() {
    echo "=== $(date -Is)  host=$(hostname)  job=${SLURM_JOB_ID:-none} ==="
    echo "GA_WORK=$GA_WORK"
    echo "GA_PY=$GA_PY"
    echo "HF_HOME=$HF_HOME"
    run_py -c 'import torch;print("torch",torch.__version__,"cuda",torch.cuda.is_available(),
          torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")' 2>/dev/null || true
    echo "==="
}

collect() {                      # collect results/foo.json ...  -> $GA_SCRATCH/collected
    mkdir -p "$GA_SCRATCH/collected"
    ( cd "$GA_WORK" && cp -f "$@" "$GA_SCRATCH/collected/" 2>/dev/null ) || true
}
