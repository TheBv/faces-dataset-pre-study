# Shared setup, sourced by every sbatch file (after `set -euo pipefail`).
# Cluster-specific lines (modules, environment) belong here, not in the sbatch files.
cd "$SLURM_SUBMIT_DIR"
# module load cuda python                    # adapt if the cluster needs modules
source "$SLURM_SUBMIT_DIR/venv/bin/activate"

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
# cv_main.py sets HF_HOME=data/HF_CACHE. Without internet on the compute nodes, run
#   python psrc/cv_main.py prefetch
# once on a node with internet and set OFFLINE=1 when submitting.
if [ "${OFFLINE:-0}" = 1 ]; then
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
fi

echo "host $(hostname)  job ${SLURM_JOB_ID:-}  gpus ${CUDA_VISIBLE_DEVICES:-none}  cpus ${SLURM_CPUS_PER_TASK:-$(nproc)}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader 2>/dev/null || true

# folds (CPU, seconds): built once from the annotation database, then reused
if [ ! -f data/neg_annotations/cv/folds.json ]; then
    python psrc/cv_main.py folds
fi
