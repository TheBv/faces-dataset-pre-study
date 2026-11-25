#!/bin/bash
# Negation cross-validation, everything in this one job: the 24 published German D-NEG
# models (out-of-domain baselines, predictions only) and all 330 in-domain training runs
# (cue: 5 label strategies, scope: 6, plain + GAT, 5 interview folds x 3 seeds), then the
# report (data/RESULTS/CV/report.md). The parallelism happens inside the job: cv_main.py
# starts JOBS_PER_GPU worker processes per GPU of the allocation (Python multiprocessing,
# one fresh process per run, pinned to one GPU) and works through all 354 runs, longest
# first. One log per run in data/RESULTS/CV/logs/.
#
# H100 cluster, one node. GPUs: gres gpu:h100:2 by default; with gpu:h100:4 (or :1) the
# same job simply uses 4 (or 1).
# Memory: one EuroBERT-210m run needs ~7.5 GB of GPU memory, so 6 per 80 GB H100 leave
# headroom (8 also fit). CPU: GAT runs parse with spaCy on the CPU, ~2 cores per process.
# Weights of finished runs are deleted after their test predictions are stored (~830 MB
# each; KEEP_MODELS=1 keeps them). Models are downloaded once before the workers start;
# on nodes without internet fetch them on a node with internet:
#   python psrc/cv_main.py prefetch
# and submit with OFFLINE=1.
#
# Submit from the project root:
#   mkdir -p logs && sbatch slurm/neg_cv.sbatch
#   sbatch --gres=gpu:h100:4 --cpus-per-task=48 slurm/neg_cv.sbatch      # 4 GPUs
#   JOBS_PER_GPU=8 sbatch slurm/neg_cv.sbatch
#
# Resume: resubmit after a failure or timeout; runs with stored predictions are skipped.
#
#SBATCH --nodes=1
#SBATCH --job-name=neg_cv
#SBATCH --partition=all
#SBATCH --gres=gpu:h100:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=logs/neg_cv_%j.log

set -euo pipefail
source "$SLURM_SUBMIT_DIR/slurm/common.sh"

# all GPUs must be on this one machine: the workers are local processes
if [ "${SLURM_JOB_NUM_NODES:-1}" != 1 ]; then
    echo "ERROR: job got ${SLURM_JOB_NUM_NODES} nodes, needs exactly 1" >&2; exit 1
fi
JOBS_PER_GPU=${JOBS_PER_GPU:-6}
KEEP_MODELS=${KEEP_MODELS:-0}
python psrc/cv_main.py run --jobs-per-gpu "$JOBS_PER_GPU" \
    $([ "$KEEP_MODELS" = 1 ] && echo --keep-models)
