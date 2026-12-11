#!/bin/bash
#SBATCH --job-name=casf-ceiling-pilot
#SBATCH --partition=research
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=20
#SBATCH --mem=192G
#SBATCH --time=2-00:00:00
#SBATCH --signal=B:USR1@600

set -euo pipefail

export CASF_GPU_COUNT=2
export CASF_CPUS_PER_GPU="${CASF_CPUS_PER_GPU:-8}"
export CASF_QWEN_WORKERS="${CASF_QWEN_WORKERS:-1}"
export CASF_WORKER_PREFIX="${CASF_WORKER_PREFIX:-ceiling}"
exec "${CASF_REPO_ROOT:?set CASF_REPO_ROOT}/scripts/inference_production_node.sh"
