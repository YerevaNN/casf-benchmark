#!/bin/bash
#SBATCH --job-name=qwen-v22-replay
#SBATCH --account=firebird
#SBATCH --partition=gpu
#SBATCH --nodelist=b200-4c
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --gres=gpu:b200:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=512G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --chdir=/mnt/fs2/casf-chembl34
#SBATCH --output=/mnt/fs2/casf-chembl34/final-generation/logs/%x-%j.out
#SBATCH --error=/mnt/fs2/casf-chembl34/final-generation/logs/%x-%j.err
set -euo pipefail
repo_root="${CASF_REPO_ROOT:?set CASF_REPO_ROOT}"
replay_root="${CASF_REPLAY_ROOT:?set CASF_REPLAY_ROOT}"
export CASF_LIBRARY_CACHE_ROOT=/mnt/fs2/casf-chembl34/experiments/qwen-paper-throughput-v1/cache
source "${replay_root}/code-engine/shared_storage_env.sh"
source "${replay_root}/code-engine/toolchain_env.sh"
export PYTHONPATH="/mnt/fs2/casf-chembl34/experiments/qwen-paper-throughput-v1/runtime:${replay_root}/code-engine:${repo_root}/src"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export TORCH_EXTENSIONS_DIR="${CASF_LIBRARY_CACHE_ROOT}/torch-extensions"
export PYTORCH_NVML_BASED_CUDA_CHECK=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
exec /mnt/fs2/casf-chembl34/node-runtime/b200-4c/envs/qwen-vllm/bin/python \
  "${repo_root}/scripts/b200_final_generation/v22_replay.py" run --root "${replay_root}"
