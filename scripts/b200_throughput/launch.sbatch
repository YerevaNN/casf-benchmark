#!/bin/bash
#SBATCH --job-name=qwen-paper-pilot
#SBATCH --account=firebird
#SBATCH --partition=gpu
#SBATCH --nodelist=b200-4c
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=20:00:00
#SBATCH --chdir=/mnt/fs2/casf-chembl34/experiments/qwen-paper-throughput-v1
#SBATCH --output=/mnt/fs2/casf-chembl34/experiments/qwen-paper-throughput-v1/slurm/%x-%j.out
#SBATCH --error=/mnt/fs2/casf-chembl34/experiments/qwen-paper-throughput-v1/slurm/%x-%j.err

set -euo pipefail
pilot_root=/mnt/fs2/casf-chembl34/experiments/qwen-paper-throughput-v1
export CASF_LIBRARY_CACHE_ROOT="${pilot_root}/cache"
export CASF_ARTIFACT_ROOT="${pilot_root}"
export CASF_TRITON_CACHE_DIR="${pilot_root}/cache/triton"
export CASF_TORCHINDUCTOR_CACHE_DIR="${pilot_root}/cache/torchinductor"
source "${pilot_root}/code/shared_storage_env.sh"
source "${pilot_root}/code/toolchain_env.sh"
export PYTHONPATH="${pilot_root}/runtime:${pilot_root}/code"
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export TORCH_EXTENSIONS_DIR="${pilot_root}/cache/torch-extensions"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
python_bin=/mnt/fs2/casf-chembl34/node-runtime/b200-4c/envs/qwen-vllm/bin/python
mkdir -p "${pilot_root}/results"
telemetry_pid=""
cleanup() {
  if [[ -n "${telemetry_pid}" ]]; then
    kill "${telemetry_pid}" 2>/dev/null || true
    wait "${telemetry_pid}" 2>/dev/null || true
  fi
}
trap cleanup EXIT
nvidia-smi --query-gpu=timestamp,index,uuid,utilization.gpu,memory.used,memory.total,power.draw --format=csv,noheader,nounits --loop=5 > "${pilot_root}/results/gpu-telemetry-${SLURM_JOB_ID}.csv" &
telemetry_pid=$!
env -u SLURM_TRES_PER_TASK srun --ntasks=1 --gpus-per-task=1 --gpu-bind=single:1 --cpu-bind=cores "${python_bin}" "${pilot_root}/code/campaign.py" "${pilot_root}/config.json"
