#!/bin/bash
#SBATCH --job-name=casf-loqi-bf16-gemm
#SBATCH --account=firebird
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:10:00
#SBATCH --chdir=/mnt/fs2/casf-chembl34
#SBATCH --output=/mnt/fs2/casf-chembl34/experiments/slurm/%x-%j.out
#SBATCH --error=/mnt/fs2/casf-chembl34/experiments/slurm/%x-%j.err

set -euo pipefail
source "${CASF_RELEASE_ROOT:?set CASF_RELEASE_ROOT}/launch/inference_firebird_shared_storage_env.sh"
source "${CASF_REPO_ROOT:?set CASF_REPO_ROOT}/scripts/inference_firebird_toolchain_env.sh"
available_bytes="$(df --output=avail -B1 /mnt/fs2 | tail -1 | tr -d ' ')"
if (( available_bytes < 30 * 1024 * 1024 * 1024 )); then
  echo "/mnt/fs2 has less than 30 GiB available; refusing BF16 GEMM probe" >&2
  exit 2
fi
experiment_root="${CASF_EXPERIMENT_ROOT:?set CASF_EXPERIMENT_ROOT}"
casf_require_project_path "${experiment_root}" CASF_EXPERIMENT_ROOT
output_root="${experiment_root}/runs/job-${SLURM_JOB_ID}"
mkdir -p "${output_root}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONPATH="${CASF_REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
env -u SLURM_TRES_PER_TASK \
  srun --ntasks=1 --gpus-per-task=1 --gpu-bind=single:1 --cpu-bind=cores \
  "${CASF_ENV_ROOT:?set CASF_ENV_ROOT}/loqi/bin/python" \
  "${CASF_REPO_ROOT}/scripts/benchmark_loqi_bf16_matmul.py" \
  --output "${output_root}/benchmark.json"
