#!/bin/bash
#SBATCH --job-name=casf-loqi-atune-4g
#SBATCH --account=firebird
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --gres=gpu:b200:4
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --exclusive
#SBATCH --time=00:45:00
#SBATCH --signal=B:USR1@300
#SBATCH --chdir=/mnt/fs2/casf-chembl34
#SBATCH --output=/mnt/fs2/casf-chembl34/experiments/slurm/%x-%j.out
#SBATCH --error=/mnt/fs2/casf-chembl34/experiments/slurm/%x-%j.err

set -euo pipefail

release_root="${CASF_RELEASE_ROOT:?set CASF_RELEASE_ROOT}"
source "${release_root}/launch/inference_firebird_shared_storage_env.sh"
source "${CASF_REPO_ROOT:?set CASF_REPO_ROOT}/scripts/inference_firebird_toolchain_env.sh"

experiment_root="${CASF_EXPERIMENT_ROOT:?set CASF_EXPERIMENT_ROOT}"
output_root="${experiment_root}/runs/job-${SLURM_JOB_ID}"
mkdir -p "${output_root}"
export CASF_EXPERIMENT_OUTPUT="${output_root}"

available_bytes="$(df --output=avail -B1 /mnt/fs2 | tail -1 | tr -d ' ')"
if (( available_bytes < 30 * 1024 * 1024 * 1024 )); then
  echo "/mnt/fs2 has less than 30 GiB available; refusing to start LoQI profile" >&2
  exit 2
fi

env -u SLURM_TRES_PER_TASK \
  srun --ntasks=4 --gpus-per-task=1 --gpu-bind=single:1 \
  --cpu-bind=cores --cpus-per-task=8 \
  "${experiment_root}/launch/inference_firebird_loqi_autotune_profile_slot.sh"
