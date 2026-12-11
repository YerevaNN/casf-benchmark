#!/bin/bash
#SBATCH --job-name=casf-firebird-tuning
#SBATCH --account=firebird
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --gres=gpu:b200:8
#SBATCH --cpus-per-task=16
#SBATCH --mem=1400G
#SBATCH --exclusive
#SBATCH --time=19:30:00
#SBATCH --signal=B:USR1@600
#SBATCH --chdir=/mnt/fs2/casf-chembl34
#SBATCH --output=/mnt/fs2/casf-chembl34/tuning/%x-%j.out
#SBATCH --error=/mnt/fs2/casf-chembl34/tuning/%x-%j.err

set -euo pipefail

repo_root="${CASF_REPO_ROOT:?set CASF_REPO_ROOT}"
case "$(realpath -m "${repo_root}")" in
  /mnt/fs2/casf-chembl34/*) ;;
  *) echo "CASF_REPO_ROOT must be inside /mnt/fs2/casf-chembl34" >&2; exit 2 ;;
esac
source "${repo_root}/scripts/inference_firebird_shared_storage_env.sh"
configs="${CASF_TUNING_CONFIGS:?set colon-separated CASF_TUNING_CONFIGS}"
: "${CASF_SOURCE_COMMIT:?set CASF_SOURCE_COMMIT}"
gpu_count="${CASF_GPU_COUNT:-8}"
if [[ ! "${gpu_count}" =~ ^[1-9][0-9]*$ ]]; then
  echo "CASF_GPU_COUNT must be a positive integer" >&2
  exit 2
fi
export CASF_GPU_COUNT="${gpu_count}"
source "${repo_root}/scripts/inference_firebird_toolchain_env.sh"
casf_require_project_path "${CASF_TUNING_OUTPUT:?set CASF_TUNING_OUTPUT}" CASF_TUNING_OUTPUT
casf_require_project_path "${CASF_TUNING_WORKLOAD:?set CASF_TUNING_WORKLOAD}" CASF_TUNING_WORKLOAD
casf_require_project_path "${CASF_ARTIFACT_ROOT:?set CASF_ARTIFACT_ROOT}" CASF_ARTIFACT_ROOT
IFS=: read -r -a config_paths <<< "${configs}"
for config in "${config_paths[@]}"; do
  casf_require_project_path "${config}" CASF_TUNING_CONFIGS
done
mkdir -p "${CASF_PROJECT_ROOT}/tuning" "${CASF_TUNING_OUTPUT}"

active_step=""
stop_step() {
  if [[ -n "${active_step}" ]] && kill -0 "${active_step}" 2>/dev/null; then
    kill -TERM "${active_step}" 2>/dev/null || true
    wait "${active_step}" 2>/dev/null || true
  fi
  exit 99
}
trap stop_step USR1 TERM INT

for config in "${config_paths[@]}"; do
  export CASF_TUNING_CONFIG="${config}"
  env -u SLURM_TRES_PER_TASK \
    srun --ntasks="${gpu_count}" --gpus-per-task=1 --gpu-bind=single:1 \
    --cpu-bind=cores --cpus-per-task=16 \
    "${repo_root}/scripts/inference_firebird_tuning_slot.sh" &
  active_step=$!
  wait "${active_step}"
  active_step=""
done
