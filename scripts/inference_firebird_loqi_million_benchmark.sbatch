#!/bin/bash
#SBATCH --job-name=casf-loqi-million
#SBATCH --account=firebird
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --nodelist=b200-4c
#SBATCH --ntasks=4
#SBATCH --gres=gpu:b200:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --exclusive
#SBATCH --time=04:00:00
#SBATCH --signal=B:USR1@600
#SBATCH --chdir=/mnt/fs2/casf-chembl34
#SBATCH --output=/mnt/fs2/casf-chembl34/experiments/slurm/%x-%j.out
#SBATCH --error=/mnt/fs2/casf-chembl34/experiments/slurm/%x-%j.err

set -euo pipefail

casf_require_four_gpu_allocation() {
  local allocation_tres="${1#* AllocTRES=}"
  allocation_tres="${allocation_tres%% *}"
  case ",${allocation_tres}," in
    *,gres/gpu=4,*) return 0 ;;
    *)
      echo "Four-way LoQI benchmark requires exactly four allocated GPUs; got AllocTRES=${allocation_tres}" >&2
      return 2
      ;;
  esac
}
casf_require_four_gpu_allocation "$(scontrol show job -o "${SLURM_JOB_ID:?SLURM_JOB_ID is required}")"

release_root="${CASF_RELEASE_ROOT:?set CASF_RELEASE_ROOT}"
source "${release_root}/launch/inference_firebird_shared_storage_env.sh"
source "${CASF_REPO_ROOT:?set CASF_REPO_ROOT}/scripts/inference_firebird_toolchain_env.sh"

experiment_root="${CASF_EXPERIMENT_ROOT:?set CASF_EXPERIMENT_ROOT}"
output_root="${experiment_root}/runs/job-${SLURM_JOB_ID}"
telemetry="${output_root}/gpu-telemetry.csv"
mkdir -p "${experiment_root}/slurm" "${output_root}"
export CASF_EXPERIMENT_OUTPUT="${output_root}"
export PYTHONPATH="${CASF_REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

available_bytes="$(df --output=avail -B1 /mnt/fs2 | tail -1 | tr -d ' ')"
if (( available_bytes < 30 * 1024 * 1024 * 1024 )); then
  echo "/mnt/fs2 has less than 30 GiB available; refusing to start LoQI output" >&2
  exit 2
fi

telemetry_pid=""
active_step=""
cleanup() {
  if [[ -n "${active_step}" ]] && kill -0 "${active_step}" 2>/dev/null; then
    kill -TERM "${active_step}" 2>/dev/null || true
    wait "${active_step}" 2>/dev/null || true
  fi
  if [[ -n "${telemetry_pid}" ]] && kill -0 "${telemetry_pid}" 2>/dev/null; then
    kill -TERM "${telemetry_pid}" 2>/dev/null || true
    wait "${telemetry_pid}" 2>/dev/null || true
  fi
}
trap cleanup EXIT USR1 TERM INT

nvidia-smi \
  --query-gpu=timestamp,index,uuid,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu \
  --format=csv,noheader,nounits --loop=5 > "${telemetry}" &
telemetry_pid=$!

env -u SLURM_TRES_PER_TASK \
  srun --ntasks=4 --gpus-per-task=1 --gpu-bind=single:1 \
  --cpu-bind=cores --cpus-per-task=16 \
  "${experiment_root}/launch/inference_firebird_loqi_process_screen_slot.sh" &
active_step=$!
wait "${active_step}"
active_step=""

kill -TERM "${telemetry_pid}" 2>/dev/null || true
wait "${telemetry_pid}" 2>/dev/null || true
telemetry_pid=""
