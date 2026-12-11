#!/bin/bash
#SBATCH --job-name=chembl34-qwen-final
#SBATCH --account=firebird
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --gres=gpu:b200:8
#SBATCH --cpus-per-task=16
#SBATCH --mem=1400G
#SBATCH --exclusive
#SBATCH --time=04:00:00
#SBATCH --signal=B:USR1@900
#SBATCH --no-requeue
#SBATCH --chdir=/mnt/fs2/casf-chembl34
#SBATCH --output=/mnt/fs2/casf-chembl34/final-generation/logs/%x-%A_%a.out
#SBATCH --error=/mnt/fs2/casf-chembl34/final-generation/logs/%x-%A_%a.err

set -euo pipefail

repo_root="$(realpath -m "${CASF_REPO_ROOT:?set CASF_REPO_ROOT}")"
campaign_root="$(realpath -m "${CASF_CAMPAIGN_ROOT:?set CASF_CAMPAIGN_ROOT}")"
run_id="${CASF_RUN_ID:?set CASF_RUN_ID}"
job_id="${CASF_JOB_ID:-${SLURM_ARRAY_TASK_ID:?set CASF_JOB_ID or submit as an array}}"
deployment="${CASF_DEPLOYMENT_CONFIG:-${repo_root}/deployment/final_generation/qwen_v22_8xb200.yaml}"
resolved="${CASF_RESOLVED_CONFIG:-/mnt/fs2/casf-chembl34/final-generation/runtime-v22/resolved-production.json}"
control_root="${CASF_CONTROL_ROOT:-/mnt/fs2/casf-chembl34/final-generation/control}"
qwen_python="${CASF_QWEN_PYTHON:-/mnt/fs2/casf-chembl34/node-runtime/b200-4c/envs/qwen-vllm/bin/python}"
export CASF_QWEN_PYTHON="${qwen_python}"

mkdir -p /mnt/fs2/casf-chembl34/final-generation/logs "${control_root}"
source "${repo_root}/scripts/b200_final_generation/firebird_env.sh"
[[ -f "${campaign_root}/campaign.json" ]] || { echo "campaign.json is missing" >&2; exit 2; }
[[ -f "${resolved}" ]] || { echo "run bootstrap_firebird.sh before submission" >&2; exit 2; }

reclaim_stop="${control_root}/${run_id}/reclaim-stop-${SLURM_JOB_ID}"
rm -f "${reclaim_stop}"
(
  while [[ ! -e "${reclaim_stop}" ]]; do
    "${qwen_python}" -m casf_benchmark.final_generation.transfer reclaim \
      --run-id "${run_id}" \
      --spool fs1:/mnt/fs1/casf-chembl34/final-generation/spool \
      --spool fs2:/mnt/fs2/casf-chembl34/final-generation/spool || true
    sleep 30
  done
) &
reclaim_pid=$!

worker_pid=""
finish() {
  local status="${1:-0}"
  trap - EXIT INT TERM USR1
  touch "${reclaim_stop}"
  kill "${reclaim_pid}" 2>/dev/null || true
  wait "${reclaim_pid}" 2>/dev/null || true
  if [[ -n "${worker_pid}" ]] && kill -0 "${worker_pid}" 2>/dev/null; then
    kill -TERM "${worker_pid}" 2>/dev/null || true
    wait "${worker_pid}" 2>/dev/null || true
  fi
  exit "${status}"
}
trap 'finish 99' USR1
trap 'finish 130' INT
trap 'finish 143' TERM
trap 'finish $?' EXIT

export CASF_SOURCE_COMMIT="$(git -C "${repo_root}" rev-parse HEAD)"
worker_args=(
  --deployment "${deployment}" --resolved-config "${resolved}"
  --campaign-root "${campaign_root}" --run-id "${run_id}"
  --job-id "${job_id}" --control-root "${control_root}"
)
if [[ -n "${CASF_MAX_LIGANDS_PER_WORKER:-}" ]]; then
  worker_args+=(--max-ligands-per-worker "${CASF_MAX_LIGANDS_PER_WORKER}")
fi
env -u SLURM_TRES_PER_TASK \
  srun --ntasks=8 --gpus-per-task=1 --gpu-bind=single:1 \
  --distribution=block:block --cpu-bind=cores --cpus-per-task=16 --kill-on-bad-exit=1 \
  "${repo_root}/scripts/b200_final_generation/worker_slot.sh" \
    "${worker_args[@]}" &
worker_pid=$!
wait "${worker_pid}"
worker_pid=""

finish 0
