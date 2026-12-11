#!/bin/bash

set -euo pipefail

repo_root="${CASF_REPO_ROOT:?set CASF_REPO_ROOT}"
case "$(realpath -m "${repo_root}")" in
  /mnt/fs2/casf-chembl34/*) ;;
  *) echo "CASF_REPO_ROOT must be inside /mnt/fs2/casf-chembl34" >&2; exit 2 ;;
esac
source "${repo_root}/scripts/inference_firebird_shared_storage_env.sh"
environment_root="${CASF_ENV_ROOT:?set CASF_ENV_ROOT}"
artifact_root="${CASF_ARTIFACT_ROOT:?set CASF_ARTIFACT_ROOT}"
queue_root="${CASF_QUEUE_ROOT:?set CASF_QUEUE_ROOT}"
run_id="${CASF_RUN_ID:?set CASF_RUN_ID}"
spool_root="${CASF_SPOOL_ROOT:-${CASF_LOCAL_SPOOL:-${CASF_PROJECT_ROOT}/runs/${run_id}/spool}}"
method="${CASF_METHOD:?set CASF_METHOD}"
workload="${CASF_WORKLOAD:?set CASF_WORKLOAD}"
optimization_workload="${CASF_OPTIMIZATION_WORKLOAD:?set CASF_OPTIMIZATION_WORKLOAD}"
qwen_environment="${CASF_QWEN_ENV_NAME:?set CASF_QWEN_ENV_NAME}"
qwen_config="${CASF_QWEN_CONFIG:?set CASF_QWEN_CONFIG}"
loqi_config="${CASF_LOQI_CONFIG:?set CASF_LOQI_CONFIG}"
gpu_count="${CASF_GPU_COUNT:?set CASF_GPU_COUNT}"
cpus_per_gpu="${CASF_CPUS_PER_GPU:-16}"
batch_group="${CASF_BATCH_GROUP:-}"
offload_config="${CASF_OFFLOAD_CONFIG:-${repo_root}/deployment/configs/offload_100gb_v1.yaml}"
shard_sizing_config="${CASF_SHARD_SIZING_CONFIG:-${repo_root}/deployment/configs/shard_sizing_firebird_v1.yaml}"
qwen_command="${environment_root}/${qwen_environment}/bin/casf-inference"
loqi_command="${environment_root}/loqi/bin/casf-inference"
control_command="${qwen_command}"
coordinator_socket="${queue_root}/coordinator.sock"
stop_claims_file="${queue_root}/stop-claims-${SLURM_JOB_ID:-manual}"
worker_prefix="${CASF_WORKER_PREFIX:-firebird}-${method}"

source "${repo_root}/scripts/inference_firebird_toolchain_env.sh"

for path_and_label in \
  "${repo_root}|CASF_REPO_ROOT" \
  "${environment_root}|CASF_ENV_ROOT" \
  "${artifact_root}|CASF_ARTIFACT_ROOT" \
  "${queue_root}|CASF_QUEUE_ROOT" \
  "${spool_root}|CASF_SPOOL_ROOT" \
  "${workload}|CASF_WORKLOAD" \
  "${optimization_workload}|CASF_OPTIMIZATION_WORKLOAD" \
  "${qwen_config}|CASF_QWEN_CONFIG" \
  "${loqi_config}|CASF_LOQI_CONFIG" \
  "${offload_config}|CASF_OFFLOAD_CONFIG" \
  "${shard_sizing_config}|CASF_SHARD_SIZING_CONFIG"; do
  casf_require_project_path "${path_and_label%%|*}" "${path_and_label#*|}"
done

if [[ ! "${gpu_count}" =~ ^[1-9][0-9]*$ ]]; then
  echo "CASF_GPU_COUNT must be a positive integer" >&2
  exit 2
fi
if [[ "${method}" == "qwen_1p7b_fsq" ]]; then
  command="${qwen_command}"
  environment_name="${qwen_environment}"
  generator_config="${qwen_config}"
elif [[ "${method}" == "loqi" ]]; then
  command="${loqi_command}"
  environment_name="loqi"
  generator_config="${loqi_config}"
else
  echo "CASF_METHOD must be qwen_1p7b_fsq or loqi" >&2
  exit 2
fi

mkdir -p "${spool_root}" "${queue_root%/*}"
if [[ ! -d "${queue_root}" ]]; then
  "${control_command}" materialize-queues \
    --workload "${workload}" --output "${queue_root}" \
    --qwen-config "${qwen_config}" --loqi-config "${loqi_config}" \
    --optimization-workload "${optimization_workload}" --attempts-per-item 128
fi

rm -f "${stop_claims_file}"
"${control_command}" queue-coordinator \
  --queue "${queue_root}" --socket "${coordinator_socket}" &
coordinator_pid=$!
coordinator_ready=0
for _attempt in $(seq 1 100); do
  kill -0 "${coordinator_pid}" 2>/dev/null || {
    echo "queue coordinator exited during startup" >&2
    exit 1
  }
  if [[ -S "${coordinator_socket}" ]] && \
     CASF_QUEUE_COORDINATOR_SOCKET="${coordinator_socket}" \
       "${control_command}" queue-status --queue "${queue_root}" \
       >/dev/null 2>&1; then
    coordinator_ready=1
    break
  fi
  sleep 0.1
done
if (( ! coordinator_ready )); then
  echo "queue coordinator did not become ready" >&2
  exit 1
fi
export CASF_QUEUE_COORDINATOR_SOCKET="${coordinator_socket}"

if [[ "${method}" == "loqi" ]]; then
  "${control_command}" queue-status --queue "${queue_root}" \
    --require-method-complete qwen_1p7b_fsq
fi

"${command}" preflight \
  --method "${method}" \
  --artifact-manifest "${repo_root}/deployment/artifact_manifests/chembl34_inference_artifacts_v1.json" \
  --artifact-root "${artifact_root}" --workload "${workload}" \
  --lock-file "${repo_root}/envs/${environment_name}/uv.lock" \
  --generator-config "${generator_config}" --spool "${spool_root}"

run_manifest="${spool_root}/${run_id}/generated_dataset/run_manifest.json"
"${control_command}" write-run-manifest \
  --output "${run_manifest}" --run-id "${run_id}" --phase "${method}" \
  --repo-root "${repo_root}" \
  --artifact-manifest "${repo_root}/deployment/artifact_manifests/chembl34_inference_artifacts_v1.json" \
  --workload "${workload}" --optimization-workload "${optimization_workload}" \
  --qwen-config "${qwen_config}" --loqi-config "${loqi_config}" \
  --qwen-lock "${repo_root}/envs/${qwen_environment}/uv.lock" \
  --loqi-lock "${repo_root}/envs/loqi/uv.lock" --queue "${queue_root}" \
  --source-commit "${CASF_SOURCE_COMMIT:?set CASF_SOURCE_COMMIT}"

worker_step_pid=""
shutdown_started=0

finalize() {
  local requested_status="${1:-0}"
  local graceful="${2:-0}"
  if (( shutdown_started )); then
    return
  fi
  shutdown_started=1
  trap - EXIT INT TERM USR1
  set +e

  touch "${stop_claims_file}"
  if [[ -n "${worker_step_pid}" ]] && kill -0 "${worker_step_pid}" 2>/dev/null; then
    if (( graceful )); then
      wait "${worker_step_pid}" 2>/dev/null
    else
      kill -TERM "${worker_step_pid}" 2>/dev/null
      wait "${worker_step_pid}" 2>/dev/null
    fi
  fi
  worker_step_pid=""

  for slot in $(seq 0 "$((gpu_count - 1))"); do
    "${control_command}" release-worker-items \
      --queue "${queue_root}" \
      --worker-id "${worker_prefix}-slot-${slot}" \
      --reason "controlled Slurm shutdown" || requested_status=1
  done

  kill -TERM "${coordinator_pid}" 2>/dev/null
  wait "${coordinator_pid}" 2>/dev/null
  rm -f "${stop_claims_file}"
  exit "${requested_status}"
}

trap 'finalize 0 1' USR1
trap 'finalize 130 0' INT
trap 'finalize 143 0' TERM
trap 'finalize $? 0' EXIT

export CASF_ENV_NAME="${environment_name}"
export CASF_GENERATOR_CONFIG="${generator_config}"
export CASF_STOP_CLAIMS_FILE="${stop_claims_file}"
export CASF_SHARD_SIZING_CONFIG="${shard_sizing_config}"
export CASF_WORKER_PREFIX="${worker_prefix}"
export CASF_BATCH_GROUP="${batch_group}"
env -u SLURM_TRES_PER_TASK \
  srun --ntasks="${gpu_count}" --gpus-per-task=1 --gpu-bind=single:1 \
  --cpu-bind=cores --cpus-per-task="${cpus_per_gpu}" \
  "${repo_root}/scripts/inference_worker_slot.sh" &
worker_step_pid=$!
wait "${worker_step_pid}"
worker_step_pid=""

status_args=(--queue "${queue_root}" --require-method-complete "${method}")
if [[ -n "${batch_group}" ]]; then
  status_args+=(--batch-group "${batch_group}")
fi
"${control_command}" queue-status "${status_args[@]}"
