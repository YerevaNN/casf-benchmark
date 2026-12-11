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
method="${CASF_METHOD:?set CASF_METHOD to qwen_1p7b_fsq or loqi}"
generator_config="${CASF_GENERATOR_CONFIG:?set CASF_GENERATOR_CONFIG}"
environment_name="${CASF_ENV_NAME:?set CASF_ENV_NAME}"
offload_config="${CASF_OFFLOAD_CONFIG:-${repo_root}/deployment/configs/offload_100gb_v1.yaml}"
shard_sizing_config="${CASF_SHARD_SIZING_CONFIG:-${repo_root}/deployment/configs/shard_sizing_firebird_v1.yaml}"
slot="${SLURM_LOCALID:?SLURM_LOCALID is required}"
worker_id="${CASF_WORKER_PREFIX:-worker}-slot-${slot}"
batch_group_args=()
if [[ -n "${CASF_BATCH_GROUP:-}" ]]; then
  batch_group_args=(--batch-group "${CASF_BATCH_GROUP}")
fi

for path_and_label in \
  "${repo_root}|CASF_REPO_ROOT" \
  "${environment_root}|CASF_ENV_ROOT" \
  "${artifact_root}|CASF_ARTIFACT_ROOT" \
  "${queue_root}|CASF_QUEUE_ROOT" \
  "${spool_root}|CASF_SPOOL_ROOT" \
  "${generator_config}|CASF_GENERATOR_CONFIG" \
  "${offload_config}|CASF_OFFLOAD_CONFIG" \
  "${shard_sizing_config}|CASF_SHARD_SIZING_CONFIG"; do
  casf_require_project_path "${path_and_label%%|*}" "${path_and_label#*|}"
done

command="${environment_root}/${environment_name}/bin/casf-inference"
if [[ ! -x "${command}" ]]; then
  echo "locked inference command is missing" >&2
  exit 2
fi

if [[ "${method}" != "qwen_1p7b_fsq" && "${method}" != "loqi" ]]; then
  echo "CASF_METHOD must be qwen_1p7b_fsq or loqi" >&2
  exit 2
fi
while true; do
  shard_args=(--shard-sizing-config "${shard_sizing_config}")
  if [[ -n "${CASF_MAX_ITEMS_PER_SHARD:-}" || -n "${CASF_MAX_ATTEMPTS_PER_SHARD:-}" ]]; then
    if [[ -z "${CASF_MAX_ITEMS_PER_SHARD:-}" || -z "${CASF_MAX_ATTEMPTS_PER_SHARD:-}" ]]; then
      echo "set both CASF_MAX_ITEMS_PER_SHARD and CASF_MAX_ATTEMPTS_PER_SHARD" >&2
      exit 2
    fi
    shard_args=(
      --max-items-per-shard "${CASF_MAX_ITEMS_PER_SHARD}"
      --max-attempts-per-shard "${CASF_MAX_ATTEMPTS_PER_SHARD}"
    )
  fi
  set +e
  "${command}" production-generate \
    --queue "${queue_root}" \
    --spool "${spool_root}" \
    --run-id "${run_id}" \
    --worker-id "${worker_id}" \
    --method "${method}" \
    --generator-config "${generator_config}" \
    --artifact-root "${artifact_root}" \
    "${shard_args[@]}" \
    --max-shards "${CASF_MAX_SHARDS_PER_RESIDENCY:-1000000}" \
    --lease-seconds "${CASF_LEASE_SECONDS:-21600}" \
    --previous-model-unloaded \
    --offload-config "${offload_config}" \
    --stop-file "${CASF_STOP_CLAIMS_FILE:?set CASF_STOP_CLAIMS_FILE}" \
    "${batch_group_args[@]}"
  status=$?
  set -e
  if [[ "${status}" -eq 75 ]]; then
    sleep "${CASF_BACKPRESSURE_POLL_SECONDS:-30}"
    continue
  fi
  if [[ "${status}" -ne 0 ]]; then
    exit "${status}"
  fi
  break
done

