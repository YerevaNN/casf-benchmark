#!/bin/bash
#SBATCH --job-name=casf-mixed-validation
#SBATCH --partition=research
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=20
#SBATCH --mem=192G
#SBATCH --time=02:00:00

set -euo pipefail

repo_root="${CASF_REPO_ROOT:?set CASF_REPO_ROOT}"
environment_root="${CASF_ENV_ROOT:?set CASF_ENV_ROOT}"
artifact_root="${CASF_ARTIFACT_ROOT:?set CASF_ARTIFACT_ROOT}"
queue_root="${CASF_QUEUE_ROOT:?set CASF_QUEUE_ROOT}"
spool_root="${CASF_LOCAL_SPOOL:?set CASF_LOCAL_SPOOL}"
run_id="${CASF_RUN_ID:?set CASF_RUN_ID}"
test_offload_root="${CASF_TEST_OFFLOAD_ROOT:?set CASF_TEST_OFFLOAD_ROOT}"
qwen_environment="${CASF_QWEN_ENV_NAME:?set CASF_QWEN_ENV_NAME}"
qwen_config="${CASF_QWEN_CONFIG:?set CASF_QWEN_CONFIG}"
loqi_config="${CASF_LOQI_CONFIG:?set CASF_LOQI_CONFIG}"
workload="${CASF_WORKLOAD:-${repo_root}/data/pilot/chembl34_v1/workload_smoke_tiered_v1.csv}"
offload_config="${CASF_OFFLOAD_CONFIG:-${repo_root}/deployment/configs/offload_100gb_v1.yaml}"
qwen_command="${environment_root}/${qwen_environment}/bin/casf-inference"
loqi_command="${environment_root}/loqi/bin/casf-inference"

mkdir -p "${spool_root}" "${test_offload_root}"
"${qwen_command}" materialize-queues --workload "${workload}" --output "${queue_root}"

srun --exclusive --ntasks=1 --gpus-per-task=1 --cpus-per-task=8 \
  "${qwen_command}" preflight \
  --method qwen_1p7b_fsq \
  --artifact-manifest "${repo_root}/deployment/artifact_manifests/chembl34_inference_artifacts_v1.json" \
  --artifact-root "${artifact_root}" --workload "${workload}" \
  --lock-file "${repo_root}/envs/${qwen_environment}/uv.lock" \
  --generator-config "${qwen_config}" --spool "${spool_root}" &
qwen_preflight_pid=$!
srun --exclusive --ntasks=1 --gpus-per-task=1 --cpus-per-task=8 \
  "${loqi_command}" preflight \
  --method loqi \
  --artifact-manifest "${repo_root}/deployment/artifact_manifests/chembl34_inference_artifacts_v1.json" \
  --artifact-root "${artifact_root}" --workload "${workload}" \
  --lock-file "${repo_root}/envs/loqi/uv.lock" \
  --generator-config "${loqi_config}" --spool "${spool_root}" &
loqi_preflight_pid=$!
wait "${qwen_preflight_pid}"
wait "${loqi_preflight_pid}"

srun --exclusive --ntasks=1 --gpus-per-task=1 --cpus-per-task=8 \
  "${qwen_command}" production-generate \
  --queue "${queue_root}" --spool "${spool_root}" --run-id "${run_id}" \
  --worker-id validation-slot-0 --method qwen_1p7b_fsq \
  --generator-config "${qwen_config}" --artifact-root "${artifact_root}" \
  --max-items-per-shard 1 --max-attempts-per-shard 1000 --max-shards 1 \
  --offload-config "${offload_config}" &
qwen_pid=$!
srun --exclusive --ntasks=1 --gpus-per-task=1 --cpus-per-task=8 \
  "${loqi_command}" production-generate \
  --queue "${queue_root}" --spool "${spool_root}" --run-id "${run_id}" \
  --worker-id validation-slot-1 --method loqi \
  --generator-config "${loqi_config}" --artifact-root "${artifact_root}" \
  --max-items-per-shard 1 --max-attempts-per-shard 1000 --max-shards 1 \
  --offload-config "${offload_config}" &
loqi_pid=$!
wait "${qwen_pid}"
wait "${loqi_pid}"

# Freeze the actual generated shards, interrupt after one copied file, and prove
# that the persisted batch resumes before any verified local shard is removed.
set +e
"${qwen_command}" offload \
  --config "${offload_config}" \
  --spool "${spool_root}" \
  --local-destination "${test_offload_root}/${run_id}" \
  --force --test-interrupt-after-files 1
interrupted_status=$?
set -e
if [[ "${interrupted_status}" -eq 0 ]]; then
  echo "fault-injected offload unexpectedly succeeded" >&2
  exit 2
fi
if ! find "${spool_root}" -name shard.json -print -quit | grep -q .; then
  echo "interrupted offload removed local shards without a receipt" >&2
  exit 2
fi
"${qwen_command}" offload \
  --config "${offload_config}" \
  --spool "${spool_root}" \
  --local-destination "${test_offload_root}/${run_id}" \
  --force

"${qwen_command}" offload \
  --config "${offload_config}" \
  --spool "${spool_root}" \
  --local-destination "${test_offload_root}/${run_id}" \
  --continuous --force --poll-seconds 2 &
offload_pid=$!
cleanup() {
  kill "${offload_pid}" 2>/dev/null || true
  wait "${offload_pid}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

export CASF_QWEN_WORKERS=1
export CASF_WORKER_PREFIX=validation
export CASF_QWEN_ENV_NAME="${qwen_environment}"
export CASF_QWEN_CONFIG="${qwen_config}"
export CASF_LOQI_CONFIG="${loqi_config}"
export CASF_OFFLOAD_CONFIG="${offload_config}"
srun --ntasks=2 --gpus-per-task=1 --cpus-per-task=8 \
  "${repo_root}/scripts/inference_worker_slot.sh"

"${qwen_command}" queue-status --queue "${queue_root}" --require-complete
cleanup
trap - EXIT INT TERM
"${qwen_command}" offload \
  --config "${offload_config}" \
  --spool "${spool_root}" \
  --local-destination "${test_offload_root}/${run_id}" \
  --drain

receipt_count=0
while IFS= read -r control; do
  "${qwen_command}" verify-receipt \
    --control "${control}" --receipt "${control}/receipt.json"
  receipt_count=$((receipt_count + 1))
done < <(find "${spool_root}/.offload/batches" -mindepth 1 -maxdepth 1 -type d -print)
if (( receipt_count < 1 )); then
  echo "mixed validation produced no verified offload receipts" >&2
  exit 2
fi
if find "${test_offload_root}/${run_id}/.partial" -mindepth 1 -print -quit 2>/dev/null | grep -q .; then
  echo "remote rehearsal staging contains an incomplete transfer" >&2
  exit 2
fi

