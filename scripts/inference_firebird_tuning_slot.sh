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
workload="${CASF_TUNING_WORKLOAD:?set CASF_TUNING_WORKLOAD}"
output_root="${CASF_TUNING_OUTPUT:?set CASF_TUNING_OUTPUT}"
method="${CASF_TUNING_METHOD:?set CASF_TUNING_METHOD}"
config="${CASF_TUNING_CONFIG:?set CASF_TUNING_CONFIG}"
stage="${CASF_TUNING_STAGE:?set CASF_TUNING_STAGE}"
attempts="${CASF_TUNING_ATTEMPTS:?set CASF_TUNING_ATTEMPTS}"
target_count="${CASF_TUNING_TARGET_COUNT:?set CASF_TUNING_TARGET_COUNT}"
slot="${SLURM_LOCALID:?SLURM_LOCALID is required}"
gpu_count="${CASF_GPU_COUNT:-8}"

for path_and_label in \
  "${repo_root}|CASF_REPO_ROOT" \
  "${environment_root}|CASF_ENV_ROOT" \
  "${artifact_root}|CASF_ARTIFACT_ROOT" \
  "${workload}|CASF_TUNING_WORKLOAD" \
  "${output_root}|CASF_TUNING_OUTPUT" \
  "${config}|CASF_TUNING_CONFIG"; do
  casf_require_project_path "${path_and_label%%|*}" "${path_and_label#*|}"
done

if [[ ! "${gpu_count}" =~ ^[1-9][0-9]*$ ]]; then
  echo "CASF_GPU_COUNT must be a positive integer" >&2
  exit 2
fi
if (( slot < 0 || slot >= gpu_count )); then
  echo "SLURM_LOCALID ${slot} is outside the ${gpu_count}-GPU allocation" >&2
  exit 2
fi
start=$((slot * target_count / gpu_count))
stop=$(((slot + 1) * target_count / gpu_count - 1))
if (( start > stop )); then
  echo "slot ${slot} received no optimization ligands" >&2
  exit 2
fi
target_indexes="$(seq "${start}" "${stop}" | paste -sd, -)"
config_name="$(basename "${config}" .yaml)"
config_id="${stage}-${config_name}-slot${slot}"
report="${output_root}/${config_id}/benchmark.json"
if [[ -f "${report}" ]]; then
  python - "${report}" <<'PY'
import json
import sys
payload = json.load(open(sys.argv[1]))
if payload.get("status") != "complete":
    raise SystemExit("existing tuning report is incomplete")
PY
  exit 0
fi

if [[ "${method}" == "qwen_1p7b_fsq" ]]; then
  command="${environment_root}/qwen-vllm/bin/casf-inference"
  lock="${repo_root}/envs/qwen-vllm/uv.lock"
  overrides=(
    --set "token_capture_path=${output_root}/${config_id}/token_ids.jsonl"
  )
  if [[ -n "${CASF_TUNING_LIGAND_SCHEDULING:-}" ]]; then
    overrides+=(--set "ligand_scheduling=${CASF_TUNING_LIGAND_SCHEDULING}")
  fi
else
  command="${environment_root}/loqi/bin/casf-inference"
  lock="${repo_root}/envs/loqi/uv.lock"
  overrides=()
fi
if [[ ! -x "${command}" ]]; then
  echo "locked inference command is missing: ${command}" >&2
  exit 2
fi

mkdir -p "${output_root}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
"${command}" benchmark \
  --method "${method}" --config-id "${config_id}" \
  --generator-config "${config}" --artifact-root "${artifact_root}" \
  --artifact-manifest "${repo_root}/deployment/artifact_manifests/chembl34_inference_artifacts_v1.json" \
  --workload "${workload}" --lock-file "${lock}" --repo-root "${repo_root}" \
  --output "${output_root}" --target-indexes "${target_indexes}" \
  --attempts "${attempts}" --repetitions 1 --gpus-used 1 \
  "${overrides[@]}"
