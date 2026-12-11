#!/bin/bash
#SBATCH --job-name=casf-benchmark
#SBATCH --partition=research
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00

set -euo pipefail

repo_root="${CASF_REPO_ROOT:?set CASF_REPO_ROOT}"
environment_root="${CASF_ENV_ROOT:?set CASF_ENV_ROOT}"
artifact_root="${CASF_ARTIFACT_ROOT:?set CASF_ARTIFACT_ROOT}"
output_root="${CASF_BENCHMARK_ROOT:?set CASF_BENCHMARK_ROOT}"
method="${CASF_METHOD:?set CASF_METHOD}"
config_id="${CASF_CONFIG_ID:?set CASF_CONFIG_ID}"
attempts="${CASF_ATTEMPTS:?set CASF_ATTEMPTS}"
target_indexes="${CASF_TARGET_INDEXES:?set CASF_TARGET_INDEXES}"
repetitions="${CASF_REPETITIONS:-1}"
gpus_used="${CASF_GPUS_USED:-1}"

visible_devices="${CUDA_VISIBLE_DEVICES:-}"
if [[ -z "${visible_devices}" ]]; then
  echo "CUDA_VISIBLE_DEVICES is empty" >&2
  exit 2
fi
IFS=',' read -r -a visible_gpu_array <<< "${visible_devices}"
if (( ${#visible_gpu_array[@]} < gpus_used )); then
  echo "CASF_GPUS_USED=${gpus_used} exceeds ${#visible_gpu_array[@]} allocated GPUs" >&2
  exit 2
fi

case "${method}" in
  qwen_1p7b_fsq)
    environment_name="${CASF_ENV_NAME:-qwen-hf}"
    config="${CASF_GENERATOR_CONFIG:-${repo_root}/src/casf_benchmark/config/pilot_qwen_1p7b_fsq.yaml}"
    ;;
  loqi)
    environment_name="${CASF_ENV_NAME:-loqi}"
    config="${CASF_GENERATOR_CONFIG:-${repo_root}/src/casf_benchmark/config/pilot_loqi.yaml}"
    ;;
  *)
    echo "unsupported CASF_METHOD=${method}" >&2
    exit 2
    ;;
esac

command="${environment_root}/${environment_name}/bin/casf-inference"
if [[ ! -x "${command}" ]]; then
  echo "casf-inference is missing: ${command}" >&2
  exit 2
fi
mkdir -p "${output_root}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

args=(
  benchmark
  --method "${method}"
  --config-id "${config_id}"
  --generator-config "${config}"
  --artifact-root "${artifact_root}"
  --artifact-manifest "${repo_root}/deployment/artifact_manifests/chembl34_inference_artifacts_v1.json"
  --workload "${CASF_WORKLOAD:-${repo_root}/data/pilot/chembl34_v1/workload_smoke_tiered_v1.csv}"
  --lock-file "${repo_root}/envs/${environment_name}/uv.lock"
  --repo-root "${repo_root}"
  --output "${output_root}"
  --target-indexes "${target_indexes}"
  --attempts "${attempts}"
  --repetitions "${repetitions}"
  --gpus-used "${gpus_used}"
)

add_override() {
  local environment_name="$1"
  local config_key="$2"
  local value="${!environment_name:-}"
  if [[ -n "${value}" ]]; then
    args+=(--set "${config_key}=${value}")
  fi
}

add_override CASF_ENGINE engine
add_override CASF_REQUEST_SHAPE request_shape
add_override CASF_BATCH_SIZE batch_size
add_override CASF_ACTIVE_SEQUENCES active_sequences
add_override CASF_FSQ_BATCH_SIZE fsq_batch_size
add_override CASF_FSQ_DECODE_MODE fsq_decode_mode
add_override CASF_TOKEN_CAPTURE_PATH token_capture_path
add_override CASF_DEVICE device
add_override CASF_FSQ_DEVICE fsq_device
add_override CASF_GPU_LAYOUT gpu_layout
add_override CASF_FSQ_TRANSFER_MODE fsq_transfer_mode
add_override CASF_GPU_MEMORY_UTILIZATION gpu_memory_utilization
add_override CASF_VLLM_ENFORCE_EAGER vllm_enforce_eager
add_override CASF_REFERENCE_BATCH_SIZE reference_batch_size
add_override CASF_MAX_BATCH_SIZE max_batch_size
add_override CASF_GRAPH_PREPARATION graph_preparation
add_override CASF_EXECUTION execution
add_override CASF_PRECISION precision

if [[ -n "${CASF_WARMUP_TARGET_INDEX:-}" ]]; then
  args+=(--warmup-target-index "${CASF_WARMUP_TARGET_INDEX}")
fi

"${command}" "${args[@]}"
