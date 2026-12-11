#!/bin/bash
#SBATCH --job-name=casf-qwen-finalists
#SBATCH --partition=research
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=192G
#SBATCH --time=04:00:00

set -euo pipefail

repo_root="${CASF_REPO_ROOT:?set CASF_REPO_ROOT}"
environment_root="${CASF_ENV_ROOT:?set CASF_ENV_ROOT}"
artifact_root="${CASF_ARTIFACT_ROOT:?set CASF_ARTIFACT_ROOT}"
output_root="${CASF_BENCHMARK_ROOT:?set CASF_BENCHMARK_ROOT}"
workload="${CASF_WORKLOAD:-${repo_root}/data/pilot/chembl34_v1/workload_primary_ceiling_v1.csv}"
target_indexes="${CASF_TARGET_INDEXES:-532,11,31}"
repetitions="${CASF_REPETITIONS:-3}"
warmup_target="${CASF_WARMUP_TARGET_INDEX:-532}"
prefix="${CASF_FINALIST_ID_PREFIX:-qwen-finalists-r3-v1}"
command="${environment_root}/qwen-vllm/bin/casf-inference"
manifest="${repo_root}/deployment/artifact_manifests/chembl34_inference_artifacts_v1.json"
lock="${repo_root}/envs/qwen-vllm/uv.lock"
sequential_config="${repo_root}/deployment/configs/qwen_vllm_candidate_v1.yaml"
double_buffer_config="${repo_root}/deployment/configs/qwen_vllm_double_buffer_v1.yaml"

mkdir -p "${output_root}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

run_candidate() {
  local mode="$1"
  local config="$2"
  local attempts="$3"
  "${command}" benchmark \
    --method qwen_1p7b_fsq \
    --config-id "${prefix}-${mode}-n${attempts}" \
    --generator-config "${config}" \
    --artifact-root "${artifact_root}" \
    --artifact-manifest "${manifest}" \
    --workload "${workload}" \
    --lock-file "${lock}" \
    --repo-root "${repo_root}" \
    --output "${output_root}" \
    --target-indexes "${target_indexes}" \
    --attempts "${attempts}" \
    --repetitions "${repetitions}" \
    --gpus-used 1 \
    --warmup-target-index "${warmup_target}"
}

run_candidate sequential "${sequential_config}" 192
run_candidate sequential "${sequential_config}" 750
run_candidate double-buffer "${double_buffer_config}" 192
run_candidate double-buffer "${double_buffer_config}" 750
