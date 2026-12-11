#!/bin/bash
#SBATCH --job-name=casf-qwen-layouts
#SBATCH --partition=research
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=20
#SBATCH --mem=192G
#SBATCH --time=04:00:00

set -euo pipefail

repo_root="${CASF_REPO_ROOT:?set CASF_REPO_ROOT}"
environment_root="${CASF_ENV_ROOT:?set CASF_ENV_ROOT}"
artifact_root="${CASF_ARTIFACT_ROOT:?set CASF_ARTIFACT_ROOT}"
output_root="${CASF_BENCHMARK_ROOT:?set CASF_BENCHMARK_ROOT}"
workload="${CASF_WORKLOAD:-${repo_root}/data/pilot/chembl34_v1/workload_primary_ceiling_v1.csv}"
target_indexes="${CASF_TARGET_INDEXES:-11}"
attempts="${CASF_ATTEMPTS:-750}"
repetitions="${CASF_REPETITIONS:-1}"
warmup_target="${CASF_WARMUP_TARGET_INDEX:-532}"
prefix="${CASF_LAYOUT_ID_PREFIX:-qwen-layout-v1}"
command="${environment_root}/qwen-vllm/bin/casf-inference"
manifest="${repo_root}/deployment/artifact_manifests/chembl34_inference_artifacts_v1.json"
lock="${repo_root}/envs/qwen-vllm/uv.lock"
replicated_config="${repo_root}/deployment/configs/qwen_vllm_candidate_v1.yaml"
double_buffer_config="${repo_root}/deployment/configs/qwen_vllm_double_buffer_v1.yaml"
pinned_config="${repo_root}/deployment/configs/qwen_vllm_split_pinned_v1.yaml"
peer_config="${repo_root}/deployment/configs/qwen_vllm_split_peer_v1.yaml"

mkdir -p "${output_root}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
benchmark_args() {
  local config_id="$1"
  local config="$2"
  local gpus="$3"
  printf '%s\0' \
    benchmark --method qwen_1p7b_fsq --config-id "${config_id}" \
    --generator-config "${config}" --artifact-root "${artifact_root}" \
    --artifact-manifest "${manifest}" --workload "${workload}" \
    --lock-file "${lock}" --repo-root "${repo_root}" --output "${output_root}" \
    --target-indexes "${target_indexes}" --attempts "${attempts}" \
    --repetitions "${repetitions}" --gpus-used "${gpus}" \
    --warmup-target-index "${warmup_target}"
}

mapfile -d '' replica_0_args < <(benchmark_args "${prefix}-replica-0" "${replicated_config}" 1)
mapfile -d '' replica_1_args < <(benchmark_args "${prefix}-replica-1" "${replicated_config}" 1)
srun --exclusive --ntasks=1 --gpus-per-task=1 --cpus-per-task=8 \
  "${command}" "${replica_0_args[@]}" &
replica_0_pid=$!
srun --exclusive --ntasks=1 --gpus-per-task=1 --cpus-per-task=8 \
  "${command}" "${replica_1_args[@]}" &
replica_1_pid=$!
wait "${replica_0_pid}"
wait "${replica_1_pid}"

mapfile -d '' double_0_args < <(benchmark_args "${prefix}-double-0" "${double_buffer_config}" 1)
mapfile -d '' double_1_args < <(benchmark_args "${prefix}-double-1" "${double_buffer_config}" 1)
srun --exclusive --ntasks=1 --gpus-per-task=1 --cpus-per-task=8 \
  "${command}" "${double_0_args[@]}" &
double_0_pid=$!
srun --exclusive --ntasks=1 --gpus-per-task=1 --cpus-per-task=8 \
  "${command}" "${double_1_args[@]}" &
double_1_pid=$!
wait "${double_0_pid}"
wait "${double_1_pid}"

mapfile -d '' pinned_args < <(benchmark_args "${prefix}-split-pinned" "${pinned_config}" 2)
srun --exclusive --ntasks=1 --gpus-per-task=2 --cpus-per-task=16 \
  "${command}" "${pinned_args[@]}"
mapfile -d '' peer_args < <(benchmark_args "${prefix}-split-peer" "${peer_config}" 2)
srun --exclusive --ntasks=1 --gpus-per-task=2 --cpus-per-task=16 \
  "${command}" "${peer_args[@]}"

"${command}" compare-qwen-layouts \
  --replica-report "${output_root}/${prefix}-replica-0/benchmark.json" \
  --replica-report "${output_root}/${prefix}-replica-1/benchmark.json" \
  --double-buffer-report "${output_root}/${prefix}-double-0/benchmark.json" \
  --double-buffer-report "${output_root}/${prefix}-double-1/benchmark.json" \
  --split-report "${output_root}/${prefix}-split-pinned/benchmark.json" \
  --split-report "${output_root}/${prefix}-split-peer/benchmark.json" \
  --output "${output_root}/${prefix}-comparison.json"
