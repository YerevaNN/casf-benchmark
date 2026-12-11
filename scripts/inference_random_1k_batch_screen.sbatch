#!/bin/bash
#SBATCH --job-name=casf-1k-batch-screen
#SBATCH --partition=research
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --array=0-8%2

set -euo pipefail

repo_root="${CASF_REPO_ROOT:?set CASF_REPO_ROOT}"
environment_root="${CASF_ENV_ROOT:?set CASF_ENV_ROOT}"
artifact_root="${CASF_ARTIFACT_ROOT:?set CASF_ARTIFACT_ROOT}"
output_root="${CASF_BENCHMARK_ROOT:?set CASF_BENCHMARK_ROOT}/screen"
workload="${CASF_WORKLOAD:-${repo_root}/data/pilot/chembl34_parent_random_1k_v1/workload_parent_random_1k_ceiling_v1.csv}"
warmup_workload="${CASF_WARMUP_WORKLOAD:-${repo_root}/data/pilot/chembl34_v1/workload_primary_ceiling_v1.csv}"
prefix="${CASF_SWEEP_ID_PREFIX:-random-1k-batch-v1}"
warmup_target="${CASF_WARMUP_TARGET_INDEX:-532}"
target_indexes="${CASF_SCREEN_TARGET_INDEXES:-$(seq 0 10 990 | paste -sd, -)}"
task="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required}"

manifest="${repo_root}/deployment/artifact_manifests/chembl34_inference_artifacts_v1.json"
if [[ "$(($(wc -l < "${workload}") - 1))" -ne 1000 ]]; then
  echo "the random ceiling workload must contain exactly 1,000 targets" >&2
  exit 2
fi

case "${task}" in
  0)
    method=qwen_1p7b_fsq
    name=qwen-a256-c256-f128-u70
    overrides=(
      --set active_sequences=256 --set pipeline_chunk_size=256
      --set fsq_batch_size=128 --set gpu_memory_utilization=0.70
    )
    ;;
  1)
    method=qwen_1p7b_fsq
    name=qwen-a512-c512-f256-u70
    overrides=(
      --set active_sequences=512 --set pipeline_chunk_size=512
      --set fsq_batch_size=256 --set gpu_memory_utilization=0.70
    )
    ;;
  2)
    method=qwen_1p7b_fsq
    name=qwen-a768-c750-f512-u70
    overrides=(
      --set active_sequences=768 --set pipeline_chunk_size=750
      --set fsq_batch_size=512 --set gpu_memory_utilization=0.70
    )
    ;;
  3)
    method=qwen_1p7b_fsq
    name=qwen-a768-c750-f512-u82
    overrides=(
      --set active_sequences=768 --set pipeline_chunk_size=750
      --set fsq_batch_size=512 --set gpu_memory_utilization=0.82
    )
    ;;
  4)
    method=loqi
    name=loqi-ref512-fp32
    overrides=(--set reference_batch_size=512 --set precision=float32)
    ;;
  5)
    method=loqi
    name=loqi-ref1536-fp32
    overrides=(--set reference_batch_size=1536 --set precision=float32)
    ;;
  6)
    method=loqi
    name=loqi-ref2560-fp32
    overrides=(--set reference_batch_size=2560 --set precision=float32)
    ;;
  7)
    method=qwen_1p7b_fsq
    name=qwen-a768-c750-f512-u88
    overrides=(
      --set active_sequences=768 --set pipeline_chunk_size=750
      --set fsq_batch_size=512 --set gpu_memory_utilization=0.88
    )
    ;;
  8)
    method=qwen_1p7b_fsq
    name=qwen-a768-c750-f512-u90
    overrides=(
      --set active_sequences=768 --set pipeline_chunk_size=750
      --set fsq_batch_size=512 --set gpu_memory_utilization=0.90
    )
    ;;
  *)
    echo "unsupported screen task ${task}" >&2
    exit 2
    ;;
esac

if [[ "${method}" == qwen_1p7b_fsq ]]; then
  command="${environment_root}/qwen-vllm/bin/casf-inference"
  lock="${repo_root}/envs/qwen-vllm/uv.lock"
  generator_config="${repo_root}/deployment/configs/qwen_vllm_double_buffer_v1.yaml"
  attempts=750
else
  command="${environment_root}/loqi/bin/casf-inference"
  lock="${repo_root}/envs/loqi/uv.lock"
  generator_config="${repo_root}/deployment/configs/loqi_candidate_v1.yaml"
  attempts=250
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
  --method "${method}" \
  --config-id "${prefix}-${name}-screen" \
  --generator-config "${generator_config}" \
  --artifact-root "${artifact_root}" \
  --artifact-manifest "${manifest}" \
  --workload "${workload}" \
  --lock-file "${lock}" \
  --repo-root "${repo_root}" \
  --output "${output_root}" \
  --target-indexes "${target_indexes}" \
  --attempts "${attempts}" \
  --repetitions 1 \
  --gpus-used 1 \
  --warmup-workload "${warmup_workload}" \
  --warmup-target-index "${warmup_target}" \
  "${overrides[@]}"
