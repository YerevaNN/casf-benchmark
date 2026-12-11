#!/bin/bash
#SBATCH --job-name=casf-stress-memory
#SBATCH --partition=research
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=20
#SBATCH --mem=192G
#SBATCH --time=01:00:00

set -euo pipefail

repo_root="${CASF_REPO_ROOT:?set CASF_REPO_ROOT}"
environment_root="${CASF_ENV_ROOT:?set CASF_ENV_ROOT}"
artifact_root="${CASF_ARTIFACT_ROOT:?set CASF_ARTIFACT_ROOT}"
output_root="${CASF_BENCHMARK_ROOT:?set CASF_BENCHMARK_ROOT}"
workload="${CASF_WORKLOAD:-${repo_root}/data/pilot/chembl34_v1/workload_stress_tiered_v1.csv}"
warmup_workload="${CASF_WARMUP_WORKLOAD:-${repo_root}/data/pilot/chembl34_v1/workload_primary_ceiling_v1.csv}"
target_indexes="${CASF_TARGET_INDEXES:-24,28}"
warmup_target="${CASF_WARMUP_TARGET_INDEX:-532}"
prefix="${CASF_STRESS_ID_PREFIX:-frozen-stress-v1}"
manifest="${repo_root}/deployment/artifact_manifests/chembl34_inference_artifacts_v1.json"
qwen_command="${environment_root}/qwen-vllm/bin/casf-inference"
loqi_command="${environment_root}/loqi/bin/casf-inference"
qwen_lock="${repo_root}/envs/qwen-vllm/uv.lock"
loqi_lock="${repo_root}/envs/loqi/uv.lock"
qwen_sequential="${repo_root}/deployment/configs/qwen_vllm_candidate_v1.yaml"
qwen_double_buffer="${repo_root}/deployment/configs/qwen_vllm_double_buffer_v1.yaml"
loqi_config="${repo_root}/deployment/configs/loqi_candidate_v1.yaml"

mkdir -p "${output_root}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

run_qwen() {
  local mode="$1"
  local config="$2"
  srun --exclusive --ntasks=1 --gpus-per-task=1 --cpus-per-task=8 \
    "${qwen_command}" benchmark --method qwen_1p7b_fsq \
    --config-id "${prefix}-qwen-${mode}" --generator-config "${config}" \
    --artifact-root "${artifact_root}" --artifact-manifest "${manifest}" \
    --workload "${workload}" --lock-file "${qwen_lock}" \
    --repo-root "${repo_root}" --output "${output_root}" \
    --target-indexes "${target_indexes}" --attempts 750 --repetitions 1 \
    --gpus-used 1 --warmup-workload "${warmup_workload}" \
    --warmup-target-index "${warmup_target}"
}

srun --exclusive --ntasks=1 --gpus-per-task=1 --cpus-per-task=8 \
  "${loqi_command}" benchmark --method loqi \
  --config-id "${prefix}-loqi-eager-fp32" --generator-config "${loqi_config}" \
  --artifact-root "${artifact_root}" --artifact-manifest "${manifest}" \
  --workload "${workload}" --lock-file "${loqi_lock}" \
  --repo-root "${repo_root}" --output "${output_root}" \
  --target-indexes "${target_indexes}" --attempts 250 --repetitions 1 \
  --gpus-used 1 --warmup-workload "${warmup_workload}" \
  --warmup-target-index "${warmup_target}" &
loqi_pid=$!

run_qwen sequential "${qwen_sequential}"
run_qwen double-buffer "${qwen_double_buffer}"
wait "${loqi_pid}"
