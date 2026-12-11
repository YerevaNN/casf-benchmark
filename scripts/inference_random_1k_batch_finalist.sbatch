#!/bin/bash
#SBATCH --job-name=casf-1k-batch-full
#SBATCH --partition=research
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=1-00:00:00
#SBATCH --array=0-1%2

set -euo pipefail

repo_root="${CASF_REPO_ROOT:?set CASF_REPO_ROOT}"
environment_root="${CASF_ENV_ROOT:?set CASF_ENV_ROOT}"
artifact_root="${CASF_ARTIFACT_ROOT:?set CASF_ARTIFACT_ROOT}"
benchmark_root="${CASF_BENCHMARK_ROOT:?set CASF_BENCHMARK_ROOT}"
output_root="${benchmark_root}/full"
selection="${benchmark_root}/selection/selected.json"
workload="${CASF_WORKLOAD:-${repo_root}/data/pilot/chembl34_parent_random_1k_v1/workload_parent_random_1k_ceiling_v1.csv}"
warmup_workload="${CASF_WARMUP_WORKLOAD:-${repo_root}/data/pilot/chembl34_v1/workload_primary_ceiling_v1.csv}"
prefix="${CASF_SWEEP_ID_PREFIX:-random-1k-batch-v1}"
method="${CASF_METHOD:?set CASF_METHOD to qwen_1p7b_fsq or loqi}"
warmup_target="${CASF_WARMUP_TARGET_INDEX:-532}"
task="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required}"
manifest="${repo_root}/deployment/artifact_manifests/chembl34_inference_artifacts_v1.json"

case "${task}" in
  0)
    half=first
    target_indexes="$(seq 0 499 | paste -sd, -)"
    ;;
  1)
    half=second
    target_indexes="$(seq 500 999 | paste -sd, -)"
    ;;
  *)
    echo "unsupported finalist task ${task}" >&2
    exit 2
    ;;
esac

if [[ "${method}" == qwen_1p7b_fsq ]]; then
  command="${environment_root}/qwen-vllm/bin/casf-inference"
  lock="${repo_root}/envs/qwen-vllm/uv.lock"
  generator_config="${repo_root}/deployment/configs/qwen_vllm_double_buffer_v1.yaml"
  attempts=750
  short_name=qwen
  mapfile -t overrides < <(jq -r '
    .selected.qwen_1p7b_fsq.config
    | ["active_sequences=" + (.active_sequences | tostring),
       "pipeline_chunk_size=" + (.pipeline_chunk_size | tostring),
       "fsq_batch_size=" + (.fsq_batch_size | tostring),
       "gpu_memory_utilization=" + (.gpu_memory_utilization | tostring)]
    | .[]' "${selection}")
elif [[ "${method}" == loqi ]]; then
  command="${environment_root}/loqi/bin/casf-inference"
  lock="${repo_root}/envs/loqi/uv.lock"
  generator_config="${repo_root}/deployment/configs/loqi_candidate_v1.yaml"
  attempts=250
  short_name=loqi
  mapfile -t overrides < <(jq -r '
    .selected.loqi.config
    | ["reference_batch_size=" + (.reference_batch_size | tostring),
       "precision=" + .precision]
    | .[]' "${selection}")
else
  echo "unsupported CASF_METHOD=${method}" >&2
  exit 2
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

override_args=()
for override in "${overrides[@]}"; do
  override_args+=(--set "${override}")
done

"${command}" benchmark \
  --method "${method}" \
  --config-id "${prefix}-${short_name}-selected-${half}-full" \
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
  "${override_args[@]}"
