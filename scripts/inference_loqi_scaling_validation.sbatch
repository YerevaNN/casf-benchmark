#!/bin/bash
#SBATCH --job-name=casf-loqi-scaling
#SBATCH --partition=research
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=20
#SBATCH --mem=192G
#SBATCH --time=03:00:00

set -euo pipefail

repo_root="${CASF_REPO_ROOT:?set CASF_REPO_ROOT}"
environment_root="${CASF_ENV_ROOT:?set CASF_ENV_ROOT}"
artifact_root="${CASF_ARTIFACT_ROOT:?set CASF_ARTIFACT_ROOT}"
output_root="${CASF_BENCHMARK_ROOT:?set CASF_BENCHMARK_ROOT}"
workload="${CASF_WORKLOAD:-${repo_root}/data/pilot/chembl34_v1/workload_primary_ceiling_v1.csv}"
target_indexes="${CASF_TARGET_INDEXES:-532,11,31}"
attempts="${CASF_ATTEMPTS:-250}"
repetitions="${CASF_REPETITIONS:-3}"
warmup_target="${CASF_WARMUP_TARGET_INDEX:-532}"
prefix="${CASF_SCALING_ID_PREFIX:-loqi-scaling-r3-v1}"
minimum_efficiency="${CASF_MINIMUM_SCALING_EFFICIENCY:-0.90}"
command="${environment_root}/loqi/bin/casf-inference"
manifest="${repo_root}/deployment/artifact_manifests/chembl34_inference_artifacts_v1.json"
lock="${repo_root}/envs/loqi/uv.lock"
config="${repo_root}/deployment/configs/loqi_candidate_v1.yaml"

mkdir -p "${output_root}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
benchmark_args() {
  local config_id="$1"
  printf '%s\0' \
    benchmark --method loqi --config-id "${config_id}" \
    --generator-config "${config}" --artifact-root "${artifact_root}" \
    --artifact-manifest "${manifest}" --workload "${workload}" \
    --lock-file "${lock}" --repo-root "${repo_root}" --output "${output_root}" \
    --target-indexes "${target_indexes}" --attempts "${attempts}" \
    --repetitions "${repetitions}" --gpus-used 1 \
    --warmup-target-index "${warmup_target}"
}

mapfile -d '' standalone_args < <(benchmark_args "${prefix}-standalone")
srun --exclusive --ntasks=1 --gpus-per-task=1 --cpus-per-task=16 \
  "${command}" "${standalone_args[@]}"

mapfile -d '' replica_0_args < <(benchmark_args "${prefix}-replica-0")
mapfile -d '' replica_1_args < <(benchmark_args "${prefix}-replica-1")
srun --exclusive --ntasks=1 --gpus-per-task=1 --cpus-per-task=8 \
  "${command}" "${replica_0_args[@]}" &
replica_0_pid=$!
srun --exclusive --ntasks=1 --gpus-per-task=1 --cpus-per-task=8 \
  "${command}" "${replica_1_args[@]}" &
replica_1_pid=$!
wait "${replica_0_pid}"
wait "${replica_1_pid}"

"${command}" compare-loqi-scaling \
  --standalone-report "${output_root}/${prefix}-standalone/benchmark.json" \
  --replica-report "${output_root}/${prefix}-replica-0/benchmark.json" \
  --replica-report "${output_root}/${prefix}-replica-1/benchmark.json" \
  --minimum-efficiency "${minimum_efficiency}" \
  --output "${output_root}/${prefix}-comparison.json"
