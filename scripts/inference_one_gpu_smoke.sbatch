#!/bin/bash
#SBATCH --job-name=casf-inference-smoke
#SBATCH --partition=research
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00

set -euo pipefail

repo_root="${CASF_REPO_ROOT:?set CASF_REPO_ROOT to the clean checkout}"
environment_root="${CASF_ENV_ROOT:?set CASF_ENV_ROOT to the uv environment parent}"
artifact_root="${CASF_ARTIFACT_ROOT:?set CASF_ARTIFACT_ROOT to the verified bundle}"
output_root="${CASF_OUTPUT_ROOT:?set CASF_OUTPUT_ROOT to a writable spool}"
method="${CASF_METHOD:?set CASF_METHOD to qwen_1p7b_fsq or loqi}"
run_id="${CASF_RUN_ID:-locked-smoke-${SLURM_JOB_ID}}"
target_index="${CASF_TARGET_INDEX:-0}"
attempts="${CASF_SMOKE_ATTEMPTS:-1}"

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
lock_file="${repo_root}/envs/${environment_name}/uv.lock"
artifact_manifest="${repo_root}/deployment/artifact_manifests/chembl34_inference_artifacts_v1.json"
workload="${repo_root}/data/pilot/chembl34_v1/workload_smoke_tiered_v1.csv"
mkdir -p "${output_root}"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

"${command}" preflight \
  --method "${method}" \
  --artifact-manifest "${artifact_manifest}" \
  --artifact-root "${artifact_root}" \
  --workload "${workload}" \
  --lock-file "${lock_file}" \
  --generator-config "${config}" \
  --target-index "${target_index}" \
  --spool "${output_root}"

"${command}" smoke-generation \
  --method "${method}" \
  --workload "${workload}" \
  --generator-config "${config}" \
  --artifact-root "${artifact_root}" \
  --output "${output_root}" \
  --run-id "${run_id}" \
  --target-index "${target_index}" \
  --attempts "${attempts}"
