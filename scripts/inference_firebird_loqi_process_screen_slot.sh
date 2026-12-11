#!/bin/bash

set -euo pipefail

release_root="${CASF_RELEASE_ROOT:?set CASF_RELEASE_ROOT}"
source "${release_root}/launch/inference_firebird_shared_storage_env.sh"

repo_root="${CASF_REPO_ROOT:?set CASF_REPO_ROOT}"
environment_root="${CASF_ENV_ROOT:?set CASF_ENV_ROOT}"
experiment_root="${CASF_EXPERIMENT_ROOT:?set CASF_EXPERIMENT_ROOT}"
output_root="${CASF_EXPERIMENT_OUTPUT:?set CASF_EXPERIMENT_OUTPUT}"
workload="${CASF_WORKLOAD:?set CASF_WORKLOAD}"
plan="${CASF_EXPERIMENT_PLAN:?set CASF_EXPERIMENT_PLAN}"
slot="${SLURM_LOCALID:?SLURM_LOCALID is required}"

for path_and_label in \
  "${release_root}|CASF_RELEASE_ROOT" \
  "${repo_root}|CASF_REPO_ROOT" \
  "${environment_root}|CASF_ENV_ROOT" \
  "${experiment_root}|CASF_EXPERIMENT_ROOT" \
  "${output_root}|CASF_EXPERIMENT_OUTPUT" \
  "${workload}|CASF_WORKLOAD" \
  "${plan}|CASF_EXPERIMENT_PLAN"; do
  casf_require_project_path "${path_and_label%%|*}" "${path_and_label#*|}"
done

mkdir -p "${output_root}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

exec "${environment_root}/loqi/bin/python" \
  "${experiment_root}/launch/run_loqi_process_screen.py" \
  --plan "${plan}" \
  --slot "${slot}" \
  --command "${environment_root}/loqi/bin/casf-inference" \
  --repo-root "${repo_root}" \
  --artifact-root "${CASF_ARTIFACT_ROOT:?set CASF_ARTIFACT_ROOT}" \
  --artifact-manifest "${repo_root}/deployment/artifact_manifests/chembl34_inference_artifacts_v1.json" \
  --workload "${workload}" \
  --environment-lock "${repo_root}/envs/loqi/uv.lock" \
  --output-root "${output_root}"
