#!/bin/bash

set -euo pipefail

release_root="${CASF_RELEASE_ROOT:?set CASF_RELEASE_ROOT}"
source "${release_root}/launch/inference_firebird_shared_storage_env.sh"

repo_root="${CASF_REPO_ROOT:?set CASF_REPO_ROOT}"
environment_root="${CASF_ENV_ROOT:?set CASF_ENV_ROOT}"
experiment_root="${CASF_EXPERIMENT_ROOT:?set CASF_EXPERIMENT_ROOT}"
output_root="${CASF_EXPERIMENT_OUTPUT:?set CASF_EXPERIMENT_OUTPUT}"
workload="${CASF_WORKLOAD:?set CASF_WORKLOAD}"
slot="${SLURM_LOCALID:?SLURM_LOCALID is required}"

for path_and_label in \
  "${release_root}|CASF_RELEASE_ROOT" \
  "${repo_root}|CASF_REPO_ROOT" \
  "${environment_root}|CASF_ENV_ROOT" \
  "${experiment_root}|CASF_EXPERIMENT_ROOT" \
  "${output_root}|CASF_EXPERIMENT_OUTPUT" \
  "${workload}|CASF_WORKLOAD"; do
  casf_require_project_path "${path_and_label%%|*}" "${path_and_label#*|}"
done

case "${slot}" in
  0)
    config="firebird_loqi_opt_compile_recompile64_v1.yaml"
    target=0
    attempts=200
    label="default-atoms50-batch200"
    ;;
  1)
    config="firebird_loqi_opt_compile_recompile64_max_autotune_v1.yaml"
    target=0
    attempts=200
    label="max-autotune-atoms50-batch200"
    ;;
  2)
    config="firebird_loqi_opt_compile_recompile64_v1.yaml"
    target=14
    attempts=140
    label="default-atoms135-batch140"
    ;;
  3)
    config="firebird_loqi_opt_compile_recompile64_max_autotune_v1.yaml"
    target=14
    attempts=140
    label="max-autotune-atoms135-batch140"
    ;;
  *)
    echo "unsupported autotune profile slot: ${slot}" >&2
    exit 2
    ;;
esac

cache_root="${output_root}/cache/slot-${slot}"
mkdir -p "${cache_root}/triton" "${cache_root}/torchinductor" "${cache_root}/cuda"
export TRITON_CACHE_DIR="${cache_root}/triton"
export TORCHINDUCTOR_CACHE_DIR="${cache_root}/torchinductor"
export CUDA_CACHE_PATH="${cache_root}/cuda"
export PYTHONPATH="${repo_root}/src${PYTHONPATH:+:${PYTHONPATH}}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

exec "${environment_root}/loqi/bin/python" \
  "${experiment_root}/launch/profile_loqi_operator_mix.py" \
  --generator-config "${experiment_root}/configs/${config}" \
  --workload "${workload}" \
  --target-index "${target}" \
  --attempts "${attempts}" \
  --preprofile-repetitions 1 \
  --output "${output_root}/${label}.json"
