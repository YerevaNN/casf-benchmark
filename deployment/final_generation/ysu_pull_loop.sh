#!/bin/bash

set -euo pipefail

run_id="${1:?usage: ysu_pull_loop.sh RUN_ID}"
repo_root="$(realpath -m "${CASF_REPO_ROOT:?set CASF_REPO_ROOT to this checkout}")"
firebird_host="${CASF_FIREBIRD_HOST:?set CASF_FIREBIRD_HOST, for example user@host}"
identity_file="${CASF_FIREBIRD_IDENTITY:?set CASF_FIREBIRD_IDENTITY}"
destination="${CASF_OFFLOAD_DESTINATION:-/mnt/weka/mbedrosian/firebird-artifacts/casf-chembl34-final}"
python="${CASF_TRANSFER_PYTHON:-${repo_root}/.venv/bin/python}"
log_root="${destination}/${run_id}"
mkdir -p "${log_root}"

while [[ ! -e "${log_root}/STOP_PULL" ]]; do
  if PYTHONPATH="${repo_root}/src" "${python}" -m casf_benchmark.final_generation.transfer pull \
    --host "${firebird_host}" \
    --remote-spool /mnt/fs1/casf-chembl34/final-generation/spool \
    --remote-spool /mnt/fs2/casf-chembl34/final-generation/spool \
    --run-id "${run_id}" --destination-root "${destination}" \
    --parallel-transfers "${CASF_OFFLOAD_PARALLEL_TRANSFERS:-4}" \
    --minimum-destination-free-bytes "${CASF_OFFLOAD_MINIMUM_FREE_BYTES:-32000000000}" \
    --identity-file "${identity_file}" >>"${log_root}/pull.log" 2>&1; then
    sleep 60
  else
    sleep 120
  fi
done
