#!/bin/bash
set -euo pipefail
repo_root="${CASF_REPO_ROOT:?set CASF_REPO_ROOT}"
recovery_code="${CASF_RECOVERY_CODE_ROOT:?set CASF_RECOVERY_CODE_ROOT}"
source "${repo_root}/scripts/b200_final_generation/firebird_env.sh"
export PYTHONPATH="${recovery_code}:${repo_root}/scripts/b200_final_generation:${PYTHONPATH}"
exec "${CASF_QWEN_PYTHON:?set CASF_QWEN_PYTHON}" \
  "${recovery_code}/preemption_recovery.py" \
  --manifest "${CASF_RECOVERY_MANIFEST:?set CASF_RECOVERY_MANIFEST}" "$@"
