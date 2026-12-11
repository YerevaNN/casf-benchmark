#!/bin/bash

set -euo pipefail

repo_root="$(realpath -m "${CASF_REPO_ROOT:?set CASF_REPO_ROOT}")"
source "${repo_root}/scripts/b200_final_generation/firebird_env.sh"
exec "${CASF_QWEN_PYTHON:?set CASF_QWEN_PYTHON}" \
  "${repo_root}/scripts/b200_final_generation/worker.py" "$@"
