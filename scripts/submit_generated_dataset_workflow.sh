#!/bin/bash

set -euo pipefail

if [[ $# -lt 1 || $# -gt 3 ]]; then
  echo "Usage: $0 RUN_ROOT [VALIDATION_ROOT] [RELEASE_ROOT]" >&2
  exit 2
fi

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
RUN_ROOT=$(realpath "$1")
VALIDATION_ROOT=${2:-${RUN_ROOT}/structural_validation_v1}
RELEASE_ROOT=${3:-${RUN_ROOT}/paper_dataset_v1}

source "${REPO_ROOT}/.venv/bin/activate"

python -m casf_benchmark.validation.slurm_workflow submit \
  --repo-root "${REPO_ROOT}" \
  --run-root "${RUN_ROOT}" \
  --validation-root "${VALIDATION_ROOT}" \
  --release-root "${RELEASE_ROOT}" \
  --max-retries "${CASF_MAX_RETRIES:-2}" \
  --max-parallel "${CASF_MAX_PARALLEL:-32}"
