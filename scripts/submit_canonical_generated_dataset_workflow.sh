#!/bin/bash

set -euo pipefail

if [[ $# -lt 2 || $# -gt 4 ]]; then
  echo "Usage: $0 DATASET_ROOT METHOD [VALIDATION_ROOT] [RELEASE_ROOT]" >&2
  exit 2
fi

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
DATASET_ROOT=$(realpath "$1")
METHOD=$2
PARENT_ROOT=$(dirname "${DATASET_ROOT}")
VALIDATION_ROOT=${3:-${PARENT_ROOT}/${METHOD}_structural_validation_v1}
RELEASE_ROOT=${4:-${PARENT_ROOT}/${METHOD}_paper_dataset_v1}

source "${REPO_ROOT}/.venv/bin/activate"

python -m casf_benchmark.validation.canonical_slurm_workflow submit \
  --repo-root "${REPO_ROOT}" \
  --dataset-root "${DATASET_ROOT}" \
  --validation-root "${VALIDATION_ROOT}" \
  --release-root "${RELEASE_ROOT}" \
  --method "${METHOD}" \
  --max-retries "${CASF_MAX_RETRIES:-2}" \
  --max-parallel "${CASF_MAX_PARALLEL:-20}"
