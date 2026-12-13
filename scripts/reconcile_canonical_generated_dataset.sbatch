#!/bin/bash
#SBATCH --partition=research_cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00

set -euo pipefail

: "${CASF_REPO_ROOT:?}"
: "${CASF_DATASET_ROOT:?}"
: "${CASF_VALIDATION_ROOT:?}"
: "${CASF_STAGING_ROOT:?}"
: "${CASF_RELEASE_ROOT:?}"
: "${CASF_GENERATOR_METHOD:?}"
: "${CASF_VALIDATION_PROFILE:?}"
: "${CASF_STATISTICS_CONFIG:?}"
: "${CASF_WORKFLOW_ROUND:?}"
: "${CASF_MAX_RETRIES:?}"
: "${CASF_MAX_PARALLEL:?}"

source "${CASF_REPO_ROOT}/.venv/bin/activate"
cd "${CASF_REPO_ROOT}"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

python -m casf_benchmark.validation.canonical_slurm_workflow reconcile \
  --repo-root "${CASF_REPO_ROOT}" \
  --dataset-root "${CASF_DATASET_ROOT}" \
  --validation-root "${CASF_VALIDATION_ROOT}" \
  --staging-root "${CASF_STAGING_ROOT}" \
  --release-root "${CASF_RELEASE_ROOT}" \
  --method "${CASF_GENERATOR_METHOD}" \
  --profile "${CASF_VALIDATION_PROFILE}" \
  --statistics-config "${CASF_STATISTICS_CONFIG}" \
  --round "${CASF_WORKFLOW_ROUND}" \
  --max-retries "${CASF_MAX_RETRIES}" \
  --max-parallel "${CASF_MAX_PARALLEL}"
