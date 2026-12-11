#!/bin/bash
#SBATCH --partition=research_cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00

set -euo pipefail

: "${CASF_REPO_ROOT:?}"
: "${CASF_RUN_ROOT:?}"
: "${CASF_VALIDATION_ROOT:?}"
: "${CASF_STAGING_ROOT:?}"
: "${CASF_VALIDATION_PROFILE:?}"
: "${SLURM_ARRAY_TASK_ID:?}"

SHARD_INDEX=$((SLURM_ARRAY_TASK_ID + ${CASF_SHARD_INDEX_OFFSET:-0}))

source "${CASF_REPO_ROOT}/.venv/bin/activate"
cd "${CASF_REPO_ROOT}"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

python -m casf_benchmark.validation.generated_conformers \
  --run-root "${CASF_RUN_ROOT}" \
  --validation-root "${CASF_VALIDATION_ROOT}" \
  --profile "${CASF_VALIDATION_PROFILE}" \
  --shard-index "${SHARD_INDEX}" \
  --max-workers "${SLURM_CPUS_PER_TASK}" \
  --chunk-size 8

python -m casf_benchmark.validation.normalize_generated_dataset \
  --run-root "${CASF_RUN_ROOT}" \
  --staging-root "${CASF_STAGING_ROOT}" \
  --shard-index "${SHARD_INDEX}"
