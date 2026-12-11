#!/bin/bash
#SBATCH --partition=research_cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00

set -euo pipefail

: "${CASF_REPO_ROOT:?}"
: "${CASF_DATASET_ROOT:?}"
: "${CASF_VALIDATION_ROOT:?}"
: "${CASF_GENERATOR_METHOD:?}"
: "${CASF_VALIDATION_PROFILE:?}"
: "${SLURM_ARRAY_TASK_ID:?}"

source "${CASF_REPO_ROOT}/.venv/bin/activate"
cd "${CASF_REPO_ROOT}"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

EXTRA_ARGS=()
if [[ -n "${CASF_LIMIT_TARGETS:-}" ]]; then
  EXTRA_ARGS+=(--limit-targets "${CASF_LIMIT_TARGETS}")
fi

python -m casf_benchmark.validation.canonical_generated_dataset \
  --dataset-root "${CASF_DATASET_ROOT}" \
  --validation-root "${CASF_VALIDATION_ROOT}" \
  --method "${CASF_GENERATOR_METHOD}" \
  --profile "${CASF_VALIDATION_PROFILE}" \
  --shard-index "${SLURM_ARRAY_TASK_ID}" \
  --max-workers "${SLURM_CPUS_PER_TASK}" \
  --chunk-size "${CASF_CHUNK_SIZE:-8}" \
  --checkpoint-attempts "${CASF_CHECKPOINT_ATTEMPTS:-50000}" \
  "${EXTRA_ARGS[@]}"
