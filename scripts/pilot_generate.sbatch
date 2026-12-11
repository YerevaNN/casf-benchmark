#!/bin/bash -l
#SBATCH --job-name=chembl34-pilot
#SBATCH --partition=research
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=slurm-%x-%A_%a.out
#SBATCH --error=slurm-%x-%A_%a.err

# One array task is one shard. Re-running the same task skips completed shards.
set -euo pipefail

REPO_ROOT="${CASF_REPO_ROOT:?CASF_REPO_ROOT must point to the installed checkout}"
ENV_ROOT="${CASF_ENV_ROOT:?CASF_ENV_ROOT must contain the frozen uv environments}"
export CASF_ARTIFACT_ROOT="${CASF_ARTIFACT_ROOT:?CASF_ARTIFACT_ROOT is required}"
METHOD="${METHOD:?METHOD must be qwen_1p7b_fsq or loqi}"
WORKLOAD="${WORKLOAD:-}"
MANIFEST="${MANIFEST:-}"
if [[ -z "${WORKLOAD}" && -z "${MANIFEST}" ]]; then
  WORKLOAD="${REPO_ROOT}/data/pilot/chembl34_v1/workload_primary_ceiling_v1.csv"
elif [[ -n "${WORKLOAD}" && -n "${MANIFEST}" ]]; then
  echo "Set only WORKLOAD or legacy MANIFEST, not both" >&2
  exit 2
fi
DATA_ROOT="${CASF_OUTPUT_ROOT:-${DATA_ROOT:-}}"
if [[ -z "${DATA_ROOT}" ]]; then
  echo "CASF_OUTPUT_ROOT or DATA_ROOT is required" >&2
  exit 2
fi
RUN_ID="${RUN_ID:-pilot-v1}"
N_ATTEMPTS="${N_ATTEMPTS:-}"
MOLECULES_PER_SHARD="${MOLECULES_PER_SHARD:-50}"
ATTEMPTS_PER_SHARD="${ATTEMPTS_PER_SHARD:-}"
SHARD_INDEX="${SHARD_INDEX:-${SLURM_ARRAY_TASK_ID:-}}"

if [[ "${METHOD}" == "loqi" ]]; then
  ENV_NAME="${CASF_ENV_NAME:-loqi}"
  CONFIG="${CONFIG:-${REPO_ROOT}/src/casf_benchmark/config/pilot_loqi.yaml}"
else
  ENV_NAME="${CASF_ENV_NAME:-qwen-hf}"
  CONFIG="${CONFIG:-${REPO_ROOT}/src/casf_benchmark/config/pilot_qwen_1p7b_fsq.yaml}"
fi
PYTHON_BIN="${PYTHON_BIN:-${ENV_ROOT}/${ENV_NAME}/bin/python}"
if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Frozen environment Python is missing: ${PYTHON_BIN}" >&2
  exit 2
fi

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

cd "${REPO_ROOT}"
ARGS=(
  scripts/pilot_generate.py
  --method "${METHOD}"
  --data-root "${DATA_ROOT}"
  --config "${CONFIG}"
  --run-id "${RUN_ID}"
  --molecules-per-shard "${MOLECULES_PER_SHARD}"
)
if [[ -n "${WORKLOAD}" ]]; then
  ARGS+=(--workload "${WORKLOAD}")
else
  ARGS+=(--manifest "${MANIFEST}")
fi
if [[ -n "${N_ATTEMPTS}" ]]; then
  ARGS+=(--n-attempts "${N_ATTEMPTS}")
fi
if [[ -n "${ATTEMPTS_PER_SHARD}" ]]; then
  ARGS+=(--attempts-per-shard "${ATTEMPTS_PER_SHARD}")
fi
if [[ -n "${SHARD_INDEX}" ]]; then
  ARGS+=(--shard-index "${SHARD_INDEX}")
fi
if [[ -n "${BATCH_SIZE:-}" ]]; then
  ARGS+=(--batch-size "${BATCH_SIZE}")
fi
if [[ -n "${REFERENCE_BATCH_SIZE:-}" ]]; then
  ARGS+=(--reference-batch-size "${REFERENCE_BATCH_SIZE}")
fi
if [[ -n "${LIMIT_MOLECULES:-}" ]]; then
  ARGS+=(--limit-molecules "${LIMIT_MOLECULES}")
fi
"${PYTHON_BIN}" "${ARGS[@]}"
