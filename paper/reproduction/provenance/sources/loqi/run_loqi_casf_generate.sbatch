#!/bin/bash -l
#SBATCH --job-name=loqi-casf-gen
#SBATCH --output=/mnt/weka/mbedrosian/codex_dir/loqi/logs/%A_%a_%x.out
#SBATCH --error=/mnt/weka/mbedrosian/codex_dir/loqi/logs/%A_%a_%x.err
#SBATCH --partition=students
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00

set -euo pipefail

LOQI_ROOT="/mnt/weka/mbedrosian/codex_dir/loqi"
source "${LOQI_ROOT}/codex/env.sh"
cd "${LOQI_ROOT}"

mkdir -p "${LOQI_ROOT}/logs"

CSV="${CHEMBL_MAP_CSV:?CHEMBL_MAP_CSV must be set}"
LIGAND_DIR="${LIGAND_DIR:?LIGAND_DIR must be set}"
OUTPUT_DIR="${OUTPUT_DIR:?OUTPUT_DIR must be set}"
ROWS_PER_TASK="${ROWS_PER_TASK:-1}"
BATCH_SIZE="${BATCH_SIZE:-512}"
FIXED_SET_SIZE="${FIXED_SET_SIZE:-1000}"
PB_WORKERS="${PB_WORKERS:-8}"
PB_ENERGY_THREADS="${PB_ENERGY_THREADS:-1}"

TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
MOLECULE_OFFSET_BASE="${MOLECULE_OFFSET_BASE:-0}"
OFFSET=$((MOLECULE_OFFSET_BASE + TASK_ID * ROWS_PER_TASK))

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

nvidia-smi

python "${LOQI_ROOT}/codex/loqi_casf_generate.py" \
  --chembl-map-csv "${CSV}" \
  --ligand-dir "${LIGAND_DIR}" \
  --output-dir "${OUTPUT_DIR}" \
  --molecule-offset "${OFFSET}" \
  --limit-molecules "${ROWS_PER_TASK}" \
  --fixed-set-size "${FIXED_SET_SIZE}" \
  --batch-size "${BATCH_SIZE}" \
  --posebusters-workers "${PB_WORKERS}" \
  --posebusters-energy-threads "${PB_ENERGY_THREADS}"

