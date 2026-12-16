#!/bin/bash -l
#SBATCH --job-name=nextmol-dmtl-casf
#SBATCH --partition=research
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --array=0-0
#SBATCH --output=/mnt/weka/mbedrosian/codex_dir/nextmol_dmt_l/logs/%x_%A_%a.out
#SBATCH --error=/mnt/weka/mbedrosian/codex_dir/nextmol_dmt_l/logs/%x_%A_%a.err

set -euo pipefail

PROJECT_ROOT=/mnt/weka/mbedrosian/codex_dir/nextmol_dmt_l
source "${PROJECT_ROOT}/codex/env.sh"

DATASET=${DATASET:-core}
ROWS_PER_TASK=${ROWS_PER_TASK:-1}
MOLECULE_OFFSET_BASE=${MOLECULE_OFFSET_BASE:-0}
OFFSET=$((MOLECULE_OFFSET_BASE + SLURM_ARRAY_TASK_ID * ROWS_PER_TASK))

case "${DATASET}" in
  core)
    CHEMBL_MAP_CSV=/mnt/weka/mbedrosian/data/casf16/casf16_core_chembl3d_exact_intersection.csv
    LIGAND_DIR=/mnt/weka/mbedrosian/data/casf16/CASF16/core_chembl3d_exact_intersection_ligands
    OUTPUT_DIR="${PROJECT_ROOT}/generations/casf16_core_nextmol_dmt_l_1k"
    ;;
  ref)
    CHEMBL_MAP_CSV=/mnt/weka/mbedrosian/data/casf16/casf16_ref_chembl3d_exact_intersection.csv
    LIGAND_DIR=/mnt/weka/mbedrosian/data/casf16/CASF16_REF/ref_chembl3d_exact_intersection_ligands
    OUTPUT_DIR="${PROJECT_ROOT}/generations/casf16_ref_nextmol_dmt_l_1k"
    ;;
  *)
    echo "Unknown DATASET=${DATASET}; expected core or ref" >&2
    exit 2
    ;;
esac

cd "${PROJECT_ROOT}/repo"
nvidia-smi

python "${PROJECT_ROOT}/codex/nextmol_dmt_l_casf_generate.py" \
  --chembl_map_csv "${CHEMBL_MAP_CSV}" \
  --ligand_dir "${LIGAND_DIR}" \
  --output_dir "${OUTPUT_DIR}" \
  --checkpoint "${PROJECT_ROOT}/checkpoints/drugs_dmt_l_e2999.ckpt" \
  --llm_model "${PROJECT_ROOT}/checkpoints/mollama" \
  --molecule_offset "${OFFSET}" \
  --limit_molecules 1 \
  --fixed_set_size 1000 \
  --infer_batch_size "${INFER_BATCH_SIZE:-1000}" \
  --sampling_steps "${SAMPLING_STEPS:-100}" \
  --posebusters_workers "${PB_WORKERS}" \
  --posebusters_energy_threads "${PB_ENERGY_THREADS}"
