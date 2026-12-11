#!/bin/bash
#SBATCH --job-name=plinder-torsion-indep
#SBATCH --partition=research
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --gpus-per-node=0
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=/mnt/weka/mbedrosian/code/casf-benchmark/outputs/slurm_jobs/plinder_independent_torsion/%j.out
#SBATCH --error=/mnt/weka/mbedrosian/code/casf-benchmark/outputs/slurm_jobs/plinder_independent_torsion/%j.err

# Rebuild the PLINDER minimized torsion pool as a fresh sample from the same
# ETKDG geometry, then score it on the
# cleaned 22-molecule panel, and confirm CASF tables are unchanged.

set -euo pipefail

REPO_ROOT="${CASF_REPO_ROOT:-/mnt/weka/mbedrosian/code/casf-benchmark}"
cd "${REPO_ROOT}"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

mkdir -p outputs/slurm_jobs/plinder_independent_torsion

"${REPO_ROOT}/.venv/bin/python" scripts/compare_plinder_torsion_independence.py snapshot

"${REPO_ROOT}/.venv/bin/python" scripts/run_plinder_independent_torsion.py \
  --workers 22 \
  --seed 42 \
  --starts 1 \
  --per-start 1000 \
  --max-embed-attempts 12 \
  --pools minimized

"${REPO_ROOT}/.venv/bin/python" -m casf_benchmark.cli.analyze_plinder \
  --labels torsion_independent_minimized_druglike \
  --num-workers 32 \
  --molecule-workers 8 \
  --force

"${REPO_ROOT}/.venv/bin/python" scripts/compare_plinder_torsion_independence.py check
"${REPO_ROOT}/.venv/bin/python" scripts/compare_plinder_torsion_independence.py report
