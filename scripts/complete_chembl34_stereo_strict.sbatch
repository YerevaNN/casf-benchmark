#!/bin/bash
#SBATCH --job-name=chembl34-encodable-stereo-v4
#SBATCH --partition=research_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=cpuonly:32
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --chdir=/mnt/weka/mbedrosian/code/casf-benchmark-chembl34-pilot
#SBATCH --output=/mnt/weka/mbedrosian/data/chembl_34/stereo_completion_operations/strict-%j.out
#SBATCH --error=/mnt/weka/mbedrosian/data/chembl_34/stereo_completion_operations/strict-%j.err

set -euo pipefail
operations=/mnt/weka/mbedrosian/data/chembl_34/stereo_completion_operations
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export TMPDIR="${operations}/tmp-${SLURM_JOB_ID}"
mkdir -p "${TMPDIR}"
test -w "${TMPDIR}"
export PYTHONPATH="${CASF_STEREO_SOURCE_ROOT:?set frozen source root}/src:/mnt/weka/mbedrosian/code/casf-benchmark-chembl34-pilot/.venv/lib/python3.13/site-packages"
python_bin=/mnt/weka/mbedrosian/data/enveda-casmi-2026/CASMI_Experiment_028/uvpython/cpython-3.13.12-linux-x86_64-gnu/bin/python3.13
test -x "${python_bin}"
"${python_bin}" -c 'import sys, sqlite3; from rdkit import rdBase; print(f"Python={sys.version} SQLite={sqlite3.sqlite_version} RDKit={rdBase.rdkitVersion}", flush=True)'
extra_arguments=()
if [[ -n "${CASF_STEREO_PREFLIGHT_REPORT:-}" ]]; then
  extra_arguments+=(--preflight-report "${CASF_STEREO_PREFLIGHT_REPORT}")
fi
exec "${python_bin}" \
  -m casf_benchmark.cli.complete_chembl34_stereo_strict \
  --source-index-dir /mnt/weka/mbedrosian/data/chembl_34/generation_index_v1 \
  --output-dir /mnt/weka/mbedrosian/data/chembl_34/generation_index_v4_explicit_encodable_stereo \
  --workers "${SLURM_CPUS_PER_TASK}" "${extra_arguments[@]}"
