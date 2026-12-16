#!/bin/bash
#SBATCH --partition=research_cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=03:30:00
set -e
source .venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$1/code"
output=$1
module=$2
shift 2
exec python -u -m "casf_benchmark.validation.$module" --output "$output" "$@"
