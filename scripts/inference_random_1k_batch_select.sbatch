#!/bin/bash
#SBATCH --job-name=casf-1k-batch-select
#SBATCH --partition=research
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00

set -euo pipefail

repo_root="${CASF_REPO_ROOT:?set CASF_REPO_ROOT}"
benchmark_root="${CASF_BENCHMARK_ROOT:?set CASF_BENCHMARK_ROOT}"
prefix="${CASF_SWEEP_ID_PREFIX:-random-1k-batch-v1}"
loqi_required_precision="${CASF_LOQI_REQUIRED_PRECISION:-float32}"

"${repo_root}/scripts/select_random_1k_batch_sweep.py" \
  --screen-root "${benchmark_root}/screen" \
  --prefix "${prefix}" \
  --loqi-required-precision "${loqi_required_precision}" \
  --output "${benchmark_root}/selection/selected.json"
