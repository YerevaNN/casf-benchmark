#!/usr/bin/env bash
#SBATCH --job-name=cdp-atc-range
#SBATCH --partition=research_cpu
#SBATCH --array=0-55%16
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=02:00:00
#SBATCH --output=/tmp/cdp-atc-range-%A_%a.out

set -euo pipefail

cd /mnt/weka/mbedrosian/code/casf-benchmark
. .venv/bin/activate

indices=(5 5 5 15 15 15 15)
methods=(loqi rdkit_raw rdkit_minimized qwen loqi rdkit_raw rdkit_minimized)

block=$((SLURM_ARRAY_TASK_ID / 8))
chunk=$((SLURM_ARRAY_TASK_ID % 8))
index="${indices[$block]}"
method="${methods[$block]}"
if [[ "$index" -eq 5 ]]; then
  total=2337
else
  total=1116
fi
start=$((chunk * total / 8))
end=$(((chunk + 1) * total / 8))

python -m casf_benchmark.cli.cdpkit_atc48_exploration screen-source-range \
  --index "$index" \
  --method "$method" \
  --start "$start" \
  --end "$end"
