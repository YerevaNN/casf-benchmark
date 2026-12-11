#!/usr/bin/env bash
#SBATCH --job-name=cdp-atc-source
#SBATCH --partition=research_cpu
#SBATCH --array=0-7
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=/tmp/cdp-atc-source-%A_%a.out

set -euo pipefail

cd /mnt/weka/mbedrosian/code/casf-benchmark
. .venv/bin/activate

indices=(5 5 5 5 15 15 15 15)
methods=(qwen loqi rdkit_raw rdkit_minimized qwen loqi rdkit_raw rdkit_minimized)

python -m casf_benchmark.cli.cdpkit_atc48_exploration screen-source \
  --index "${indices[$SLURM_ARRAY_TASK_ID]}" \
  --method "${methods[$SLURM_ARRAY_TASK_ID]}"
