#!/bin/bash
#SBATCH --job-name=casf-firebird-production
#SBATCH --account=firebird
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --gres=gpu:b200:8
#SBATCH --cpus-per-task=16
#SBATCH --mem=1400G
#SBATCH --exclusive
#SBATCH --time=19:30:00
#SBATCH --signal=B:USR1@600
#SBATCH --chdir=/mnt/fs2/casf-chembl34
#SBATCH --output=/mnt/fs2/casf-chembl34/runs/%x-%j/slurm.out
#SBATCH --error=/mnt/fs2/casf-chembl34/runs/%x-%j/slurm.err

set -euo pipefail

repo_root="${CASF_REPO_ROOT:?set CASF_REPO_ROOT}"
case "$(realpath -m "${repo_root}")" in
  /mnt/fs2/casf-chembl34/*) ;;
  *) echo "CASF_REPO_ROOT must be inside /mnt/fs2/casf-chembl34" >&2; exit 2 ;;
esac
source "${repo_root}/scripts/inference_firebird_shared_storage_env.sh"
export CASF_GPU_COUNT="${CASF_GPU_COUNT:-8}"
export CASF_CPUS_PER_GPU="${CASF_CPUS_PER_GPU:-16}"
exec "${repo_root}/scripts/inference_production_node.sh"
