#!/bin/bash
#SBATCH --job-name=casf-loqi-production-v6-4g-r4
#SBATCH --account=firebird
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --gres=gpu:b200:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=700G
#SBATCH --exclusive
#SBATCH --time=19:30:00
#SBATCH --signal=B:USR1@600
#SBATCH --chdir=/mnt/fs2/casf-chembl34
#SBATCH --output=/mnt/fs2/casf-chembl34/runs/%x-%j.out
#SBATCH --error=/mnt/fs2/casf-chembl34/runs/%x-%j.err

set -euo pipefail

recovery_driver="/mnt/fs2/casf-chembl34/operations/loqi-production-recovery-v1/inference_production_node.sh"
case "$(realpath -m "${recovery_driver}")" in
  /mnt/fs2/casf-chembl34/*) ;;
  *) echo "recovery driver must be inside /mnt/fs2/casf-chembl34" >&2; exit 2 ;;
esac
if [[ ! -x "${recovery_driver}" ]]; then
  echo "recovery driver is missing or not executable: ${recovery_driver}" >&2
  exit 2
fi
exec "${recovery_driver}"
