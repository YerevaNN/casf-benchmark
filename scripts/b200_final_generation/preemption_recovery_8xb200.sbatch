#!/bin/bash
#SBATCH --job-name=chembl34-qwen-recover65
#SBATCH --account=firebird
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --gres=gpu:b200:8
#SBATCH --cpus-per-task=16
#SBATCH --mem=1400G
#SBATCH --exclusive
#SBATCH --time=04:00:00
#SBATCH --no-requeue
#SBATCH --chdir=/mnt/fs2/casf-chembl34
#SBATCH --output=/mnt/fs2/casf-chembl34/final-generation/logs/%x-%A_%a.out
#SBATCH --error=/mnt/fs2/casf-chembl34/final-generation/logs/%x-%A_%a.err
set -euo pipefail
repo_root="${CASF_REPO_ROOT:?set CASF_REPO_ROOT}"
recovery_code="${CASF_RECOVERY_CODE_ROOT:?set CASF_RECOVERY_CODE_ROOT}"
source "${repo_root}/scripts/b200_final_generation/firebird_env.sh"
export PYTHONPATH="${recovery_code}:${repo_root}/scripts/b200_final_generation:${PYTHONPATH}"
export CASF_SOURCE_COMMIT="$(git -C "${repo_root}" rev-parse HEAD)"
slot="${recovery_code}/preemption_recovery_slot.sh"
step=(srun --ntasks=8 --gpus-per-task=1 --gpu-bind=single:1 --distribution=block:block
      --cpu-bind=cores --cpus-per-task=16 --kill-on-bad-exit=1 bash "${slot}")
unset SLURM_TRES_PER_TASK
mkdir -p "${CASF_RECOVERY_QUALIFICATION_ROOT:?set CASF_RECOVERY_QUALIFICATION_ROOT}/logs"
for mode in native fixed; do
  srun --output="${CASF_RECOVERY_QUALIFICATION_ROOT}/logs/${mode}-%j-%t.out" \
    --error="${CASF_RECOVERY_QUALIFICATION_ROOT}/logs/${mode}-%j-%t.err" \
    --ntasks=8 --gpus-per-task=1 --gpu-bind=single:1 --distribution=block:block \
    --cpu-bind=cores --cpus-per-task=16 --kill-on-bad-exit=1 \
    bash "${slot}" qualify --mode "${mode}"
done
"${CASF_QWEN_PYTHON}" "${recovery_code}/preemption_recovery.py" \
  --manifest "${CASF_RECOVERY_MANIFEST}" compare
"${step[@]}" resume -- \
  --deployment "${repo_root}/deployment/final_generation/qwen_v22_8xb200.yaml" \
  --resolved-config /mnt/fs2/casf-chembl34/final-generation/runtime-v22/resolved-production.json \
  --campaign-root /mnt/fs2/casf-chembl34/final-generation/campaign \
  --run-id chembl34-qwen-v22-v4-final --job-id 65 \
  --control-root /mnt/fs2/casf-chembl34/final-generation/control
