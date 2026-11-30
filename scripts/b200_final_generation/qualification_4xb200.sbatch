#!/bin/bash
#SBATCH --job-name=qwen-final-qualify
#SBATCH --account=firebird
#SBATCH --partition=gpu
#SBATCH --nodelist=b200-4c
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --gres=gpu:b200:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=512G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --chdir=/mnt/fs2/casf-chembl34
#SBATCH --output=/mnt/fs2/casf-chembl34/final-generation/logs/%x-%A_%a.out
#SBATCH --error=/mnt/fs2/casf-chembl34/final-generation/logs/%x-%A_%a.err
set -euo pipefail
repo_root="${CASF_REPO_ROOT:?set CASF_REPO_ROOT}"
campaign_root="${CASF_CAMPAIGN_ROOT:?set CASF_CAMPAIGN_ROOT}"
export CASF_QWEN_PYTHON=/mnt/fs2/casf-chembl34/node-runtime/b200-4c/envs/qwen-vllm/bin/python
export CASF_SOURCE_COMMIT="$(git -C "${repo_root}" rev-parse HEAD)"
source "${repo_root}/scripts/b200_final_generation/firebird_env.sh"
extra_args=()
if [[ "${CASF_PREFLIGHT_ONLY:-0}" == 1 ]]; then
  extra_args+=(--preflight-only)
fi
env -u SLURM_TRES_PER_TASK \
  srun --ntasks=4 --gpus-per-task=1 --gpu-bind=single:1 \
    --distribution=block:block --cpu-bind=cores --cpus-per-task=16 --kill-on-bad-exit=1 \
    "${repo_root}/scripts/b200_final_generation/worker_slot.sh" \
    --deployment "${campaign_root}/qwen_v22_4xb200_qualification.yaml" \
    --resolved-config /mnt/fs2/casf-chembl34/final-generation/runtime-v22/resolved-production.json \
    --campaign-root "${campaign_root}" --run-id "${CASF_RUN_ID:?set CASF_RUN_ID}" \
    --job-id "${SLURM_ARRAY_TASK_ID}" \
    --control-root /mnt/fs2/casf-chembl34/final-generation/control "${extra_args[@]}"
