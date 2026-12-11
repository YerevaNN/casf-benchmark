#!/bin/bash
#SBATCH --job-name=casf-loqi-bf16-diag
#SBATCH --account=firebird
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --signal=B:USR1@300
#SBATCH --chdir=/mnt/fs2/casf-chembl34
#SBATCH --output=/mnt/fs2/casf-chembl34/experiments/slurm/%x-%j.out
#SBATCH --error=/mnt/fs2/casf-chembl34/experiments/slurm/%x-%j.err

set -euo pipefail

release_root="${CASF_RELEASE_ROOT:?set CASF_RELEASE_ROOT}"
source "${release_root}/launch/inference_firebird_shared_storage_env.sh"
source "${CASF_REPO_ROOT:?set CASF_REPO_ROOT}/scripts/inference_firebird_toolchain_env.sh"
available_bytes="$(df --output=avail -B1 /mnt/fs2 | tail -1 | tr -d ' ')"
if (( available_bytes < 30 * 1024 * 1024 * 1024 )); then
  echo "/mnt/fs2 has less than 30 GiB available; refusing to start BF16 diagnostic" >&2
  exit 2
fi

experiment_root="${CASF_EXPERIMENT_ROOT:?set CASF_EXPERIMENT_ROOT}"
output_root="${experiment_root}/runs/job-${SLURM_JOB_ID}"
casf_require_project_path "${experiment_root}" CASF_EXPERIMENT_ROOT
mkdir -p "${output_root}"
export PYTHONPATH="${CASF_REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

telemetry_pid=""
cleanup() {
  if [[ -n "${telemetry_pid}" ]]; then
    kill -TERM "${telemetry_pid}" 2>/dev/null || true
    wait "${telemetry_pid}" 2>/dev/null || true
  fi
}
trap cleanup EXIT
nvidia-smi \
  --query-gpu=timestamp,index,uuid,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw \
  --format=csv,noheader,nounits --loop=5 > "${output_root}/gpu-telemetry.csv" &
telemetry_pid=$!

env -u SLURM_TRES_PER_TASK \
  srun --ntasks=1 --gpus-per-task=1 --gpu-bind=single:1 --cpu-bind=cores \
  "${CASF_ENV_ROOT:?set CASF_ENV_ROOT}/loqi/bin/python" \
  "${experiment_root}/launch/run_loqi_precision_diagnostic.py" \
  --plan "${CASF_EXPERIMENT_PLAN:?set CASF_EXPERIMENT_PLAN}" \
  --slot 0 \
  --command "${CASF_ENV_ROOT}/loqi/bin/casf-inference" \
  --repo-root "${CASF_REPO_ROOT}" \
  --artifact-root "${CASF_ARTIFACT_ROOT:?set CASF_ARTIFACT_ROOT}" \
  --artifact-manifest "${CASF_REPO_ROOT}/deployment/artifact_manifests/chembl34_inference_artifacts_v1.json" \
  --workload "${CASF_WORKLOAD:?set CASF_WORKLOAD}" \
  --environment-lock "${CASF_REPO_ROOT}/envs/loqi/uv.lock" \
  --output-root "${output_root}"
