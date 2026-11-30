#!/bin/bash

set -euo pipefail

repo_root="$(realpath -m "${CASF_REPO_ROOT:?set CASF_REPO_ROOT}")"
project_root="$(realpath -m "${CASF_PROJECT_ROOT:-/mnt/fs2/casf-chembl34}")"
stage_root="$(realpath -m "${CASF_V22_STAGE_ROOT:-${project_root}/final-generation/runtime-v22}")"
runtime_base="$(realpath -m "${CASF_JOB_RUNTIME_ROOT:-${project_root}/job-runtime/${SLURM_JOB_ID:-manual}}")"
runtime_root="${runtime_base}"
if [[ -n "${SLURM_PROCID:-}" ]]; then
  runtime_root="${runtime_base}/task-${SLURM_PROCID}"
fi

[[ "$(findmnt -n -o TARGET --target /mnt/fs1)" == "/mnt/fs1" ]] || {
  echo "/mnt/fs1 is not mounted" >&2
  return 2 2>/dev/null || exit 2
}
[[ "$(findmnt -n -o TARGET --target /mnt/fs2)" == "/mnt/fs2" ]] || {
  echo "/mnt/fs2 is not mounted" >&2
  return 2 2>/dev/null || exit 2
}
case "${repo_root}" in "${project_root}"/*) ;; *) echo "repository must be under ${project_root}" >&2; exit 2 ;; esac
case "${stage_root}" in "${project_root}"/*) ;; *) echo "V22 stage must be under ${project_root}" >&2; exit 2 ;; esac

toolchain_root="${CASF_TOOLCHAIN_ROOT:-${project_root}/node-runtime/b200-4c/toolchain/ubuntu-noble-gcc13}"
cuda_root="${CASF_CUDA_TOOLCHAIN_ROOT:-${project_root}/node-runtime/b200-4c/toolchain/cuda-13.0.88/nvidia/cu13}"
[[ -x "${toolchain_root}/usr/bin/gcc-13" ]] || { echo "locked GCC 13 toolchain is missing" >&2; exit 2; }
[[ -x "${cuda_root}/bin/nvcc" ]] || { echo "locked CUDA 13 toolchain is missing" >&2; exit 2; }

cache_root="${CASF_LIBRARY_CACHE_ROOT:-${project_root}/experiments/qwen-paper-throughput-v1/cache}"
overlay_root="${CASF_FINAL_OVERLAY_ROOT:-${project_root}/final-generation/python-overlay}"
mkdir -p \
  "${runtime_root}/tmp" \
  "${runtime_root}/xdg-cache" \
  "${runtime_root}/xdg-config" \
  "${runtime_root}/xdg-data" \
  "${cache_root}/huggingface" \
  "${cache_root}/torch" \
  "${cache_root}/cuda" \
  "${cache_root}/flashinfer" \
  "${cache_root}/torch-extensions" \
  "${cache_root}/triton" \
  "${cache_root}/torchinductor" \
  "${cache_root}/vllm"

export CC="${toolchain_root}/usr/bin/gcc-13"
export CXX="${toolchain_root}/usr/bin/g++-13"
export CUDA_HOME="${cuda_root}"
export CUDA_PATH="${cuda_root}"
export PATH="${toolchain_root}/usr/bin:${cuda_root}/bin:${PATH}"
export LD_LIBRARY_PATH="${toolchain_root}/usr/lib/x86_64-linux-gnu:${cuda_root}/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export TMPDIR="${runtime_root}/tmp" TMP="${runtime_root}/tmp" TEMP="${runtime_root}/tmp"
export XDG_CACHE_HOME="${runtime_root}/xdg-cache"
export XDG_CONFIG_HOME="${runtime_root}/xdg-config"
export XDG_DATA_HOME="${runtime_root}/xdg-data"
export HF_HOME="${cache_root}/huggingface"
export TORCH_HOME="${cache_root}/torch"
export CUDA_CACHE_PATH="${cache_root}/cuda"
export FLASHINFER_WORKSPACE_BASE="${cache_root}/flashinfer"
export TORCH_EXTENSIONS_DIR="${cache_root}/torch-extensions"
export TRITON_CACHE_DIR="${cache_root}/triton"
export TORCHINDUCTOR_CACHE_DIR="${cache_root}/torchinductor"
export VLLM_CACHE_ROOT="${cache_root}/vllm"
export PYTHONPATH="${overlay_root}:${repo_root}/src:${stage_root}/v22:${CASF_MOLGEN_RUNTIME_PATH:-${project_root}/experiments/qwen-paper-throughput-v1/runtime}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_NVML_BASED_CUDA_CHECK=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
