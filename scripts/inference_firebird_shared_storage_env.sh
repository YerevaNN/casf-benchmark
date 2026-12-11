#!/bin/bash

# Firebird policy: every project read/write path is on shared storage. This file
# changes only the current process environment; it never changes account homes.
casf_project_root="$(realpath -m "${CASF_PROJECT_ROOT:-/mnt/fs2/casf-chembl34}")"
if [[ "${casf_project_root}" != "/mnt/fs2/casf-chembl34" ]]; then
  echo "CASF_PROJECT_ROOT must be /mnt/fs2/casf-chembl34 on Firebird: ${casf_project_root}" >&2
  return 2 2>/dev/null || exit 2
fi
if [[ ! -d "${casf_project_root}" ]] || \
   [[ ! -r "${casf_project_root}" ]] || \
   [[ ! -w "${casf_project_root}" ]] || \
   [[ ! -x "${casf_project_root}" ]]; then
  echo "shared CASF project storage is unavailable or unwritable: ${casf_project_root}" >&2
  return 2 2>/dev/null || exit 2
fi
casf_mount_target="$(findmnt -n -o TARGET --target "${casf_project_root}" 2>/dev/null || true)"
if [[ "${casf_mount_target}" != "/mnt/fs2" ]]; then
  echo "CASF project root is not backed by /mnt/fs2: root=${casf_project_root} mount=${casf_mount_target}" >&2
  return 2 2>/dev/null || exit 2
fi

casf_require_project_path() {
  local path="$1"
  local label="$2"
  local normalized
  normalized="$(realpath -m "${path}")"
  case "${normalized}" in
    "${casf_project_root}"|"${casf_project_root}"/*) ;;
    *)
      echo "${label} must remain inside ${casf_project_root}: ${normalized}" >&2
      return 2
      ;;
  esac
}

casf_verify_writable_directory() {
  local path="$1"
  local label="$2"
  local probe
  casf_require_project_path "${path}" "${label}"
  mkdir -p "${path}"
  if [[ ! -r "${path}" ]] || [[ ! -w "${path}" ]] || [[ ! -x "${path}" ]]; then
    echo "${label} is not readable, writable, and searchable: ${path}" >&2
    return 2
  fi
  probe="$(mktemp "${path}/.casf-write-probe.XXXXXX")"
  rm -f "${probe}"
}

expected_install_root="${casf_project_root}/node-runtime/b200-4c"
install_root="$(realpath -m "${CASF_INSTALL_ROOT:-${expected_install_root}}")"
if [[ "${install_root}" != "${expected_install_root}" ]]; then
  echo "CASF_INSTALL_ROOT must be ${expected_install_root} on Firebird: ${install_root}" >&2
  return 2 2>/dev/null || exit 2
fi
casf_verify_writable_directory "${install_root}" CASF_INSTALL_ROOT || {
  return 2 2>/dev/null || exit 2
}

job_runtime_base="$(realpath -m "${CASF_JOB_RUNTIME_ROOT:-${casf_project_root}/job-runtime/${SLURM_JOB_ID:-manual}}")"
job_runtime_root="${job_runtime_base}"
if [[ -n "${SLURM_PROCID:-}" ]]; then
  job_runtime_root="${job_runtime_base}/task-${SLURM_PROCID}"
fi
library_cache_root="$(realpath -m "${CASF_LIBRARY_CACHE_ROOT:-${install_root}/runtime-cache}")"
casf_verify_writable_directory "${job_runtime_root}" CASF_JOB_RUNTIME_ROOT || {
  return 2 2>/dev/null || exit 2
}
casf_verify_writable_directory "${library_cache_root}" CASF_LIBRARY_CACHE_ROOT || {
  return 2 2>/dev/null || exit 2
}

umask 0002
for path in \
  "${job_runtime_root}/home" \
  "${job_runtime_root}/tmp" \
  "${job_runtime_root}/xdg-cache" \
  "${job_runtime_root}/xdg-config" \
  "${job_runtime_root}/xdg-data" \
  "${library_cache_root}/huggingface" \
  "${library_cache_root}/torch" \
  "${library_cache_root}/cuda" \
  "${library_cache_root}/numba" \
  "${library_cache_root}/matplotlib" \
  "${library_cache_root}/pip" \
  "${library_cache_root}/triton" \
  "${library_cache_root}/torchinductor" \
  "${library_cache_root}/flashinfer" \
  "${library_cache_root}/vllm"; do
  casf_verify_writable_directory "${path}" runtime-cache || {
    return 2 2>/dev/null || exit 2
  }
done

export CASF_PROJECT_ROOT="${casf_project_root}"
export CASF_INSTALL_ROOT="${install_root}"
export CASF_ACTIVE_JOB_RUNTIME_ROOT="${job_runtime_root}"
export CASF_LIBRARY_CACHE_ROOT="${library_cache_root}"
export HOME="${job_runtime_root}/home"
export TMPDIR="${job_runtime_root}/tmp"
export TMP="${TMPDIR}"
export TEMP="${TMPDIR}"
export XDG_CACHE_HOME="${job_runtime_root}/xdg-cache"
export XDG_CONFIG_HOME="${job_runtime_root}/xdg-config"
export XDG_DATA_HOME="${job_runtime_root}/xdg-data"
export HF_HOME="${library_cache_root}/huggingface"
export HUGGINGFACE_HUB_CACHE="${HF_HOME}/hub"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"
export TORCH_HOME="${library_cache_root}/torch"
export CUDA_CACHE_PATH="${library_cache_root}/cuda"
export NUMBA_CACHE_DIR="${library_cache_root}/numba"
export MPLCONFIGDIR="${library_cache_root}/matplotlib"
export PIP_CACHE_DIR="${library_cache_root}/pip"
export TRITON_CACHE_DIR="${library_cache_root}/triton"
export TORCHINDUCTOR_CACHE_DIR="${library_cache_root}/torchinductor"
export FLASHINFER_WORKSPACE_BASE="${library_cache_root}/flashinfer"
export VLLM_CACHE_ROOT="${library_cache_root}/vllm"

cd "${casf_project_root}"
