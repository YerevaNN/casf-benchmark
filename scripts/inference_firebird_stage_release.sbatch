#!/bin/bash
#SBATCH --job-name=casf-firebird-stage
#SBATCH --account=firebird
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:b200:8
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G
#SBATCH --exclusive
#SBATCH --time=04:00:00
#SBATCH --chdir=/mnt/fs2/casf-chembl34
#SBATCH --output=/mnt/fs2/casf-chembl34/tuning/%x-%j.out
#SBATCH --error=/mnt/fs2/casf-chembl34/tuning/%x-%j.err

set -euo pipefail

release="${CASF_RELEASE_ROOT:-/mnt/fs2/casf-chembl34/releases/firebird_b200_v1}"
case "$(realpath -m "${release}")" in
  /mnt/fs2/casf-chembl34/releases/*) ;;
  *) echo "CASF_RELEASE_ROOT must be inside /mnt/fs2/casf-chembl34/releases" >&2; exit 2 ;;
esac
source "${release}/launch/inference_firebird_shared_storage_env.sh"
install_root="${CASF_INSTALL_ROOT}"
source_root="${install_root}/source"
environment_root="${install_root}/envs"
uv="${release}/environments/uv/uv"
cache_archive="${release}/environments/wheelhouse/uv-cache.tar.zst"
cache="${install_root}/uv-cache"
python310_archive="${release}/environments/python/cpython-3.10.20-linux-x86_64-gnu.tar.zst"
python310_root="${install_root}/python/cpython-3.10.20-linux-x86_64-gnu"
python310="${python310_root}/bin/python3.10"
toolchain_archive="${release}/environments/toolchain/ubuntu-noble-gcc13.tar.zst"
toolchain_root="${install_root}/toolchain/ubuntu-noble-gcc13"
cuda_toolchain_archive="${release}/environments/toolchain/cuda-13.0.88-toolchain.tar.zst"
cuda_toolchain_root="${install_root}/toolchain/cuda-13.0.88"
preflight_root="${CASF_PROJECT_ROOT}/preflight/${SLURM_JOB_ID:-manual}"
shared_storage_free_floor_bytes="${CASF_SHARED_STORAGE_FREE_FLOOR_BYTES:-34359738368}"

archive_payload_bytes() {
  local archive="$1"
  local payload_bytes
  payload_bytes="$(
    LC_ALL=C tar --zstd --numeric-owner -tvf "${archive}" |
      awk '$3 ~ /^[0-9]+$/ { total += $3 } END { printf "%.0f\n", total }'
  )"
  if [[ ! "${payload_bytes}" =~ ^[0-9]+$ ]] || (( payload_bytes <= 0 )); then
    printf 'Unable to determine the uncompressed payload size of %s\n' \
      "${archive}" >&2
    return 1
  fi
  printf '%s\n' "${payload_bytes}"
}

available_bytes() {
  df --output=avail -B1 "$1" | awk 'NR == 2 { print $1 }'
}

assert_free_floor() {
  local path="$1"
  local phase="$2"
  local available
  available="$(available_bytes "${path}")"
  if [[ ! "${available}" =~ ^[0-9]+$ ]] || \
     (( available < shared_storage_free_floor_bytes )); then
    printf 'Shared-storage free-space floor violated during %s: available=%s floor=%s path=%s\n' \
      "${phase}" "${available}" "${shared_storage_free_floor_bytes}" "${path}" >&2
    return 1
  fi
}

require_extraction_space() {
  local archive="$1"
  local destination="$2"
  local label="$3"
  local parent payload_bytes overhead_bytes required_bytes available
  local -a stale_partials=()
  parent="$(dirname "${destination}")"
  shopt -s nullglob
  stale_partials=("${destination}.partial-"*)
  shopt -u nullglob
  if (( ${#stale_partials[@]} > 0 )); then
    printf 'Refusing %s extraction while stale partial installs exist:\n' \
      "${label}" >&2
    printf '  %s\n' "${stale_partials[@]}" >&2
    return 1
  fi
  payload_bytes="$(archive_payload_bytes "${archive}")"
  overhead_bytes=$((payload_bytes / 4))
  if (( overhead_bytes < 2147483648 )); then
    overhead_bytes=2147483648
  fi
  required_bytes=$((payload_bytes + overhead_bytes + shared_storage_free_floor_bytes))
  available="$(available_bytes "${parent}")"
  printf 'extraction_capacity label=%s archive=%s payload_bytes=%s overhead_bytes=%s available_bytes=%s required_bytes=%s free_floor_bytes=%s\n' \
    "${label}" "${archive}" "${payload_bytes}" "${overhead_bytes}" \
    "${available}" "${required_bytes}" "${shared_storage_free_floor_bytes}"
  if [[ ! "${available}" =~ ^[0-9]+$ ]] || (( available < required_bytes )); then
    printf 'Refusing %s extraction before writing: available=%s required=%s path=%s\n' \
      "${label}" "${available}" "${required_bytes}" "${parent}" >&2
    return 1
  fi
}

remove_replaced_install() {
  local path="$1"
  if [[ -e "${path}" ]]; then
    if ! find "${path}" -depth -delete; then
      printf 'Administrator cleanup required for inaccessible replaced install: %s\n' \
        "${path}" >&2
    fi
  fi
}

tree_access_issue() {
  local path="$1"
  local require_writable="$2"
  local issue
  if [[ "${require_writable}" == "yes" ]]; then
    issue="$(find "${path}" -type d \
      \( ! -readable -o ! -writable -o ! -executable \) -print -quit 2>/dev/null || true)"
  else
    issue="$(find "${path}" -type d \
      \( ! -readable -o ! -executable \) -print -quit 2>/dev/null || true)"
  fi
  if [[ -n "${issue}" ]]; then
    printf 'Migrated install has inaccessible directory and will be replaced: %s\n' \
      "${issue}" >&2
    return 0
  fi
  return 1
}

mkdir -p "${CASF_PROJECT_ROOT}/tuning" "${source_root}" "${environment_root}" \
  "$(dirname "${python310_root}")" "$(dirname "${toolchain_root}")" \
  "${preflight_root}"
cd "${release}"
sha256sum -c checksums.sha256
commit="$(python3 -c 'import json; print(json.load(open("release_manifest.json"))["source_commit"])')"
checkout="${source_root}/${commit}"
if [[ ! -f "${checkout}/pyproject.toml" ]]; then
  checkout_partial="${checkout}.partial-${SLURM_JOB_ID:-manual}"
  require_extraction_space \
    "${release}/source/casf-tiered-inference-next.tar.zst" "${checkout}" source
  mkdir "${checkout_partial}"
  tar --zstd -xf "${release}/source/casf-tiered-inference-next.tar.zst" \
    -C "${checkout_partial}"
  assert_free_floor "${source_root}" source-extraction
  if [[ -e "${checkout}" ]]; then
    mv "${checkout}" "${checkout}.superseded-${SLURM_JOB_ID:-manual}"
  fi
  mv "${checkout_partial}" "${checkout}"
  remove_replaced_install "${checkout}.superseded-${SLURM_JOB_ID:-manual}"
fi
cache_sha256="$(sha256sum "${cache_archive}" | cut -d' ' -f1)"
if [[ ! -f "${cache}/ARCHIVE_SHA256" ]] || \
   [[ "$(cat "${cache}/ARCHIVE_SHA256")" != "${cache_sha256}" ]] || \
   tree_access_issue "${cache}" yes; then
  cache_partial="${cache}.partial-${SLURM_JOB_ID:-manual}"
  require_extraction_space "${cache_archive}" "${cache}" uv-cache
  mkdir "${cache_partial}"
  tar --zstd -xf "${cache_archive}" --strip-components=1 -C "${cache_partial}"
  assert_free_floor "${install_root}" uv-cache-extraction
  printf '%s\n' "${cache_sha256}" > "${cache_partial}/ARCHIVE_SHA256"
  if [[ -e "${cache}" ]]; then
    mv "${cache}" "${cache}.superseded-${SLURM_JOB_ID:-manual}"
  fi
  mv "${cache_partial}" "${cache}"
  remove_replaced_install "${cache}.superseded-${SLURM_JOB_ID:-manual}"
fi
python310_sha256="$(sha256sum "${python310_archive}" | cut -d' ' -f1)"
if [[ ! -f "${python310_root}/ARCHIVE_SHA256" ]] || \
   [[ "$(cat "${python310_root}/ARCHIVE_SHA256")" != "${python310_sha256}" ]] || \
   tree_access_issue "${python310_root}" no; then
  python310_partial="${python310_root}.partial-${SLURM_JOB_ID:-manual}"
  require_extraction_space "${python310_archive}" "${python310_root}" python310
  mkdir "${python310_partial}"
  tar --zstd -xf "${python310_archive}" --strip-components=1 \
    -C "${python310_partial}"
  assert_free_floor "${install_root}" python310-extraction
  printf '%s\n' "${python310_sha256}" > "${python310_partial}/ARCHIVE_SHA256"
  if [[ -e "${python310_root}" ]]; then
    mv "${python310_root}" "${python310_root}.superseded-${SLURM_JOB_ID:-manual}"
  fi
  mv "${python310_partial}" "${python310_root}"
  remove_replaced_install "${python310_root}.superseded-${SLURM_JOB_ID:-manual}"
fi
toolchain_sha256="$(sha256sum "${toolchain_archive}" | cut -d' ' -f1)"
if [[ ! -f "${toolchain_root}/ARCHIVE_SHA256" ]] || \
   [[ "$(cat "${toolchain_root}/ARCHIVE_SHA256")" != "${toolchain_sha256}" ]] || \
   tree_access_issue "${toolchain_root}" no; then
  toolchain_partial="${toolchain_root}.partial-${SLURM_JOB_ID:-manual}"
  require_extraction_space "${toolchain_archive}" "${toolchain_root}" gcc-toolchain
  mkdir "${toolchain_partial}"
  tar --zstd -xf "${toolchain_archive}" --strip-components=1 \
    -C "${toolchain_partial}"
  assert_free_floor "${install_root}" gcc-toolchain-extraction
  printf '%s\n' "${toolchain_sha256}" > "${toolchain_partial}/ARCHIVE_SHA256"
  if [[ -e "${toolchain_root}" ]]; then
    mv "${toolchain_root}" "${toolchain_root}.superseded-${SLURM_JOB_ID:-manual}"
  fi
  mv "${toolchain_partial}" "${toolchain_root}"
  remove_replaced_install "${toolchain_root}.superseded-${SLURM_JOB_ID:-manual}"
fi
cuda_toolchain_sha256="$(sha256sum "${cuda_toolchain_archive}" | cut -d' ' -f1)"
if [[ ! -f "${cuda_toolchain_root}/ARCHIVE_SHA256" ]] || \
   [[ "$(cat "${cuda_toolchain_root}/ARCHIVE_SHA256")" != "${cuda_toolchain_sha256}" ]] || \
   tree_access_issue "${cuda_toolchain_root}" no; then
  cuda_toolchain_partial="${cuda_toolchain_root}.partial-${SLURM_JOB_ID:-manual}"
  require_extraction_space \
    "${cuda_toolchain_archive}" "${cuda_toolchain_root}" cuda-toolchain
  mkdir "${cuda_toolchain_partial}"
  tar --zstd -xf "${cuda_toolchain_archive}" --strip-components=1 \
    -C "${cuda_toolchain_partial}"
  assert_free_floor "${install_root}" cuda-toolchain-extraction
  printf '%s\n' "${cuda_toolchain_sha256}" \
    > "${cuda_toolchain_partial}/ARCHIVE_SHA256"
  if [[ -e "${cuda_toolchain_root}" ]]; then
    mv "${cuda_toolchain_root}" \
      "${cuda_toolchain_root}.superseded-${SLURM_JOB_ID:-manual}"
  fi
  mv "${cuda_toolchain_partial}" "${cuda_toolchain_root}"
  remove_replaced_install "${cuda_toolchain_root}.superseded-${SLURM_JOB_ID:-manual}"
fi
assert_free_floor "${install_root}" before-environment-sync
"${python310}" -c 'import platform, ssl; assert platform.python_version() == "3.10.20"; print(platform.python_version(), ssl.OPENSSL_VERSION)'
export CASF_INSTALL_ROOT="${install_root}"
export CASF_TOOLCHAIN_ROOT="${toolchain_root}"
export CASF_CUDA_TOOLCHAIN_ROOT="${cuda_toolchain_root}"
source "${checkout}/scripts/inference_firebird_toolchain_env.sh"
"${CC}" --version | head -n 1
"${CUDA_HOME}/bin/nvcc" --version | tail -n 1
for environment in qwen-hf qwen-vllm loqi; do
  environment_python=/usr/bin/python3.12
  if [[ "${environment}" == qwen-hf ]]; then
    environment_python="${python310}"
  fi
  UV_CACHE_DIR="${cache}" UV_PROJECT_ENVIRONMENT="${environment_root}/${environment}" \
    UV_LINK_MODE=hardlink \
    "${uv}" sync --project "${checkout}/envs/${environment}" --frozen --offline \
    --python "${environment_python}"
  assert_free_floor "${install_root}" "${environment}-sync"
done
for environment in qwen-hf qwen-vllm; do
  "${uv}" pip install --python "${environment_root}/${environment}/bin/python" \
    --offline --no-deps \
    "${release}/artifacts/chembl34_inference_v1/sources/casf_molgen3d_inference-0.1.0+8c5bb570-py3-none-any.whl"
done
"${environment_root}/qwen-vllm/bin/casf-inference" verify-artifacts \
  --manifest "${checkout}/deployment/artifact_manifests/chembl34_inference_artifacts_v1.json" \
  --artifact-root "${release}/artifacts/chembl34_inference_v1"
"${environment_root}/qwen-vllm/bin/python" -c \
  'import importlib.metadata, pyarrow, torch, transformers, vllm, zarr; print(torch.__version__, vllm.__version__, importlib.metadata.version("casf-molgen3d-inference"))'
"${environment_root}/qwen-hf/bin/python" -c \
  'import importlib.metadata, torch, transformers; print(torch.__version__, transformers.__version__, importlib.metadata.version("casf-molgen3d-inference"))'
"${environment_root}/loqi/bin/python" -c \
  'import pyarrow, torch, torch_geometric, torch_scatter, torch_sparse, zarr; print(torch.__version__)'
nvidia-smi -L > "${preflight_root}/nvidia-smi-list.txt"
nvidia-smi --query-gpu=index,uuid,name,driver_version,memory.total \
  --format=csv,noheader > "${preflight_root}/nvidia-smi.csv"
artifact_root="${release}/artifacts/chembl34_inference_v1"
artifact_manifest="${checkout}/deployment/artifact_manifests/chembl34_inference_artifacts_v1.json"
workload="${release}/workloads/optimization_100/workload.csv"
qwen_config="${checkout}/deployment/configs/firebird_qwen_reference_v1.yaml"
loqi_config="${checkout}/deployment/configs/firebird_loqi_ref512_cap1024_v1.yaml"
qwen_command="${environment_root}/qwen-vllm/bin/casf-inference"
loqi_command="${environment_root}/loqi/bin/casf-inference"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

capture_json() {
  local json_path="$1"
  local log_path="${json_path%.json}.log"
  shift
  "$@" > "${log_path}"
  "${python310}" - "${log_path}" "${json_path}" <<'PY'
import json
import os
import sys
from pathlib import Path

source = Path(sys.argv[1])
destination = Path(sys.argv[2])
text = source.read_text(encoding="utf-8", errors="replace")
decoder = json.JSONDecoder()
candidates = []
for offset, character in enumerate(text):
    if character != "{":
        continue
    try:
        value, end = decoder.raw_decode(text, offset)
    except json.JSONDecodeError:
        continue
    if isinstance(value, dict) and "status" in value:
        candidates.append((end - offset, offset, value))
if not candidates:
    raise SystemExit(f"no status-bearing JSON object found in {source}")
_, _, payload = max(candidates)
temporary = destination.with_suffix(destination.suffix + ".partial")
temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
os.replace(temporary, destination)
print(f"captured_json={destination} status={payload['status']}")
PY
}

capture_json "${preflight_root}/qwen-preflight.json" \
  "${qwen_command}" preflight --method qwen_1p7b_fsq \
  --artifact-manifest "${artifact_manifest}" --artifact-root "${artifact_root}" \
  --workload "${workload}" --lock-file "${checkout}/envs/qwen-vllm/uv.lock" \
  --generator-config "${qwen_config}" --spool "${preflight_root}"
capture_json "${preflight_root}/qwen-smoke.json" \
  "${qwen_command}" smoke-generation --method qwen_1p7b_fsq \
  --artifact-root "${artifact_root}" --workload "${workload}" \
  --generator-config "${qwen_config}" --output "${preflight_root}" \
  --run-id qwen-smoke --target-index 0 --attempts 1
capture_json "${preflight_root}/loqi-preflight.json" \
  "${loqi_command}" preflight --method loqi \
  --artifact-manifest "${artifact_manifest}" --artifact-root "${artifact_root}" \
  --workload "${workload}" --lock-file "${checkout}/envs/loqi/uv.lock" \
  --generator-config "${loqi_config}" --spool "${preflight_root}"
capture_json "${preflight_root}/loqi-smoke.json" \
  "${loqi_command}" smoke-generation --method loqi \
  --artifact-root "${artifact_root}" --workload "${workload}" \
  --generator-config "${loqi_config}" --output "${preflight_root}" \
  --run-id loqi-smoke --target-index 0 --attempts 1
"${python310}" - "${preflight_root}" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
qwen_preflight = json.loads((root / "qwen-preflight.json").read_text())
qwen_smoke = json.loads((root / "qwen-smoke.json").read_text())
loqi_preflight = json.loads((root / "loqi-preflight.json").read_text())
loqi_smoke = json.loads((root / "loqi-smoke.json").read_text())
for method, report in (("qwen_1p7b_fsq", qwen_preflight), ("loqi", loqi_preflight)):
    assert report["status"] == "ready", report
    assert report["method"] == method, report
    assert report["cuda_available"] is True, report
    resident = report["method_checks"]["resident_model_validation"]
    assert resident["status"] == "SUCCESS", resident
    assert int(resident["coordinate_atoms"]) > 0, resident
for method, report in (("qwen_1p7b_fsq", qwen_smoke), ("loqi", loqi_smoke)):
    assert report["status"] in {"wrote", "verified_existing"}, report
    assert report["method"] == method, report
    assert int(report["n_attempts"]) == 1, report
    assert int(report["n_success"]) == 1, report
    assert int(report["coordinate_rows"]) > 0, report
print("preflight_evidence=validated")
PY
(cd "${preflight_root}" && find . -type f ! -name checksums.sha256 \
  -print0 | sort -z | xargs -0 sha256sum > checksums.sha256)
printf 'source_commit=%s\nrelease=%s\n' "${commit}" "${release}" \
  > "${preflight_root}/PREFLIGHT_COMPLETE.tmp"
mv "${preflight_root}/PREFLIGHT_COMPLETE.tmp" \
  "${preflight_root}/PREFLIGHT_COMPLETE"
printf '%s\n' "${commit}" > "${install_root}/ACTIVE_COMMIT"
