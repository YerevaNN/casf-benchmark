#!/bin/bash

set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export CASF_REPO_ROOT="${CASF_REPO_ROOT:-${repo_root}}"
export CASF_PROJECT_ROOT="${CASF_PROJECT_ROOT:-/mnt/fs2/casf-chembl34}"
export CASF_V22_STAGE_ROOT="${CASF_V22_STAGE_ROOT:-${CASF_PROJECT_ROOT}/final-generation/runtime-v22}"
export CASF_FINAL_OVERLAY_ROOT="${CASF_FINAL_OVERLAY_ROOT:-${CASF_PROJECT_ROOT}/final-generation/python-overlay}"
qwen_python="${CASF_QWEN_PYTHON:-${CASF_PROJECT_ROOT}/node-runtime/b200-4c/envs/qwen-vllm/bin/python}"
deployment="${CASF_DEPLOYMENT_CONFIG:-${repo_root}/deployment/final_generation/qwen_v22_8xb200.yaml}"
resolved="${CASF_RESOLVED_CONFIG:-${CASF_V22_STAGE_ROOT}/resolved-production.json}"

[[ -x "${qwen_python}" ]] || { echo "V22 Python is missing: ${qwen_python}" >&2; exit 2; }
source "${repo_root}/scripts/b200_final_generation/firebird_env.sh"

mkdir -p "${CASF_FINAL_OVERLAY_ROOT}" "${CASF_V22_STAGE_ROOT}"
if ! PYTHONPATH="${CASF_FINAL_OVERLAY_ROOT}" "${qwen_python}" -c 'import pyarrow' >/dev/null 2>&1; then
  uv pip install --python "${qwen_python}" --target "${CASF_FINAL_OVERLAY_ROOT}" "pyarrow==26.0.1"
fi

"${qwen_python}" "${repo_root}/scripts/b200_final_generation/prepare.py" \
  stage --destination "${CASF_V22_STAGE_ROOT}/v22"
resolve_args=(
  resolve --deployment "${deployment}" --stage "${CASF_V22_STAGE_ROOT}/v22"
  --output "${resolved}"
)
if [[ -n "${CASF_MODEL_PATH:-}" ]]; then
  resolve_args+=(--model-path "${CASF_MODEL_PATH}")
fi
if [[ -n "${CASF_DECODER_PATH:-}" ]]; then
  resolve_args+=(--decoder-path "${CASF_DECODER_PATH}")
fi
"${qwen_python}" "${repo_root}/scripts/b200_final_generation/prepare.py" "${resolve_args[@]}"

"${qwen_python}" - <<'PY'
import importlib.metadata as metadata
import json
versions = {name: metadata.version(name) for name in ('torch', 'vllm', 'transformers', 'tokenizers', 'pyarrow')}
expected = {'torch': '2.14.0', 'vllm': '0.34.0', 'transformers': '5.22.0', 'tokenizers': '0.23.3', 'pyarrow': '26.0.1'}
if versions != expected:
    raise SystemExit(f'Runtime version mismatch: observed={versions}, expected={expected}')
print(json.dumps(versions, indent=2, sort_keys=True))
PY
