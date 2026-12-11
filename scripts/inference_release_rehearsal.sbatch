#!/bin/bash
#SBATCH --job-name=casf-release-rehearsal
#SBATCH --partition=research
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=192G
#SBATCH --time=04:00:00

set -euo pipefail

release_root="${CASF_RELEASE_ROOT:?set CASF_RELEASE_ROOT}"
rehearsal_root="${CASF_REHEARSAL_ROOT:?set a new CASF_REHEARSAL_ROOT}"
uv_binary="${CASF_UV_BINARY:-uv}"
if [[ -e "${rehearsal_root}" ]]; then
  echo "rehearsal root already exists: ${rehearsal_root}" >&2
  exit 2
fi
mkdir -p "${rehearsal_root}"

(cd "${release_root}" && sha256sum -c SHA256SUMS)
release_commit="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["source"]["commit"])' "${release_root}/release_manifest.json")"
repo_root="${rehearsal_root}/repo"
environment_root="${rehearsal_root}/envs"
artifact_root="${release_root}/artifacts"
spool_root="${rehearsal_root}/spool"

git clone "${release_root}/source.bundle" "${repo_root}"
git -C "${repo_root}" checkout --detach "${release_commit}"
test -z "$(git -C "${repo_root}" status --short)"
test "$(git -C "${repo_root}" rev-parse HEAD)" = "${release_commit}"

for environment in qwen-hf qwen-vllm loqi; do
  UV_PROJECT_ENVIRONMENT="${environment_root}/${environment}" \
    "${uv_binary}" sync --project "${repo_root}/envs/${environment}" --frozen --no-dev
  "${uv_binary}" pip install \
    --python "${environment_root}/${environment}/bin/python" \
    --reinstall --no-deps "${repo_root}"
done
for environment in qwen-hf qwen-vllm; do
  "${uv_binary}" pip install \
    --python "${environment_root}/${environment}/bin/python" --no-deps \
    "${artifact_root}/sources/casf_molgen3d_inference-0.1.0+8c5bb570-py3-none-any.whl"
done

unset CASF_QWEN_MODEL_SOURCE CASF_QWEN_TOKENIZER_SOURCE CASF_FSQ_DECODER_SOURCE
unset CASF_LOQI_CHECKPOINT_SOURCE CASF_LOQI_CONFIG_SOURCE CASF_LOQI_NODE_DISTRIBUTION_SOURCE
unset CASF_MOLGEN3D_WHEEL_SOURCE
export PYTHONPATH=""
export PYTHONNOUSERSITE=1
mkdir -p "${spool_root}"
workload="${repo_root}/data/pilot/chembl34_v1/workload_smoke_tiered_v1.csv"
manifest="${repo_root}/deployment/artifact_manifests/chembl34_inference_artifacts_v1.json"
offload_config="${repo_root}/deployment/configs/offload_100gb_v1.yaml"
qwen_config="${repo_root}/deployment/configs/qwen_vllm_candidate_v1.yaml"
loqi_config="${repo_root}/deployment/configs/loqi_candidate_v1.yaml"
qwen_command="${environment_root}/qwen-vllm/bin/casf-inference"
loqi_command="${environment_root}/loqi/bin/casf-inference"

"${environment_root}/qwen-vllm/bin/python" -c \
  'import importlib,sys; forbidden=("/mnt/weka/vtarasov/code/3DMolGen", "/mnt/weka/mbedrosian/codex_dir/loqi"); paths=[str(importlib.import_module(name).__file__) for name in sys.argv[1:]]; assert not any(path.startswith(forbidden) for path in paths); assert not any(str(path).startswith(forbidden) for path in sys.path); print(paths)' \
  casf_benchmark molgen3D
"${environment_root}/loqi/bin/python" -c \
  'import importlib,sys; forbidden=("/mnt/weka/vtarasov/code/3DMolGen", "/mnt/weka/mbedrosian/codex_dir/loqi"); paths=[str(importlib.import_module(name).__file__) for name in sys.argv[1:]]; assert not any(path.startswith(forbidden) for path in paths); assert not any(str(path).startswith(forbidden) for path in sys.path); print(paths)' \
  casf_benchmark megalodon

"${qwen_command}" verify-release --release-root "${release_root}"
"${qwen_command}" preflight --method qwen_1p7b_fsq \
  --artifact-manifest "${manifest}" --artifact-root "${artifact_root}" \
  --workload "${workload}" --lock-file "${repo_root}/envs/qwen-vllm/uv.lock" \
  --generator-config "${qwen_config}" --spool "${spool_root}"
"${qwen_command}" smoke-generation --method qwen_1p7b_fsq \
  --artifact-root "${artifact_root}" --workload "${workload}" \
  --generator-config "${qwen_config}" --output "${spool_root}" \
  --run-id release-rehearsal-qwen --attempts 1

"${loqi_command}" preflight --method loqi \
  --artifact-manifest "${manifest}" --artifact-root "${artifact_root}" \
  --workload "${workload}" --lock-file "${repo_root}/envs/loqi/uv.lock" \
  --generator-config "${loqi_config}" --spool "${spool_root}"
"${loqi_command}" smoke-generation --method loqi \
  --artifact-root "${artifact_root}" --workload "${workload}" \
  --generator-config "${loqi_config}" --output "${spool_root}" \
  --run-id release-rehearsal-loqi --attempts 1

received_root="${rehearsal_root}/received"
"${qwen_command}" offload \
  --config "${offload_config}" --spool "${spool_root}" \
  --local-destination "${received_root}" --drain

receipt_count=0
while IFS= read -r control; do
  "${qwen_command}" verify-receipt \
    --control "${control}" --receipt "${control}/receipt.json"
  receipt_count=$((receipt_count + 1))
done < <(find "${spool_root}/.offload/batches" -mindepth 1 -maxdepth 1 -type d -print)
if (( receipt_count < 1 )); then
  echo "release rehearsal produced no verified offload receipt" >&2
  exit 2
fi
if find "${spool_root}" -name shard.json -print -quit | grep -q .; then
  echo "release rehearsal retained a shard after receipt-validated deletion" >&2
  exit 2
fi
if ! find "${received_root}/batches" -name COMPLETE -print -quit | grep -q .; then
  echo "release rehearsal received no atomically completed transfer batch" >&2
  exit 2
fi

python3 -c 'import json,sys; json.dump({"status":"passed","commit":sys.argv[1],"verified_offload_receipts":int(sys.argv[3]),"historical_source_imports":False}, open(sys.argv[2], "w"), indent=2)' \
  "${release_commit}" "${rehearsal_root}/REHEARSAL.json" "${receipt_count}"
