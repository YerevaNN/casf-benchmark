#!/bin/bash
set -euo pipefail
replay_root="${1:?replay root required}"
source "${replay_root}/code-engine/shared_storage_env.sh"
source "${replay_root}/code-engine/toolchain_env.sh"
exec /mnt/fs2/casf-chembl34/node-runtime/b200-4c/envs/qwen-vllm/bin/python \
  "${replay_root}/code-engine/optimization_full.py" --config "${replay_root}/resolved.json" --phase generate
