#!/bin/bash
set -euo pipefail
pilot_root=/mnt/fs2/casf-chembl34/experiments/qwen-paper-throughput-v1
source "${pilot_root}/code/shared_storage_env.sh"
source "${pilot_root}/code/toolchain_env.sh"
python_bin=/mnt/fs2/casf-chembl34/node-runtime/b200-4c/envs/qwen-vllm/bin/python
exec "${python_bin}" "${pilot_root}/code/run.py" --config "$1" --phase "$2"
