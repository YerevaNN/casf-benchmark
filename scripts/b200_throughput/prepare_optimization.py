"""Stage versioned optimization code while reusing all frozen large artifacts."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess

from core import atomic_json, sha256


def main():
    arguments = argparse.ArgumentParser()
    arguments.add_argument('--stage', type=Path, required=True)
    args = arguments.parse_args()
    base = args.stage.parent
    source = Path(__file__).parent
    old_root = '/mnt/fs2/casf-chembl34/experiments/qwen-paper-throughput-v1'
    new_root = '/mnt/fs2/casf-chembl34/experiments/qwen-throughput-optimization-v2'
    config = json.loads((base / 'campaign-results/config-v3.json').read_text())
    config.update({'source_root': old_root, 'optimization_root': new_root, 'optimization_smoke_attempts': 4,
        'source_manifest': 'source-manifest-replay.json', 'preferred_coordinate_atol': .01,
        'permissive_coordinate_atol': .05, 'coordinate_thresholds': [.0001, .001, .005, .01, .02, .05, .1],
        'decoder_variants': [{'name': name, 'chunk': chunk, 'graph': graph} for name, chunk, graph in [
            ('buffered_scalar', 1, False), ('graph_scalar', 1, True), ('batch4', 4, False),
            ('batch32', 32, False), ('batch256', 256, False), ('graph256', 256, True)]],
        'target_full_seconds': 1695.2822651390452 / 4,
        'hf_baseline_seconds': 6607.735832598992, 'previous_candidate_seconds': 1695.2822651390452})
    target = args.stage / 'code-replay'
    target.mkdir(parents=True, exist_ok=True)
    for path in source.iterdir():
        if path.is_file() and path.suffix in ['.py', '.sh', '.sbatch']:
            shutil.copy2(path, target / path.name)
    for name in ['shared_storage_env.sh', 'toolchain_env.sh']:
        shutil.copy2(base / 'deployment/code' / name, target / name)
    python = '/mnt/fs2/casf-chembl34/node-runtime/b200-4c/envs/qwen-vllm/bin/python'
    slot = '\n'.join(['#!/bin/bash', 'set -euo pipefail',
        f'source {new_root}/code-replay/shared_storage_env.sh',
        f'source {new_root}/code-replay/toolchain_env.sh',
        f'exec {python} {new_root}/code-replay/optimization_worker.py --config "$1"', ''])
    (target / 'optimization_slot.sh').write_text(slot)
    (target / 'optimization_slot.sh').chmod(0o755)
    launch = '\n'.join(['#!/bin/bash', '#SBATCH --job-name=qwen-decoder-opt-4g',
        '#SBATCH --account=firebird', '#SBATCH --partition=gpu', '#SBATCH --nodelist=b200-4c',
        '#SBATCH --nodes=1', '#SBATCH --ntasks=4', '#SBATCH --gres=gpu:b200:4',
        '#SBATCH --cpus-per-task=16', '#SBATCH --mem=512G', '#SBATCH --time=04:00:00',
        '#SBATCH --no-requeue', f'#SBATCH --chdir={new_root}',
        f'#SBATCH --output={new_root}/slurm/%x-%j.out', f'#SBATCH --error={new_root}/slurm/%x-%j.err',
        'set -euo pipefail', f'export CASF_LIBRARY_CACHE_ROOT={old_root}/cache',
        f'export CASF_ARTIFACT_ROOT={old_root}',
        f'source {new_root}/code-replay/shared_storage_env.sh',
        f'source {new_root}/code-replay/toolchain_env.sh',
        f'export PYTHONPATH={old_root}/runtime:{new_root}/code-replay',
        'export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1',
        'export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8',
        f'export TORCH_EXTENSIONS_DIR={old_root}/cache/torch-extensions',
        f'mkdir -p {new_root}/results',
        f'nvidia-smi --query-gpu=timestamp,index,uuid,utilization.gpu,memory.used,power.draw --format=csv,noheader,nounits --loop=5 > {new_root}/results/gpu-telemetry-${{SLURM_JOB_ID}}.csv &',
        'telemetry_pid=$!', 'trap \'kill "${telemetry_pid}" 2>/dev/null || true\' EXIT',
        f'{python} {new_root}/code-replay/optimization_campaign.py {new_root}/config-replay.json', ''])
    (target / 'optimization_launch.sbatch').write_text(launch)
    atomic_json(args.stage / 'config-replay.json', config)
    atomic_json(args.stage / 'source-identity-replay.json', {'git_commit': subprocess.check_output(
        ['git', 'rev-parse', 'HEAD'], cwd=source, text=True).strip(), 'new_large_artifact_copies': 0})
    atomic_json(args.stage / 'source-manifest-replay.json', {
        str(p.relative_to(args.stage)): sha256(p) for p in args.stage.rglob('*')
        if p.is_file() and p.name != 'source-manifest-replay.json'})
    print(json.dumps({'stage': str(args.stage), 'optimization_root': new_root,
                      'variants': len(config['decoder_variants']), 'new_qwen_attempts': 0}))


if __name__ == '__main__':
    main()
