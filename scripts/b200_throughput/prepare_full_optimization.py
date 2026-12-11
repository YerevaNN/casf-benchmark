"""Freeze the full-million search and its after-validation four-GPU launcher."""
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
    code = Path(__file__).parent
    config = json.loads((base / 'optimization-replay-v2/config-replay.json').read_text())
    root = config['optimization_root']
    config.update({'source_manifest': 'source-manifest-full.json', 'reference_valid_fraction': .992301,
        'valid_fraction_drop_limit': .001, 'minimum_full_experiments': 7,
        'maximum_decoder_graph_bytes': 32 * 1024**3})

    def scheduler(sequences, tokens=16384):
        sizes = [n for n in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1000, 1024,
                            2000, 2048, 4000, 4096, 8000, 8192] if n <= sequences]
        return {'active_sequences': sequences, 'max_num_batched_tokens': tokens,
                'max_model_len': 2048, 'cudagraph_capture_sizes': sizes}

    config['full_experiments'] = [
        {'name': 'full_batch256_s512', 'decoder': 'batch256', 'ligand_group_size': 1, 'overlap': False,
         'settings': {'active_sequences': 512}},
        {'name': 'full_graph_scalar_s512', 'decoder': 'graph_scalar', 'ligand_group_size': 1, 'overlap': False,
         'settings': {'active_sequences': 512}},
        {'name': 'full_best_s1024', 'ligand_group_size': 1, 'overlap': False, 'settings': scheduler(1024)},
        {'name': 'full_best_s2048_g2', 'ligand_group_size': 2, 'overlap': False, 'settings': scheduler(2048)},
        {'name': 'full_best_s4096_g4', 'ligand_group_size': 4, 'overlap': False, 'settings': scheduler(4096)},
        {'name': 'full_best_s4096_g32', 'ligand_group_size': 32, 'overlap': False, 'settings': scheduler(4096)},
        {'name': 'full_overlap_best', 'ligand_group_size': 2, 'overlap': True, 'reuse_best_schedule': True,
         'settings': scheduler(2048)},
        {'name': 'full_nocompile_s4096', 'ligand_group_size': 32, 'overlap': False,
         'settings': {**scheduler(4096), 'compilation_config': {'mode': 0, 'cudagraph_mode': 'FULL'}}},
        {'name': 'full_batch256_s8192_g64', 'decoder': 'batch256', 'ligand_group_size': 64, 'overlap': False,
         'settings': {**scheduler(8192, 32768), 'gpu_memory_utilization': .8}}]
    target = args.stage / 'code-full'
    target.mkdir(parents=True, exist_ok=True)
    for path in code.iterdir():
        if path.is_file() and path.suffix in ['.py', '.sh', '.sbatch']:
            shutil.copy2(path, target / path.name)
    for name in ['shared_storage_env.sh', 'toolchain_env.sh']:
        shutil.copy2(base / 'deployment/code' / name, target / name)
    python = '/mnt/fs2/casf-chembl34/node-runtime/b200-4c/envs/qwen-vllm/bin/python'
    slot = '\n'.join(['#!/bin/bash', 'set -euo pipefail',
        f'source {root}/code-full/shared_storage_env.sh', f'source {root}/code-full/toolchain_env.sh',
        f'exec {python} {root}/code-full/optimization_full.py --config "$1" --phase "$2"', ''])
    (target / 'optimization_full_slot.sh').write_text(slot)
    (target / 'optimization_full_slot.sh').chmod(0o755)
    launch = (base / 'optimization-replay-v2/code-replay/optimization_launch.sbatch').read_text()
    launch = launch.replace('qwen-decoder-opt-4g', 'qwen-full-opt-4g').replace('--time=04:00:00', '--time=08:00:00')
    launch = launch.replace('/code-replay', '/code-full').replace('/config-replay.json', '/config-full.json')
    launch = launch.replace('/optimization_campaign.py', '/optimization_full_campaign.py')
    (target / 'optimization_full_launch.sbatch').write_text(launch)
    atomic_json(args.stage / 'config-full.json', config)
    atomic_json(args.stage / 'source-identity-full.json', {'git_commit': subprocess.check_output(
        ['git', 'rev-parse', 'HEAD'], cwd=code, text=True).strip(),
        'new_large_artifact_copies': 0, 'maximum_new_generation_attempts': len(config['full_experiments']) * 1000000,
        'user_authorization': 'Autonomous full-million optimization, relaxed decoder tolerance, 2026-11-29.'})
    atomic_json(args.stage / 'source-manifest-full.json', {
        str(p.relative_to(args.stage)): sha256(p) for p in args.stage.rglob('*')
        if p.is_file() and p.name != 'source-manifest-full.json'})
    print(json.dumps({'stage': str(args.stage), 'full_experiments': len(config['full_experiments']),
                      'target_seconds': config['target_full_seconds']}))


if __name__ == '__main__':
    main()
