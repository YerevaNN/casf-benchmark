"""Verify the frozen source, replay all saved attempts, and compare decoder loss."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from campaign import verify_deployment
from core import atomic_json, sha256
from optimization_metrics import aggregate_loss


def main():
    config_path = Path(sys.argv[1]).resolve()
    config = json.loads(config_path.read_text())
    root, source = Path(config['optimization_root']), Path(config['source_root'])
    began = time.perf_counter()
    manifest = json.loads((root / config['source_manifest']).read_text())
    for name, digest in manifest.items():
        if sha256(root / name) != digest:
            raise ValueError('Frozen optimization payload changed: ' + name)
    verify_deployment(source, config['deployment_manifest'])
    atomic_json(root / ('VERIFIED-' + os.environ['SLURM_JOB_ID'] + '.json'), {'code': manifest})
    atomic_json(root / 'STATUS.json', {'state': 'running', 'phase': 'decoder_replay_1m',
        'job_id': os.environ['SLURM_JOB_ID'], 'gpu_count': 4, 'updated_at': time.time()})
    env = dict(os.environ)
    env.pop('SLURM_TRES_PER_TASK', None)
    command = ['srun', '--ntasks=4', '--gpus-per-task=1', '--gpu-bind=single:1',
        '--distribution=block:block', '--cpu-bind=cores', '--cpus-per-task=16', '--kill-on-bad-exit=1',
        f'--output={root}/slurm/replay-%j-%t.out', f'--error={root}/slurm/replay-%j-%t.err',
        str(Path(__file__).parent / 'optimization_slot.sh'), str(config_path)]
    result = subprocess.run(command, env=env)
    if result.returncode:
        atomic_json(root / 'STATUS.json', {'state': 'failed', 'returncode': result.returncode, 'updated_at': time.time()})
        raise RuntimeError('Four-GPU decoder replay failed')
    reports = []
    for variant in config['decoder_variants']:
        workers, arrays = [], []
        for rank in range(4):
            base = root / 'workers' / f'rank-{rank}' / 'results'
            workers.append(json.loads((base / (variant['name'] + '.json')).read_text()))
            if workers[-1]['state'] == 'complete':
                path = base / (variant['name'] + '-loss.npz')
                if sha256(path) != workers[-1]['loss_arrays_sha256']:
                    raise ValueError('Loss-array checksum changed')
                with np.load(path) as data:
                    arrays.append({k: data[k].copy() for k in data.files})
        if not all(w['state'] == 'complete' for w in workers):
            report = {'variant': variant, 'state': 'failed', 'workers': workers}
        else:
            loss = aggregate_loss([w['loss'] for w in workers], arrays)
            if loss['attempts'] != 1000000 or not all(w['tf32_enabled'] for w in workers):
                raise ValueError('Replay coverage or precision changed')
            ids = [i for w in workers for i in w['ordered_ligand_ids']]
            if len(ids) != len(set(ids)) or len(ids) != 1000:
                raise ValueError('Replay ligand coverage changed')
            report = {'variant': variant, 'state': 'complete', 'loss': loss,
                'new_qwen_attempts': 0, 'max_worker_wall_seconds': max(w['worker_wall_seconds'] for w in workers),
                'max_decode_seconds': max(w['decode_seconds'] for w in workers),
                'max_preparation_seconds': max(w['preparation_seconds'] for w in workers),
                'max_load_seconds': max(w['model_and_preflight_load_seconds'] for w in workers),
                'preferred_bound_passed': loss['max_abs_difference'] <= config['preferred_coordinate_atol'],
                'permissive_bound_passed': loss['max_abs_difference'] <= config['permissive_coordinate_atol'],
                'eligible': loss['status_mismatches'] == 0 and loss['finite_masks_equal']
                    and loss['max_abs_difference'] <= config['permissive_coordinate_atol']
                    and loss['robust_chiral_volume_sign_flips'] == 0,
                'workers': workers}
        reports.append(report)
        atomic_json(root / 'results' / (variant['name'] + '.json'), report)
    eligible = [r for r in reports if r.get('eligible')]
    selection = min(eligible, key=lambda r: r['max_worker_wall_seconds']) if eligible else None
    atomic_json(root / 'results/decoder_selection.json', {'selected': selection, 'variants': reports,
        'preferred_coordinate_atol': config['preferred_coordinate_atol'],
        'permissive_coordinate_atol': config['permissive_coordinate_atol']})
    atomic_json(root / 'STATUS.json', {'state': 'decoder_replay_complete', 'job_id': os.environ['SLURM_JOB_ID'],
        'new_qwen_attempts': 0, 'wall_seconds': time.perf_counter() - began,
        'selected_decoder': selection['variant'] if selection else None, 'updated_at': time.time()})


if __name__ == '__main__':
    main()
