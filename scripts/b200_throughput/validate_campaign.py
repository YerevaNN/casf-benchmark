"""Standalone expanded validation, preserving the failed campaign's budget."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from campaign import check_gpu_assignment, collect_budget, verify_deployment
from core import atomic_json, sha256
from numerics import decoder_policy
from orchestration import partition


def main():
    config_path = Path(sys.argv[1]).resolve()
    config = json.loads(config_path.read_text())
    root = Path(config['root'])
    directory = config_path.parent
    phase = 'verify_expanded_validation'
    try:
        manifest = json.loads((directory / 'manifest.json').read_text())
        for name, expected in manifest.items():
            if sha256(directory / name) != expected:
                raise ValueError('Expanded validation payload changed: ' + name)
        verify_deployment(root)
        assignment = None
        reports = []
        for kind in ['hf', 'vllm']:
            phase = 'validate_' + kind
            atomic_json(root / 'STATUS.json', {'state': 'running', 'phase': phase, 'job_id': os.environ['SLURM_JOB_ID'], 'gpu_count': 4, 'validation_ligands': len(config['validation_topology_ids']), 'updated_at': time.time()})
            env = dict(os.environ)
            env.pop('SLURM_TRES_PER_TASK', None)
            command = ['srun', '--ntasks=4', '--gpus-per-task=1', '--gpu-bind=single:1', '--distribution=block:block', '--cpu-bind=cores', '--cpus-per-task=16', '--kill-on-bad-exit=1', f'--output={directory}/{phase}-%j-%t.out', f'--error={directory}/{phase}-%j-%t.err', 'bash', str(directory / 'slot.sh'), str(config_path), kind]
            result = subprocess.run(command, env=env)
            budget = collect_budget(root, config)
            if result.returncode:
                raise RuntimeError(f'{phase} exited with {result.returncode}')
            assignment = check_gpu_assignment(root, phase, 4, assignment)
            workers = []
            for rank in range(4):
                report = json.loads((root / 'workers' / f'rank-{rank}' / 'results' / (phase + '.json')).read_text())
                if report['ordered_ligand_ids'] != partition(config['validation_topology_ids'], rank, 4):
                    raise ValueError('Validation ligand coverage changed')
                workers.append(report)
            reports.extend(workers)
            atomic_json(root / 'results' / (phase + '.json'), {'passed': True, 'workers': workers, 'budget': budget, 'ligands': len(config['validation_topology_ids'])})
        policy = decoder_policy(reports, config)
        atomic_json(root / 'results/decoder-selection.json', {'selected': policy, 'validation_config_sha256': sha256(config_path), 'coordinate_policy': config['coordinate_policy'], 'coverage': config['validation_topology_ids'], 'job_id': os.environ['SLURM_JOB_ID']})
        atomic_json(root / 'STATUS.json', {'state': 'validation_complete', 'job_id': os.environ['SLURM_JOB_ID'], 'decoder_policy': policy, 'budget': collect_budget(root, config), 'updated_at': time.time()})
    except BaseException as exc:
        collect_budget(root, config)
        atomic_json(root / 'STATUS.json', {'state': 'failed', 'phase': phase, 'job_id': os.environ['SLURM_JOB_ID'], 'error': repr(exc), 'traceback': traceback.format_exc(), 'updated_at': time.time()})
        raise


if __name__ == '__main__':
    main()
