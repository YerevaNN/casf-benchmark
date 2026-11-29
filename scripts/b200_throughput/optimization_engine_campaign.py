"""Gate engine-process alternatives, then measure qualified full-million runs."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from campaign import verify_deployment
from core import atomic_json, read_manifest, sha256
from optimization_full_campaign import collect_budget, launch


def main():
    config = json.loads(Path(sys.argv[1]).read_text())
    root, previous = Path(config['optimization_root']), Path(config['previous_optimization_root'])
    prior = json.loads((previous / 'OPTIMIZATION_REPORT.json').read_text())
    if any(row.get('goal_reached') for row in prior['experiments']):
        atomic_json(root / 'STATUS.json', {'state': 'skipped_existing_target', 'previous_root': str(previous)})
        return
    if prior['state'] != 'further_optimization_needed':
        raise RuntimeError('Previous campaign did not reach a reviewed terminal state')
    manifest = json.loads((root / config['source_manifest']).read_text())
    for name, digest in manifest.items():
        if sha256(root / name) != digest:
            raise ValueError('Frozen engine-trial payload changed: ' + name)
    verify_deployment(Path(config['source_root']), config['deployment_manifest'])
    atomic_json(root / ('VERIFIED-' + os.environ['SLURM_JOB_ID'] + '.json'), {'code': manifest})
    eligible = [row for row in prior['experiments'] if row.get('eligible')]
    if not eligible:
        raise ValueError('No eligible previous full run to establish scheduler settings')
    best = min(eligible, key=lambda row: row['wall_seconds'])
    if sha256(previous / 'resolved' / (best['name'] + '.json')) != best['resolved_config_sha256']:
        raise ValueError('Selected previous scheduler configuration changed')
    atomic_json(root / 'results/previous_best.json', {'report_sha256': sha256(previous / 'OPTIMIZATION_REPORT.json'),
        'previous_attempts': prior['budget']['new_attempts_total'], 'selected': best})
    rows = read_manifest(Path(config['source_root']) / 'inputs/primary_1k.csv', config['primary_hash'])
    panel = set(config['validation_topology_ids'])
    if len(panel) < 100 or not panel <= {row['topology_id'] for row in rows}:
        raise ValueError('Engine repeatability panel lost frozen ligand coverage')
    qualified, gates = [], []
    for variant in config['engine_variants']:
        name = variant['name']
        settings = {**best['resolved_scheduler'], **variant['settings']}
        experiment = {'name': name, 'decoder': best['decoder']['name'],
            'ligand_group_size': best['experiment']['ligand_group_size'],
            'overlap': variant.get('overlap', False),
            'settings': settings}
        resolved = {**config, **settings, 'gate_name': name + '-gate',
                    'environment_tag': name + '-gate', 'experiment': experiment}
        path = root / 'resolved' / (name + '-gate.json')
        atomic_json(path, resolved)
        atomic_json(root / 'STATUS.json', {'state': 'running', 'phase': name, 'kind': 'seed_repeat_gate',
            'job_id': os.environ['SLURM_JOB_ID'], 'updated_at': time.time()})
        code, seconds = launch(root, path, name, 'gate')
        result = {'name': name, 'returncode': code, 'gate_wall_seconds': seconds,
                  'resolved_config_sha256': sha256(path), 'eligible_for_full_run': False}
        if code == 0:
            workers = []
            for rank in range(4):
                expected = [r['topology_id'] for r in rows[rank::4] if r['topology_id'] in panel]
                worker = json.loads((root / 'workers' / f'rank-{rank}' / 'results' /
                                     (resolved['gate_name'] + '.json')).read_text())
                if (worker['state'] != 'passed' or not worker['token_repeat_exact']
                        or worker['ordered_ligand_ids'] != expected or worker['attempts'] != len(expected) * 2000):
                    raise ValueError('Seeded engine gate coverage or repeatability changed')
                workers.append(worker)
            if len({worker['engine_precision'][0]['gpu_uuid'] for worker in workers}) != 4:
                raise ValueError('Seeded engine gate does not own four distinct GPUs')
            result.update({'eligible_for_full_run': True, 'workers': workers,
                           'attempts': sum(worker['attempts'] for worker in workers)})
            qualified.append(experiment)
        gates.append(result)
        atomic_json(root / 'ENGINE_GATE_REPORT.json', {'gates': gates, 'budget': collect_budget(root),
            'previous_root': str(previous), 'updated_at': time.time()})
    if not qualified:
        atomic_json(root / 'STATUS.json', {'state': 'no_engine_variant_passed', 'job_id': os.environ['SLURM_JOB_ID']})
        return
    config.update({'full_experiments': qualified, 'minimum_full_experiments': len(qualified)})
    path = root / 'qualified-full-config.json'
    atomic_json(path, config)
    subprocess.run([sys.executable, str(Path(__file__).with_name('optimization_full_campaign.py')),
                    str(path)], check=True)


if __name__ == '__main__':
    main()
