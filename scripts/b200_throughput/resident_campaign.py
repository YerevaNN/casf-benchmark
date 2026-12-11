"""Run bounded four-GPU sessions and retain all outcomes and budget journals."""
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

from campaign import verify_deployment
from core import atomic_json, sha256
from optimization_metrics import aggregate_loss
from resident_experiment import compare_outputs


def charged_attempts(root):
    charged = Counter()
    for journal in (Path(root) / 'workers').glob('rank-*/sessions/*/generation_budget.jsonl'):
        keys = [tuple(json.loads(line)['key']) for line in journal.read_text().splitlines()]
        if len(keys) != len(set(keys)):
            raise ValueError('Resident budget has duplicate reservations')
        for stage, ligand, begin, count in keys:
            if count <= 0:
                raise ValueError('Invalid generation reservation count')
            charged[stage] += count
    return charged


def previous_attempts(campaign):
    total = campaign.get('previously_charged_attempts', 0)
    for job in campaign.get('previous_jobs', []):
        actual = sum(charged_attempts(job['root']).values())
        if actual > job['maximum_new_attempts']:
            raise ValueError('Previous job exceeded its reserved generation budget')
        total += actual
    return total


def collect(root, config):
    session = config['resident_session']
    workers = [json.loads((root / f'workers/rank-{i}/sessions/{session}/results/RESIDENT_REPORT.json').read_text())
               for i in range(4)]
    if any(w['state'] != 'complete' for w in workers) or len({w['gpu_uuid'] for w in workers}) != 4:
        raise ValueError('Resident session lost distinct four-GPU coverage')
    expected = set(config['validation_topology_ids'])
    ids = [ligand for w in workers for ligand in w['rounds'][0]['ordered_ligand_ids']]
    if len(ids) != len(expected) or set(ids) != expected:
        raise ValueError('Resident panel ligand coverage changed')
    rounds = []
    for index, specification in enumerate(config['resident_rounds']):
        parts = [w['rounds'][index] for w in workers]
        if any(p['name'] != specification['name'] for p in parts):
            raise ValueError('Resident round identities changed')
        rounds.append({'name': specification['name'], 'settings': specification,
            'attempts': sum(p['attempts'] for p in parts),
            'successes': sum(p['successes'] for p in parts),
            'max_worker_seconds': max(p['wall_seconds'] for p in parts),
            'four_gpu_window_seconds': max(p['finished_at_unix'] for p in parts) - min(p['started_at_unix'] for p in parts),
            'max_generation_call_seconds': max(p['generation_call_seconds'] for p in parts),
            'worker_batch_updates': [p.get('batch_updates') for p in parts],
            'comparison': [p.get('comparison') for p in parts]})
    distributions = []
    for worker in workers:
        audit = worker['scalar_audit']
        path = Path(audit['distributions_path'])
        if sha256(path) != audit['distributions_sha256']:
            raise ValueError('Resident scalar distributions changed')
        with np.load(path) as data:
            distributions.append({k: data[k].copy() for k in data.files})
    return {'state': 'complete', 'session': session, 'ligands': len(ids),
        'max_model_and_preflight_load_seconds': max(w['model_and_preflight_load_seconds'] for w in workers),
        'rounds': rounds, 'minimum_free_vram_fraction': min(w['minimum_free_vram_fraction'] for w in workers),
        'scalar_loss': aggregate_loss([w['scalar_audit']['loss'] for w in workers], distributions),
        'new_attempts': sum(w['total_new_attempts'] for w in workers),
        'note': f'{len(ids)}-ligand screening timings. No full1M timing or 3x production claim.'}


def main():
    root = Path(sys.argv[1])
    campaign = json.loads((root / 'CAMPAIGN_CONFIG.json').read_text())
    if len(campaign['sessions']) != 2:
        raise ValueError('Expected a paired baseline and candidate resident session')
    manifest = json.loads((root / 'source-manifest.json').read_text())
    for name, digest in manifest.items():
        if sha256(root / name) != digest:
            raise ValueError('Frozen resident payload changed: ' + name)
    atomic_json(root / ('VERIFIED-' + os.environ['SLURM_JOB_ID'] + '.json'), {'code': manifest})
    base = json.loads((root / campaign['sessions'][0]).read_text())
    prior = previous_attempts(campaign)
    planned = sum(len(c['validation_topology_ids']) * c['attempts_per_ligand'] * len(c['resident_rounds'])
                  for c in [json.loads((root / name).read_text()) for name in campaign['sessions']])
    if (planned > campaign['maximum_new_attempts'] or
            prior + planned > campaign.get('cumulative_attempts_ceiling', prior + planned)):
        raise ValueError('Planned resident work exceeds the cumulative budget')
    verify_deployment(Path(base['source_root']), base['deployment_manifest'])
    sessions = []
    for relative in campaign['sessions']:
        path = root / relative
        config = json.loads(path.read_text())
        tag = config['resident_session']
        required = config['storage_floor_bytes'] + campaign.get('minimum_start_headroom_bytes', 0)
        if shutil.disk_usage(root).free < required:
            sessions.append({'session': tag, 'state': 'failed_before_sampling',
                             'reason': 'Insufficient shared-storage headroom for the bounded session'})
            break
        atomic_json(root / 'STATUS.json', {'state': 'running', 'session': tag,
                    'job_id': os.environ['SLURM_JOB_ID'], 'updated_at': time.time()})
        env = dict(os.environ)
        env.pop('SLURM_TRES_PER_TASK', None)
        began = time.perf_counter()
        command = ['srun', '--ntasks=4', '--gpus-per-task=1', '--gpu-bind=single:1',
                   '--distribution=block:block', '--cpu-bind=cores', '--cpus-per-task=16',
                   '--kill-on-bad-exit=1', f'--output={root}/slurm/{tag}-%j-%t.out',
                   f'--error={root}/slurm/{tag}-%j-%t.err',
                   'bash', str(root / 'resident_slot.sh'), str(path)]
        result = subprocess.run(command, env=env)
        if result.returncode:
            sessions.append({'session': tag, 'state': 'failed', 'returncode': result.returncode,
                             'allocation_step_seconds': time.perf_counter() - began})
            break
        report = collect(root, config)
        report['allocation_step_seconds'] = time.perf_counter() - began
        sessions.append(report)
        atomic_json(root / 'SESSION_REPORTS.json', {'sessions': sessions})
    charged = charged_attempts(root)
    if sum(charged.values()) > campaign['maximum_new_attempts']:
        raise ValueError('Resident campaign exceeded its bounded budget')
    cumulative = prior + sum(charged.values())
    if cumulative > campaign.get('cumulative_attempts_ceiling', cumulative):
        raise ValueError('Resident recovery exceeded the original cumulative budget')
    complete = len(sessions) == len(campaign['sessions']) and all(s['state'] == 'complete' for s in sessions)
    schedule_comparison = None
    if complete:
        baseline, candidate = sessions
        comparisons = []
        for rank in range(4):
            directory = root / f'workers/rank-{rank}/sessions'
            control = directory / baseline['session'] / 'results' / baseline['rounds'][0]['name']
            changed = directory / candidate['session'] / 'results' / candidate['rounds'][0]['name']
            for path in control.glob('*.npz'):
                comparisons.append(compare_outputs(changed / path.name, path))
        control_fraction = baseline['rounds'][0]['successes'] / baseline['rounds'][0]['attempts']
        changed_fraction = candidate['rounds'][0]['successes'] / candidate['rounds'][0]['attempts']
        schedule_comparison = {
            'ligands_compared': len(comparisons),
            'different_token_streams': sum(c['different_token_streams'] for c in comparisons),
            'status_mismatches': sum(c['status_mismatches'] for c in comparisons),
            'coordinates_bitwise_equal': all(c['coordinates_bitwise_equal'] for c in comparisons),
            'v22_panel_valid_fraction': control_fraction,
            'larger_batch_panel_valid_fraction': changed_fraction,
            'valid_fraction_drop': control_fraction - changed_fraction,
            'valid_fraction_drop_limit': base['valid_fraction_drop_limit'],
            'valid_fraction_guard_passed': control_fraction - changed_fraction <= base['valid_fraction_drop_limit'],
            'note': 'Changed batching may change sampled tokens. Each session separately passed exact native/repeat comparison and its own paired scalar audit.'}
        if len(comparisons) != len(base['validation_topology_ids']):
            raise ValueError('Cross-schedule comparison lost ligand coverage')
        if campaign.get('require_exact_cross_schedule'):
            schedule_comparison['exact_outputs_required'] = True
            schedule_comparison['exact_outputs_passed'] = (
                schedule_comparison['different_token_streams'] == 0
                and schedule_comparison['status_mismatches'] == 0
                and schedule_comparison['coordinates_bitwise_equal'])
            complete = complete and schedule_comparison['exact_outputs_passed']
    report = {'state': 'complete' if complete else 'failed',
        'job_id': os.environ['SLURM_JOB_ID'], 'sessions': sessions,
        'new_attempts_by_round': dict(charged), 'charged_new_attempts': sum(charged.values()),
        'charged_attempts_cumulative': cumulative,
        'cross_schedule_comparison': schedule_comparison,
        'target': campaign['target'], 'updated_at': time.time(),
        'azure_publication': 'preserve for outbox; no destination/authentication configured'}
    atomic_json(root / 'SMALL_EXPERIMENT_REPORT.json', report)
    atomic_json(root / 'STATUS.json', {k: report[k] for k in ['state', 'job_id', 'updated_at']})
    print(json.dumps(report), flush=True)
    if not complete:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
