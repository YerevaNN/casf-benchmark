"""Launch four replicas per phase, audit coverage, then choose one node-wide mode."""
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from core import atomic_json, read_manifest, sha256
from orchestration import aggregate_stage, choose_screen, partition

PHASES = ['hf_full', 'baseline_replay', 'screen_control', 'screen_a2', 'screen_a4', 'candidate_full']


def mirror_outputs(root, checkpoint):
    from azure_tables import queue_outputs
    # Cloud publication runs separately: never hold four idle GPUs while waiting
    # for a storage-service connection or a large verified transfer.
    queue_outputs(root, checkpoint)


def verify_deployment(root, manifest_name=None):
    manifest_path = root / (manifest_name or 'deployment_manifest.json')
    manifest = json.loads(manifest_path.read_text())
    files = {}
    for name, expected in manifest['files'].items():
        path = root / name
        if path.is_symlink() or sha256(path) != expected:
            raise ValueError('Wrong staged artifact: ' + name)
        stamp = path.stat()
        files[name] = {'sha256': expected, 'size': stamp.st_size, 'mtime_ns': stamp.st_mtime_ns}
    # Hash large artifacts once on the compute node, then workers verify this
    # job's receipt and file stamps instead of each rereading the full 8 GB.
    receipt = 'JOB_VERIFIED-' + os.environ['SLURM_JOB_ID'] + '.json' if manifest_name else 'JOB_VERIFIED.json'
    atomic_json(root / receipt, {'job_id': os.environ['SLURM_JOB_ID'], 'manifest_sha256': sha256(manifest_path), 'files': files})


def collect_budget(root, config):
    counts = Counter()
    workers = []
    for rank in range(config['world_size']):
        journal = root / 'workers' / f'rank-{rank}' / 'generation_budget.jsonl'
        local = Counter()
        keys = set()
        if journal.exists():
            for line in journal.read_text().splitlines():
                key = tuple(json.loads(line)['key'])
                if key in keys:
                    raise ValueError('Duplicate model call in worker budget journal')
                keys.add(key)
                local[key[0]] += key[3]
        counts.update(local)
        workers.append(dict(local))
    for stage, count in counts.items():
        if stage not in config['budget_limits'] or count > config['budget_limits'][stage]:
            raise ValueError('Combined four-GPU generation budget exceeded')
    budget = {'counts': dict(counts), 'total_new_attempts': sum(counts.values()), 'workers': workers, 'limits': config['budget_limits']}
    atomic_json(root / 'generation_budget.json', budget)
    return budget


def audit_outputs(root, config, phase):
    screen = phase.startswith('screen_')
    rows = read_manifest(root / ('inputs/optimization_100.csv' if screen else 'inputs/primary_1k.csv'), config['panel_hash'] if screen else config['primary_hash'])
    ordered_ids = [row['topology_id'] for row in rows]
    reports = []
    for rank in range(config['world_size']):
        base = root / 'workers' / f'rank-{rank}' / 'results'
        report = json.loads((base / (phase + '-timing.json')).read_text())
        directory = base / phase
        complete = json.loads((directory / 'COMPLETE.json').read_text())
        if any(complete[key] != report[key] for key in ['attempts', 'successes', 'eligible']):
            raise ValueError('Worker completion marker disagrees with phase report')
        expected = partition(ordered_ids, rank, config['world_size'])
        actual = {p.stem for p in directory.glob('*.json') if p.name != 'COMPLETE.json'}
        if actual != set(expected):
            raise ValueError('Worker ligand coverage changed')
        success, attempts = 0, 0
        for topology_id in expected:
            receipt = json.loads((directory / (topology_id + '.json')).read_text())
            if receipt['topology_id'] != topology_id or receipt['attempts'] != config['attempts_per_ligand']:
                raise ValueError('Worker attempt coverage changed')
            if sha256(directory / (topology_id + '.npz')) != receipt['sha256']:
                raise ValueError('Committed output checksum mismatch')
            attempts += receipt['attempts']
            success += receipt['successes']
        if attempts != report['attempts'] or success != report['successes']:
            raise ValueError('Worker report disagrees with committed attempts')
        reports.append(report)
    return reports, ordered_ids


def check_gpu_assignment(root, phase, world_size, previous):
    assignment = {}
    for rank in range(world_size):
        metadata = json.loads((root / 'workers' / f'rank-{rank}' / 'results' / ('environment-' + phase + '.json')).read_text())
        identity = metadata['gpu_uuid']
        assignment[rank] = metadata['visible_devices'] if identity == 'unavailable' else identity
    if len(set(assignment.values())) != world_size:
        raise ValueError('Workers are not bound to four distinct GPUs')
    if previous is not None and assignment != previous:
        raise ValueError('Physical GPU assignment changed between phases')
    return assignment


def main():
    config_path = Path(sys.argv[1]).resolve()
    config = json.loads(config_path.read_text())
    root = Path(config['root'])
    if int(os.environ['SLURM_NTASKS']) != config['world_size']:
        raise ValueError('Wrong four-GPU job allocation')
    began = time.time()
    phase = 'verify_deployment'
    try:
        verify_started = time.perf_counter()
        verify_deployment(root, config.get('deployment_manifest'))
        verification_seconds = time.perf_counter() - verify_started
        validation = json.loads((root / 'results/decoder-selection.json').read_text())
        if validation['validation_config_sha256'] != config['validation_config_sha256']:
            raise ValueError('Missing the frozen 112-ligand validation receipt')
        if validation['job_id'] != str(config['validation_job_id']):
            raise ValueError('The required validation job has not completed')
        for kind in ['hf', 'vllm']:
            validated = json.loads((root / 'results' / ('validate_' + kind + '.json')).read_text())
            if any(r['decoder_implementation_sha256'] != sha256(Path(__file__).parent / 'models.py') for r in validated['workers']):
                raise ValueError('The decoder implementation differs from the validated source')
        mirror_outputs(root, 'validation')
        screens = []
        gpu_assignment = None
        for phase in PHASES:
            collect_budget(root, config)
            atomic_json(root / 'STATUS.json', {'state': 'running', 'phase': phase, 'gpu_count': config['world_size'], 'job_id': os.environ['SLURM_JOB_ID'], 'started_at': began, 'updated_at': time.time()})
            env = dict(os.environ)
            env.pop('SLURM_TRES_PER_TASK', None)
            command = ['srun', f"--ntasks={config['world_size']}", '--gpus-per-task=1', '--gpu-bind=single:1', '--distribution=block:block', '--cpu-bind=cores', '--cpus-per-task=16', '--kill-on-bad-exit=1', f'--output={root}/slurm/{phase}-%j-%t.out', f'--error={root}/slurm/{phase}-%j-%t.err', str(Path(__file__).resolve().parent / 'slot.sh'), str(config_path), phase]
            started = time.perf_counter()
            result = subprocess.run(command, env=env)
            budget = collect_budget(root, config)
            if result.returncode:
                raise RuntimeError(f'Four-GPU phase {phase} failed with return code {result.returncode}')
            gpu_assignment = check_gpu_assignment(root, phase, config['world_size'], gpu_assignment)
            if phase == 'baseline_replay':
                rows = read_manifest(root / 'inputs/primary_1k.csv', config['primary_hash'])
                ordered = [row['topology_id'] for row in rows]
                workers = []
                for rank in range(config['world_size']):
                    report = json.loads((root / 'workers' / f'rank-{rank}' / 'results/baseline_replay.json').read_text())
                    if report['ordered_ligand_ids'] != partition(ordered, rank, config['world_size']) or report['attempts'] != 250000:
                        raise ValueError('Full baseline replay coverage changed')
                    workers.append(report)
                if not all(r['passed'] and r['scalar_fallback_passed'] for r in workers):
                    raise ValueError('Baseline numerical replay failed')
                atomic_json(root / 'results/baseline_replay.json', {'passed': True, 'attempts': 1000000, 'new_qwen_attempts': 0, 'workers': workers, 'wall_seconds': time.perf_counter() - started})
                if not all(r['batched_passed'] for r in workers):
                    validation['selected'].update({'decoder_chunk': 1, 'coordinate_atol': config['reference_coordinate_atol'], 'batched_eligible': False, 'tf32_enabled': True, 'reason': 'Full-baseline replay exceeded the fixed bound; use reference-preserving scalar decoding.'})
                    validation['baseline_replay_withdrew_batching'] = True
                    atomic_json(root / 'results/decoder-selection.json', validation)
                mirror_outputs(root, phase)
                continue
            if phase.startswith('smoke_'):
                workers = [json.loads((root / 'workers' / f'rank-{rank}' / 'results' / (phase + '.json')).read_text()) for rank in range(config['world_size'])]
                if not all(r['passed'] for r in workers):
                    raise ValueError('A GPU smoke correctness gate failed')
                atomic_json(root / 'results' / (phase + '.json'), {'passed': True, 'gpu_count': config['world_size'], 'workers': workers, 'wall_seconds': time.perf_counter() - started, 'cumulative_budget': budget})
                continue
            reports, ordered_ids = audit_outputs(root, config, phase)
            expected = len(ordered_ids) * config['attempts_per_ligand']
            report = aggregate_stage(phase, reports, time.perf_counter() - started, expected)
            report['ordered_ligand_ids'] = ordered_ids
            report['coverage_verified'] = True
            atomic_json(root / 'results' / (phase + '.json'), report)
            if phase.startswith('screen_'):
                screens.append(report)
            if phase == 'screen_a4':
                selected = choose_screen(screens, config['screen_min_relative_gain'])
                atomic_json(root / 'results/selection.json', {'selected': selected, 'screens': screens, 'mode_b': config['mode_b'], 'minimum_relative_gain': config['screen_min_relative_gain']})
            mirror_outputs(root, phase)
        hf = json.loads((root / 'results/hf_full.json').read_text())
        candidate = json.loads((root / 'results/candidate_full.json').read_text())
        selected = json.loads((root / 'results/selection.json').read_text())
        report = {'gpu_count': config['world_size'], 'hf': hf, 'candidate': candidate, 'selection': selected, 'decoder_selection': json.loads((root / 'results/decoder-selection.json').read_text()), 'baseline_replay': {'attempts': 1000000, 'new_qwen_attempts': 0, 'passed': True}, 'budget': collect_budget(root, config), 'one_time_artifact_verification_seconds': verification_seconds, 'campaign_wall_seconds': time.time() - began, 'complete_wall_speedup': hf['wall_seconds'] / candidate['wall_seconds'], 'successful_throughput_ratio': candidate['successful_conformers_per_second'] / hf['successful_conformers_per_second'], 'limitations': ['One full run per implementation; tiny differences are not statistically established.', '100-ligand neutral screen, 25 ligands per GPU; rare charges checked by baseline replay.', 'Mode B skipped: no verified shared-stream integration in this pilot.', 'Each screen is a separate Slurm phase; all model reloads and warmups are included in its complete wall time.', 'Generation intervals include host work; no claim of exclusive Qwen kernel time.']}
        atomic_json(root / 'REPORT.json', report)
        lines = ['Four-B200 paper-pair throughput pilot', '', 'Implementation | GPUs | Attempts | Successes | Complete seconds | Successes/second', '--- | ---: | ---: | ---: | ---: | ---:']
        for label, row in [('Basic Hugging Face', hf), ('Selected candidate', candidate)]:
            lines.append(f"{label} | {config['world_size']} | {row['attempts']} | {row['successes']} | {row['wall_seconds']:.2f} | {row['successful_conformers_per_second']:.3f}")
        lines += ['', f"Complete wall speedup: {report['complete_wall_speedup']:.3f}x", f"New sampled generations: {report['budget']['total_new_attempts']:,}", '', *report['limitations']]
        (root / 'REPORT.txt').write_text('\n'.join(lines) + '\n')
        atomic_json(root / 'STATUS.json', {'state': 'complete', 'gpu_count': config['world_size'], 'updated_at': time.time(), 'report': str(root / 'REPORT.json')})
        mirror_outputs(root, 'complete')
    except BaseException as exc:
        atomic_json(root / 'STATUS.json', {'state': 'failed', 'phase': phase, 'error': repr(exc), 'traceback': traceback.format_exc(), 'updated_at': time.time(), 'note': 'Stopped; no automatic retry, refill or additional generation.'})
        raise


if __name__ == '__main__':
    main()
