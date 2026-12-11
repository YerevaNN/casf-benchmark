"""Measure complete full runs, audit their scalar loss, and stop at the target."""
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from campaign import verify_deployment
from core import atomic_json, read_manifest, sha256, shard_rows
from optimization_metrics import aggregate_loss

SCHEDULER_KEYS = ['active_sequences', 'max_num_batched_tokens', 'max_model_len',
                  'gpu_memory_utilization', 'cudagraph_capture_sizes', 'compilation_config',
                  'max_cudagraph_capture_size', 'vllm_multiprocessing',
                  'pause_request_admission', 'async_scheduling', 'defer_cuda_init',
                  'vllm_multiprocessing_method', 'disable_engine_log_stats', 'compress_outputs',
                  'skip_empty_gumbel_tiles', 'cache_package_distributions',
                  'cache_immutable_import_stats', 'sampling_params_skip_clone', 'memory_monitor_backend',
                  'scheduler_cls', 'backend_final_only', 'enable_prefix_caching', 'fast_decode_allocation',
                  'metadata_cache_workers', 'fail_fast_vram', 'preflight_decoder_memory',
                  'cache_vllm_environment', 'cache_vllm_import_metadata', 'ligand_order']


def launch(root, config_path, name, phase):
    env = dict(os.environ)
    env.pop('SLURM_TRES_PER_TASK', None)
    command = ['srun', '--ntasks=4', '--gpus-per-task=1', '--gpu-bind=single:1',
        '--distribution=block:block', '--cpu-bind=cores', '--cpus-per-task=16', '--kill-on-bad-exit=1',
        f'--output={root}/slurm/{name}-{phase}-%j-%t.out',
        f'--error={root}/slurm/{name}-{phase}-%j-%t.err',
        str(Path(__file__).parent / 'optimization_full_slot.sh'), str(config_path), phase]
    if json.loads(Path(config_path).read_text()).get('reuse_allocation', False):
        command.insert(1, '--overlap')
    began = time.perf_counter()
    result = subprocess.run(command, env=env)
    return result.returncode, time.perf_counter() - began


def full_receipts(root, config):
    rows = read_manifest(Path(config['source_root']) / 'inputs/primary_1k.csv', config['primary_hash'])
    name = config['experiment']['name']
    workers = []
    uuids = []
    for rank in range(4):
        base = root / 'workers' / f'rank-{rank}'
        directory = base / 'results' / name
        worker = json.loads((directory / 'COMPLETE.json').read_text())
        expected = [r['topology_id'] for r in shard_rows(rows, rank, config.get('ligand_order', 'manifest'))]
        if worker['ordered_ligand_ids'] != expected or worker['attempts'] != 250000:
            raise ValueError('Full-run attempt coverage changed')
        attempts = successes = 0
        for ligand in expected:
            receipt = json.loads((directory / (ligand + '.json')).read_text())
            if receipt['attempts'] != 1000 or receipt['sha256'] != sha256(directory / (ligand + '.npz')):
                raise ValueError('Full-run output checksum/coverage failed')
            attempts += receipt['attempts']
            successes += receipt['successes']
        if attempts != worker['attempts'] or successes != worker['successes'] or not worker['tf32_enabled']:
            raise ValueError('Full-run totals or precision changed')
        environment = json.loads((base / ('environment-' + name + '-generate.json')).read_text())
        uuids.append(environment['gpu_uuid'])
        workers.append(worker)
    if len(set(uuids)) != 4:
        raise ValueError('Full-run workers do not own four distinct GPUs')
    return workers, uuids


def collect_loss(root, config):
    name = config['experiment']['name']
    workers, arrays = [], []
    for rank in range(4):
        base = root / 'workers' / f'rank-{rank}' / 'results'
        report = json.loads((base / (name + '-loss.json')).read_text())
        path = base / (name + '-loss.npz')
        if report['attempts'] != 250000 or sha256(path) != report['loss_arrays_sha256']:
            raise ValueError('Scalar audit coverage or checksum changed')
        workers.append(report)
        with np.load(path) as data:
            arrays.append({key: data[key].copy() for key in data.files})
    return aggregate_loss([w['loss'] for w in workers], arrays)


def collect_budget(root):
    counts = Counter()
    for rank in range(4):
        path = root / 'workers' / f'rank-{rank}' / 'generation_budget.jsonl'
        if not path.exists():
            continue
        keys = set()
        for line in path.read_text().splitlines():
            key = tuple(json.loads(line)['key'])
            if key in keys:
                raise ValueError('Duplicate attempt reservation')
            keys.add(key)
            counts[key[0]] += key[3]
    if any(v > 1000000 for v in counts.values()):
        raise ValueError('A full experiment exceeded one million attempts')
    result = {'new_attempts_by_experiment': dict(counts), 'new_attempts_total': sum(counts.values()),
              'original_pilot_attempts': 2300912}
    atomic_json(root / 'generation_budget.json', result)
    return result


def write_report(root, config, experiments, replay, state):
    payload = {'state': state, 'targets': {'maximum_full_seconds': config['target_full_seconds'],
        'ten_times_hf_seconds': config['hf_baseline_seconds'] / 10},
        'hf_baseline_seconds': config['hf_baseline_seconds'],
        'previous_candidate_seconds': config['previous_candidate_seconds'],
        'decoder_replay': replay, 'experiments': experiments, 'budget': collect_budget(root),
        'azure_publication': 'awaiting_connection', 'updated_at': time.time()}
    atomic_json(root / 'OPTIMIZATION_REPORT.json', payload)
    lines = ['Four-B200 optimization campaign', '',
        'Full-run complete wall includes worker imports, model initialization, decoder warmup, all generation, parsing, decoding, output finalization and terminal checksum/coverage verification.',
        'Scalar-reference quality audits are reported separately and generate zero new samples.', '',
        'Experiment | State | Complete seconds | Speedup vs HF | Speedup vs prior candidate | Valid outputs | Max coordinate error A | Eligible']
    for row in experiments:
        lines.append(f"{row['name']} | {row['state']} | {row.get('wall_seconds', 0):.3f} | {row.get('speedup_vs_hf', 0):.3f} | {row.get('speedup_vs_previous_candidate', 0):.3f} | {row.get('successes', '')} | {row.get('loss', {}).get('max_abs_difference', '')} | {row.get('eligible', False)}")
    lines += ['', 'Preferred coordinate bound: 0.01 A. Permissive comparison bound: 0.05 A. Exact graph/stereo/charge/H matching and TF32 stay enabled.',
        'Any one-time package metadata cache build is recorded separately and added to the cold full wall for the strict target decision.',
        'Threshold exceedance counts, raw-coordinate RMSD/displacement distributions, bond-length drift and robust chiral-volume sign flips are in the JSON report.',
        'Validity is strict parser/graph agreement plus finite coordinates; geometry loss is paired with the scalar decoder on the SAME generated codes. HF and changed vLLM schedules may sample different token streams.',
        'The full input set remains the frozen 1,000 ChEMBL ligands, 1,000 attempts per ligand, four disjoint 250-ligand shards.',
        'All scientific outputs remain on shared project storage. Azure publication awaits destination/authentication.']
    (root / 'OPTIMIZATION_REPORT.txt').write_text('\n'.join(lines) + '\n')
    return payload


def main():
    config_path = Path(sys.argv[1]).resolve()
    config = json.loads(config_path.read_text())
    root = Path(config['optimization_root'])
    manifest = json.loads((root / config['source_manifest']).read_text())
    for name, digest in manifest.items():
        if sha256(root / name) != digest:
            raise ValueError('Frozen full-run payload changed: ' + name)
    verify_deployment(Path(config['source_root']), config['deployment_manifest'])
    atomic_json(root / ('VERIFIED-' + os.environ['SLURM_JOB_ID'] + '.json'), {'code': manifest})
    replay = json.loads((root / 'results/decoder_selection.json').read_text())
    if replay['selected'] is None:
        raise ValueError('No decoder passed the million-attempt loss audit')
    selected = replay['selected']
    if selected['variant']['graph'] and max(w['peak_gpu_bytes'] for w in selected['workers']) > config['maximum_decoder_graph_bytes']:
        # The replay has no Qwen KV cache. Leave enough room for that cache in
        # full generation instead of selecting a graph pool that cannot fit.
        alternatives = [r for r in replay['variants'] if r.get('eligible') and not r['variant']['graph']]
        selected = min(alternatives, key=lambda r: r['max_worker_wall_seconds'])
    atomic_json(root / 'results/full_decoder_selection.json', {'selected': selected,
        'replay_selection': replay['selected']['variant'], 'maximum_decoder_graph_bytes': config['maximum_decoder_graph_bytes']})
    proofs = {r['variant']['name']: r for r in replay['variants']}
    graph_proof = proofs.get('graph_scalar', {})
    config['reference_graph_verified'] = (graph_proof.get('state') == 'complete'
        and graph_proof['loss']['status_mismatches'] == 0
        and graph_proof['loss']['max_abs_difference'] == 0.)
    experiments = []
    gpu_assignment = None
    for index, specification in enumerate(config['full_experiments']):
        if index >= config['minimum_full_experiments'] and any(r.get('goal_reached') for r in experiments):
            break
        name = specification['name']
        decoder_name = specification.get('decoder', 'selected')
        proof = selected if decoder_name == 'selected' else proofs[decoder_name]
        if not proof.get('eligible'):
            experiments.append({'name': name, 'state': 'skipped_decoder_loss_gate', 'decoder': decoder_name})
            continue
        resolved = {**config, **specification.get('settings', {}), 'experiment': dict(specification)}
        if specification.get('reuse_best_schedule'):
            previous = [r for r in experiments if r.get('eligible')]
            if previous:
                best = min(previous, key=lambda r: r['wall_seconds'])
                for key in SCHEDULER_KEYS:
                    resolved.pop(key, None)
                resolved.update(best['resolved_scheduler'])
                resolved['experiment']['ligand_group_size'] = best['experiment']['ligand_group_size']
        resolved['decoder_chunk'] = proof['variant']['chunk']
        resolved['decoder_graph'] = proof['variant']['graph']
        resolved['optimization_worker_limits'] = {**config.get('optimization_worker_limits', {}),
            **{e['name']: 250000 for e in config['full_experiments']}}
        resolved['environment_tag'] = name + '-generate'
        metadata_preparation = 0.
        if resolved.get('cache_package_distributions'):
            cache = json.loads((root / 'results/package-distribution-cache-preparation.json').read_text())
            if cache['sha256'] != resolved['package_distribution_cache_sha256']:
                raise ValueError('Metadata-cache preparation receipt changed')
            metadata_preparation = cache['native_scan_seconds']
        actual_path = root / 'resolved' / (name + '.json')
        atomic_json(actual_path, resolved)
        atomic_json(root / 'STATUS.json', {'state': 'running', 'phase': name, 'kind': 'generate',
            'job_id': os.environ['SLURM_JOB_ID'], 'updated_at': time.time()})
        started = time.perf_counter()
        returncode, step_seconds = launch(root, actual_path, name, 'generate')
        if returncode:
            experiments.append({'name': name, 'state': 'generation_failed', 'returncode': returncode,
                                'wall_seconds': step_seconds, 'experiment': specification})
            write_report(root, config, experiments, replay, 'running')
            continue
        workers, assignment = full_receipts(root, resolved)
        if gpu_assignment is not None and assignment != gpu_assignment:
            raise ValueError('Physical GPU assignment changed between experiments')
        gpu_assignment = assignment
        wall = time.perf_counter() - started
        successes = sum(w['successes'] for w in workers)
        row = {'name': name, 'state': 'generation_complete', 'attempts': 1000000, 'successes': successes,
            'wall_seconds': wall, 'slurm_step_seconds': step_seconds,
            'metadata_cache_preparation_seconds': metadata_preparation,
            'wall_seconds_including_metadata_cache_preparation': wall + metadata_preparation,
            'successes_per_second': successes / wall,
            'speedup_vs_hf': config['hf_baseline_seconds'] / wall,
            'speedup_vs_previous_candidate': config['previous_candidate_seconds'] / wall,
            'experiment': resolved['experiment'],
            'resolved_scheduler': {k: resolved[k] for k in SCHEDULER_KEYS if k in resolved},
            'decoder': proof['variant'], 'workers': workers,
            'failure_counts': dict(sum((Counter(w['failure_counts']) for w in workers), Counter())),
            'resolved_config_sha256': sha256(actual_path)}
        experiments.append(row)
        write_report(root, config, experiments, replay, 'running')
        resolved['environment_tag'] = name + '-audit'
        audit_path = root / 'resolved' / (name + '-audit.json')
        atomic_json(audit_path, resolved)
        atomic_json(root / 'STATUS.json', {'state': 'running', 'phase': name, 'kind': 'scalar_loss_audit',
            'job_id': os.environ['SLURM_JOB_ID'], 'updated_at': time.time()})
        returncode, audit_seconds = launch(root, audit_path, name, 'audit')
        row['audit_wall_seconds'] = audit_seconds
        if returncode:
            row.update({'state': 'audit_failed', 'audit_returncode': returncode, 'eligible': False})
        else:
            loss = collect_loss(root, resolved)
            row.update({'state': 'complete', 'loss': loss,
                'preferred_bound_passed': loss['max_abs_difference'] <= config['preferred_coordinate_atol'],
                'permissive_bound_passed': loss['max_abs_difference'] <= config['permissive_coordinate_atol'],
                'eligible': loss['status_mismatches'] == 0 and loss['finite_masks_equal']
                    and loss['max_abs_difference'] <= config['permissive_coordinate_atol']
                    and loss['robust_chiral_volume_sign_flips'] == 0
                    and successes / 1000000 >= config['reference_valid_fraction'] - config['valid_fraction_drop_limit']})
            row['goal_reached'] = row['eligible'] and wall + metadata_preparation <= config['target_full_seconds']
        atomic_json(root / 'results' / (name + '.json'), row)
        write_report(root, config, experiments, replay, 'running')
    achieved = any(r.get('goal_reached') for r in experiments)
    write_report(root, config, experiments, replay, 'goal_reached' if achieved else 'further_optimization_needed')
    atomic_json(root / 'STATUS.json', {'state': 'goal_reached' if achieved else 'further_optimization_needed',
        'job_id': os.environ['SLURM_JOB_ID'], 'updated_at': time.time(),
        'report': str(root / 'OPTIMIZATION_REPORT.json')})


if __name__ == '__main__':
    main()
