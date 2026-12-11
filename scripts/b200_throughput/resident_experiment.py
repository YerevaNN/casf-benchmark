"""Bounded resident-worker trials; cold startup and warm chunk timing stay separate."""
import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np

from core import Budget, Parser, atomic_json, load_tokens, save_tokens, sha256, store_ligand, unpack_ids
from optimization_metrics import aggregate_loss, geometry_indices, paired_loss


def compare_outputs(candidate, reference):
    """Compare the same ligand/attempt identities, including invalid-output masks."""
    for path in [candidate, reference]:
        receipt = json.loads(path.with_suffix('.json').read_text())
        if sha256(path) != receipt['sha256']:
            raise ValueError('Saved comparison output checksum changed')
    with np.load(candidate) as left, np.load(reference) as right:
        if left['attempt_index'].tolist() != right['attempt_index'].tolist():
            raise ValueError('Comparison attempt identities changed')
        if left['seeds'].tolist() != right['seeds'].tolist():
            raise ValueError('Comparison seeds changed')
        a, b = unpack_ids(left['ids'], left['offsets']), unpack_ids(right['ids'], right['offsets'])
        tokens = sum(x != y for x, y in zip(a, b))
        if len(a) != len(b):
            raise ValueError('Comparison attempt counts differ')
        statuses = int(np.count_nonzero(left['status'] != right['status']))
        if left['coordinates'].shape != right['coordinates'].shape:
            raise ValueError('Comparison coordinate shapes differ')
        exact = bool(np.array_equal(left['coordinates'].view(np.uint32),
                                    right['coordinates'].view(np.uint32)))
    return {'different_token_streams': tokens, 'status_mismatches': statuses,
            'coordinates_bitwise_equal': exact}


def barrier(config, tag):
    directory = Path(config['optimization_root']) / 'barriers' / config['resident_session'] / tag
    atomic_json(directory / ('rank-' + os.environ['SLURM_PROCID'] + '.json'), {'ready': True})
    deadline = time.monotonic() + config['barrier_timeout_seconds']
    while not all((directory / f'rank-{i}.json').exists() for i in range(4)):
        if time.monotonic() >= deadline:
            raise RuntimeError('Resident round synchronization timed out')
        time.sleep(.1)


def run_round(config, root, tops, engine, decoder, parser, memory, stream, spec, budget):
    import torch
    tag = spec['name']
    stage = root / 'results' / tag
    if stage.exists():
        raise RuntimeError('Refusing to repeat an existing resident round')
    batch_before = None
    if config.get('batch_request_updates'):
        batch_before = engine.model.collective_rpc('throughput_batch_update_mode',
            args=(spec.get('batch_request_updates', False),))[0]
    barrier(config, tag)
    began, started_unix = time.perf_counter(), time.time()
    engine.model.collective_rpc('throughput_execution_mode', args=(spec.get('execution_tuning', False),))
    engine.set_allocation_enabled(spec.get('allocation_shortcut', True))
    engine.reset_prefix_cache()
    records, pending = [], deque()
    generation_seconds = 0.
    cleanup_seconds = 0.

    def process(group, generated, seconds):
        result = []
        with torch.cuda.stream(stream):
            for top, ids in zip(group, generated):
                parsed, parse_seconds = parser.batch(ids, top)
                statuses, xyz, metrics = decoder.batched(top, parsed)
                metrics.update(parse_seconds=parse_seconds, generation_group_seconds=seconds)
                result.append(store_ligand(stage, top, ids, statuses, xyz, metrics,
                    config['seed_base'], compressed=False))
        return result

    with ThreadPoolExecutor(max_workers=1) as processor:
        size = config['experiment']['ligand_group_size']
        for begin in range(0, len(tops), size):
            if shutil.disk_usage(root).free < config['storage_floor_bytes']:
                raise RuntimeError('Shared-storage free-space floor reached')
            while pending and (pending[0].done() or len(pending) >= 2):
                records.extend(pending.popleft().result())
            memory.assert_floor(config['minimum_free_vram_fraction'])
            engine.model.collective_rpc('throughput_assert_memory_floor',
                args=(config['minimum_free_vram_fraction'],))
            group = tops[begin:begin + size]
            for top in group:
                budget.reserve(tag, top.row['topology_id'], 0, config['attempts_per_ligand'])
            before = time.perf_counter()
            generated = engine.generate_many(group, 0, config['attempts_per_ligand'])
            seconds = time.perf_counter() - before
            generation_seconds += seconds
            if spec.get('execution_tuning'):
                before = time.perf_counter()
                engine.model.collective_rpc('throughput_group_cleanup')
                cleanup_seconds += time.perf_counter() - before
            for top, ids in zip(group, generated):
                save_tokens(root / 'captures' / tag / top.row['topology_id'] / '0000-1000.npz',
                            ids, compressed=False)
            pending.append(processor.submit(process, group, generated, seconds))
        while pending:
            records.extend(pending.popleft().result())
    elapsed, finished_unix = time.perf_counter() - began, time.time()
    if [r['topology_id'] for r in records] != [t.row['topology_id'] for t in tops]:
        raise ValueError('Resident round coverage/order changed')
    result = {'name': tag, 'attempts': len(tops) * config['attempts_per_ligand'],
        'ligands': len(tops), 'ordered_ligand_ids': [r['topology_id'] for r in records],
        'successes': sum(r['successes'] for r in records),
        'failure_counts': dict(sum((Counter(r['failure_counts']) for r in records), Counter())),
        'wall_seconds': elapsed, 'generation_call_seconds': generation_seconds,
        'group_cleanup_seconds': cleanup_seconds,
        'started_at_unix': started_unix, 'finished_at_unix': finished_unix,
        'execution_state': engine.model.collective_rpc('throughput_execution_state'),
        'minimum_free_vram_fraction': memory.assert_floor(config['minimum_free_vram_fraction']),
        'note': 'Round timing includes processing/storage, mode setup and cleanup; comparison and scalar audit are separate.'}
    if spec.get('execution_tuning') and not result['execution_state'][0]['fast_stop_calls']:
        raise ValueError('Execution experiment did not exercise its certified stopping path')
    if batch_before is not None:
        batch_after = engine.model.collective_rpc('throughput_batch_update_state')[0]
        result['batch_updates'] = {**batch_after, 'round_fast_requests':
            batch_after['fast_requests'] - batch_before['fast_requests']}
        if bool(result['batch_updates']['round_fast_requests']) != spec.get('batch_request_updates', False):
            raise ValueError('Batch update experiment was not exercised in the expected mode')
    if spec.get('reference_round'):
        reference = root / 'results' / spec['reference_round']
        comparisons = [compare_outputs(stage / (t.row['topology_id'] + '.npz'),
                        reference / (t.row['topology_id'] + '.npz')) for t in tops]
        result['comparison'] = {
            'different_token_streams': sum(c['different_token_streams'] for c in comparisons),
            'status_mismatches': sum(c['status_mismatches'] for c in comparisons),
            'coordinates_bitwise_equal': all(c['coordinates_bitwise_equal'] for c in comparisons)}
        atomic_json(stage / 'COMPARISON.json', result['comparison'])
        if (result['comparison']['different_token_streams'] or result['comparison']['status_mismatches']
                or not result['comparison']['coordinates_bitwise_equal']):
            raise ValueError('Resident/native/candidate outputs are not exact; results retained')
    if spec.get('compare_v22_gate'):
        different = 0
        for top in tops:
            ligand = top.row['topology_id']
            path = Path(config['reference_capture_directory']) / (ligand + '.npz')
            if sha256(path) != config['reference_capture_sha256'][ligand]:
                raise ValueError('V22 reference capture checksum changed')
            current = load_tokens(root / 'captures' / tag / ligand / '0000-1000.npz')
            previous = load_tokens(path)
            if len(current) != len(previous):
                raise ValueError('V22 reference attempt counts changed')
            different += sum(a != b for a, b in zip(current, previous))
        result['different_token_streams_vs_v22_gate'] = different
        if different:
            atomic_json(stage / 'V22_MISMATCH.json', result)
            raise ValueError('Resident V22 control changed the saved V22 gate tokens')
    if spec.get('compare_previous_control'):
        previous = (Path(config['historical_control_root']) / 'workers' /
                    ('rank-' + os.environ['SLURM_PROCID']) /
                    'sessions/v22_resident/results/cold_first')
        comparisons = [compare_outputs(stage / (t.row['topology_id'] + '.npz'),
                        previous / (t.row['topology_id'] + '.npz')) for t in tops]
        result['previous_control_exact'] = all(
            not c['different_token_streams'] and not c['status_mismatches']
            and c['coordinates_bitwise_equal'] for c in comparisons)
        if not result['previous_control_exact']:
            raise ValueError('Recovery control differs from the preserved original control')
    atomic_json(stage / 'COMPLETE.json', result)
    print(json.dumps({'round': tag, 'seconds': elapsed, 'successes': result['successes'],
                      'comparison': result.get('comparison')}), flush=True)
    return result


def scalar_audit(config, root, tops, decoder, parser, tag, memory):
    began = time.perf_counter()
    decoder.prepare(tops, 1, config['reference_graph_verified'])
    rows, arrays = [], []
    for top in tops:
        path = root / 'results' / tag / (top.row['topology_id'] + '.npz')
        receipt = json.loads(path.with_suffix('.json').read_text())
        if sha256(path) != receipt['sha256']:
            raise ValueError('Output changed before scalar audit')
        with np.load(path) as data:
            ids = unpack_ids(data['ids'], data['offsets'])
            statuses, xyz = data['status'].tolist(), data['coordinates'].copy()
        parsed, _ = parser.batch(ids, top)
        ref_status, ref_xyz, _ = decoder.decode(top, parsed, 1, config['reference_graph_verified'])
        bonds, centers = geometry_indices(top.row['generator_prompt_smiles'])
        row, distribution = paired_loss(statuses, xyz, ref_status, ref_xyz,
                                        config['coordinate_thresholds'], bonds, centers)
        row['topology_id'] = top.row['topology_id']
        atomic_json(root / 'results' / (tag + '-loss') / (row['topology_id'] + '.json'), row)
        rows.append(row)
        arrays.append(distribution)
        memory.assert_floor(config['minimum_free_vram_fraction'])
    loss = aggregate_loss(rows, arrays)
    atomic_json(root / 'results' / (tag + '-loss.json'), loss)
    distributions = root / 'results' / (tag + '-loss.npz')
    np.savez(distributions, **{k: np.concatenate([a[k] for a in arrays]) for k in arrays[0]})
    if (loss['max_abs_difference'] > .05 or loss['status_mismatches']
            or loss['robust_chiral_volume_sign_flips'] or not loss['finite_masks_equal']):
        raise ValueError('Resident scalar audit failed')
    return {'wall_seconds': time.perf_counter() - began, 'loss': loss, 'new_qwen_attempts': 0,
            'distributions_path': str(distributions), 'distributions_sha256': sha256(distributions)}


def run(config):
    import torch
    from models import DeviceMemory, VLLM
    from optimization_worker import load
    from optimized_decoder import OptimizedDecoder
    cold = time.perf_counter()
    worker, _, all_tops, tokenizer = load(config)
    root = worker / 'sessions' / config['resident_session']
    root.mkdir(parents=True, exist_ok=True)
    selected = set(config['validation_topology_ids'])
    if len(selected) < 100:
        raise ValueError('Resident test requires at least 100 frozen ligands')
    tops = [top for top in all_tops if top.row['topology_id'] in selected]
    if not tops:
        raise ValueError('Resident shard has no selected ligands')
    engine = VLLM(config, tokenizer)
    decoder, parser = OptimizedDecoder(config), Parser(tokenizer)
    memory = DeviceMemory(config['memory_monitor_backend'])
    memory.start()
    # Prepare the full original shard, so panel timing retains V22's memory footprint.
    decoder.prepare(all_tops, config['decoder_chunk'], config['decoder_graph'])
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        preflight = decoder.memory_preflight(all_tops, config['decoder_chunk'], config['decoder_graph'])
    memory.assert_floor(config['minimum_free_vram_fraction'])
    engine.model.collective_rpc('throughput_assert_memory_floor', args=(config['minimum_free_vram_fraction'],))
    loaded = time.perf_counter() - cold
    atomic_json(root / 'results/RESIDENT_STARTUP.json', {
        'model_and_preflight_load_seconds': loaded,
        'decoder_memory_preflight': preflight,
        'gpu_uuid': engine.engine_precision[0]['gpu_uuid'], 'panel_ligands': len(tops)})
    limits = {r['name']: len(tops) * config['attempts_per_ligand'] for r in config['resident_rounds']}
    budget = Budget(root / 'generation_budget.json', limits)
    rounds = []
    for spec in config['resident_rounds']:
        result = run_round(config, root, tops, engine, decoder, parser, memory, stream, spec, budget)
        rounds.append(result)
        atomic_json(root / 'results/RESIDENT_PROGRESS.json', {'rounds': rounds})
    engine.model.collective_rpc('throughput_execution_mode', args=(False,))
    allocation = engine.allocation_info(require_exercised=True)
    # Audit one representative round. Exact token/status/coordinate equality above
    # makes this scalar comparison applicable to each other round in this session.
    audit = scalar_audit(config, root, tops, decoder, parser, config['resident_rounds'][0]['name'], memory)
    minimum = min(memory.stop(), engine.model.collective_rpc('throughput_finish_memory')[0])
    report = {'state': 'complete', 'gpu_uuid': engine.engine_precision[0]['gpu_uuid'],
        'panel_ligands': len(tops), 'model_and_preflight_load_seconds': loaded,
        'decoder_memory_preflight': preflight, 'rounds': rounds, 'scalar_audit': audit,
        'minimum_free_vram_fraction': minimum,
        'decode_allocation': allocation,
        'total_new_attempts': sum(r['attempts'] for r in rounds),
        'worker_total_seconds': time.perf_counter() - cold,
        'scope': 'Small repeated panel, not a measured full-million run.'}
    if minimum < config['minimum_free_vram_fraction']:
        raise ValueError('Resident memory floor failed')
    atomic_json(root / 'results/RESIDENT_REPORT.json', report)
    return report


def main():
    arguments = argparse.ArgumentParser()
    arguments.add_argument('--config', type=Path, required=True)
    args = arguments.parse_args()
    config = json.loads(args.config.read_text())
    try:
        run(config)
    except BaseException as exc:
        import traceback
        atomic_json(Path(config['optimization_root']) / 'failures' /
                    ('resident-' + os.environ.get('SLURM_PROCID', 'unknown') + '.json'),
                    {'error': repr(exc), 'traceback': traceback.format_exc(), 'updated_at': time.time()})
        raise


if __name__ == '__main__':
    main()
