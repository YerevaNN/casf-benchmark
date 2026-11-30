"""Full million-attempt generation and separate paired scalar-reference audit."""
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from core import Budget, Parser, atomic_json, save_tokens, sha256, store_ligand, unpack_ids
from models import DeviceMemory, VLLM
from optimization_metrics import aggregate_loss, geometry_indices, paired_loss
from optimization_worker import load
from optimized_decoder import OptimizedDecoder


def generate_full(config):
    cold = time.perf_counter()
    root, _, tops, tokenizer = load(config)
    if config.get('preflight_decoder_memory') and not config.get('defer_cuda_init'):
        raise ValueError('Joint decoder memory preflight requires the monitored separate engine')
    name = config['experiment']['name']
    stage = root / 'results' / name
    if (stage / 'COMPLETE.json').exists():
        raise RuntimeError('Refusing to repeat a completed full run')
    budget = Budget(root / 'generation_budget.json', config['optimization_worker_limits'])
    parser = Parser(tokenizer)
    if config.get('defer_cuda_init', False):
        engine = VLLM(config, tokenizer)
        decoder = OptimizedDecoder(config)
    else:
        decoder = OptimizedDecoder(config)
    memory = DeviceMemory(config.get('memory_monitor_backend', 'cuda'))
    memory.start()
    if not config.get('defer_cuda_init', False):
        engine = VLLM(config, tokenizer)
    decoder.prepare(tops, config['decoder_chunk'], config['decoder_graph'])
    stream = torch.cuda.Stream() if config['experiment']['overlap'] else None
    preflight = None
    if config.get('preflight_decoder_memory'):
        # Warm the actual decoder stream: warming a different stream can leave
        # a second allocator cache resident rather than reusing these blocks.
        with torch.cuda.stream(stream if stream is not None else torch.cuda.current_stream()):
            preflight = decoder.memory_preflight(tops, config['decoder_chunk'], config['decoder_graph'])
        preflight['minimum_free_vram_fraction'] = memory.assert_floor(config['minimum_free_vram_fraction'])
        child_minimum = engine.model.collective_rpc('throughput_assert_memory_floor', args=(config['minimum_free_vram_fraction'],))
        if len(child_minimum) != 1: raise RuntimeError('Missing joint-memory preflight coverage')
        preflight['minimum_free_vram_fraction'] = min(preflight['minimum_free_vram_fraction'], child_minimum[0])
    engine.reset_prefix_cache()
    loaded = time.perf_counter() - cold
    began, started_unix = time.perf_counter(), time.time()
    records, pending = [], deque()
    generation_seconds = 0.

    def process(group, generated, interval, seconds):
        # One decoder owner, one stream. Every output buffer is retained through
        # its final D2H event; graph capture is completed before requests begin.
        context = torch.cuda.stream(stream) if stream is not None else torch.cuda.stream(torch.cuda.current_stream())
        result = []
        with context:
            for top, ids in zip(group, generated):
                parsed, parsing = parser.batch(ids, top)
                statuses, xyz, metrics = decoder.batched(top, parsed)
                metrics.update({'parse_seconds': parsing, 'generation_group_seconds': seconds,
                    'generation_group_size': len(group), 'generation_group_interval': interval,
                    'generation_seed_mode': 'per_attempt_seed', 'hf_batch_size': None})
                result.append(store_ligand(stage, top, ids, statuses, xyz, metrics, config['seed_base'],
                                           compressed=config.get('compress_outputs', True)))
        return result

    def collect(future):
        records.extend(future.result())
        print(json.dumps({'experiment': name, 'finished_ligands': len(records),
                          'total_ligands': len(tops), 'committed_attempts': len(records) * 1000}), flush=True)

    with ThreadPoolExecutor(max_workers=1) as decoder_worker:
        group_size = config['experiment']['ligand_group_size']
        for begin in range(0, len(tops), group_size):
            if shutil.disk_usage(root).free < config['storage_floor_bytes']:
                raise RuntimeError('Shared-storage floor reached; stop admission')
            while pending and (pending[0].done() or len(pending) >= 2):
                collect(pending.popleft())
            if config.get('fail_fast_vram'):
                memory.assert_floor(config['minimum_free_vram_fraction'])
            group = tops[begin:begin + group_size]
            for top in group:
                budget.reserve(name, top.row['topology_id'], 0, config['attempts_per_ligand'])
            generation_begin = time.perf_counter()
            generated = engine.generate_many(group, 0, config['attempts_per_ligand'])
            generation_end = time.perf_counter()
            seconds = generation_end - generation_begin
            generation_seconds += seconds
            for top, ids in zip(group, generated):
                save_tokens(root / 'captures' / name / top.row['topology_id'] /
                            f"0000-{config['attempts_per_ligand']:04d}.npz", ids,
                            compressed=config.get('compress_outputs', True))
            arguments = (group, generated, [generation_begin, generation_end], seconds)
            if stream is not None:
                pending.append(decoder_worker.submit(process, *arguments))
            else:
                records.extend(process(*arguments))
                print(json.dumps({'experiment': name, 'finished_ligands': len(records),
                                  'total_ligands': len(tops)}), flush=True)
        while pending:
            collect(pending.popleft())
    if [r['topology_id'] for r in records] != [t.row['topology_id'] for t in tops]:
        raise ValueError('Committed ligand order or coverage changed')
    allocation_info = engine.allocation_info(require_exercised=True) if config.get('fast_decode_allocation') else None
    minimum_free = memory.stop()
    if config.get('defer_cuda_init', False):
        child_minima = engine.model.collective_rpc('throughput_finish_memory')
        if len(child_minima) != 1 or not 0 <= child_minima[0] <= 1:
            raise RuntimeError('Missing device-wide startup memory coverage')
        minimum_free = min(minimum_free, child_minima[0])
    if minimum_free < config['minimum_free_vram_fraction']:
        raise RuntimeError('Device-wide free-VRAM floor failed')
    report = {'state': 'complete', 'experiment': config['experiment'], 'attempts': len(tops) * config['attempts_per_ligand'],
        'ordered_ligand_ids': [r['topology_id'] for r in records],
        'successes': sum(r['successes'] for r in records),
        'failure_counts': dict(sum((Counter(r['failure_counts']) for r in records), Counter())),
        'worker_wall_seconds': time.perf_counter() - began, 'model_and_preflight_load_seconds': loaded,
        'worker_cold_seconds': time.perf_counter() - cold, 'generation_seconds': generation_seconds,
        'decode_seconds': sum(r['metrics']['decode_seconds'] for r in records),
        'parse_seconds': sum(r['metrics']['parse_seconds'] for r in records),
        'started_at_unix': started_unix, 'finished_at_unix': time.time(),
        'minimum_free_vram_fraction': minimum_free,
        'memory_monitor_backend': config.get('memory_monitor_backend', 'cuda'),
        'tf32_enabled': bool(torch.backends.cuda.matmul.allow_tf32),
        'engine_precision': engine.engine_precision,
        'engine_runtime': engine.engine_runtime,
        'engine_sampler': engine.engine_sampler,
        'vllm_environment_cache_enabled': getattr(engine, 'environment_cache_enabled', False),
        'vllm_metadata_cache_hits': getattr(engine, 'vllm_metadata_cache_hits', None),
        'decoder_memory_preflight': preflight,
        'decode_allocation': allocation_info,
        'immutable_import_stat_cache': getattr(engine, 'import_stat_cache', None),
        'engine_import_stat_cache': getattr(engine, 'engine_import_stat_cache', None),
        'package_distribution_cache_sha256': config.get('package_distribution_cache_sha256'),
        'package_distribution_cache_hits': config.get('package_distribution_cache_hits', 0),
        'resolved_decoder_chunk': config['decoder_chunk'], 'resolved_decoder_graph': config['decoder_graph'],
        'timing_note': 'Generation and decode overlap when enabled; their durations are not additive.'}
    if not report['tf32_enabled']:
        raise ValueError('TF32 unexpectedly disabled')
    atomic_json(stage / 'COMPLETE.json', report)
    return report


def audit_full(config):
    began = time.perf_counter()
    root, _, tops, tokenizer = load(config)
    name = config['experiment']['name']
    parser, decoder = Parser(tokenizer), OptimizedDecoder(config)
    graph_reference = config['reference_graph_verified']
    decoder.prepare(tops, 1, graph_reference)
    rows, arrays = [], []
    for top in tops:
        if shutil.disk_usage(root).free < config['storage_floor_bytes']:
            raise RuntimeError('Shared-storage floor reached during scalar audit')
        ligand = top.row['topology_id']
        path = root / 'results' / name / (ligand + '.npz')
        receipt = json.loads(path.with_suffix('.json').read_text())
        if sha256(path) != receipt['sha256']:
            raise ValueError('New generation output changed before scalar audit')
        with np.load(path) as data:
            ids = unpack_ids(data['ids'], data['offsets'])
            statuses = data['status'].tolist()
            xyz = data['coordinates'].copy()
        parsed, _ = parser.batch(ids, top)
        reference_status, reference_xyz, _ = decoder.decode(top, parsed, 1, graph_reference)
        bonds, centers = geometry_indices(top.row['generator_prompt_smiles'])
        row, distribution = paired_loss(statuses, xyz, reference_status, reference_xyz,
                                        config['coordinate_thresholds'], bonds, centers)
        row['topology_id'] = ligand
        rows.append(row)
        arrays.append(distribution)
        directory = root / 'scalar-reference' / name
        directory.mkdir(parents=True, exist_ok=True)
        reference_path = directory / (ligand + '.npz')
        np.savez_compressed(reference_path, coordinates=reference_xyz,
                            status=np.asarray(reference_status), attempt_index=np.arange(len(ids)))
        row.update({'generated_output_sha256': receipt['sha256'],
                    'scalar_reference_sha256': sha256(reference_path)})
        atomic_json(root / 'results' / (name + '-loss') / (ligand + '.json'), row)
        if len(rows) % 25 == 0:
            print(json.dumps({'audit': name, 'finished_ligands': len(rows),
                              'max_abs_difference': max(r['max_abs_difference'] for r in rows)}), flush=True)
    distribution_path = root / 'results' / (name + '-loss.npz')
    np.savez_compressed(distribution_path, **{k: np.concatenate([a[k] for a in arrays]) for k in arrays[0]})
    report = {'state': 'complete', 'attempts': 250000, 'ordered_ligand_ids': [r['topology_id'] for r in rows],
        'loss': aggregate_loss(rows, arrays), 'new_qwen_attempts': 0,
        'scalar_reference_graph': graph_reference, 'worker_wall_seconds': time.perf_counter() - began,
        'loss_arrays_sha256': sha256(distribution_path)}
    atomic_json(root / 'results' / (name + '-loss.json'), report)
    return report


def main():
    import argparse
    arguments = argparse.ArgumentParser()
    arguments.add_argument('--config', type=Path, required=True)
    arguments.add_argument('--phase', choices=['generate', 'audit'], required=True)
    args = arguments.parse_args()
    config = json.loads(args.config.read_text())
    root = Path(config['optimization_root'])
    try:
        (generate_full if args.phase == 'generate' else audit_full)(config)
    except BaseException as exc:
        import traceback
        atomic_json(root / 'failures' / (config['experiment']['name'] + '-' + args.phase + '-' +
                    __import__('os').environ.get('SLURM_PROCID', 'unknown') + '.json'),
                    {'error': repr(exc), 'traceback': traceback.format_exc(), 'updated_at': time.time()})
        raise


if __name__ == '__main__':
    main()
