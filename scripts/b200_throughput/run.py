"""One isolated GPU replica; the Slurm parent coordinates the four replicas."""
from __future__ import annotations

import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
import importlib.metadata
import json
import os
from pathlib import Path
import resource
import shutil
import time
import traceback

import numpy as np
import torch

from core import Budget, Parser, atomic_json, load_tokens, read_manifest, save_tokens, sha256, store_ligand, topology
from models import Decoder, DeviceMemory, HF, VLLM, precision_setup
from orchestration import partition, worker_limits


def load(config):
    from transformers import AutoTokenizer
    precision_setup()
    root = Path(config['root'])
    if not str(root.resolve()).startswith('/mnt/fs2/casf-chembl34/'):
        raise ValueError('Pilot root outside shared project directory')
    if os.environ.get('CASF_ARTIFACT_ROOT') != str(root):
        raise ValueError('Actual submitted artifact root differs from pilot root')
    if torch.cuda.device_count() != 1 or 'B200' not in torch.cuda.get_device_name(0):
        raise ValueError('Expected exactly one allocated B200')
    cache_vars = ['TMPDIR', 'HF_HOME', 'TORCH_HOME', 'CUDA_CACHE_PATH', 'NUMBA_CACHE_DIR', 'MPLCONFIGDIR', 'PIP_CACHE_DIR', 'TRITON_CACHE_DIR', 'TORCHINDUCTOR_CACHE_DIR', 'FLASHINFER_WORKSPACE_BASE', 'VLLM_CACHE_ROOT', 'TORCH_EXTENSIONS_DIR', 'XDG_CACHE_HOME', 'XDG_CONFIG_HOME', 'XDG_DATA_HOME']
    for name in cache_vars:
        value = os.environ.get(name)
        if not value or not str(Path(value).resolve()).startswith('/mnt/fs2/casf-chembl34/'):
            raise ValueError('Actual worker cache/temp path is outside shared project storage: ' + name)
    if shutil.disk_usage(root).free < config['storage_floor_bytes']:
        raise RuntimeError('Shared-storage free-space floor reached')
    manifest_path = root / config.get('deployment_manifest', 'deployment_manifest.json')
    manifest = json.loads(manifest_path.read_text())
    verified_name = 'JOB_VERIFIED-' + os.environ['SLURM_JOB_ID'] + '.json' if config.get('deployment_manifest') else 'JOB_VERIFIED.json'
    verified = json.loads((root / verified_name).read_text())
    if verified['job_id'] != os.environ.get('SLURM_JOB_ID') or verified['manifest_sha256'] != sha256(manifest_path):
        raise ValueError('Missing current-job artifact verification')
    for name, expected in manifest['files'].items():
        stamp = (root / name).stat()
        record = verified['files'][name]
        if record['sha256'] != expected or record['size'] != stamp.st_size or record['mtime_ns'] != stamp.st_mtime_ns:
            raise ValueError('Deployment changed: ' + name)
    rows = read_manifest(root / 'inputs/primary_1k.csv', config['primary_hash'])
    panel = read_manifest(root / 'inputs/optimization_100.csv', config['panel_hash'])
    if len(rows) != 1000 or len(panel) != 100:
        raise ValueError('Wrong panel size')
    tops = [topology(r) for r in rows]
    by_id = {t.row['topology_id']: t for t in tops}
    if any(r['generator_prompt_smiles'] != by_id[r['topology_id']].row['generator_prompt_smiles'] for r in panel):
        raise ValueError('Optimization panel is not a frozen subset')
    tokenizer = AutoTokenizer.from_pretrained(config['model_path'], local_files_only=True, padding_side='left')
    tokenizer.pad_token = tokenizer.eos_token
    contract = json.loads((root / 'model/coordtoken_contract.json').read_text())
    if contract['checkpoint_sha256'] != config['decoder_sha256'] or contract['tokenizer_sha256'] != sha256(root / 'model/tokenizer.json'):
        raise ValueError('Tokenizer/decoder contract mismatch')
    cfg = json.loads((root / 'model/config.json').read_text())
    if cfg['coordtoken_checkpoint_sha256'] != config['decoder_sha256']:
        raise ValueError('Wrong model decoder binding')
    rank = int(os.environ['SLURM_PROCID'])
    world_size = int(os.environ['SLURM_NTASKS'])
    if world_size != config['world_size']:
        raise ValueError('Actual Slurm worker count differs from configuration')
    tops = partition(tops, rank, world_size)
    panel = partition([by_id[r['topology_id']] for r in panel], rank, world_size)
    worker_root = root / 'workers' / f'rank-{rank}'
    config['budget_limits'] = worker_limits(config['budget_limits'], world_size)
    config['rank'] = rank
    provenance = {
        'gpu_name': torch.cuda.get_device_name(0), 'visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
        'gpu_uuid': str(getattr(torch.cuda.get_device_properties(0), 'uuid', 'unavailable')),
        'job_id': os.environ.get('SLURM_JOB_ID'), 'cpu_affinity': sorted(os.sched_getaffinity(0)),
        'versions': {name: importlib.metadata.version(name) for name in ['torch', 'transformers', 'vllm', 'numpy', 'rdkit', 'einops']},
        'runtime_module': __import__('molgen3D.data_processing.coordtoken', fromlist=['__file__']).__file__,
        'root_free_bytes': shutil.disk_usage('/').free, 'shared_free_bytes': shutil.disk_usage(root).free,
        'config': config, 'input_count': len(tops), 'panel_count': len(panel),
        'actual_cache_environment': {name: os.environ[name] for name in cache_vars},
    }
    atomic_json(worker_root / 'results' / ('environment-' + config['phase'] + '.json'), provenance)
    return worker_root, tops, panel, tokenizer


def generate(engine, top, n, stage, root, budget, config):
    ids, elapsed = [], 0.
    raw = root / 'captures' / stage / top.row['topology_id']
    size = config['hf_batch_size'] if isinstance(engine, HF) else n
    for begin in range(0, n, size):
        count = min(size, n - begin)
        path = raw / f'{begin:04d}-{count:04d}.npz'
        if path.exists():
            raise RuntimeError('Existing partial stage requires explicit saved-ID recovery')
        budget.reserve(stage, top.row['topology_id'], begin, count)
        started = time.perf_counter()
        generated = engine.generate(top, begin, count)
        elapsed += time.perf_counter() - started
        if len(generated) != count:
            raise RuntimeError('Incomplete generation call')
        save_tokens(path, generated)
        ids.extend(generated)
    return ids, elapsed


def parity(decoder, parser, top, ids, tolerance, *, full_chunk=False):
    reference, reference_seconds = parser.batch(ids, top, direct=False)
    direct, direct_seconds = parser.batch(ids, top, direct=True)
    if reference != direct:
        raise ValueError('Direct parser changed stream/classification')
    saved = [p for p in direct if p[0] == 'ok']
    if not saved:
        return {'attempts_replayed': 0, 'parser_attempts_checked': len(ids), 'all_molecular_failures': True, 'parser_reference_seconds': reference_seconds, 'parser_direct_seconds': direct_seconds}
    # Repeated SAVED streams exercise full/tail chunk boundaries without generation.
    parsed = (saved * (1 + 257 // len(saved)))[:257] if full_chunk else saved[:16]
    ref_status, ref_xyz, _ = decoder.reference(top, parsed)
    status, xyz, metrics = decoder.batched(top, parsed)
    if status != ref_status:
        raise ValueError('Batched decoder changed per-attempt status')
    ok = np.asarray(status) == 'ok'
    diff = np.abs(xyz[ok] - ref_xyz[ok])
    maximum = float(diff.max(initial=0))
    if maximum > tolerance or not np.array_equal(np.isfinite(xyz), np.isfinite(ref_xyz)):
        raise ValueError(f'Decoder parity failed: max coordinate difference {maximum}')
    return {'attempts_replayed': len(parsed), 'max_abs_difference': maximum, 'bitwise_equal_fraction': float(np.mean(xyz[ok].view(np.uint32) == ref_xyz[ok].view(np.uint32))), 'parser_reference_seconds': reference_seconds, 'parser_direct_seconds': direct_seconds, 'decoder_chunks': metrics['decoder_chunks']}


def choose_representatives(tops):
    selected = []
    charged = sorted((t for t in tops if t.row['formal_charge'] != '0'), key=lambda t: abs(int(t.row['formal_charge'])), reverse=True)
    for top in [min(tops, key=lambda t: len(t.tokens)), max(tops, key=lambda t: len(t.tokens)), *charged[:3], *[t for t in tops if '@' in t.row['generator_prompt_smiles']][:3], tops[0]]:
        if top not in selected:
            selected.append(top)
    return selected[:8]


def smoke(root, tops, tokenizer, config, budget, kind):
    parser, decoder = Parser(tokenizer), Decoder(config)
    engine = HF(config, tokenizer) if kind == 'hf' else VLLM(config, tokenizer)
    records = []
    for top in choose_representatives(tops):
        smoke_top = type(top)({**top.row, 'topology_id': kind + '-' + top.row['topology_id']}, top.tokens, top.positions, top.segments, top.tail)
        if kind == 'vllm':
            engine.reset_prefix_cache()
        count = config['smoke_attempts_per_case']
        ids, _ = generate(engine, smoke_top, count, 'smoke', root, budget, config)
        full_chunk = not any(r['parity'].get('attempts_replayed') == 257 for r in records)
        record = {'topology_id': top.row['topology_id'], 'parity': parity(decoder, parser, top, ids, config['coordinate_atol'], full_chunk=full_chunk)}
        if kind == 'vllm':
            # Identical per-attempt seeds and submission shape; repetitions are budgeted.
            engine.reset_prefix_cache()
            budget.reserve('smoke', 'repeat-' + smoke_top.row['topology_id'], 0, count)
            again = engine.generate(smoke_top, 0, count)
            save_tokens(root / 'captures/smoke' / ('repeat-' + smoke_top.row['topology_id'] + '.npz'), again)
            if ids != again:
                raise ValueError('Same-engine seeded smoke tokens differ')
            record['token_repeat_exact'] = True
        records.append(record)
    if not any(r['parity'].get('attempts_replayed') == 257 for r in records):
        raise ValueError('No valid smoke stream to verify full/tail decoder chunks')
    atomic_json(root / 'results' / ('smoke_' + kind + '.json'), {'passed': True, 'cases': records})


def run_variant(root, tops, engine, decoder, parser, config, budget, stage, cap, *, reference=False, control=None):
    directory = root / 'results' / stage
    if (directory / 'COMPLETE.json').exists():
        raise RuntimeError('Stage already completed; refusing duplicate run')
    started = time.perf_counter()
    started_unix = time.time()
    torch.cuda.reset_peak_memory_stats()
    memory = DeviceMemory()
    memory.start()
    maximum_inflight = 0
    n = config['attempts_per_ligand']
    results, pending, writes = [], deque(), deque()
    inflight, next_top = 0, 0
    parser_wait_seconds, writer_wait_seconds = 0., 0.
    queue_samples = []

    def parse(top, ids, generation_seconds):
        begin = time.perf_counter()
        parsed, seconds = parser.batch(ids, top, direct=not reference)
        return top, ids, parsed, {'generation_seconds': generation_seconds, 'parse_seconds': seconds, 'parse_interval': [begin, time.perf_counter()]}

    def commit(top, ids, statuses, coords, metrics):
        metrics['control_parity_passed'] = True
        if control is not None:
            path = root / 'results' / control / (top.row['topology_id'] + '.npz')
            with np.load(path, allow_pickle=False) as previous:
                from core import unpack_ids
                if unpack_ids(previous['ids'], previous['offsets']) != ids or previous['status'].tolist() != statuses:
                    metrics['control_parity_passed'] = False
                    metrics['control_parity_reason'] = 'Qwen tokens or attempt decisions differ'
                ok = (np.asarray(statuses) == 'ok') & (previous['status'] == 'ok')
                diff = np.abs(previous['coordinates'][ok] - coords[ok])
                maximum = float(diff.max(initial=0))
                if maximum > config['coordinate_atol'] or not np.array_equal(np.isfinite(previous['coordinates']), np.isfinite(coords)):
                    metrics['control_parity_passed'] = False
                    metrics['control_parity_reason'] = 'Coordinates or finite mask differ beyond tolerance'
                metrics['control_coordinate_max_difference'] = maximum
        return store_ligand(directory, top, ids, statuses, coords, metrics, config['seed_base'])

    # Single parser/storage workers; the generation and decoder owner is this thread.
    with ThreadPoolExecutor(max_workers=config['parser_workers']) as parsing, ThreadPoolExecutor(max_workers=config['storage_workers']) as storage:
        while next_top < len(tops) or pending or writes:
            queue_samples.append([len(pending), len(writes), inflight])
            while writes and writes[0].done():
                results.append(writes.popleft().result())
                inflight -= 1
            if next_top < len(tops) and inflight < cap:
                if shutil.disk_usage(root).free < config['storage_floor_bytes']:
                    raise RuntimeError('Shared-storage floor reached; stop admission')
                top = tops[next_top]
                generation_begin = time.perf_counter()
                ids, seconds = generate(engine, top, n, stage, root, budget, config)
                generation_end = time.perf_counter()
                future = parsing.submit(parse, top, ids, seconds)
                pending.append((future, [generation_begin, generation_end]))
                next_top += 1
                inflight += 1
                maximum_inflight = max(maximum_inflight, inflight)
                continue
            if pending:
                future, generation_interval = pending.popleft()
                wait_started = time.perf_counter()
                top, ids, parsed, metrics = future.result()
                parser_wait_seconds += time.perf_counter() - wait_started
                metrics['generation_interval'] = generation_interval
                decode_begin = time.perf_counter()
                statuses, coords, decode_metrics = decoder.reference(top, parsed) if reference else decoder.batched(top, parsed)
                metrics.update(decode_metrics)
                metrics['decode_interval'] = [decode_begin, time.perf_counter()]
                metrics['inflight_at_decode'] = inflight
                metrics['output_tokens'] = sum(map(len, ids))
                metrics['generation_seed_mode'] = 'per_batch_seed_then_row_rng' if reference else 'per_attempt_seed'
                metrics['hf_batch_size'] = config['hf_batch_size'] if reference else None
                writes.append(storage.submit(commit, top, ids, statuses, coords, metrics))
                continue
            if writes:
                wait_started = time.perf_counter()
                results.append(writes.popleft().result())
                writer_wait_seconds += time.perf_counter() - wait_started
                inflight -= 1
    if inflight or len(results) != len(tops) or [r['topology_id'] for r in results] != [t.row['topology_id'] for t in tops]:
        raise RuntimeError('Drain lost, reordered or duplicated ligand results')
    wall = time.perf_counter() - started
    minimum_free_fraction = memory.stop()
    if minimum_free_fraction < config['minimum_free_vram_fraction']:
        raise RuntimeError('Device-wide peak memory violated the free-VRAM floor')
    successes = sum(r['successes'] for r in results)
    phases = ['generation_seconds', 'parse_seconds', 'decode_seconds', 'input_preparation_seconds', 'coordinate_validation_seconds', 'h2d_seconds', 'neural_seconds', 'd2h_seconds', 'compress_write_verify_seconds']
    failure_counts = Counter()
    for r in results:
        failure_counts.update(r['failure_counts'])
    eligible = all(r['metrics']['control_parity_passed'] for r in results)
    free, total = torch.cuda.mem_get_info()
    overlaps = []
    generation_intervals = [r['metrics']['generation_interval'] for r in results]
    for r in results:
        begin, end = r['metrics']['parse_interval']
        overlaps.append(sum(max(0., min(end, b) - max(begin, a)) for a, b in generation_intervals))
    report = {'stage': stage, 'attempts': len(tops) * n, 'successes': successes, 'wall_seconds': wall, 'successful_conformers_per_second': successes / wall, 'attempts_per_second': len(tops) * n / wall, 'failure_counts': dict(failure_counts), 'peak_host_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024, 'torch_peak_gpu_bytes': torch.cuda.max_memory_allocated(), 'device_wide_peak_used_bytes': memory.total - memory.minimum_free, 'minimum_free_vram_fraction': minimum_free_fraction, 'end_free_vram_fraction': free / total, 'max_global_inflight': maximum_inflight, 'cap': cap, 'cpu_parse_vs_generation_call_overlap_seconds': sum(overlaps), 'model_model_overlap_seconds': 0., 'stage_seconds_sums_not_additive': {k: sum(r['metrics'].get(k) or 0 for r in results) for k in phases}, 'coordinate_max_difference': max((r['metrics'].get('control_coordinate_max_difference', 0) for r in results), default=0), 'parity_passed': True, 'control_stage': control, 'timing_note': 'Generation/decoder intervals include host overhead. CUDA-event neural/transfer times are separate. Stage totals can overlap and must not be summed as wall time.'}
    report['parity_passed'] = eligible
    report['started_at_unix'] = started_unix
    report['finished_at_unix'] = time.time()
    report['eligible'] = eligible
    report['ineligible_reasons'] = sorted({r['metrics']['control_parity_reason'] for r in results if not r['metrics']['control_parity_passed']})
    report['parser_completion_wait_seconds'] = parser_wait_seconds
    report['writer_backpressure_wait_seconds'] = writer_wait_seconds
    report['queue_transition_samples'] = queue_samples
    report['peak_pinned_buffer_bytes'] = sum(t.numel() * t.element_size() for pair in getattr(decoder, 'buffers', {}).values() for t in pair)
    report['cpu_storage_vs_generation_call_overlap_seconds'] = sum(max(0., min(r['metrics']['storage_interval'][1], b) - max(r['metrics']['storage_interval'][0], a)) for r in results for a, b in generation_intervals)
    atomic_json(directory / 'COMPLETE.json', report)
    print(json.dumps(report), flush=True)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--phase', required=True, choices=['smoke_hf', 'smoke_vllm', 'hf_full', 'baseline_replay', 'screen_control', 'screen_a2', 'screen_a4', 'candidate_full'])
    args = ap.parse_args()
    config = json.loads(Path(args.config).read_text())
    config['phase'] = args.phase
    if config.get('expanded_validation_required'):
        selection = json.loads((Path(config['root']) / 'results/decoder-selection.json').read_text())['selected']
        if selection['tf32_enabled'] is not True or selection['decoder_chunk'] not in [1, config['decoder_chunk']]:
            raise ValueError('Unapproved decoder numerical policy')
        config['decoder_chunk'] = selection['decoder_chunk']
        config['coordinate_atol'] = selection['coordinate_atol']
    root = Path(config['root']) / 'workers' / ('rank-' + os.environ.get('SLURM_PROCID', 'unknown'))
    cold_started = time.perf_counter()
    try:
        root, tops, panel, tokenizer = load(config)
        budget = Budget(root / 'generation_budget.json', config['budget_limits'])
        if args.phase.startswith('smoke_'):
            smoke(root, tops, tokenizer, config, budget, args.phase[6:])
            atomic_json(root / 'results' / (args.phase + '-timing.json'), {'cold_wall_seconds': time.perf_counter() - cold_started, 'cache_note': 'First engine startup/compilation costs are included here; later model-reload timings retain shared compiler caches.'})
            return
        if args.phase == 'baseline_replay':
            from validation import baseline_replay
            baseline_replay(root, tops, tokenizer, config)
            return
        parser, decoder = Parser(tokenizer), Decoder(config)
        engine = HF(config, tokenizer) if args.phase == 'hf_full' else VLLM(config, tokenizer)
        loaded = time.perf_counter() - cold_started
        if args.phase == 'hf_full':
            report = run_variant(root, tops, engine, decoder, parser, config, budget, 'hf_full', 1, reference=True)
        elif args.phase.startswith('screen_'):
            warmup_started = time.perf_counter()
            # CPU/direct-decoder replay includes rare charged cases from full baseline.
            replay = []
            for top in choose_representatives(tops):
                ids = load_tokens(root / 'captures/hf_full' / top.row['topology_id'] / '0000-0128.npz')
                replay.append({'topology_id': top.row['topology_id'], 'result': parity(decoder, parser, top, ids, config['coordinate_atol'])})
            atomic_json(root / 'results/full_baseline_replay.json', replay)
            # Establish shared topology/buffer/fragment caches before any timed
            # mode. These synthetic parser inputs are not Qwen generations.
            from molgen3D.data_processing.coordtoken import CodeStream
            for top in panel:
                decoder._cached_topology(top)
                width = (len(top.tokens) + 7) // 8 * 8
                decoder._buffer(width, len(top.positions))
                stream = CodeStream(top.tokens, top.positions, (0,) * len(top.positions), 0)
                parser.direct(tokenizer.encode('[CONFORMER]' + stream.serialize() + '[/CONFORMER]', add_special_tokens=False), top)
            shared_warmup_seconds = time.perf_counter() - warmup_started
            cap = {'screen_control': 1, 'screen_a2': 2, 'screen_a4': 4}[args.phase]
            engine.reset_prefix_cache()
            report = run_variant(root, panel, engine, decoder, parser, config, budget, args.phase, cap, control=None if cap == 1 else 'screen_control')
            report['replay_and_cache_warmup_seconds'] = shared_warmup_seconds
        else:
            selection = json.loads((Path(config['root']) / 'results/selection.json').read_text())
            report = run_variant(root, tops, engine, decoder, parser, config, budget, 'candidate_full', selection['selected']['cap'])
        report['model_and_preflight_load_seconds'] = loaded
        report['cold_wall_seconds'] = time.perf_counter() - cold_started
        atomic_json(root / 'results' / (args.phase + '-timing.json'), report)
    except BaseException as exc:
        atomic_json(root / 'results' / ('FAILED-' + args.phase + '.json'), {'phase': args.phase, 'error': repr(exc), 'traceback': traceback.format_exc(), 'time': time.time(), 'note': 'No automatic retry or replacement generations.'})
        raise


if __name__ == '__main__':
    main()
