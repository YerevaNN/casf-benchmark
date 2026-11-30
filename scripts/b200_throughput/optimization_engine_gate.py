"""Repeat a frozen 112-ligand panel before engine-process throughput trials."""
from collections import Counter
import cProfile
import json
from pathlib import Path
import pstats
import shutil
import sys
import time

from core import Budget, Parser, atomic_json, load_tokens, save_tokens, sha256
from models import VLLM
from optimization_worker import load


def validate(config):
    if config['attempts_per_ligand'] != 1000:
        raise ValueError('Engine gate requires 1,000 attempts per ligand')
    root, _, tops, tokenizer = load(config)
    name = config['gate_name']
    tops = [top for top in tops if top.row['topology_id'] in config['validation_topology_ids']]
    if not tops:
        raise ValueError('Empty engine repeatability panel shard')
    budget = Budget(root / 'generation_budget.json', config['optimization_worker_limits'])
    parser, engine = Parser(tokenizer), VLLM(config, tokenizer)
    began = time.perf_counter()
    statuses, captures = Counter(), []
    for repeat in [False, True]:
        phase = name + ('-repeat' if repeat else '-first')
        engine.reset_prefix_cache()
        size = config['experiment']['ligand_group_size']
        for begin in range(0, len(tops), size):
            if shutil.disk_usage(root).free < config['storage_floor_bytes']:
                raise RuntimeError('Shared-storage floor reached during engine validation')
            group = tops[begin:begin + size]
            for top in group:
                budget.reserve(phase, top.row['topology_id'], 0, config['attempts_per_ligand'])
            profile = cProfile.Profile() if repeat and begin == 0 else None
            gpu_profile = profile is not None and config.get('profile_engine_group', False)
            profile_dir = root / 'results' / (name + '-profile')
            if gpu_profile:
                engine.model.collective_rpc('throughput_profile_start')
            if profile is not None:
                profile.enable()
            try:
                generated = engine.generate_many(group, 0, config['attempts_per_ligand'])
                if profile is not None:
                    profile.disable()
                # Scientific captures take precedence over diagnostic teardown.
                for top, ids in zip(group, generated):
                    save_tokens(root / 'captures' / phase / top.row['topology_id'] / '0000-1000.npz', ids,
                                compressed=config.get('compress_outputs', True))
            finally:
                if profile is not None:
                    profile.disable()
                    profile_dir.mkdir(parents=True, exist_ok=True)
                    with (profile_dir / 'parent-cumulative.txt').open('w') as stream:
                        pstats.Stats(profile, stream=stream).strip_dirs().sort_stats('cumulative').print_stats(50)
                if gpu_profile:
                    engine.model.collective_rpc('throughput_profile_stop', args=(str(profile_dir),))
            for top, ids in zip(group, generated):
                ligand = top.row['topology_id']
                path = root / 'captures' / phase / ligand / '0000-1000.npz'
                if not repeat and config.get('reference_gate_root'):
                    reference = (Path(config['reference_gate_root']) / 'workers' / root.name /
                        'captures' / config['reference_gate_phase'] / ligand / '0000-1000.npz')
                    if sha256(reference) != config['reference_gate_hashes'][ligand]:
                        raise ValueError('Native sampler reference tokens changed')
                    if ids != load_tokens(reference):
                        atomic_json(root / 'results' / (name + '-prior-mismatch.json'), {
                            'topology_id': ligand, 'reference_sha256': sha256(reference),
                            'candidate_sha256': sha256(path)})
                        raise ValueError('Sampler changed native-engine generated tokens')
                parsed, _ = parser.batch(ids, top)
                statuses.update(status for status, _ in parsed)
                original = root / 'captures' / (name + '-first') / ligand / '0000-1000.npz'
                if repeat and ids != load_tokens(original):
                    atomic_json(root / 'results' / (name + '-mismatch.json'), {
                        'topology_id': ligand, 'first_sha256': sha256(original),
                        'repeat_sha256': sha256(path)})
                    raise ValueError('Identical seeded engine requests produced different tokens')
                captures.append({'topology_id': ligand, 'phase': phase, 'sha256': sha256(path)})
                print(json.dumps({'gate': name, 'phase': phase, 'captured_ligands': len(captures)}), flush=True)
    report = {'state': 'passed', 'ligands': len(tops),
        'ordered_ligand_ids': [t.row['topology_id'] for t in tops],
        'attempts': len(tops) * config['attempts_per_ligand'] * 2,
        'token_repeat_exact': True, 'parser_status_counts_both_passes': dict(statuses),
        'engine_precision': engine.engine_precision, 'captures': captures,
        'engine_sampler': getattr(engine, 'engine_sampler', None),
        'decode_allocation': engine.allocation_info(require_exercised=True) if config.get('fast_decode_allocation') else None,
        'immutable_import_stat_cache': getattr(engine, 'import_stat_cache', None),
        'engine_import_stat_cache': getattr(engine, 'engine_import_stat_cache', None),
        'prior_engine_tokens_exact': bool(config.get('reference_gate_root')),
        'package_distribution_cache_hits': config.get('package_distribution_cache_hits', 0),
        'wall_seconds_after_model_load': time.perf_counter() - began,
        'timing_note': 'Repeatability gate with parent profiling (and optional engine CUDA profiling) on the repeat pass first group; not a throughput benchmark.'}
    if config.get('defer_cuda_init', False):
        report['engine_runtime'] = engine.engine_runtime
        minimum = engine.model.collective_rpc('throughput_finish_memory')
        if len(minimum) != 1 or not 0 <= minimum[0] <= 1:
            raise RuntimeError('Missing startup memory coverage')
        report['minimum_free_vram_fraction'] = minimum[0]
        if minimum[0] < config['minimum_free_vram_fraction']:
            raise RuntimeError('Device-wide free-VRAM floor failed during repeatability gate')
    atomic_json(root / 'results' / (name + '.json'), report)


if __name__ == '__main__':
    config = json.loads(Path(sys.argv[1]).read_text())
    try:
        validate(config)
    except BaseException as exc:
        import os
        import traceback
        root = Path(config['optimization_root']) / 'failures'
        atomic_json(root / (config['gate_name'] + '-' + os.environ.get('SLURM_PROCID', 'unknown') + '.json'),
                    {'error': repr(exc), 'traceback': traceback.format_exc(), 'updated_at': time.time()})
        raise
