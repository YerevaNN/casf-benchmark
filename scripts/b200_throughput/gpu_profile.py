"""Bounded V22 engine/decoder profiling, separate from throughput timing."""
import argparse
import cProfile
import json
import os
from pathlib import Path
import pstats
import shutil
import subprocess
import time

from core import Budget, Parser, atomic_json, sha256, store_ligand
from resident_campaign import charged_attempts
from resident_experiment import scalar_audit


def profile_group(tops, count):
    if count != 2 or len(tops) < count:
        raise ValueError('V22 profiling requires one original two-ligand group per GPU')
    return tops[:count]


def worker(config):
    import torch
    from models import DeviceMemory, VLLM
    from optimization_worker import load
    from optimized_decoder import OptimizedDecoder

    began = time.perf_counter()
    worker_root, _, all_tops, tokenizer = load(config)
    root = worker_root / 'sessions/v22_profile'
    root.mkdir(parents=True, exist_ok=True)
    tops = profile_group(all_tops, config['profile_ligands_per_rank'])
    engine = VLLM(config, tokenizer)
    decoder, parser = OptimizedDecoder(config), Parser(tokenizer)
    memory = DeviceMemory(config['memory_monitor_backend'])
    memory.start()
    decoder.prepare(all_tops, config['decoder_chunk'], config['decoder_graph'])
    decoder.memory_preflight(all_tops, config['decoder_chunk'], config['decoder_graph'])
    memory.assert_floor(config['minimum_free_vram_fraction'])
    engine.model.collective_rpc('throughput_assert_memory_floor', args=(config['minimum_free_vram_fraction'],))
    if shutil.disk_usage(root.parent).free < config['storage_floor_bytes'] + config['profile_headroom_bytes']:
        raise RuntimeError('Insufficient shared-storage headroom for GPU profiling')
    budget = Budget(root / 'generation_budget.json', {'profile': len(tops) * config['attempts_per_ligand']})
    atomic_json(root / 'results/STARTUP.json', {'startup_seconds': time.perf_counter() - began})
    for top in tops:
        budget.reserve('profile', top.row['topology_id'], 0, config['attempts_per_ligand'])
    engine.reset_prefix_cache()
    host = cProfile.Profile()
    engine.model.collective_rpc('throughput_profile_start')
    host.enable()
    try:
        start = time.perf_counter()
        generated = engine.generate_many(tops, 0, config['attempts_per_ligand'])
        generation_seconds = time.perf_counter() - start
    finally:
        host.disable()
        engine.model.collective_rpc('throughput_profile_stop', args=(str(root / 'results/engine-profile'),))
    with (root / 'results/parent-cumulative.txt').open('w') as stream:
        pstats.Stats(host, stream=stream).strip_dirs().sort_stats('cumulative').print_stats(80)
    records = []
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=activities) as profile:
        for top, ids in zip(tops, generated):
            with torch.profiler.record_function('strict_parse'):
                parsed, parse_seconds = parser.batch(ids, top)
            with torch.profiler.record_function('fp32_decoder'):
                status, xyz, metrics = decoder.batched(top, parsed)
            metrics['parse_seconds'] = parse_seconds
            with torch.profiler.record_function('lossless_output_storage'):
                records.append(store_ligand(root / 'results/profile', top, ids, status, xyz,
                                            metrics, config['seed_base'], compressed=False))
    (root / 'results/decoder-cuda-kernels.txt').write_text(
        profile.key_averages().table(sort_by='self_cuda_time_total', row_limit=80))
    profile.export_chrome_trace(str(root / 'results/decoder-trace.json'))
    audit = scalar_audit(config, root, tops, decoder, parser, 'profile', memory)
    minimum = min(memory.stop(), engine.model.collective_rpc('throughput_finish_memory')[0])
    if minimum < config['minimum_free_vram_fraction']:
        raise ValueError('Profiling memory floor failed')
    report = {'state': 'complete', 'gpu_uuid': engine.engine_precision[0]['gpu_uuid'],
        'ligands': [t.row['topology_id'] for t in tops],
        'attempts': sum(r['attempts'] for r in records), 'generation_call_seconds_profiled': generation_seconds,
        'scalar_audit': audit, 'minimum_free_vram_fraction': minimum,
        'note': 'One original V22 two-ligand group per GPU. Diagnostic traces only; not a throughput or population-quality benchmark.'}
    atomic_json(root / 'results/PROFILE_REPORT.json', report)


def controller(root):
    from campaign import verify_deployment
    campaign = json.loads((root / 'CAMPAIGN_CONFIG.json').read_text())
    manifest = json.loads((root / 'source-manifest.json').read_text())
    for name, digest in manifest.items():
        if sha256(root / name) != digest:
            raise ValueError('Frozen profiling payload changed: ' + name)
    atomic_json(root / ('VERIFIED-' + os.environ['SLURM_JOB_ID'] + '.json'), {'code': manifest})
    config = json.loads((root / 'config.json').read_text())
    expected = 4 * config['profile_ligands_per_rank'] * config['attempts_per_ligand']
    if (expected > campaign['maximum_new_attempts'] or
            campaign['previously_charged_attempts'] + expected > campaign['cumulative_attempts_ceiling']):
        raise ValueError('Profiling exceeds its bounded generation budget')
    verify_deployment(Path(config['source_root']), config['deployment_manifest'])
    atomic_json(root / 'STATUS.json', {'state': 'running', 'job_id': os.environ['SLURM_JOB_ID']})
    command = ['srun', '--ntasks=4', '--gpus-per-task=1', '--gpu-bind=single:1',
               '--distribution=block:block', '--cpu-bind=cores', '--cpus-per-task=16',
               '--kill-on-bad-exit=1', f'--output={root}/slurm/profile-%j-%t.out',
               f'--error={root}/slurm/profile-%j-%t.err', 'bash', str(root / 'profile_slot.sh')]
    env = dict(os.environ)
    env.pop('SLURM_TRES_PER_TASK', None)
    result = subprocess.run(command, env=env)
    charged = sum(charged_attempts(root).values())
    if charged > campaign['maximum_new_attempts']:
        raise ValueError('Profiling exceeded its generation budget')
    workers = []
    if result.returncode == 0:
        workers = [json.loads((root / f'workers/rank-{i}/sessions/v22_profile/results/PROFILE_REPORT.json').read_text()) for i in range(4)]
        if len({w['gpu_uuid'] for w in workers}) != 4 or sum(w['attempts'] for w in workers) != expected:
            raise ValueError('Profiling lost four-GPU or attempt coverage')
    report = {'state': 'complete' if result.returncode == 0 else 'failed',
        'job_id': os.environ['SLURM_JOB_ID'], 'returncode': result.returncode,
        'charged_new_attempts': charged, 'workers': workers,
        'note': 'Instrumented profiling; do not use as an unprofiled throughput measurement.'}
    atomic_json(root / 'PROFILE_REPORT.json', report)
    atomic_json(root / 'STATUS.json', {'state': report['state'], 'job_id': report['job_id']})
    if result.returncode:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('--worker', action='store_true')
    args = parser.parse_args()
    if args.worker:
        try:
            worker(json.loads((args.root / 'config.json').read_text()))
        except BaseException as exc:
            import traceback
            atomic_json(args.root / 'failures' / ('profile-' + os.environ.get('SLURM_PROCID', 'unknown') + '.json'),
                        {'error': repr(exc), 'traceback': traceback.format_exc()})
            raise
    else:
        controller(args.root)


if __name__ == '__main__':
    main()
