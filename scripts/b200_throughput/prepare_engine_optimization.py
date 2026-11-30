"""Stage optional CPU-scheduling trials without changing the running payload."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess

from core import atomic_json, sha256


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', type=Path, required=True)
    parser.add_argument('--root', default='/mnt/fs2/casf-chembl34/experiments/qwen-throughput-optimization-v3')
    parser.add_argument('--reuse-allocation', action='store_true')
    parser.add_argument('--previous-root')
    parser.add_argument('--previous-alternatives', nargs='+', default=[])
    parser.add_argument('--host-bundle', action='store_true')
    parser.add_argument('--masked-gumbel', action='store_true')
    parser.add_argument('--metadata-cache', action='store_true')
    parser.add_argument('--cpu-bundle', action='store_true',
                        help='Cache immutable import stats and use native request-owned shallow parameter clones')
    parser.add_argument('--nvml-monitor', action='store_true',
                        help='Keep 20ms device-wide memory checks without CUDA memory-query calls')
    parser.add_argument('--backend-final-only', action='store_true',
                        help='Use native async state updates but deliver each token sequence to the frontend once')
    parser.add_argument('--prefill-bundle', action='store_true',
                        help='Inherit a qualified engine, disable prefix caching and cap scheduled tokens at 4096')
    parser.add_argument('--fast-allocation', action='store_true',
                        help='Require a qualified uncached parent, then skip native allocation calls proven to be no-ops')
    parser.add_argument('--metadata-workers', type=int,
                        help='Inherit the qualified engine and build its identical metadata mapping with 2..16 threads')
    parser.add_argument('--queue-sizes', type=int, nargs='+',
                        help='Ligands waiting per generation call; inherits the qualified active-request limit')
    parser.add_argument('--profile-engine-group', action='store_true')
    parser.add_argument('--time-limit', default='01:00:00')
    args = parser.parse_args()
    if args.metadata_workers is not None and not 2 <= args.metadata_workers <= 16:
        raise ValueError('Parallel metadata preparation was validated for 2..16 workers')
    if args.queue_sizes and (any(n < 1 or n > 250 for n in args.queue_sizes)
                            or len(set(args.queue_sizes)) != len(args.queue_sizes)
                            or args.masked_gumbel or args.metadata_cache):
        raise ValueError('Queue trials require distinct sizes in 1..250 and an already-qualified sampler/cache')
    if args.masked_gumbel and args.metadata_cache:
        raise ValueError('Metadata-only comparison must inherit an already-qualified sampler')
    if args.masked_gumbel or args.metadata_cache or args.cpu_bundle or args.nvml_monitor or args.backend_final_only or args.prefill_bundle or args.fast_allocation or args.metadata_workers:
        args.host_bundle = True
    base, source = args.stage.parent, Path(__file__).parent
    config = json.loads((base / 'optimization-full-v2/config-full.json').read_text())
    template_root = config['optimization_root']
    previous = args.previous_root or template_root
    root = args.root
    if (not root.startswith('/mnt/fs2/casf-chembl34/experiments/') or root == previous
            or any(not p.startswith('/mnt/fs2/casf-chembl34/experiments/') or p == root
                   for p in args.previous_alternatives)):
        raise ValueError('Engine trials require a separate shared-project experiment root')
    variants = [{'name': 'full_mp_sync_admission', 'settings': {'vllm_multiprocessing': True,
        'pause_request_admission': True, 'async_scheduling': False}},
        {'name': 'full_mp_async_admission', 'settings': {'vllm_multiprocessing': True,
        'pause_request_admission': True, 'async_scheduling': True}}]
    if args.host_bundle:
        variants = [{'name': 'full_host_bundle', 'overlap': True, 'settings': {
            'vllm_multiprocessing': True, 'pause_request_admission': True,
            'defer_cuda_init': True, 'vllm_multiprocessing_method': 'fork',
            'disable_engine_log_stats': True, 'compress_outputs': False}}]
    if args.masked_gumbel:
        variants[0].update(name='full_masked_gumbel', require_prior_token_match=True)
        variants[0]['settings']['skip_empty_gumbel_tiles'] = True
    if args.metadata_cache:
        variants[0].update(name='full_metadata_cache', require_prior_token_match=True)
        variants[0]['settings']['cache_package_distributions'] = True
    if args.queue_sizes:
        variants = [{'name': f'full_queue{size}', 'ligand_group_size': size,
                     'overlap': True, 'settings': {}} for size in args.queue_sizes]
    if args.cpu_bundle:
        if args.queue_sizes or args.metadata_cache:
            raise ValueError('CPU bundle requires an already-qualified queue and metadata configuration')
        variants[0].update(name='full_cpu_sampler_bundle' if args.masked_gumbel else 'full_cpu_bundle',
                           require_prior_token_match=True)
        variants[0]['settings'].update(cache_immutable_import_stats=True, sampling_params_skip_clone=True)
    if args.nvml_monitor:
        if args.queue_sizes:
            raise ValueError('NVML trial must inherit a qualified queue')
        variants[0].update(name='full_nvml_cpu_sampler_bundle' if args.cpu_bundle else 'full_nvml_monitor',
                           require_prior_token_match=True)
        variants[0]['settings']['memory_monitor_backend'] = 'nvml'
    if args.backend_final_only:
        if args.queue_sizes or args.cpu_bundle or args.masked_gumbel or args.metadata_cache or args.nvml_monitor:
            raise ValueError('Final-only trial inherits qualified sampler, CPU and queue settings')
        variants[0].update(name='full_backend_final_only', require_prior_token_match=True)
        variants[0]['settings'].update(backend_final_only=True,
                                       scheduler_cls='final_only_scheduler.FinalOnlyAsyncScheduler')
    if args.prefill_bundle:
        if args.queue_sizes or args.cpu_bundle or args.masked_gumbel or args.metadata_cache or args.nvml_monitor or args.backend_final_only or args.fast_allocation:
            raise ValueError('Prefill bundle inherits the qualified engine and sampler without other overrides')
        # Cache policy and prefill chunking intentionally change batch composition.
        # Require repeatability, then compare full outputs; native draw identity
        # is reserved for optimizations intended to preserve the schedule.
        variants[0].update(name='full_prefill4096_no_prefix', require_prior_token_match=False)
        variants[0]['settings'].update(enable_prefix_caching=False, max_num_batched_tokens=4096)
    if args.fast_allocation:
        if args.queue_sizes or args.cpu_bundle or args.masked_gumbel or args.metadata_cache or args.nvml_monitor or args.backend_final_only:
            raise ValueError('Fast allocation inherits a qualified uncached engine without other overrides')
        variants[0].update(name='full_fast_decode_allocation', require_prior_token_match=True)
        variants[0]['settings']['fast_decode_allocation'] = True
    if args.metadata_workers:
        if any((args.queue_sizes, args.cpu_bundle, args.masked_gumbel, args.metadata_cache,
                args.nvml_monitor, args.backend_final_only, args.prefill_bundle, args.fast_allocation)):
            raise ValueError('Parallel metadata preparation inherits an otherwise unchanged qualified engine')
        variants[0].update(name=f'full_parallel_metadata_w{args.metadata_workers}', require_prior_token_match=True)
        variants[0]['settings'] = {'metadata_cache_workers': args.metadata_workers}
    config.update({'optimization_root': root, 'previous_optimization_root': previous,
        'previous_alternative_roots': args.previous_alternatives,
        'allocation_time_limit': args.time_limit,
        'cache_package_distributions': args.metadata_cache or args.metadata_workers is not None,
        'profile_engine_group': args.profile_engine_group or
            (args.host_bundle and not (args.masked_gumbel or args.metadata_cache or args.queue_sizes or args.metadata_workers)),
        'sampler_micro_gate': args.masked_gumbel,
        'reuse_allocation': args.reuse_allocation,
        'source_manifest': 'source-manifest-engine.json', 'engine_variants': variants,
        'optimization_worker_limits': {
            **{v['name']: 250000 for v in variants},
            **{v['name'] + '-gate-' + phase: 33000 for v in variants for phase in ['first', 'repeat']}}})
    if args.metadata_workers:
        config['metadata_cache_workers'] = args.metadata_workers
    target = args.stage / 'code-engine'
    target.mkdir(parents=True, exist_ok=True)
    for path in source.iterdir():
        if path.is_file() and path.suffix in ['.py', '.sh', '.sbatch']:
            shutil.copy2(path, target / path.name)
    for name in ['shared_storage_env.sh', 'toolchain_env.sh']:
        shutil.copy2(base / 'deployment/code' / name, target / name)
    python = '/mnt/fs2/casf-chembl34/node-runtime/b200-4c/envs/qwen-vllm/bin/python'
    slot = '\n'.join(['#!/bin/bash', 'set -euo pipefail',
        f'source {root}/code-engine/shared_storage_env.sh', f'source {root}/code-engine/toolchain_env.sh',
        *(['export PYTORCH_NVML_BASED_CUDA_CHECK=1', 'export CUDA_DEVICE_ORDER=PCI_BUS_ID']
          if args.host_bundle else []),
        'if [[ "$2" == gate ]]; then',
        f'  exec {python}' + (' -X importtime' if args.host_bundle and not (args.masked_gumbel or args.metadata_cache) else '') +
        f' {root}/code-engine/optimization_engine_gate.py "$1"', 'fi',
        'if [[ "$2" == micro ]]; then',
        f'  exec {python} {root}/code-engine/sampler_microbenchmark.py "$1"', 'fi',
        f'exec {python} {root}/code-engine/optimization_full.py --config "$1" --phase "$2"', ''])
    (target / 'optimization_full_slot.sh').write_text(slot)
    (target / 'optimization_full_slot.sh').chmod(0o755)
    launch = (base / 'optimization-full-v2/code-full/optimization_full_launch.sbatch').read_text()
    launch = launch.replace(template_root, root).replace('/code-full', '/code-engine')
    launch = launch.replace('qwen-full-opt-4g', 'qwen-engine-opt-4g').replace('/config-full.json', '/config-engine.json')
    launch = launch.replace('/optimization_full_campaign.py', '/optimization_engine_campaign.py')
    launch = launch.replace('--time=08:00:00', '--time=' + args.time_limit)
    (target / 'optimization_engine_launch.sbatch').write_text(launch)
    selection = base / 'optimization-results/results/decoder_selection.json'
    if not selection.exists():
        raise FileNotFoundError('Copy the completed decoder replay proof before staging')
    (args.stage / 'results').mkdir(exist_ok=True)
    shutil.copy2(selection, args.stage / 'results/decoder_selection.json')
    atomic_json(args.stage / 'config-engine.json', config)
    atomic_json(args.stage / 'source-identity-engine.json', {
        'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=source, text=True).strip(),
        'new_large_artifact_copies': 0,
        'expected_maximum_additional_attempts': len(variants) * (1000000 + len(config['validation_topology_ids']) * 2000),
        'ledger_hard_ceiling': len(variants) * (1000000 + 33000 * 4 * 2), 'previous_root': previous,
        'authorization': 'User requested autonomous full-million throughput optimization until target.'})
    atomic_json(args.stage / 'source-manifest-engine.json', {
        str(path.relative_to(args.stage)): sha256(path) for path in args.stage.rglob('*')
        if path.is_file() and path.name != 'source-manifest-engine.json'})
    print(json.dumps({'stage': str(args.stage), 'conditional_full_trials': len(variants),
                      'repeat_panel': len(config['validation_topology_ids'])}))


if __name__ == '__main__':
    main()
