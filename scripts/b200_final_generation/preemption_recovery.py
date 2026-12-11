"""Qualify an explicit scheduler overlay, then resume only unsaved job-65 ligands.

The original worker, resolved config and staged V22 snapshot stay immutable. The
overlay is loaded under its own name and, only for the recovery process, aliased
to the scheduler name in the frozen config. Forked engine processes inherit it.
Every recovered rank records the overlay and qualification provenance separately.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

from prepare import atomic_json, sha256


def receipt_contract_sha256(path: Path) -> str:
    payload = json.loads(path.read_text())
    # The pull loop revalidates retained shards and refreshes only this timestamp.
    # Hash every other field, including payload hashes and the full ID inventory.
    payload.pop('verified_at_unix')
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def checked_manifest(path: Path) -> dict:
    manifest = json.loads(path.read_text())
    if manifest['job_id'] != 65 or manifest['run_id'] != 'chembl34-qwen-v22-v4-final':
        raise ValueError('Recovery is restricted to the failed final logical job')
    for name, digest in manifest['files'].items():
        if sha256(Path(name)) != digest:
            raise ValueError(f'Recovery provenance file changed: {name}')
    for name, digest in manifest.get('preserved_receipt_contracts', {}).items():
        if receipt_contract_sha256(Path(name)) != digest:
            raise ValueError(f'Preserved receipt payload or ligand inventory changed: {name}')
    config = json.loads(Path(manifest['resolved_config']).read_text())
    if config['vllm_multiprocessing_method'] != 'fork':
        raise ValueError('Scheduler overlay requires the qualified fork engine')
    return manifest


def load_overlay(manifest: dict):
    sys.path.insert(0, str(Path(manifest['overlay_module']).parent))
    module = importlib.import_module('final_only_scheduler_recovery')
    if Path(module.__file__).resolve() != Path(manifest['overlay_module']).resolve():
        raise ValueError('Unexpected scheduler overlay import origin')
    module.verify_source()  # Keep all native vLLM source guards enabled.
    return module


def bind_qualification_scheduler(mode: str) -> str:
    # V22 validates this import name before constructing LLM. Keep the frozen
    # setting and bind the qualification implementation explicitly, as resume
    # does for its fixed overlay. Each mode runs in a fresh fork-based process.
    probe = importlib.import_module('preemption_probe')
    selected = probe.NativeProbeScheduler if mode == 'native' else probe.FixedProbeScheduler
    probe.FinalOnlyAsyncScheduler = selected
    sys.modules['final_only_scheduler'] = probe
    return selected.__module__ + '.' + selected.__qualname__


def load_base_worker(manifest: dict):
    spec = importlib.util.spec_from_file_location('preemption_recovery_base_worker', manifest['base_worker'])
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    cap = int(manifest['generation_group_cap'])
    if cap < 1:
        raise ValueError('Recovery ligand-group cap must be positive')
    original = worker.group_size_for_budget
    worker.group_size_for_budget = lambda *args, **kwargs: min(cap, original(*args, **kwargs))
    return worker


def qualify(path: Path, mode: str) -> dict:
    manifest = checked_manifest(path)
    config = json.loads(Path(manifest['resolved_config']).read_text())
    sys.path.insert(0, str(Path(manifest['runtime_stage']) / 'v22'))
    sys.path.insert(0, manifest['molgen_runtime'])
    load_overlay(manifest)
    import torch
    from core import Parser, store_ligand, topology
    from models import DeviceMemory, VLLM, precision_setup
    from optimized_decoder import OptimizedDecoder
    from package_distribution_cache import during_tokenizer_import
    from casf_benchmark.final_generation.storage import completed_ligands
    from rdkit import Chem

    Chem.SetUseLegacyStereoPerception(False)
    precision_setup()
    if torch.cuda.is_initialized() or int(os.environ['SLURM_NTASKS']) != 8:
        raise ValueError('Qualification requires eight deferred-CUDA workers')
    rank = int(os.environ['SLURM_PROCID'])
    tops = [topology(row) for row in manifest['rows_by_rank'][str(rank)]]
    if len(tops) != 2:
        raise ValueError('Qualification uses two ligands with 1,000 attempts each per rank')
    output = Path(manifest['qualification_root']) / mode / f'rank-{rank:02d}'
    if (output / 'COMPLETE.json').exists():
        raise ValueError('Refusing to repeat completed qualification')
    actual_scheduler = bind_qualification_scheduler(mode)
    worker = load_base_worker(manifest)
    deployment = worker._load_yaml(Path(manifest['deployment']))
    _, production_rows = worker._load_job(Path(manifest['campaign_root']), 65, rank, deployment)
    finished = completed_ligands(worker._spool_policies(deployment), run_id=manifest['run_id'], job_id=65, worker_rank=rank)
    warmup = {row['topology_id']: topology(row) for row in production_rows if row['topology_id'] not in finished}
    warmup.update({top.row['topology_id']: top for top in tops})
    warmup_tops = list(warmup.values())
    with during_tokenizer_import(config):
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(config['model_path'], local_files_only=True, padding_side='left')
    tokenizer.pad_token = tokenizer.eos_token
    parser = Parser(tokenizer)
    engine = VLLM(config, tokenizer)
    decoder = OptimizedDecoder(config)
    memory = DeviceMemory(config.get('memory_monitor_backend', 'nvml'))
    memory.start()
    decoder.prepare(warmup_tops, config['decoder_chunk'], config['decoder_graph'])
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        decoder.memory_preflight(warmup_tops, config['decoder_chunk'], config['decoder_graph'])
    memory.assert_floor(config['minimum_free_vram_fraction'])
    engine.model.collective_rpc('throughput_assert_memory_floor', args=(config['minimum_free_vram_fraction'],))
    engine.reset_prefix_cache()
    def process(group, generated):
        receipts = []
        with torch.cuda.stream(stream):
            for top, ids in zip(group, generated):
                parsed, seconds = parser.batch(ids, top)
                statuses, xyz, metrics = decoder.batched(top, parsed)
                metrics['parse_seconds'] = seconds
                receipts.append(store_ligand(output, top, ids, statuses, xyz, metrics, config['seed_base']))
        return receipts

    cap = int(manifest['generation_group_cap'])
    receipts = []
    with ThreadPoolExecutor(max_workers=1) as decoder_worker:
        pending = []
        for begin in range(0, len(tops), cap):
            memory.assert_floor(config['minimum_free_vram_fraction'])
            group = tops[begin:begin + cap]
            generated = engine.generate_many(group, 0, 1000)
            pending.append(decoder_worker.submit(process, group, generated))
        for future in pending:
            receipts.extend(future.result())
    minimum = min(memory.stop(), *engine.model.collective_rpc('throughput_finish_memory'))
    if minimum < config['minimum_free_vram_fraction']:
        raise ValueError(f'Qualification crossed the free-VRAM floor: observed={minimum:.8f}')
    report = {'state': 'complete', 'mode': mode, 'rank': rank, 'attempts': 2000,
              'actual_qualification_scheduler': actual_scheduler,
              'scheduler_name_in_frozen_config': config['scheduler_cls'],
              'generation_group_cap': cap, 'full_remaining_decoder_warmup_topologies': len(warmup_tops),
              'manifest_sha256': sha256(path), 'minimum_free_vram_fraction': minimum,
              'ligands': [t.row['topology_id'] for t in tops], 'receipts': receipts,
              'allocation': engine.allocation_info(require_exercised=True),
              'completed_at_unix': time.time()}
    atomic_json(output / 'COMPLETE.json', report)
    return report


def compare(path: Path) -> dict:
    import numpy as np
    manifest = checked_manifest(path)
    root = Path(manifest['qualification_root'])
    observed = {}
    for mode, name in (('native', 'NativeProbeScheduler'), ('fixed', 'FixedProbeScheduler')):
        logs = list((root / 'logs').glob(mode + '-*.out'))
        observed[mode] = any('preemption_probe_stale_output_seen' in line and name in line
                             for log in logs for line in log.read_text().splitlines())
    cpu_proof = json.loads(Path(manifest['cpu_stale_forwarding_proof']).read_text())
    if cpu_proof['state'] != 'passed' or cpu_proof['actual_native_helper_cases_passed'] < 3:
        raise ValueError('Actual native-helper stale-forwarding CPU proof has not passed')
    attempts = accepted = 0
    for rank in range(8):
        directories = [root / mode / f'rank-{rank:02d}' for mode in ('native', 'fixed')]
        reports = [json.loads((p / 'COMPLETE.json').read_text()) for p in directories]
        for report, implementation in zip(reports, ('NativeProbeScheduler', 'FixedProbeScheduler')):
            if report['actual_qualification_scheduler'] != 'preemption_probe.' + implementation:
                raise ValueError('Qualification did not use the declared native/fixed implementation')
            if report['generation_group_cap'] != manifest['generation_group_cap']:
                raise ValueError('Qualification used a different ligand-group cap')
        expected = [r['topology_id'] for r in manifest['rows_by_rank'][str(rank)]]
        if any(r['state'] != 'complete' or r['attempts'] != 2000 or r['ligands'] != expected
               or r['manifest_sha256'] != sha256(path) for r in reports):
            raise ValueError('Native/fixed qualification coverage differs')
        for ligand in expected:
            files = [p / (ligand + '.npz') for p in directories]
            for file in files:
                receipt = json.loads(file.with_suffix('.json').read_text())
                if receipt['attempts'] != 1000 or receipt['sha256'] != sha256(file):
                    raise ValueError('Qualification payload checksum changed')
            with np.load(files[0], allow_pickle=False) as a, np.load(files[1], allow_pickle=False) as b:
                for key in ('ids', 'offsets', 'status', 'attempt_index', 'seeds'):
                    if not np.array_equal(a[key], b[key]):
                        raise ValueError(f'Native/fixed {key} mismatch for {ligand}')
                mask = a['status'] == 'ok'
                if a['coordinates'][mask].tobytes() != b['coordinates'][mask].tobytes():
                    raise ValueError(f'Native/fixed accepted coordinate bits differ for {ligand}')
                accepted += int(mask.sum())
            attempts += 1000
    report = {'state': 'passed', 'manifest_sha256': sha256(path), 'paired_attempts': attempts,
              'additional_qualification_attempts': attempts * 2,
              'bitwise_equal_accepted_geometries': accepted,
              'native_and_fixed_tokens_and_statuses_identical': True,
              'native_stale_output_observed': observed['native'],
              'fixed_stale_output_observed': observed['fixed'],
              'cpu_native_stale_forwarding_verified': True,
              'production_group_cap': manifest['generation_group_cap'],
              'scope': 'eight two-ligand groups; not a full-million-attempt V22 replay',
              'completed_at_unix': time.time()}
    atomic_json(root / 'COMPARISON.json', report)
    return report


def resume(path: Path, arguments: list[str]) -> None:
    manifest = checked_manifest(path)
    comparison_path = Path(manifest['qualification_root']) / 'COMPARISON.json'
    comparison = json.loads(comparison_path.read_text())
    if (comparison['state'] != 'passed' or comparison['manifest_sha256'] != sha256(path)
            or not comparison.get('cpu_native_stale_forwarding_verified')
            or comparison.get('production_group_cap') != manifest['generation_group_cap']):
        raise ValueError('The exact recovery overlay has not passed GPU qualification')
    if arguments[:1] == ['--']:
        arguments = arguments[1:]
    for flag, expected in (('--job-id', '65'), ('--run-id', manifest['run_id']),
                           ('--resolved-config', manifest['resolved_config']),
                           ('--control-root', manifest['control_root']),
                           ('--campaign-root', manifest['campaign_root']),
                           ('--deployment', manifest['deployment'])):
        if (arguments.count(flag) != 1 or arguments.index(flag) + 1 >= len(arguments)
                or arguments[arguments.index(flag) + 1] != expected):
            raise ValueError(f'Unexpected recovery worker argument: {flag}')
    module = load_overlay(manifest)
    sys.modules['final_only_scheduler'] = module
    import torch
    if torch.cuda.is_initialized():
        raise ValueError('Overlay import initialized parent CUDA')
    rank = int(os.environ['SLURM_PROCID'])
    directory = Path(manifest['control_root']) / manifest['run_id'] / 'job-0065' / f'rank-{rank:02d}'
    record = {'state': 'started', 'manifest_sha256': sha256(path),
              'comparison_sha256': sha256(comparison_path), 'slurm_job_id': os.environ['SLURM_JOB_ID'],
              'base_worker_commit': manifest['base_worker_commit'], 'patch_commit': manifest['patch_commit'],
              'overlay_module': module.__file__, 'overlay_sha256': sha256(Path(module.__file__)),
              'base_resolved_config_sha256': sha256(Path(manifest['resolved_config'])),
              'generation_group_cap': manifest['generation_group_cap'],
              'note': 'Base staged V22 files unchanged; explicit per-process native-preemption compatibility fix.'}
    atomic_json(directory / 'SCHEDULER_RECOVERY.json', record)
    sys.argv = [manifest['base_worker'], *arguments]
    load_base_worker(manifest).main()
    record['state'] = 'complete'
    record['completion_sha256'] = sha256(directory / 'COMPLETE.json')
    atomic_json(directory / 'SCHEDULER_RECOVERY.json', record)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    sub = parser.add_subparsers(dest='command', required=True)
    probe = sub.add_parser('qualify')
    probe.add_argument('--mode', choices=('native', 'fixed'), required=True)
    sub.add_parser('compare')
    recovery = sub.add_parser('resume')
    recovery.add_argument('worker_args', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.command == 'qualify':
        print(json.dumps(qualify(args.manifest, args.mode)), flush=True)
    elif args.command == 'compare':
        print(json.dumps(compare(args.manifest)), flush=True)
    else:
        resume(args.manifest, args.worker_args)


if __name__ == '__main__':
    main()
