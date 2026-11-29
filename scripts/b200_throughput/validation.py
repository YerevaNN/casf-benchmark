"""100-ligand TF32 validation and full-baseline replay, without resampling IDs."""
from collections import Counter
import json
import os
from pathlib import Path
import time

import numpy as np

from core import (Budget, Parser, atomic_json, load_tokens, read_manifest,
                  save_tokens, sha256, topology, unpack_ids)
from numerics import compare, validation_ids
from orchestration import partition


def captured(engine, seed_top, count, call_id, root, budget):
    path = root / 'captures/smoke' / call_id / f'0000-{count:04d}.npz'
    key = ('smoke', call_id, 0, count)
    if path.exists():
        if key not in budget.submitted:
            raise ValueError('Saved validation IDs have no charged reservation')
        ids = load_tokens(path)
        if len(ids) != count:
            raise ValueError('Incomplete validation capture')
        receipt = path.with_suffix('.json')
        if receipt.exists() and json.loads(receipt.read_text())['sha256'] != sha256(path):
            raise ValueError('Validation capture checksum changed')
        return ids
    if key in budget.submitted:
        for previous in sorted((root / 'captures/smoke').glob(call_id + '-recovery-*/' + path.name)):
            recovered_key = ('smoke', previous.parent.name, 0, count)
            if recovered_key in budget.submitted:
                return captured(engine, seed_top, count, previous.parent.name, root, budget)
        # Explicitly budget this debug retry under a new call identity, preserving
        # its seed for the repeatability check. The old call remains charged.
        call_id += '-recovery-' + os.environ['SLURM_JOB_ID']
        return captured(engine, seed_top, count, call_id, root, budget)
    budget.reserve('smoke', call_id, 0, count)
    ids = engine.generate(seed_top, 0, count)
    if len(ids) != count:
        raise ValueError('Incomplete validation generation')
    save_tokens(path, ids)
    atomic_json(path.with_suffix('.json'), {'sha256': sha256(path), 'count': count, 'seed_topology_id': seed_top.row['topology_id']})
    return ids


def check_decoder(decoder, parser, tokenizer, top, ids, config):
    reference, _ = parser.batch(ids, top, direct=False)
    direct, _ = parser.batch(ids, top, direct=True)
    if reference != direct:
        raise ValueError('Exact parser, graph or classification parity failed')
    valid = [item for item in direct if item[0] == 'ok']
    real_valid = len(valid)
    if not valid:
        # Cover the tensor contract for this graph even when all real generations
        # fail. Report this separately; synthetic codes add no Qwen attempts.
        from molgen3D.data_processing.coordtoken import CodeStream
        stream = CodeStream(top.tokens, top.positions, tuple((i * 131 + 37) % 4096 for i in range(len(top.positions))), 173)
        valid = [('ok', stream)]
        synthetic_ids = tokenizer.encode('[CONFORMER]' + stream.serialize() + '[/CONFORMER]', add_special_tokens=False)
        if parser.reference(synthetic_ids, top) != parser.direct(synthetic_ids, top):
            raise ValueError('Synthetic stream parser parity failed')
    expected_status, expected_xyz, _ = decoder.reference(top, valid)
    original_chunk = decoder.config['decoder_chunk']
    try:
        decoder.config['decoder_chunk'] = 1
        status, xyz, _ = decoder.batched(top, valid)
        scalar = compare(status, xyz, expected_status, expected_xyz, config['reference_coordinate_atol'])
    finally:
        decoder.config['decoder_chunk'] = original_chunk
    checks = []
    for count in [8, 256, 257]:
        indices = np.arange(count) % len(valid)
        replay = [valid[i] for i in indices]
        status, xyz, metrics = decoder.batched(top, replay)
        row = compare(status, xyz, [expected_status[i] for i in indices], expected_xyz[indices], config['batched_coordinate_atol'])
        row.update({'attempts_replayed': count, 'chunks': metrics['decoder_chunks']})
        if count in [8, 256] and all(s == 'ok' for s in status):
            stock = decoder.codec.decode_batch([item[1].serialize() for item in replay])
            stock_xyz = np.stack([coordinates[list(stream.atom_positions)] for stream, coordinates in stock]).astype(np.float32)
            stock_check = compare(status, xyz, ['ok'] * count, stock_xyz, 0.)
            if not stock_check['passed'] or stock_check['bitwise_equal_fraction'] != 1.:
                raise ValueError('Direct arrays changed the stock batched decoder output')
            row['stock_batch_bitwise_equal'] = True
        checks.append(row)
    return {'topology_id': top.row['topology_id'], 'real_attempts': len(ids), 'real_valid_streams': real_valid,
            'synthetic_neural_coverage': real_valid == 0,
            'parse_status_counts': dict(Counter(s for s, _ in direct)),
            'scalar_fallback': scalar, 'batched_checks': checks,
            'batched_passed': all(row['passed'] for row in checks),
            'max_abs_difference': max(row['max_abs_difference'] for row in checks)}


def validate(root, tops, tokenizer, config, budget, kind):
    from models import Decoder, HF, VLLM
    began = time.perf_counter()
    parser, decoder = Parser(tokenizer), Decoder(config)
    engine = HF(config, tokenizer) if kind == 'hf' else VLLM(config, tokenizer)
    phase = 'validate_' + kind
    records = []
    for case_index, top in enumerate(tops):
        prefix = config.get('validation_vllm_call_prefix', phase) if kind == 'vllm' else phase
        name = prefix + '-' + top.row['topology_id']
        seed_name = phase + '-' + top.row['topology_id']
        seed_top = type(top)({**top.row, 'topology_id': seed_name}, top.tokens, top.positions, top.segments, top.tail)
        count = config['validation_hf_attempts'] if kind == 'hf' else config['validation_vllm_attempts']
        if kind == 'vllm' and case_index in config.get('validation_vllm_multi_case_offsets', []):
            count = config['validation_vllm_multi_attempts']
        if kind == 'vllm':
            engine.reset_prefix_cache()
        ids = captured(engine, seed_top, count, name, root, budget)
        record = check_decoder(decoder, parser, tokenizer, top, ids, config)
        if kind == 'vllm':
            engine.reset_prefix_cache()
            repeated = captured(engine, seed_top, count, 'repeat-' + name, root, budget)
            if ids != repeated:
                raise ValueError('Identical vLLM seeds/requests produced different tokens')
            record['token_repeat_exact'] = True
        records.append(record)
        atomic_json(root / 'results' / phase / (top.row['topology_id'] + '.json'), record)
        print(json.dumps({'phase': phase, 'finished_ligands': len(records), 'total_ligands': len(tops), 'topology_id': record['topology_id'], 'max_abs_difference': record['max_abs_difference'], 'batched_passed': record['batched_passed']}), flush=True)
    import torch
    report = {'passed': True, 'phase': phase, 'ligands': len(records), 'ordered_ligand_ids': [r['topology_id'] for r in records],
              'decoder_implementation_sha256': sha256(Path(__import__('models').__file__)),
              'scalar_fallback_passed': all(r['scalar_fallback']['passed'] for r in records),
              'batched_passed': all(r['batched_passed'] for r in records),
              'max_abs_difference': max(r['max_abs_difference'] for r in records),
              'ligands_without_real_valid_streams': [r['topology_id'] for r in records if r['synthetic_neural_coverage']],
              'new_attempts_charged_cumulative': budget.state['counts'], 'wall_seconds': time.perf_counter() - began,
              'tf32_enabled': bool(torch.backends.cuda.matmul.allow_tf32),
              'actual_float32_matmul_precision': torch.get_float32_matmul_precision(),
              'actual_vllm_multiprocessing': os.environ.get('VLLM_ENABLE_V1_MULTIPROCESSING'),
              'records': records}
    if not report['tf32_enabled']:
        raise ValueError('TF32 must remain enabled')
    if not report['scalar_fallback_passed']:
        raise ValueError('The original-precision scalar fallback failed correctness')
    atomic_json(root / 'results' / (phase + '.json'), report)
    return report


def baseline_replay(root, tops, tokenizer, config):
    from models import Decoder
    parser, decoder = Parser(tokenizer), Decoder(config)
    began = time.perf_counter()
    rows = []
    for top in tops:
        directory = root / 'results/hf_full'
        receipt = json.loads((directory / (top.row['topology_id'] + '.json')).read_text())
        path = directory / (top.row['topology_id'] + '.npz')
        if sha256(path) != receipt['sha256']:
            raise ValueError('Baseline output checksum changed')
        with np.load(path, allow_pickle=False) as data:
            ids = unpack_ids(data['ids'], data['offsets'])
            expected_status = data['status'].tolist()
            expected_xyz = data['coordinates'].copy()
        reference, _ = parser.batch(ids, top, direct=False)
        direct, _ = parser.batch(ids, top, direct=True)
        if direct != reference:
            raise ValueError('Full-baseline parser parity failed')
        status, xyz, _ = decoder.batched(top, direct)
        result = compare(status, xyz, expected_status, expected_xyz, config['coordinate_atol'])
        scalar_passed = True
        if not result['passed']:
            original = config['decoder_chunk']
            try:
                config['decoder_chunk'] = 1
                status, xyz, _ = decoder.batched(top, direct)
                scalar = compare(status, xyz, expected_status, expected_xyz, config['reference_coordinate_atol'])
                scalar_passed = scalar['passed']
            finally:
                config['decoder_chunk'] = original
        if not scalar_passed:
            raise ValueError('Baseline replay failed even with reference-preserving scalar decoding')
        result.update({'topology_id': top.row['topology_id'], 'attempts': len(ids), 'baseline_sha256': receipt['sha256'], 'scalar_fallback_passed': scalar_passed})
        rows.append(result)
        atomic_json(root / 'results/baseline_replay' / (top.row['topology_id'] + '.json'), result)
        print(json.dumps({'phase': 'baseline_replay', 'finished_ligands': len(rows), 'total_ligands': len(tops), **result}), flush=True)
    report = {'passed': True, 'ordered_ligand_ids': [r['topology_id'] for r in rows], 'attempts': sum(r['attempts'] for r in rows),
              'batched_passed': all(r['passed'] for r in rows), 'scalar_fallback_passed': True,
              'max_abs_difference': max(r['max_abs_difference'] for r in rows), 'new_qwen_attempts': 0,
              'wall_seconds': time.perf_counter() - began, 'records': rows}
    atomic_json(root / 'results/baseline_replay.json', report)
    return report


def main():
    import argparse
    from run import load
    arguments = argparse.ArgumentParser()
    arguments.add_argument('--config', required=True)
    arguments.add_argument('--kind', choices=['hf', 'vllm'], required=True)
    args = arguments.parse_args()
    config = json.loads(Path(args.config).read_text())
    config['phase'] = 'validate_' + args.kind
    root, _, _, tokenizer = load(config)
    source = Path(config['root'])
    rows = read_manifest(source / 'inputs/primary_1k.csv', config['primary_hash'])
    panel = read_manifest(source / 'inputs/optimization_100.csv', config['panel_hash'])
    ids = validation_ids(rows, panel)
    if ids != config['validation_topology_ids']:
        raise ValueError('Frozen validation coverage changed')
    by_id = {row['topology_id']: row for row in rows}
    selected = partition(ids, config['rank'], config['world_size'])
    tops = [topology(by_id[key]) for key in selected]
    budget = Budget(root / 'generation_budget.json', config['budget_limits'])
    try:
        validate(root, tops, tokenizer, config, budget, args.kind)
    except BaseException as exc:
        import traceback
        atomic_json(root / 'results' / ('FAILED-' + config['phase'] + '.json'), {'error': repr(exc), 'traceback': traceback.format_exc(), 'at': time.time()})
        raise


if __name__ == '__main__':
    main()
