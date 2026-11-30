"""Four disjoint shards of saved million-attempt decoder experiments."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import traceback

import numpy as np
import torch

from core import Parser, atomic_json, canonical_gpu_uuid, read_manifest, sha256, shard_rows, store_ligand, topology, unpack_ids
from models import precision_setup
from optimized_decoder import OptimizedDecoder
from optimization_metrics import aggregate_loss, geometry_indices, paired_loss
from package_distribution_cache import during_tokenizer_import


def load(config):
    with during_tokenizer_import(config):
        from transformers import AutoTokenizer
    precision_setup()
    if config.get('defer_cuda_init', False):
        if torch.cuda.is_initialized():
            raise RuntimeError('Parent CUDA initialized before deferred engine setup')
        assigned = os.environ.get('CUDA_VISIBLE_DEVICES', '')
        if not assigned or ',' in assigned:
            raise ValueError('Expected exactly one assigned B200')
        identity = subprocess.check_output(['nvidia-smi', '-i', assigned,
            '--query-gpu=uuid,name', '--format=csv,noheader'], text=True).strip().splitlines()
        if len(identity) != 1 or ', ' not in identity[0]:
            raise ValueError('Cannot resolve assigned GPU without initializing CUDA')
        uuid, name = identity[0].split(', ', 1)
        uuid = canonical_gpu_uuid(uuid)
        if 'B200' not in name:
            raise ValueError('Expected exactly one assigned B200')
        config['preflight_gpu_uuid'] = uuid
    else:
        if torch.cuda.device_count() != 1 or 'B200' not in torch.cuda.get_device_name(0):
            raise ValueError('Expected exactly one assigned B200')
        uuid, name = str(torch.cuda.get_device_properties(0).uuid), torch.cuda.get_device_name(0)
    if any(not os.environ.get(k, '').startswith('/mnt/fs2/casf-chembl34/')
           for k in ['TMPDIR', 'HF_HOME', 'TORCH_HOME', 'CUDA_CACHE_PATH', 'VLLM_CACHE_ROOT']):
        raise ValueError('Cache/temp escaped shared project storage')
    rank = int(os.environ['SLURM_PROCID'])
    source, root = Path(config['source_root']), Path(config['optimization_root'])
    if shutil.disk_usage(root).free < config['storage_floor_bytes']:
        raise RuntimeError('Shared-storage free-space floor reached')
    verified = json.loads((root / ('VERIFIED-' + os.environ['SLURM_JOB_ID'] + '.json')).read_text())
    for name, digest in verified['code'].items():
        if sha256(root / name) != digest:
            raise ValueError('Optimization source changed: ' + name)
    rows = read_manifest(source / 'inputs/primary_1k.csv', config['primary_hash'])
    if len(rows) != 1000 or int(os.environ['SLURM_NTASKS']) != 4:
        raise ValueError('Frozen four-GPU workload changed')
    tops = [topology(r) for r in shard_rows(rows, rank, config.get('ligand_order', 'manifest'))]
    tokenizer = AutoTokenizer.from_pretrained(config['model_path'], local_files_only=True, padding_side='left')
    tokenizer.pad_token = tokenizer.eos_token
    worker = root / 'workers' / f'rank-{rank}'
    atomic_json(worker / ('environment-' + config.get('environment_tag', 'replay') + '.json'), {'job_id': os.environ['SLURM_JOB_ID'],
        'gpu_uuid': uuid, 'gpu_name': name,
        'torch': torch.__version__, 'tf32_enabled': torch.backends.cuda.matmul.allow_tf32,
        'config': config})
    return worker, source / 'workers' / f'rank-{rank}', tops, tokenizer


def replay(config):
    cold = time.perf_counter()
    root, source, tops, tokenizer = load(config)
    parser, decoder = Parser(tokenizer), OptimizedDecoder(config)
    loaded = time.perf_counter() - cold
    smoke = []
    smoke_tops = [t for t in tops if t.row['topology_id'] in config['validation_topology_ids']]
    for variant in config['decoder_variants']:
        record = {'variant': variant, 'ligands': len(smoke_tops)}
        try:
            decoder.prepare(tops, variant['chunk'], variant['graph'])
            maximum = 0.
            for top in smoke_tops:
                path = source / 'results/candidate_full' / (top.row['topology_id'] + '.npz')
                with np.load(path) as data:
                    ids = unpack_ids(data['ids'], data['offsets'])[:config['optimization_smoke_attempts']]
                    reference_status = data['status'][:len(ids)].tolist()
                    reference_xyz = data['coordinates'][:len(ids)].copy()
                parsed, _ = parser.batch(ids, top)
                status, xyz, _ = decoder.decode(top, parsed, variant['chunk'], variant['graph'])
                if xyz.shape != reference_xyz.shape or status != reference_status:
                    raise ValueError('Decoder smoke shape or classification mismatch')
                mask = np.asarray(status) == 'ok'
                maximum = max(maximum, float(np.abs(xyz[mask] - reference_xyz[mask]).max(initial=0.)))
            record.update({'state': 'passed', 'max_abs_difference': maximum})
        except Exception as exc:
            record.update({'state': 'failed', 'error': repr(exc), 'traceback': traceback.format_exc()})
        smoke.append(record)
        atomic_json(root / 'results/decoder-smoke.json', {'new_qwen_attempts': 0, 'records': smoke})
        print(json.dumps({'smoke': variant['name'], 'state': record['state'], 'ligands': len(smoke_tops)}), flush=True)
        decoder.plans.clear()
        torch.cuda.empty_cache()
    for variant in config['decoder_variants']:
        name = variant['name']
        began = time.perf_counter()
        try:
            if next(r for r in smoke if r['variant']['name'] == name)['state'] != 'passed':
                raise RuntimeError('Decoder failed preliminary hardware smoke; see decoder-smoke.json')
            decoder.plans.clear()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            warm = time.perf_counter()
            decoder.prepare(tops, variant['chunk'], variant['graph'])
            preparation = time.perf_counter() - warm
            rows, arrays = [], []
            decode_seconds = 0.
            for top in tops:
                if shutil.disk_usage(root).free < config['storage_floor_bytes']:
                    raise RuntimeError('Shared-storage free-space floor reached')
                ligand = top.row['topology_id']
                path = source / 'results/candidate_full' / (ligand + '.npz')
                receipt = json.loads(path.with_suffix('.json').read_text())
                if sha256(path) != receipt['sha256']:
                    raise ValueError('Saved reference checksum changed')
                with np.load(path, allow_pickle=False) as data:
                    ids = unpack_ids(data['ids'], data['offsets'])
                    expected_status = data['status'].tolist()
                    expected_xyz = data['coordinates'].copy()
                    if data['attempt_index'].tolist() != list(range(1000)):
                        raise ValueError('Saved attempt order changed')
                parsed, parse_seconds = parser.batch(ids, top)
                status, xyz, metrics = decoder.decode(top, parsed, variant['chunk'], variant['graph'])
                bonds, centers = geometry_indices(top.row['generator_prompt_smiles'])
                row, distribution = paired_loss(status, xyz, expected_status, expected_xyz,
                                               config['coordinate_thresholds'], bonds, centers)
                row['topology_id'] = ligand
                rows.append(row)
                arrays.append(distribution)
                decode_seconds += metrics['decode_seconds']
                metrics.update({'parse_seconds': parse_seconds, 'coordinate_loss': row,
                                'reference_sha256': receipt['sha256'], 'new_qwen_attempts': 0})
                store_ligand(root / 'results' / name, top, ids, status, xyz, metrics, config['seed_base'])
                if len(rows) % 25 == 0:
                    print(json.dumps({'variant': name, 'finished_ligands': len(rows), 'total_ligands': len(tops),
                                      'max_abs_difference': max(r['max_abs_difference'] for r in rows)}), flush=True)
            distribution_path = root / 'results' / (name + '-loss.npz')
            np.savez_compressed(distribution_path, **{k: np.concatenate([a[k] for a in arrays]) for k in arrays[0]})
            report = {'variant': variant, 'state': 'complete', 'new_qwen_attempts': 0,
                'ordered_ligand_ids': [r['topology_id'] for r in rows],
                'loss': aggregate_loss(rows, arrays), 'decode_seconds': decode_seconds,
                'model_and_preflight_load_seconds': loaded, 'preparation_seconds': preparation,
                'worker_wall_seconds': time.perf_counter() - began,
                'tf32_enabled': bool(torch.backends.cuda.matmul.allow_tf32),
                'peak_gpu_bytes': torch.cuda.max_memory_allocated(),
                'loss_arrays_sha256': sha256(distribution_path)}
            atomic_json(root / 'results' / (name + '.json'), report)
        except Exception as exc:
            atomic_json(root / 'results' / (name + '.json'), {'variant': variant, 'state': 'failed',
                'error': repr(exc), 'traceback': traceback.format_exc(), 'new_qwen_attempts': 0,
                'worker_wall_seconds': time.perf_counter() - began})
            decoder.plans.clear()
            torch.cuda.empty_cache()
            print(traceback.format_exc(), flush=True)


def main():
    arguments = argparse.ArgumentParser()
    arguments.add_argument('--config', type=Path, required=True)
    args = arguments.parse_args()
    replay(json.loads(args.config.read_text()))


if __name__ == '__main__':
    main()
