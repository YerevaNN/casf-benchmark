"""GPU equivalence and isolated timing of the empty-tile sampler shortcut."""
import json
from pathlib import Path
import statistics
import sys
import time

import torch

from core import atomic_json
from masked_gumbel import masked_gumbel_kernel, verify_source
from models import DeviceMemory
from optimization_worker import load
from vllm.v1.worker.gpu.sample import gumbel


def benchmark(config):
    root, _, _, _ = load(config)
    torch.manual_seed(20261130)
    native = gumbel._gumbel_sample_kernel
    identity = verify_source()
    vocab = int(json.loads((Path(config['model_path']) / 'config.json').read_text())['vocab_size'])
    memory = DeviceMemory(config.get('memory_monitor_backend', 'cuda'))
    memory.start()
    checks, measurements = [], []

    def sample(kernel, args):
        gumbel._gumbel_sample_kernel = kernel
        return gumbel.gumbel_sample(**args)

    def inputs(rows, vocab, mode, dtype=torch.float32):
        logits = torch.full((rows, vocab + 17), float('-inf'), device='cuda', dtype=dtype)[:, :vocab]
        if mode == 'dense':
            logits.normal_()
        else:
            low = max(0, vocab - 4096) if mode == 'clustered' else 0
            indices = torch.randint(low, vocab, (rows, min(50, vocab)), device='cuda')
            logits.scatter_(1, indices, torch.randn(indices.shape, device='cuda', dtype=dtype))
        return {'logits': logits,
            'expanded_idx_mapping': torch.randperm(rows, device='cuda', dtype=torch.int32),
            'temperature': torch.ones(rows, device='cuda'),
            'seed': torch.arange(rows, device='cuda', dtype=torch.int64) * 104729 + (1 << 40),
            'pos': torch.arange(rows, device='cuda', dtype=torch.int64) % 317,
            'apply_temperature': False, 'is_drafting': False}

    def check(label, args):
        expected = sample(native, args)
        actual = sample(masked_gumbel_kernel, args)
        if not torch.equal(expected, actual):
            raise ValueError('Empty-tile sampler changed native sampled tokens: ' + label)
        checks.append({'name': label, 'rows': args['logits'].shape[0], 'exact_token_match': True})

    try:
        edge = inputs(32, 2507, 'uniform')
        edge['temperature'][::3] = .7
        edge['temperature'][::7] = 0
        edge['logits'][0] = float('-inf')
        edge['logits'][1] = 0
        edge['logits'][2, 1024] = float('nan')
        edge['logits'][3, [0, 1024, 2506]] = float('inf')
        edge['logits'][4] = float('-inf')
        edge['logits'][4, 2506] = float('nan')
        edge['expanded_idx_mapping'][6] = -1
        edge['logits'][6] = float('-inf')
        for dtype in [torch.float32, torch.bfloat16]:
            for fp64 in [False, True]:
                args = {**edge, 'logits': edge['logits'].to(dtype), 'use_fp64': fp64}
                for apply_temperature in [False, True]:
                    for drafting in [False, True]:
                        args.update(apply_temperature=apply_temperature, is_drafting=drafting)
                        check(f'edges-{dtype}-{fp64}-{apply_temperature}-{drafting}', args)
                args.update(bias=torch.zeros_like(args['logits']))
                args['bias'][5, 0] = float('nan')
                check(f'bias-{dtype}-{fp64}', args)
                args.pop('bias')
                # The shortcut must preserve every logits-cache side effect.
                caches = []
                for kernel in [native, masked_gumbel_kernel]:
                    cache = torch.zeros((32, 2, 2507), device='cuda', dtype=dtype)
                    output = sample(kernel, {**args, 'logits_cache': cache,
                        'logits_cache_col': torch.ones((), device='cuda', dtype=torch.int32)})
                    caches.append((output, cache))
                if (not torch.equal(caches[0][0], caches[1][0])
                        or not torch.equal(caches[0][1].view(torch.uint8), caches[1][1].view(torch.uint8))):
                    raise ValueError('Sampler logits-cache contents changed')
                checks.append({'name': f'cache-{dtype}-{fp64}', 'rows': 32, 'exact_token_match': True})
        for rows, mode in [(1, 'clustered'), (32, 'clustered'), (512, 'clustered'),
                           (2048, 'clustered'), (2048, 'uniform'), (512, 'dense')]:
            args = inputs(rows, vocab, mode)
            check(f'production-vocab-{rows}-{mode}', args)
            permutation = torch.randperm(rows, device='cuda')
            permuted = {**args, 'logits': args['logits'][permutation],
                        'expanded_idx_mapping': args['expanded_idx_mapping'][permutation],
                        'pos': args['pos'][permutation]}
            if not torch.equal(sample(native, args)[permutation], sample(masked_gumbel_kernel, permuted)):
                raise ValueError('Sampler request permutation changed its seeded stream')
            timings = {}
            for name, kernel in [('native', native), ('empty_tile', masked_gumbel_kernel)]:
                for _ in range(3): sample(kernel, args)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    output = sample(kernel, args)
                samples = []
                for _ in range(3):
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    start.record()
                    for _ in range(30): graph.replay()
                    end.record()
                    end.synchronize()
                    samples.append(start.elapsed_time(end) / 30)
                timings[name] = statistics.median(samples)
                del graph, output
            measurements.append({'rows': rows, 'mode': mode, 'milliseconds': timings,
                'speedup': timings['native'] / timings['empty_tile']})
            print(json.dumps(measurements[-1]), flush=True)
        minimum = memory.stop()
        if minimum < config['minimum_free_vram_fraction']:
            raise RuntimeError('Sampler microbenchmark VRAM floor failed')
        atomic_json(root / 'results/sampler-micro.json', {'state': 'passed', 'new_qwen_attempts': 0,
            'native_source_sha256': identity, 'checks': checks, 'measurements': measurements,
            'minimum_free_vram_fraction': minimum,
            'note': 'Synthetic post-top-k logits, CUDA graph replay. This is not a 1M generation timing.'})
    finally:
        gumbel._gumbel_sample_kernel = native


if __name__ == '__main__':
    config = json.loads(Path(sys.argv[1]).read_text())
    try:
        benchmark(config)
    except BaseException as exc:
        import os
        import traceback
        atomic_json(Path(config['optimization_root']) / 'failures' /
            ('sampler-micro-' + os.environ.get('SLURM_PROCID', 'unknown') + '.json'),
            {'error': repr(exc), 'traceback': traceback.format_exc(), 'updated_at': time.time()})
        raise
