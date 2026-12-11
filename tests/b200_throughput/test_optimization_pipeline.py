from contextlib import contextmanager
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.mark.parametrize('overlap', [False, True])
@pytest.mark.parametrize('deferred', [False, True])
@pytest.mark.parametrize('failure', ['none', 'write', 'space', 'vram'])
@pytest.mark.parametrize('graph', [False, True])
def test_full_pipeline_commits_ordered_mixed_outcomes_and_never_false_complete(tmp_path, monkeypatch, overlap, deferred, failure, graph):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts/b200_throughput'))
    from core import Topology, sha256
    tops = [Topology({'topology_id': str(i), 'generator_prompt_smiles': 'C'}, ('[C]',), (0,), ('[C]',), '') for i in range(5)]
    generated_groups = []
    initialization = []
    active_stream, preflight_streams = [None], []

    class Engine:
        engine_runtime = None
        engine_sampler = None
        engine_precision = [{'tf32_enabled': True, 'float32_matmul_precision': 'high',
                             'default_dtype': 'torch.float32'}]
        def __init__(self, *args):
            initialization.append('engine')
            self.model = SimpleNamespace(collective_rpc=lambda method, **kwargs: [.08])
        def reset_prefix_cache(self): pass
        def generate_many(self, group, begin, count):
            generated_groups.append([t.row['topology_id'] for t in group])
            return [[[j] for j in range(count)] for _ in group]

    class Parser:
        def __init__(self, *args): pass
        def batch(self, ids, top):
            return [('graph_mismatch' if row == [1] else 'ok', None) for row in ids], .001

    class Decoder:
        def __init__(self, *args): initialization.append('decoder')
        def prepare(self, *args): pass
        def memory_preflight(self, all_tops, chunk, used_graph):
            assert all_tops is tops and chunk == 4 and used_graph is graph
            preflight_streams.append(active_stream[0])
            return {'shapes': 1, 'new_qwen_attempts': 0}
        def batched(self, top, parsed):
            if preflight_streams: assert active_stream[0] is preflight_streams[0]
            xyz = np.zeros((len(parsed), 1, 3), np.float32)
            xyz[[i for i, p in enumerate(parsed) if p[0] != 'ok']] = np.nan
            return [p[0] for p in parsed], xyz, {'decode_seconds': .001}

    class Memory:
        def __init__(self, backend): assert backend == 'cuda'
        def start(self): pass
        def stop(self): return .1
        def assert_floor(self, fraction):
            assert fraction == .05
            if failure == 'vram': raise RuntimeError('Device-wide free-VRAM floor failed')
            return .1

    @contextmanager
    def stream_context(stream):
        previous, active_stream[0] = active_stream[0], stream
        try: yield
        finally: active_stream[0] = previous
    default_stream = object()
    fake_torch = SimpleNamespace(cuda=SimpleNamespace(Stream=lambda: object(),
        stream=stream_context, current_stream=lambda: default_stream),
        backends=SimpleNamespace(cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=True))))
    monkeypatch.setitem(sys.modules, 'torch', fake_torch)
    monkeypatch.setitem(sys.modules, 'models', SimpleNamespace(DeviceMemory=Memory, VLLM=Engine))
    monkeypatch.setitem(sys.modules, 'optimized_decoder', SimpleNamespace(OptimizedDecoder=Decoder))
    monkeypatch.setitem(sys.modules, 'optimization_worker', SimpleNamespace(load=lambda config: (tmp_path, None, tops, None)))
    path = Path(__file__).resolve().parents[2] / 'scripts/b200_throughput/optimization_full.py'
    spec = importlib.util.spec_from_file_location('mock_optimization_full', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, 'Parser', Parser)
    config = {'experiment': {'name': 'trial', 'ligand_group_size': 2, 'overlap': overlap},
        'defer_cuda_init': deferred, 'compress_outputs': not deferred,
        'optimization_worker_limits': {'trial': 15}, 'decoder_chunk': 4, 'decoder_graph': graph,
        'minimum_free_vram_fraction': .05, 'attempts_per_ligand': 3, 'seed_base': 123,
        'storage_floor_bytes': 1, 'fail_fast_vram': True}
    if deferred and failure == 'none': config['preflight_decoder_memory'] = True
    if failure == 'space':
        monkeypatch.setattr(module.shutil, 'disk_usage', lambda *a: SimpleNamespace(free=0))
        with pytest.raises(RuntimeError, match='Shared-storage floor'):
            module.generate_full(config)
        assert not generated_groups
        assert not (tmp_path / 'generation_budget.json').exists()
        assert not (tmp_path / 'results/trial/COMPLETE.json').exists()
        return
    if failure == 'vram':
        with pytest.raises(RuntimeError, match='free-VRAM floor'):
            module.generate_full(config)
        assert not generated_groups
        assert not (tmp_path / 'generation_budget.json').exists()
        assert not (tmp_path / 'results/trial/COMPLETE.json').exists()
        return
    if failure == 'write':
        def fail(*args, **kwargs): raise OSError('storage failed')
        monkeypatch.setattr(module, 'store_ligand', fail)
        with pytest.raises(OSError, match='storage failed'):
            module.generate_full(config)
        assert not (tmp_path / 'results/trial/COMPLETE.json').exists()
    else:
        report = module.generate_full(config)
        assert initialization == (['engine', 'decoder'] if deferred else ['decoder', 'engine'])
        assert report['minimum_free_vram_fraction'] == (.08 if deferred else .1)
        assert report['attempts'] == 15 and report['successes'] == 10
        assert report['failure_counts'] == {'graph_mismatch': 5}
        assert report['ordered_ligand_ids'] == [str(i) for i in range(5)]
        if config.get('preflight_decoder_memory'):
            assert report['decoder_memory_preflight']['minimum_free_vram_fraction'] == .08
        assert generated_groups == [['0', '1'], ['2', '3'], ['4']]
        for i in range(5):
            receipt = json.loads((tmp_path / f'results/trial/{i}.json').read_text())
            assert receipt['sha256'] == sha256(tmp_path / f'results/trial/{i}.npz')
            with np.load(tmp_path / f'results/trial/{i}.npz') as data:
                assert data['attempt_index'].tolist() == [0, 1, 2]
                assert data['status'].tolist() == ['ok', 'graph_mismatch', 'ok']
    budget = json.loads((tmp_path / 'generation_budget.json').read_text())
    assert budget['counts']['trial'] <= 15
