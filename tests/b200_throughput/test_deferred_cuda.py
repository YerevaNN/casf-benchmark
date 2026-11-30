import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize('initialized', [False, True])
def test_deferred_preflight_resolves_gpu_without_parent_cuda_queries(tmp_path, monkeypatch, initialized):
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(cuda=SimpleNamespace(
        is_initialized=lambda: initialized), __version__='pinned', backends=SimpleNamespace(
        cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=True)))))
    monkeypatch.setitem(sys.modules, 'models', SimpleNamespace(precision_setup=lambda: None))
    monkeypatch.setitem(sys.modules, 'optimized_decoder', SimpleNamespace(OptimizedDecoder=None))
    monkeypatch.setitem(sys.modules, 'transformers', SimpleNamespace(AutoTokenizer=SimpleNamespace(
        from_pretrained=lambda *a, **kw: SimpleNamespace(eos_token='eos'))))
    path = Path(__file__).resolve().parents[2] / 'scripts/b200_throughput/optimization_worker.py'
    spec = importlib.util.spec_from_file_location('deferred_worker', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setenv('SLURM_JOB_ID', '123')
    monkeypatch.setenv('SLURM_PROCID', '1')
    monkeypatch.setenv('SLURM_NTASKS', '4')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '1')
    for name in ['TMPDIR', 'HF_HOME', 'TORCH_HOME', 'CUDA_CACHE_PATH', 'VLLM_CACHE_ROOT']:
        monkeypatch.setenv(name, '/mnt/fs2/casf-chembl34/cache')
    (tmp_path / 'VERIFIED-123.json').write_text('{"code": {}}')
    owned = 'd2f3002e-15ce-7958-2502-c098f51d32be'
    monkeypatch.setattr(module.subprocess, 'check_output', lambda *a, **kw: 'GPU-' + owned + ', NVIDIA B200\n')
    monkeypatch.setattr(module, 'read_manifest', lambda *a: [{'topology_id': str(i)} for i in range(1000)])
    monkeypatch.setattr(module, 'topology', lambda row: row)
    config = {'defer_cuda_init': True, 'source_root': str(tmp_path), 'optimization_root': str(tmp_path),
              'storage_floor_bytes': 1, 'primary_hash': 'frozen', 'model_path': 'frozen'}
    if initialized:
        with pytest.raises(RuntimeError, match='Parent CUDA initialized'): module.load(config)
    else:
        worker, _, tops, _ = module.load(config)
        assert len(tops) == 250 and tops[0]['topology_id'] == '1'
        assert config['preflight_gpu_uuid'] == owned
        assert json.loads((worker / 'environment-replay.json').read_text())['gpu_uuid'] == owned
