"""A scalar validation must not leave a one-row buffer for a larger batch."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np


def test_pinned_buffer_grows_after_scalar_validation(monkeypatch):
    fake_torch = SimpleNamespace(int64='int64', float32='float32', empty=lambda shape, **kwargs: np.empty(shape))
    monkeypatch.setitem(sys.modules, 'torch', fake_torch)
    path = Path(__file__).resolve().parents[2] / 'scripts/b200_throughput/models.py'
    specification = importlib.util.spec_from_file_location('buffer_models', path)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    decoder = module.Decoder.__new__(module.Decoder)
    decoder.config, decoder.buffers = {'decoder_chunk': 1}, {}
    assert decoder._buffer(8, 3)[0].shape == (1, 9)
    decoder.config['decoder_chunk'] = 256
    large = decoder._buffer(8, 3)
    assert large[0].shape == (256, 9) and large[1].shape == (256, 3, 3)
    decoder.config['decoder_chunk'] = 8
    assert decoder._buffer(8, 3) is large


def test_offline_vllm_sets_deterministic_scheduling_and_preserves_tf32(monkeypatch):
    import os
    observed = {}
    backend = SimpleNamespace(cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=False)), cudnn=SimpleNamespace())
    fake_torch = SimpleNamespace(backends=backend, float32='torch.float32',
        get_default_dtype=lambda: 'torch.float32', get_float32_matmul_precision=lambda: 'high',
        set_float32_matmul_precision=lambda value: observed.update(precision=value),
        cuda=SimpleNamespace(get_device_properties=lambda i: SimpleNamespace(uuid='GPU-owned'),
                             device_count=lambda: 1))
    monkeypatch.setitem(sys.modules, 'torch', fake_torch)

    def engine(**kwargs):
        observed['multiprocessing'] = os.environ['VLLM_ENABLE_V1_MULTIPROCESSING']
        observed['vllm_precision'] = os.environ['VLLM_FLOAT32_MATMUL_PRECISION']
        return object()

    monkeypatch.setitem(sys.modules, 'vllm', SimpleNamespace(LLM=engine, SamplingParams=object))
    monkeypatch.setenv('VLLM_ENABLE_V1_MULTIPROCESSING', '1')
    monkeypatch.setenv('VLLM_FLOAT32_MATMUL_PRECISION', 'highest')
    path = Path(__file__).resolve().parents[2] / 'scripts/b200_throughput/models.py'
    specification = importlib.util.spec_from_file_location('deterministic_models', path)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    module.VLLM({'precision': {'float32_matmul_precision': 'high'}, 'model_path': 'frozen',
                 'active_sequences': 512, 'max_model_len': 4096, 'gpu_memory_utilization': 0.7}, None)
    assert observed == {'multiprocessing': '0', 'vllm_precision': 'high', 'precision': 'high'}
    assert backend.cuda.matmul.allow_tf32
