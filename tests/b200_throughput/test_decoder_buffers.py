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
