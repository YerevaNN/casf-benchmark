"""The full replay compares saved baseline coordinates without another generator."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts/b200_throughput'))
from core import Topology, store_ligand
import validation


def test_replay_preserves_baseline_and_detects_need_for_scalar_fallback(tmp_path, monkeypatch):
    top = Topology({'topology_id': 'one', 'generator_prompt_smiles': 'C'}, ('[C]',), (0,), ('[C]',), '')
    expected = np.full((2, 1, 3), np.nan, np.float32)
    expected[0] = 0
    receipt = store_ligand(tmp_path / 'results/hf_full', top, [[1], []], ['ok', 'no_span'], expected, {}, 1)

    class Parser:
        def __init__(self, tokenizer):
            pass

        def batch(self, ids, top, direct):
            return [('ok', 'saved'), ('no_span', None)], 0

    class Decoder:
        def __init__(self, config):
            self.config = config

        def batched(self, top, parsed):
            xyz = expected.copy()
            xyz[0] = 0.002 if self.config['decoder_chunk'] > 1 else 0
            return ['ok', 'no_span'], xyz, {}

    monkeypatch.setattr(validation, 'Parser', Parser)
    monkeypatch.setitem(sys.modules, 'models', SimpleNamespace(Decoder=Decoder))
    config = {'decoder_chunk': 256, 'coordinate_atol': 0.001, 'reference_coordinate_atol': 0.0001}
    report = validation.baseline_replay(tmp_path, [top], None, config)
    assert report['passed'] and report['scalar_fallback_passed']
    assert not report['batched_passed']
    assert report['new_qwen_attempts'] == 0 and report['attempts'] == 2
    assert config['decoder_chunk'] == 256
    from core import sha256
    assert sha256(tmp_path / 'results/hf_full/one.npz') == receipt['sha256']
