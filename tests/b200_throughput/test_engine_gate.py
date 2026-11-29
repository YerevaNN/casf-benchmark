import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize('mismatch', [False, True])
def test_engine_gate_charges_repeats_and_preserves_entire_failed_group(tmp_path, monkeypatch, mismatch):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts/b200_throughput'))
    from core import load_tokens
    tops = [SimpleNamespace(row={'topology_id': str(i)}) for i in range(3)]

    class Engine:
        engine_precision = [{'tf32_enabled': True}]
        def __init__(self, *args): self.calls = 0
        def reset_prefix_cache(self): pass
        def generate_many(self, group, begin, count):
            self.calls += 1
            ids = [[[j] for j in range(count)] for _ in group]
            if mismatch and self.calls == 2:
                ids[0][0] = [9999]
            return ids

    class Parser:
        def __init__(self, *args): pass
        def batch(self, ids, top): return [('ok', None)] * len(ids), 0.

    monkeypatch.setitem(sys.modules, 'models', SimpleNamespace(VLLM=Engine))
    monkeypatch.setitem(sys.modules, 'optimization_worker', SimpleNamespace(
        load=lambda config: (tmp_path, None, tops, None)))
    path = Path(__file__).resolve().parents[2] / 'scripts/b200_throughput/optimization_engine_gate.py'
    spec = importlib.util.spec_from_file_location('mock_engine_gate', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, 'Parser', Parser)
    config = {'gate_name': 'trial', 'attempts_per_ligand': 1000,
        'validation_topology_ids': ['0', '1', '2'], 'storage_floor_bytes': 1,
        'experiment': {'ligand_group_size': 3},
        'optimization_worker_limits': {'trial-first': 3000, 'trial-repeat': 3000}}
    if mismatch:
        with pytest.raises(ValueError, match='different tokens'):
            module.validate(config)
        assert not (tmp_path / 'results/trial.json').exists()
        assert (tmp_path / 'results/trial-mismatch.json').exists()
    else:
        module.validate(config)
        report = json.loads((tmp_path / 'results/trial.json').read_text())
        assert report['attempts'] == 6000 and report['token_repeat_exact']
        assert report['parser_status_counts_both_passes'] == {'ok': 6000}
    budget = json.loads((tmp_path / 'generation_budget.json').read_text())
    assert budget['counts'] == {'trial-first': 3000, 'trial-repeat': 3000}
    # Even the unexamined ligands survive an early mismatch in their group.
    for i in range(3):
        for phase in ['trial-first', 'trial-repeat']:
            assert len(load_tokens(tmp_path / f'captures/{phase}/{i}/0000-1000.npz')) == 1000
