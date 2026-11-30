import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize('mismatch', [False, True])
@pytest.mark.parametrize('profile_failure', [False, True])
def test_engine_gate_charges_repeats_and_preserves_entire_failed_group(tmp_path, monkeypatch, mismatch, profile_failure):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts/b200_throughput'))
    from core import load_tokens
    tops = [SimpleNamespace(row={'topology_id': str(i)}) for i in range(3)]

    class Engine:
        engine_precision = [{'tf32_enabled': True}]
        def __init__(self, *args):
            self.calls = 0
            self.model = SimpleNamespace(collective_rpc=self.rpc)
        def rpc(self, method, **kwargs):
            if method == 'throughput_profile_stop': raise RuntimeError('profiler teardown failed')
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
        'profile_engine_group': profile_failure,
        'validation_topology_ids': ['0', '1', '2'], 'storage_floor_bytes': 1,
        'experiment': {'ligand_group_size': 3},
        'optimization_worker_limits': {'trial-first': 3000, 'trial-repeat': 3000}}
    if profile_failure:
        with pytest.raises(RuntimeError, match='profiler teardown'): module.validate(config)
        assert not (tmp_path / 'results/trial.json').exists()
    elif mismatch:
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


@pytest.mark.parametrize('fault', [None, 'token', 'checksum'])
def test_sampler_gate_compares_frozen_native_tokens_before_allowing_full_run(tmp_path, monkeypatch, fault):
    from core import save_tokens, sha256
    root = tmp_path / 'rank-0'
    root.mkdir()
    tops = [SimpleNamespace(row={'topology_id': str(i)}) for i in range(3)]

    class Engine:
        engine_precision = [{'tf32_enabled': True}]
        def __init__(self, *args): pass
        def reset_prefix_cache(self): pass
        def generate_many(self, group, begin, count):
            return [[[j] for j in range(count)] for _ in group]

    class Parser:
        def __init__(self, *args): pass
        def batch(self, ids, top): return [('ok', None)] * len(ids), 0.

    monkeypatch.setitem(sys.modules, 'models', SimpleNamespace(VLLM=Engine))
    monkeypatch.setitem(sys.modules, 'optimization_worker', SimpleNamespace(load=lambda config: (root, None, tops, None)))
    path = Path(__file__).resolve().parents[2] / 'scripts/b200_throughput/optimization_engine_gate.py'
    spec = importlib.util.spec_from_file_location('native_token_gate', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, 'Parser', Parser)
    hashes = {}
    for i in range(3):
        reference = tmp_path / f'prior/workers/rank-0/captures/native-first/{i}/0000-1000.npz'
        ids = [[j] for j in range(1000)]
        if fault == 'token' and i == 0: ids[0] = [9999]
        save_tokens(reference, ids)
        hashes[str(i)] = sha256(reference)
        if fault == 'checksum' and i == 0:
            with reference.open('ab') as stream: stream.write(b'changed')
    config = {'gate_name': 'trial', 'attempts_per_ligand': 1000,
        'validation_topology_ids': ['0', '1', '2'], 'storage_floor_bytes': 1,
        'experiment': {'ligand_group_size': 3},
        'reference_gate_root': str(tmp_path / 'prior'), 'reference_gate_phase': 'native-first',
        'reference_gate_hashes': hashes,
        'optimization_worker_limits': {'trial-first': 3000, 'trial-repeat': 3000}}
    if fault:
        with pytest.raises(ValueError, match='Sampler changed' if fault == 'token' else 'reference tokens changed'):
            module.validate(config)
        assert not (root / 'results/trial.json').exists()
        for i in range(3): assert (root / f'captures/trial-first/{i}/0000-1000.npz').exists()
        assert json.loads((root / 'generation_budget.json').read_text())['counts'] == {'trial-first': 3000}
    else:
        module.validate(config)
        report = json.loads((root / 'results/trial.json').read_text())
        assert report['prior_engine_tokens_exact'] and report['token_repeat_exact']


@pytest.mark.parametrize('fault', [None, 'native_mismatch', 'repeat_mismatch'])
def test_same_engine_native_allocation_control_is_charged_and_compared_before_full_run(tmp_path, monkeypatch, fault):
    from core import load_tokens
    tops = [SimpleNamespace(row={'topology_id': str(i)}) for i in range(3)]
    modes = []
    class Engine:
        engine_precision = [{'tf32_enabled': True}]
        def __init__(self, *args): self.calls = 0
        def reset_prefix_cache(self): pass
        def set_allocation_enabled(self, enabled): modes.append(enabled)
        def allocation_info(self, **kwargs): return {'enabled': True}
        def generate_many(self, group, begin, count):
            self.calls += 1
            ids = [[[j] for j in range(count)] for _ in group]
            if (fault == 'native_mismatch' and self.calls == 2) or (fault == 'repeat_mismatch' and self.calls == 3):
                ids[0][0] = [9999]
            return ids
    class Parser:
        def __init__(self, *args): pass
        def batch(self, ids, top): return [('ok', None)] * len(ids), 0.
    monkeypatch.setitem(sys.modules, 'models', SimpleNamespace(VLLM=Engine))
    monkeypatch.setitem(sys.modules, 'optimization_worker', SimpleNamespace(load=lambda config: (tmp_path, None, tops, None)))
    path = Path(__file__).resolve().parents[2] / 'scripts/b200_throughput/optimization_engine_gate.py'
    spec = importlib.util.spec_from_file_location('allocation_control_gate', path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    monkeypatch.setattr(module, 'Parser', Parser)
    config = {'gate_name': 'trial', 'attempts_per_ligand': 1000, 'same_engine_native_allocation': True,
        'fast_decode_allocation': True, 'validation_topology_ids': ['0','1','2'], 'storage_floor_bytes': 1,
        'experiment': {'ligand_group_size': 3},
        'optimization_worker_limits': {f'trial-{p}': 3000 for p in ['native','first','repeat']}}
    if fault:
        with pytest.raises(ValueError, match='shortcut changed' if fault == 'native_mismatch' else 'different tokens'):
            module.validate(config)
        assert not (tmp_path / 'results/trial.json').exists()
    else:
        module.validate(config)
        report = json.loads((tmp_path / 'results/trial.json').read_text())
        assert report['attempts'] == 9000 and report['native_allocation_tokens_exact']
        assert report['passes'] == 3 and report['token_repeat_exact']
    phases = ['native','first'] + ([] if fault == 'native_mismatch' else ['repeat'])
    assert modes == ([False, True] if fault == 'native_mismatch' else [False, True, True])
    budget = json.loads((tmp_path / 'generation_budget.json').read_text())
    assert budget['counts'] == {f'trial-{p}': 3000 for p in phases}
    for phase in phases:
        for top in tops:
            assert len(load_tokens(tmp_path / f'captures/trial-{phase}' / top.row['topology_id'] / '0000-1000.npz')) == 1000
