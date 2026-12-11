"""Integrity checks that must pass before spending the GPU generation budget."""
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest

PILOT = Path(__file__).resolve().parents[2] / 'scripts/b200_throughput'
sys.path.insert(0, str(PILOT))
from core import Budget, Topology, load_tokens, save_tokens, store_ligand


def test_failed_call_stays_charged_after_restart(tmp_path):
    limits = {'smoke': 32}
    path = tmp_path / 'budget.json'
    Budget(path, limits).reserve('smoke', 'ligand', 0, 16)
    restored = Budget(path, limits)
    with pytest.raises(RuntimeError, match='already submitted'):
        restored.reserve('smoke', 'ligand', 0, 16)
    restored.reserve('smoke', 'ligand', 16, 16)
    with pytest.raises(RuntimeError, match='budget exceeded'):
        restored.reserve('smoke', 'other', 0, 1)
    assert Budget(path, limits).state['counts'] == {'smoke': 32}


def test_storage_keeps_failed_attempts_and_coordinate_bits(tmp_path):
    top = Topology({'topology_id': 'test', 'generator_prompt_smiles': 'C'}, ('[C]',), (0,), ('[C]',), '')
    ids = [[151671, 147547, 151672], [], [42]]
    statuses = ['ok', 'parse_error', 'no_span']
    xyz = np.full((3, 1, 3), np.nan, np.float32)
    xyz[0] = [[-0., np.nextafter(np.float32(1), np.float32(2)), -12.34567]]
    result = store_ligand(tmp_path, top, ids, statuses, xyz, {}, 42)
    assert result['attempts'] == 3 and result['successes'] == 1
    with np.load(tmp_path / 'test.npz', allow_pickle=False) as d:
        assert d['coordinates'].tobytes() == xyz.tobytes()
        assert d['attempt_index'].tolist() == [0, 1, 2]
        assert d['status'].tolist() == statuses
    with pytest.raises(RuntimeError, match='overwrite'):
        store_ligand(tmp_path, top, ids, statuses, xyz, {}, 42)


def test_token_capture_preserves_empty_and_partial_streams(tmp_path):
    path = tmp_path / 'capture.npz'
    ids = [[], [0, 151672], [147547, 151642, 1000], []]
    save_tokens(path, ids)
    assert load_tokens(path) == ids


def test_storage_refuses_missing_attempt_results(tmp_path):
    top = Topology({'topology_id': 'test', 'generator_prompt_smiles': 'C'}, ('[C]',), (0,), ('[C]',), '')
    with pytest.raises(ValueError, match='Incomplete'):
        store_ligand(tmp_path, top, [[1], [2]], ['ok'], np.zeros((2, 1, 3), np.float32), {}, 42)
    assert not (tmp_path / 'test.json').exists()
