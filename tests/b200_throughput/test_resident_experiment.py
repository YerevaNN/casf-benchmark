from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from core import sha256, store_ligand
import execution_overhead as overhead
from resident_experiment import compare_outputs


@pytest.mark.parametrize('token,length,limit,expected', [
    (151672, 1, 2048, 'stop'), (151672, 1000, 1000, 'stop'),
    (9, 1000, 2048, 'length'), (9, 2, 3, 'length'), (9, 2, 2048, None)])
def test_fixed_stop_preserves_stop_before_length_and_continuation(monkeypatch, token, length, limit, expected):
    monkeypatch.setattr(overhead, '_status', SimpleNamespace(FINISHED_STOPPED='stop', FINISHED_LENGTH_CAPPED='length'))
    output = [9] * (length - 1) + [token]
    request = SimpleNamespace(_throughput_fixed_stop=True, _output_token_ids=output,
        _all_token_ids=[1] + output, max_tokens=1000, status='running', stop_reason=None)
    assert overhead.check_stop(request, limit) == (expected is not None)
    assert request.status == (expected or 'running')
    assert request.stop_reason == (151672 if expected == 'stop' else None)


@pytest.mark.parametrize('change', [dict(eos_token_id=151672), dict(stop_token_ids=[5]),
                                  dict(min_tokens=1), dict(repetition_detection={})])
def test_stop_policy_rejects_unsupported_settings(change):
    p = dict(eos_token_id=None, stop_token_ids=[151672], min_tokens=0, repetition_detection=None)
    p.update(change)
    assert not overhead.fixed_policy(SimpleNamespace(pooling_params=None, sampling_params=SimpleNamespace(**p)))


def test_uncertified_request_uses_native_stop(monkeypatch):
    marker = object()
    monkeypatch.setattr(overhead, '_native_stop', lambda request, limit: marker)
    assert overhead.check_stop(SimpleNamespace(), 2048) is marker


@pytest.mark.parametrize('fault', [None, 'token', 'status', 'coordinate', 'attempt', 'seeds', 'checksum'])
def test_resident_comparison_checks_outputs_and_attempt_identity(tmp_path, fault):
    top = SimpleNamespace(row={'topology_id': 'ligand', 'generator_prompt_smiles': 'C'}, positions=[0])
    ids = [[3, 4], [5]]
    status = ['ok', 'parse_error']
    coords = np.array([[[1., 2., 3.]], [[np.nan, np.nan, np.nan]]], dtype=np.float32)
    store_ligand(tmp_path / 'a', top, ids, status, coords, {}, 1, compressed=False)
    right_ids, right_status, right_coords = deepcopy(ids), list(status), coords.copy()
    if fault == 'token': right_ids[0][0] = 99
    if fault == 'status': right_status[1] = 'graph_mismatch'
    if fault == 'coordinate': right_coords[0, 0, 0] += 1
    store_ligand(tmp_path / 'b', top, right_ids, right_status, right_coords, {}, 1, compressed=False)
    left, right = tmp_path / 'a/ligand.npz', tmp_path / 'b/ligand.npz'
    if fault == 'checksum':
        with right.open('ab') as f: f.write(b'changed')
        with pytest.raises(ValueError, match='checksum'): compare_outputs(left, right)
    elif fault in ['attempt', 'seeds']:
        import json
        with np.load(right) as data: arrays = {k: data[k].copy() for k in data.files}
        key = 'attempt_index' if fault == 'attempt' else 'seeds'
        arrays[key] = arrays[key][::-1]
        np.savez(right, **arrays)
        receipt = json.loads(right.with_suffix('.json').read_text());receipt['sha256'] = sha256(right)
        right.with_suffix('.json').write_text(json.dumps(receipt))
        with pytest.raises(ValueError, match='identities' if fault == 'attempt' else 'seeds'):
            compare_outputs(left, right)
    else:
        report = compare_outputs(left, right)
        assert report['different_token_streams'] == (fault == 'token')
        assert report['status_mismatches'] == (fault == 'status')
        assert report['coordinates_bitwise_equal'] == (fault != 'coordinate')
