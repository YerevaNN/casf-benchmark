"""Coverage, nonfinite decisions, and the fixed TF32 fallback policy."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts/b200_throughput'))
from numerics import compare, decoder_policy, validation_ids


def test_panel_is_preserved_and_all_charged_stress_cases_are_added_once():
    rows = [{'topology_id': str(i), 'generator_prompt_smiles': 'C' * (i + 1), 'formal_charge': '1' if i == 3 else '0'} for i in range(6)]
    assert validation_ids(rows, rows[1:3]) == ['1', '2', '3', '0', '5']


def test_coordinate_limit_does_not_hide_status_or_nonfinite_changes():
    ref = np.zeros((2, 1, 3), dtype=np.float32)
    candidate = ref.copy()
    candidate[0, 0, 0] = 0.00027
    assert not compare(['ok', 'ok'], candidate, ['ok', 'ok'], ref, 0.0001)['passed']
    assert compare(['ok', 'ok'], candidate, ['ok', 'ok'], ref, 0.001)['passed']
    assert not compare(['ok', 'parse_error'], candidate, ['ok', 'ok'], ref, 0.001)['passed']
    candidate[1] = np.nan
    assert not compare(['ok', 'ok'], candidate, ['ok', 'ok'], ref, 0.001)['passed']


def test_failed_batched_check_keeps_tf32_and_selects_validated_scalar():
    config = {'decoder_chunk': 256, 'batched_coordinate_atol': 0.001, 'reference_coordinate_atol': 0.0001}
    reports = [{'passed': True, 'scalar_fallback_passed': True, 'batched_passed': False, 'max_abs_difference': 0.002}]
    selected = decoder_policy(reports, config)
    assert selected['decoder_chunk'] == 1 and selected['tf32_enabled']
    assert selected['coordinate_atol'] == 0.0001
    reports[0]['scalar_fallback_passed'] = False
    with pytest.raises(ValueError, match='fallback'):
        decoder_policy(reports, config)
