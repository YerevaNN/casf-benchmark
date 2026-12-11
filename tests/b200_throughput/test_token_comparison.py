import numpy as np

import pytest

from compare_generated_tokens import coordinate_comparison, equal_sequences
from core import pack_ids


def packed(ids):
    values, offsets = pack_ids(ids)
    return {'ids': values, 'offsets': offsets}


def test_token_comparison_keeps_empty_attempts_and_ignores_other_attempt_lengths():
    left = packed([[1, 2], [], [3], [4, 5]])
    assert equal_sequences(left, left).tolist() == [True] * 4
    assert equal_sequences(left, packed([[1], [], [3], [5, 4]])).tolist() == [False, True, True, False]


def test_coordinate_comparison_excludes_different_draws_and_invalid_conformers():
    coordinates = np.zeros((4, 2, 3), dtype=np.float32)
    coordinates[3] = np.nan
    left = {'coordinates': coordinates, 'status': np.asarray(['ok', 'ok', 'ok', 'parse_error'])}
    right = {'coordinates': coordinates.copy(), 'status': left['status'].copy()}
    right['coordinates'][1, 0, 0] = .01
    right['coordinates'][2] = 100  # A different draw is not numerical decoder loss.
    result = coordinate_comparison(left, right, np.asarray([True, True, False, True]))
    assert result['paired_valid_identical_token_streams'] == 2
    assert result['bitwise_equal_coordinate_streams'] == 1
    assert result['max_coordinate_difference_on_identical_tokens'] == pytest.approx(.01)
    right['coordinates'][0] = np.nan
    with pytest.raises(ValueError, match='nonfinite'):
        coordinate_comparison(left, right, np.asarray([True, True, False, True]))
