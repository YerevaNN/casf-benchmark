import numpy as np

from compare_generated_tokens import equal_sequences
from core import pack_ids


def packed(ids):
    values, offsets = pack_ids(ids)
    return {'ids': values, 'offsets': offsets}


def test_token_comparison_keeps_empty_attempts_and_ignores_other_attempt_lengths():
    left = packed([[1, 2], [], [3], [4, 5]])
    assert equal_sequences(left, left).tolist() == [True] * 4
    assert equal_sequences(left, packed([[1], [], [3], [5, 4]])).tolist() == [False, True, True, False]
