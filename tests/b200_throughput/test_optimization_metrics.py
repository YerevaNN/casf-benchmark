from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts/b200_throughput'))
from optimization_metrics import aggregate_loss, paired_loss


def test_loss_counts_thresholds_per_conformer_and_preserves_failures():
    ref = np.zeros((3, 2, 3), np.float32)
    ref[2] = np.nan
    xyz = ref.copy()
    xyz[0, 0, 0] = .002
    xyz[1, :, 1] = .02
    row, arrays = paired_loss(['ok', 'ok', 'graph_mismatch'], xyz,
        ['ok', 'ok', 'graph_mismatch'], ref, [.001, .01, .05], [(0, 1)])
    assert row['attempts'] == 3 and row['paired_valid'] == 2
    assert row['exceeds_threshold'] == {'0.001': 2, '0.01': 1, '0.05': 0}
    assert row['status_mismatches'] == 0 and row['finite_masks_equal']
    assert row['max_bond_length_change'] == pytest.approx(.002)
    assert arrays['conformer_rmsd'][1] == pytest.approx(.02)
    combined = aggregate_loss([row, row], [arrays, arrays])
    assert combined['attempts'] == 6 and combined['exceeds_threshold']['0.01'] == 2
    assert combined['component_max_quantiles']['max'] == pytest.approx(.02)


def test_loss_detects_geometry_stereo_flip_and_status_loss():
    ref = np.asarray([[[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]], np.float32)
    xyz = ref.copy()
    xyz[0, 3, 2] = -1
    row, _ = paired_loss(['ok'], xyz, ['ok'], ref, [.05], centers=[(0, 1, 2, 3)])
    assert row['robust_chiral_centers_checked'] == row['robust_chiral_volume_sign_flips'] == 1
    row, _ = paired_loss(['decode_error'], np.full_like(ref, np.nan), ['ok'], ref, [.05])
    assert row['status_mismatches'] == 1 and row['candidate_successes'] == 0
    assert not row['finite_masks_equal']


def test_loss_rejects_nonfinite_success():
    with pytest.raises(ValueError, match='nonfinite'):
        paired_loss(['ok'], np.full((1, 1, 3), np.nan), ['ok'], np.zeros((1, 1, 3)), [.05])


def test_aligned_rmsd_removes_rigid_motion_but_preserves_reflection_error():
    ref = np.asarray([[[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]], np.float64)
    rotation = np.asarray([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
    _, arrays = paired_loss(['ok'], ref @ rotation + 3, ['ok'], ref, [.05])
    assert arrays['conformer_rmsd'][0] > 1
    assert arrays['aligned_conformer_rmsd'][0] == pytest.approx(0, abs=1e-7)
    reflected = ref.copy()
    reflected[:, :, 2] *= -1
    _, arrays = paired_loss(['ok'], reflected, ['ok'], ref, [.05])
    assert arrays['aligned_conformer_rmsd'][0] > .1
