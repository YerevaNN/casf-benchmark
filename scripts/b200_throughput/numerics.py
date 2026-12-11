"""Frozen validation coverage and numerical decisions; no model generation."""
import numpy as np


def validation_ids(rows, panel):
    selected = [row['topology_id'] for row in panel]
    extras = [row for row in rows if int(row['formal_charge']) != 0]
    extras += [min(rows, key=lambda r: len(r['generator_prompt_smiles'])),
               max(rows, key=lambda r: len(r['generator_prompt_smiles'])),
               max(rows, key=lambda r: r['generator_prompt_smiles'].count('@'))]
    for row in extras:
        if row['topology_id'] not in selected:
            selected.append(row['topology_id'])
    return selected


def compare(status, xyz, expected_status, expected_xyz, tolerance):
    if xyz.shape != expected_xyz.shape or xyz.dtype != np.float32 or expected_xyz.dtype != np.float32:
        raise ValueError('Coordinate shape or FP32 dtype changed')
    same_status = list(status) == list(expected_status)
    same_finite = np.array_equal(np.isfinite(xyz), np.isfinite(expected_xyz))
    ok = (np.asarray(status) == 'ok') & (np.asarray(expected_status) == 'ok')
    difference = np.abs(xyz[ok] - expected_xyz[ok])
    maximum = float(difference[np.isfinite(difference)].max(initial=0))
    return {'statuses_equal': same_status, 'finite_masks_equal': same_finite,
            'max_abs_difference': maximum,
            'bitwise_equal_fraction': float(np.mean(xyz[ok].view(np.uint32) == expected_xyz[ok].view(np.uint32))) if ok.any() else None,
            'passed': same_status and same_finite and maximum <= tolerance}


def decoder_policy(reports, config):
    if not reports or not all(r['passed'] and r['scalar_fallback_passed'] for r in reports):
        raise ValueError('Reference-preserving scalar fallback has not passed validation')
    batched = all(r['batched_passed'] for r in reports)
    return {'decoder_chunk': config['decoder_chunk'] if batched else 1,
            'coordinate_atol': config['batched_coordinate_atol'] if batched else config['reference_coordinate_atol'],
            'tf32_enabled': True, 'batched_eligible': batched,
            'reason': 'Batched TF32 met the fixed numerical bound.' if batched else 'Batched validation failed; retain TF32 and use the validated scalar decoder.',
            'max_abs_difference': max(r['max_abs_difference'] for r in reports)}
