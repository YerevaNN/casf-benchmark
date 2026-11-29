"""Paired geometric loss for saved attempts, without alignment or atom remapping."""
from collections import Counter

import numpy as np


def geometry_indices(smiles):
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles)
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    centers = [(a.GetIdx(), *(n.GetIdx() for n in list(a.GetNeighbors())[:3]))
               for a in mol.GetAtoms()
               if a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED and a.GetDegree() >= 3]
    return bonds, centers


def paired_loss(status, xyz, reference_status, reference_xyz, thresholds, bonds=(), centers=()):
    xyz, reference_xyz = np.asarray(xyz), np.asarray(reference_xyz)
    if xyz.shape != reference_xyz.shape or len(status) != len(reference_status):
        raise ValueError('Paired output shapes differ')
    candidate_ok = np.asarray(status) == 'ok'
    reference_ok = np.asarray(reference_status) == 'ok'
    if not np.isfinite(xyz[candidate_ok]).all():
        raise ValueError('Successful output contains nonfinite coordinates')
    if not np.isfinite(reference_xyz[reference_ok]).all():
        raise ValueError('Successful reference contains nonfinite coordinates')
    mask = candidate_ok & reference_ok
    candidate, reference = xyz[mask].astype(np.float64), reference_xyz[mask].astype(np.float64)
    difference = candidate - reference
    component_max = np.max(np.abs(difference), axis=(1, 2), initial=0.)
    atom_distance = np.linalg.norm(difference, axis=2)
    rmsd = np.sqrt(np.mean(np.sum(difference ** 2, axis=2), axis=1))
    aligned_rmsd = np.empty(len(reference))
    if len(reference):
        centered_candidate = candidate - candidate.mean(axis=1, keepdims=True)
        centered_reference = reference - reference.mean(axis=1, keepdims=True)
        covariance = np.einsum('nki,nkj->nij', centered_candidate, centered_reference)
        u, singular, vt = np.linalg.svd(covariance)
        trace = singular[:, :2].sum(axis=1) + np.linalg.det(u @ vt) * singular[:, 2]
        squared = (np.sum(centered_candidate ** 2, axis=(1, 2)) +
                   np.sum(centered_reference ** 2, axis=(1, 2)) - 2 * trace) / candidate.shape[1]
        aligned_rmsd = np.sqrt(np.maximum(squared, 0.))
    bond_max = np.zeros(len(reference))
    if bonds and len(reference):
        a, b = np.asarray(bonds).T
        change = np.abs(np.linalg.norm(candidate[:, a] - candidate[:, b], axis=2) -
                        np.linalg.norm(reference[:, a] - reference[:, b], axis=2))
        bond_max = change.max(axis=1)
    stereo_flips = robust_centers = 0
    for center, a, b, c in centers:
        def volume(v):
            return np.einsum('ij,ij->i', np.cross(v[:, a] - v[:, center], v[:, b] - v[:, center]), v[:, c] - v[:, center])
        before, after = volume(reference), volume(candidate)
        robust = np.abs(before) >= 0.01
        robust_centers += int(robust.sum())
        stereo_flips += int(((before * after < 0) & robust).sum())
    row = {'attempts': len(status), 'paired_valid': int(mask.sum()),
           'candidate_successes': int(candidate_ok.sum()), 'reference_successes': int(reference_ok.sum()),
           'status_mismatches': sum(a != b for a, b in zip(status, reference_status)),
           'finite_masks_equal': bool(np.array_equal(np.isfinite(xyz), np.isfinite(reference_xyz))),
           'max_abs_difference': float(component_max.max(initial=0.)),
           'max_atom_displacement': float(atom_distance.max(initial=0.)),
           'max_bond_length_change': float(bond_max.max(initial=0.)),
           'robust_chiral_centers_checked': robust_centers, 'robust_chiral_volume_sign_flips': stereo_flips,
           'exceeds_threshold': {str(t): int((component_max > t).sum()) for t in thresholds},
           'failure_counts': dict(Counter(s for s in status if s != 'ok'))}
    return row, {'component_max': component_max, 'conformer_rmsd': rmsd, 'aligned_conformer_rmsd': aligned_rmsd,
                 'atom_displacement_max': atom_distance.max(axis=1, initial=0.), 'bond_length_change_max': bond_max}


def aggregate_loss(rows, arrays):
    result = {}
    for key in ['attempts', 'paired_valid', 'candidate_successes', 'reference_successes',
                'status_mismatches', 'robust_chiral_centers_checked', 'robust_chiral_volume_sign_flips']:
        result[key] = sum(r[key] for r in rows)
    for key in ['max_abs_difference', 'max_atom_displacement', 'max_bond_length_change']:
        result[key] = max((r[key] for r in rows), default=0.)
    result['finite_masks_equal'] = all(r['finite_masks_equal'] for r in rows)
    result['exceeds_threshold'] = dict(sum((Counter(r['exceeds_threshold']) for r in rows), Counter()))
    result['failure_counts'] = dict(sum((Counter(r['failure_counts']) for r in rows), Counter()))
    for key in ['component_max', 'conformer_rmsd', 'aligned_conformer_rmsd', 'atom_displacement_max', 'bond_length_change_max']:
        values = np.concatenate([a[key] for a in arrays]) if arrays else np.empty(0)
        result[key + '_quantiles'] = dict(zip(['p50', 'p95', 'p99', 'p999', 'max'],
             np.quantile(values, [.5, .95, .99, .999, 1.]).tolist())) if len(values) else {}
    return result
