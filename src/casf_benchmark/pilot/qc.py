"""Offline geometry flags. Flags never replace or edit coordinates."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

# Bit flags. A set bit means the check failed.
QC_NON_FINITE = 1 << 0
QC_ATOM_COUNT = 1 << 1
QC_EXTREME_DISTANCE = 1 << 2
QC_STERIC_CLASH = 1 << 3
QC_BOND_LENGTH = 1 << 4
QC_BOND_ANGLE = 1 << 5
QC_DISCONNECTED_GEOMETRY = 1 << 6
QC_EXACT_DUPLICATE = 1 << 7
QC_NEAR_DUPLICATE = 1 << 8

# Heavy-atom distance above this is treated as an extended/unfolded outlier.
EXTREME_DISTANCE_A = 25.0
# Non-bonded heavy atoms closer than this are a severe clash.
CLASH_DISTANCE_A = 0.7
# Bond length is anomalous outside a wide multiple of the covalent sum.
BOND_LENGTH_MIN_FACTOR = 0.55
BOND_LENGTH_MAX_FACTOR = 1.80
NEAR_DUPLICATE_RMSD_A = 0.05


@dataclass(frozen=True)
class QcSummary:
    n_checked: int
    n_flagged: int
    flag_counts: dict[str, int]


def _covalent_radius(symbol: str) -> float:
    table = Chem.GetPeriodicTable()
    try:
        return float(table.GetRcovalent(symbol))
    except Exception:
        return 0.77


def heavy_coords(coords: np.ndarray, heavy_atom_count: int) -> np.ndarray:
    return np.asarray(coords[:heavy_atom_count], dtype=np.float64)


def kabsch_rmsd(left: np.ndarray, right: np.ndarray) -> float:
    """Heavy-atom RMSD after optimal rotation, without reflection."""
    if left.shape != right.shape or left.ndim != 2 or left.shape[1] != 3:
        raise ValueError(f"RMSD inputs must share shape (n, 3); got {left.shape} and {right.shape}")
    if left.shape[0] == 0:
        return 0.0
    a = left - left.mean(axis=0)
    b = right - right.mean(axis=0)
    covariance = a.T @ b
    v, _s, wt = np.linalg.svd(covariance)
    sign = np.sign(np.linalg.det(v @ wt))
    if sign == 0:
        sign = 1.0
    rotation = v @ np.diag([1.0, 1.0, sign]) @ wt
    delta = a @ rotation - b
    return float(np.sqrt(np.mean(np.sum(delta * delta, axis=1))))


def _dihedral(coords: np.ndarray, indices: tuple[int, int, int, int]) -> float:
    points = coords[list(indices)]
    b0 = points[0] - points[1]
    b1 = points[2] - points[1]
    b2 = points[3] - points[2]
    normal_a = np.cross(b0, b1)
    normal_b = np.cross(b1, b2)
    denominator = np.linalg.norm(normal_a) * np.linalg.norm(normal_b)
    if denominator < 1e-12:
        return float("nan")
    cosine = float(np.clip(np.dot(normal_a, normal_b) / denominator, -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def parse_torsions(torsion_atoms: str) -> list[tuple[int, int, int, int]]:
    if not torsion_atoms:
        return []
    parsed = []
    for chunk in torsion_atoms.split(";"):
        parts = [int(value) for value in chunk.split("-")]
        if len(parts) == 4:
            parsed.append((parts[0], parts[1], parts[2], parts[3]))
    return parsed


def flag_conformer(
    coords: np.ndarray,
    *,
    heavy_atom_count: int,
    bonds: list[tuple[int, int, float]],
    angles: list[tuple[int, int, int]],
) -> int:
    """Return a bitfield. ``coords`` is not written."""
    flags = 0
    array = np.asarray(coords)
    heavy = array[:heavy_atom_count]
    if heavy.size == 0 or not np.isfinite(heavy).all():
        return flags | QC_NON_FINITE
    if heavy.shape[0] != heavy_atom_count or heavy.shape[1] != 3:
        return flags | QC_ATOM_COUNT
    diffs = heavy[:, None, :] - heavy[None, :, :]
    distances = np.linalg.norm(diffs, axis=2)
    iu = np.triu_indices(heavy_atom_count, k=1)
    pairwise = distances[iu]
    if pairwise.size and float(pairwise.max()) > EXTREME_DISTANCE_A:
        flags |= QC_EXTREME_DISTANCE
    bonded = {tuple(sorted(pair[:2])) for pair in bonds}
    angle_pairs = set()
    for i, _j, k in angles:
        angle_pairs.add(tuple(sorted((i, k))))
    clash = False
    for index, (i, k) in enumerate(zip(iu[0], iu[1])):
        pair = (int(i), int(k))
        if pair in bonded or pair in angle_pairs:
            continue
        if float(pairwise[index]) < CLASH_DISTANCE_A:
            clash = True
            break
    if clash:
        flags |= QC_STERIC_CLASH
    bad_bond = False
    for i, j, expected in bonds:
        if i >= heavy_atom_count or j >= heavy_atom_count:
            continue
        length = float(distances[i, j])
        if length < BOND_LENGTH_MIN_FACTOR * expected or length > BOND_LENGTH_MAX_FACTOR * expected:
            bad_bond = True
            break
    if bad_bond:
        flags |= QC_BOND_LENGTH
    bad_angle = False
    for i, j, k in angles:
        if max(i, j, k) >= heavy_atom_count:
            continue
        v1 = heavy[i] - heavy[j]
        v2 = heavy[k] - heavy[j]
        denom = np.linalg.norm(v1) * np.linalg.norm(v2)
        if denom < 1e-8:
            bad_angle = True
            break
        cosine = float(np.clip(np.dot(v1, v2) / denom, -1.0, 1.0))
        angle = np.degrees(np.arccos(cosine))
        if angle < 40.0:
            bad_angle = True
            break
    if bad_angle:
        flags |= QC_BOND_ANGLE
    # A geometry is disconnected when a heavy atom is more than 3.5 A from
    # every other heavy atom. Rings and chains of a connected graph should
    # have a nearer neighbor than that.
    if heavy_atom_count > 1:
        np.fill_diagonal(distances, np.inf)
        if float(distances.min(axis=1).max()) > 3.5:
            flags |= QC_DISCONNECTED_GEOMETRY
    return flags


def reference_geometry(smiles: str) -> tuple[int, list[tuple[int, int, float]], list[tuple[int, int, int]]]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Cannot parse QC reference SMILES: {smiles}")
    heavy = mol.GetNumAtoms()
    bonds = []
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        expected = _covalent_radius(bond.GetBeginAtom().GetSymbol()) + _covalent_radius(
            bond.GetEndAtom().GetSymbol()
        )
        bonds.append((i, j, expected))
    angles = []
    for atom in mol.GetAtoms():
        neighbors = [neighbor.GetIdx() for neighbor in atom.GetNeighbors()]
        center = atom.GetIdx()
        for left in range(len(neighbors)):
            for right in range(left + 1, len(neighbors)):
                angles.append((neighbors[left], center, neighbors[right]))
    return heavy, bonds, angles


def duplicate_flags(
    coords_list: list[np.ndarray],
    heavy_atom_count: int,
    *,
    near_rmsd: float = NEAR_DUPLICATE_RMSD_A,
) -> list[int]:
    """Mark later conformers that repeat an earlier one. Order is preserved."""
    flags = [0] * len(coords_list)
    kept: list[np.ndarray] = []
    for index, coords in enumerate(coords_list):
        heavy = heavy_coords(coords, heavy_atom_count)
        if not np.isfinite(heavy).all():
            continue
        for previous in kept:
            rmsd = kabsch_rmsd(heavy, previous)
            if rmsd == 0.0:
                flags[index] |= QC_EXACT_DUPLICATE
                break
            if rmsd <= near_rmsd:
                flags[index] |= QC_NEAR_DUPLICATE
                break
        else:
            kept.append(heavy)
    return flags


def posebusters_available() -> bool:
    try:
        import posebusters  # noqa: F401
    except Exception:
        return False
    return True


def optional_posebusters_pass(mol: Chem.Mol) -> bool | None:
    """Return a pass/fail when PoseBusters imports. Never edits ``mol``."""
    if not posebusters_available():
        return None
    from posebusters import PoseBusters

    checker = PoseBusters(config="mol")
    table = checker.bust([Chem.Mol(mol)], None, None)
    if table is None or table.empty:
        return None
    numeric = table.select_dtypes(include=["bool", "number"])
    if numeric.empty:
        return None
    return bool(numeric.all(axis=None))


def mol_with_coords(smiles: str, coords: np.ndarray) -> Chem.Mol:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("Cannot build a QC molecule from the prompt SMILES")
    conf = Chem.Conformer(mol.GetNumAtoms())
    heavy = coords[: mol.GetNumAtoms()]
    for index in range(mol.GetNumAtoms()):
        x, y, z = (float(value) for value in heavy[index])
        conf.SetAtomPosition(index, (x, y, z))
    mol.AddConformer(conf, assignId=True)
    AllChem.AssignStereochemistryFrom3D(mol, replaceExistingTags=False)
    return mol
