"""Minimal LoQI conformer-inference graph adapter.

Derived from ``scripts/sample_conformers.py`` at LoQI commit
``3f1c3fe015ca07b0d7f907d8f6ebc4b5dea7ba83`` (Apache-2.0).  The original
script is not installed by LoQI's Python project, so the production worker
keeps only the SMILES validation and PyG conversion needed for raw sampling.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any


FULL_ATOM_ENCODER = {
    "H": 0,
    "B": 1,
    "C": 2,
    "N": 3,
    "O": 4,
    "F": 5,
    "Al": 6,
    "Si": 7,
    "P": 8,
    "S": 9,
    "Cl": 10,
    "As": 11,
    "Br": 12,
    "I": 13,
    "Hg": 14,
    "Bi": 15,
    "Se": 16,
}
SUPPORTED_ELEMENTS = set(FULL_ATOM_ENCODER) - {"Al", "Hg", "Bi"}


@dataclass(frozen=True)
class MoleculePreparation:
    molecule: Any | None
    canonical_smiles: str | None
    error: str | None
    parse_seconds: float
    add_hydrogens_seconds: float


def prepare_molecule(smiles: str, *, add_hs: bool) -> MoleculePreparation:
    """Apply the author inference validation, allowing declared multimers."""
    from rdkit import Chem

    started = time.perf_counter()
    text = str(smiles or "").strip()
    if not text:
        return MoleculePreparation(None, None, "Empty SMILES string", 0.0, 0.0)
    molecule = Chem.MolFromSmiles(text)
    if molecule is None:
        return MoleculePreparation(
            None,
            None,
            f"RDKit failed to parse SMILES: {text!r}",
            time.perf_counter() - started,
            0.0,
        )
    canonical = Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)
    molecule = Chem.MolFromSmiles(canonical)
    parse_seconds = time.perf_counter() - started
    if molecule is None:
        return MoleculePreparation(
            None,
            canonical,
            f"Revalidation failed after canonicalization: {canonical!r}",
            parse_seconds,
            0.0,
        )
    add_started = time.perf_counter()
    if add_hs:
        molecule = Chem.AddHs(molecule)
    add_seconds = time.perf_counter() - add_started
    for atom in molecule.GetAtoms():
        symbol = atom.GetSymbol()
        if symbol not in SUPPORTED_ELEMENTS:
            return MoleculePreparation(
                None,
                canonical,
                f"Unsupported element: {symbol!r}",
                parse_seconds,
                add_seconds,
            )
        if atom.GetNumRadicalElectrons() > 0:
            return MoleculePreparation(
                None,
                canonical,
                f"Radical electrons are not supported at atom {atom.GetIdx()}",
                parse_seconds,
                add_seconds,
            )
    return MoleculePreparation(
        molecule, canonical, None, parse_seconds, add_seconds
    )


def _add_stereo_bonds(molecule, edge_index, edge_attr):
    from rdkit import Chem
    import torch

    Chem.AssignStereochemistry(molecule, cleanIt=True, force=True)
    additions: list[tuple[int, int, int]] = []
    chi_bonds = [7, 8]
    ez_bonds = {Chem.BondStereo.STEREOE: 5, Chem.BondStereo.STEREOZ: 6}
    for bond in molecule.GetBonds():
        stereo = bond.GetStereo()
        if bond.GetBondType() == Chem.BondType.DOUBLE and stereo in ez_bonds:
            idx_3, idx_4 = bond.GetStereoAtoms()
            atom_1, atom_2 = bond.GetBeginAtom(), bond.GetEndAtom()
            idx_1, idx_2 = atom_1.GetIdx(), atom_2.GetIdx()
            idx_5 = [
                atom.GetIdx()
                for atom in atom_1.GetNeighbors()
                if atom.GetIdx() not in {idx_2, idx_3}
            ]
            idx_6 = [
                atom.GetIdx()
                for atom in atom_2.GetNeighbors()
                if atom.GetIdx() not in {idx_1, idx_4}
            ]
            inverse = (
                Chem.BondStereo.STEREOE
                if stereo == Chem.BondStereo.STEREOZ
                else Chem.BondStereo.STEREOZ
            )
            additions.extend(
                [(idx_3, idx_4, ez_bonds[stereo]), (idx_4, idx_3, ez_bonds[stereo])]
            )
            if idx_5:
                additions.extend(
                    [(idx_5[0], idx_4, ez_bonds[inverse]), (idx_4, idx_5[0], ez_bonds[inverse])]
                )
            if idx_6:
                additions.extend(
                    [(idx_3, idx_6[0], ez_bonds[inverse]), (idx_6[0], idx_3, ez_bonds[inverse])]
                )
            if idx_5 and idx_6:
                additions.extend(
                    [(idx_5[0], idx_6[0], ez_bonds[stereo]), (idx_6[0], idx_5[0], ez_bonds[stereo])]
                )
        if bond.GetBeginAtom().HasProp("_CIPCode"):
            atom = bond.GetBeginAtom()
            neighbors = atom.GetNeighbors()
            if not all(item.HasProp("_CIPRank") for item in neighbors):
                continue
            ordered = sorted(
                (item.GetIdx() for item in neighbors),
                key=lambda index: int(molecule.GetAtomWithIdx(index).GetProp("_CIPRank")),
                reverse=True,
            )
            if len(ordered) < 3:
                continue
            a, b, c = (
                ordered[:3]
                if atom.GetProp("_CIPCode") == "R"
                else ordered[:3][::-1]
            )
            d = ordered[-1]
            additions.extend(
                [
                    (a, d, chi_bonds[0]),
                    (b, d, chi_bonds[0]),
                    (c, d, chi_bonds[0]),
                    (d, a, chi_bonds[0]),
                    (d, b, chi_bonds[0]),
                    (d, c, chi_bonds[0]),
                    (b, a, chi_bonds[1]),
                    (c, b, chi_bonds[1]),
                    (a, c, chi_bonds[1]),
                ]
            )
    if not additions:
        return edge_index, edge_attr
    stereo_index = torch.tensor(
        [[source, target] for source, target, _ in additions], dtype=torch.long
    ).T
    stereo_attr = torch.tensor(
        [bond_type for _, _, bond_type in additions], dtype=torch.uint8
    )
    return (
        torch.cat([edge_index, stereo_index], dim=1),
        torch.cat([edge_attr, stereo_attr]),
    )


def molecule_to_graph(molecule, *, use_stereo_bonds: bool):
    """Convert one explicit-H molecule to the exact LoQI sampling fields."""
    from rdkit import Chem
    import torch
    from torch_geometric.data import Data

    molecule = Chem.Mol(molecule)
    Chem.SanitizeMol(molecule)
    Chem.Kekulize(molecule, clearAromaticFlags=True)
    adjacency = torch.from_numpy(Chem.rdmolops.GetAdjacencyMatrix(molecule, useBO=True))
    edge_index = adjacency.nonzero().contiguous().T
    bond_types = adjacency[edge_index[0], edge_index[1]]
    bond_types[bond_types == 1.5] = 4
    edge_attr = bond_types.to(torch.uint8)
    if use_stereo_bonds:
        edge_index, edge_attr = _add_stereo_bonds(
            molecule, edge_index, edge_attr
        )
    atom_types = torch.tensor(
        [FULL_ATOM_ENCODER[atom.GetSymbol()] for atom in molecule.GetAtoms()],
        dtype=torch.uint8,
    )
    charges = torch.tensor(
        [atom.GetFormalCharge() for atom in molecule.GetAtoms()], dtype=torch.int8
    )
    return Data(
        x=atom_types,
        edge_index=edge_index,
        edge_attr=edge_attr,
        pos=torch.zeros((molecule.GetNumAtoms(), 3), dtype=torch.float32),
        charges=charges,
    )


def collate_repeated_graph(template, count: int):
    """Collate without adding attempt-index attributes that PyG may offset."""
    from torch_geometric.data import Batch

    if count < 1:
        raise ValueError("LoQI graph batch count must be positive")
    return Batch.from_data_list([template] * count)


def collate_graphs(graphs):
    """Baseline collation for independently reconstructed graph objects."""
    from torch_geometric.data import Batch

    if not graphs:
        raise ValueError("Cannot collate an empty LoQI graph list")
    return Batch.from_data_list(graphs)
