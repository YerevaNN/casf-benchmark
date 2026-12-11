"""Reference coordinates must not affect the independent PLINDER torsion pools."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from casf_benchmark.generation import plinder_independent_torsion as torsion
from casf_benchmark.generation.plinder_independent_torsion import (
    N_ETKDG_STARTS,
    CONFORMERS_PER_START,
    embed_etkdg_start,
    generate_from_reference_row,
    provenance_document,
    topology_from_smiles,
    write_molecule_provenance,
)

SMILES = "CC[C@H](N)C(=O)O"


def _disable_logs() -> None:
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")


def _experimental_conformer(shift: float) -> Chem.Mol:
    mol = Chem.AddHs(Chem.MolFromSmiles(SMILES))
    params = AllChem.ETKDGv3()
    params.randomSeed = 7
    params.enforceChirality = True
    assert AllChem.EmbedMolecule(mol, params) >= 0
    conformer = mol.GetConformer()
    for atom_idx in range(mol.GetNumAtoms()):
        point = conformer.GetAtomPosition(atom_idx)
        conformer.SetAtomPosition(atom_idx, (point.x + shift, point.y - shift, point.z + 2 * shift))
    return mol


def _positions(mols: list[Chem.Mol]) -> list[tuple[tuple[float, float, float], ...]]:
    encoded = []
    for mol in mols:
        conformer = mol.GetConformer()
        encoded.append(
            tuple(
                (
                    conformer.GetAtomPosition(atom_idx).x,
                    conformer.GetAtomPosition(atom_idx).y,
                    conformer.GetAtomPosition(atom_idx).z,
                )
                for atom_idx in range(mol.GetNumAtoms())
            )
        )
    return encoded


def _same_positions(left: Chem.Mol, right: Chem.Mol) -> bool:
    if left.GetNumAtoms() != right.GetNumAtoms() or left.GetNumConformers() == 0 or right.GetNumConformers() == 0:
        return False
    left_conf = left.GetConformer()
    right_conf = right.GetConformer()
    return all(
        left_conf.GetAtomPosition(index).Distance(right_conf.GetAtomPosition(index)) < 1e-8
        for index in range(left.GetNumAtoms())
    )


def test_translated_experimental_coordinates_do_not_change_output() -> None:
    _disable_logs()
    kwargs = dict(global_seed=42, molecule_id="stereo", n_starts=2, per_start=3, max_embed_attempts=4)
    original = generate_from_reference_row(SMILES, _experimental_conformer(0.0), **kwargs)
    translated = generate_from_reference_row(SMILES, _experimental_conformer(25.0), **kwargs)
    assert original.ok and translated.ok
    assert _positions(original.raw_mols) == _positions(translated.raw_mols)
    assert _positions(original.minimized_mols) == _positions(translated.minimized_mols)
    assert original.etkdg_seeds == translated.etkdg_seeds
    assert original.experimental_coordinates_used is False


def test_generation_functions_do_not_receive_experimental_conformers(monkeypatch: pytest.MonkeyPatch) -> None:
    _disable_logs()
    experimental = _experimental_conformer(4.0)
    seen: list[Chem.Mol] = []
    real_embed = torsion.embed_etkdg_start
    real_batch = torsion.generate_torsion_batch

    def spy_embed(topology, attempt_seeds, *, expected_smiles):
        seen.append(Chem.Mol(topology))
        assert topology.GetNumConformers() == 0
        return real_embed(topology, attempt_seeds, expected_smiles=expected_smiles)

    def spy_batch(ref_mol, **kwargs):
        seen.append(Chem.Mol(ref_mol))
        assert not _same_positions(ref_mol, experimental)
        assert ref_mol.GetNumConformers() == 1
        return real_batch(ref_mol, **kwargs)

    monkeypatch.setattr(torsion, "embed_etkdg_start", spy_embed)
    monkeypatch.setattr(torsion, "generate_torsion_batch", spy_batch)
    generated = generate_from_reference_row(
        SMILES,
        experimental,
        global_seed=42,
        molecule_id="spy",
        n_starts=1,
        per_start=2,
        max_embed_attempts=4,
    )
    assert generated.ok
    assert seen
    assert all(not _same_positions(mol, experimental) for mol in seen)


def test_embedding_rejects_a_molecule_that_already_has_coordinates() -> None:
    with pytest.raises(ValueError, match="already has coordinates"):
        embed_etkdg_start(_experimental_conformer(0.0), [1], expected_smiles=SMILES)


def test_full_pool_is_paired_and_keeps_identity() -> None:
    _disable_logs()
    generated = generate_from_reference_row(
        SMILES,
        _experimental_conformer(0.0),
        global_seed=42,
        molecule_id="full",
        n_starts=N_ETKDG_STARTS,
        per_start=CONFORMERS_PER_START,
    )
    assert generated.ok
    assert len(generated.raw_mols) == 1000
    assert len(generated.minimized_mols) == 1000
    assert len(generated.etkdg_seeds) == N_ETKDG_STARTS
    assert len({start.etkdg_seed for start in generated.starts}) == N_ETKDG_STARTS
    for start in generated.starts:
        assert start.retained == CONFORMERS_PER_START
        assert start.attempted == start.retained + start.clash_rejected
    assert _positions(generated.raw_mols) != _positions(generated.minimized_mols)
    assert generated.minimized_sampling["retained"] == 1000
    for index, raw in enumerate(generated.raw_mols):
        assert raw.GetIntProp("raw_conformer_index") == index
        assert torsion.mol_matches_expected_smiles(raw, generated.canonical_isomeric_smiles, from_3d=True)
    for index, minimized in enumerate(generated.minimized_mols):
        assert minimized.GetIntProp("minimized_index") == index
        assert minimized.GetIntProp("etkdg_index") == 0
        assert torsion.mol_matches_expected_smiles(minimized, generated.canonical_isomeric_smiles, from_3d=True)
    assert {record["outcome"] for record in generated.mmff_statuses} == {"retained"}
    assert generated.experimental_coordinates_used is False


def test_coordinate_free_topology_has_no_conformer() -> None:
    topology = topology_from_smiles(SMILES)
    assert topology.GetNumConformers() == 0
    assert any(atom.GetAtomicNum() == 1 for atom in topology.GetAtoms())


def test_provenance_records_seeds_and_file_hashes(tmp_path: Path) -> None:
    _disable_logs()
    generated = generate_from_reference_row(
        SMILES,
        _experimental_conformer(1.0),
        global_seed=11,
        molecule_id="Prov Mol",
        n_starts=1,
        per_start=2,
        max_embed_attempts=4,
    )
    path = write_molecule_provenance(generated, tmp_path)
    document = json.loads(path.read_text(encoding="utf-8"))
    assert document["topology_source"] == "isomeric_smiles"
    assert document["seed_source"] == "rdkit_etkdg_v3"
    assert document["global_seed"] == 11
    assert document["etkdg_seeds"] == generated.etkdg_seeds
    assert document["experimental_coordinates_used"] is False
    assert document["raw_conformer_count"] == 2
    assert document["minimized_conformer_count"] == 2
    assert document["mmff_status_counts"]
    assert document["starts"][0]["retained"] == 2
    raw_hash = document["output_hashes"]["raw_sdf"]
    assert raw_hash == torsion.sha256_file(tmp_path / "Prov_Mol_raw.sdf")
    again = provenance_document(generated)
    assert again["experimental_coordinates_used"] is False
