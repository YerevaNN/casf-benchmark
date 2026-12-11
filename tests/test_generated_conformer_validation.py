from __future__ import annotations

import hashlib
import json
from pathlib import Path
import zlib

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from casf_benchmark.validation.generated_conformers import (
    _specified_stereo_counts,
    expected_check_columns,
    load_profile,
    molecule_with_coordinates,
    profile_sha256,
    read_and_verify_shard,
    run_posebusters_records,
)


ATTEMPT_DTYPE = np.dtype(
    [
        ("target_ordinal", "<u4"),
        ("attempt_index", "<u2"),
        ("seed", "<u8"),
        ("status", "u1"),
        ("detail", "<u2"),
        ("atom_count", "<u2"),
        ("coord_offset", "<u8"),
        ("coord_atoms", "<u2"),
    ]
)


def _embedded(smiles: str) -> tuple[Chem.Mol, Chem.Mol]:
    reference = Chem.AddHs(Chem.MolFromSmiles(smiles))
    predicted = Chem.Mol(reference)
    parameters = AllChem.ETKDGv3()
    parameters.randomSeed = 7
    parameters.enforceChirality = True
    assert AllChem.EmbedMolecule(predicted, parameters) == 0
    return reference, predicted


def test_profile_primary_composite_is_complete_and_hashed() -> None:
    profile = load_profile()
    checks = expected_check_columns(profile["posebusters"])
    assert profile["primary_composite"] == ["coordinate_finite", *checks]
    assert len(profile_sha256(profile)) == 64
    assert all(module["function"] != "energy_ratio" for module in profile["posebusters"]["modules"])


def test_coordinate_free_reference_detects_mirrored_tetrahedral_stereo() -> None:
    profile = load_profile()
    reference, predicted = _embedded("C[C@H](O)C(=O)O")
    mirrored = Chem.Mol(predicted)
    conformer = mirrored.GetConformer()
    for atom_index in range(mirrored.GetNumAtoms()):
        point = conformer.GetAtomPosition(atom_index)
        conformer.SetAtomPosition(atom_index, (-point.x, point.y, point.z))

    frame = run_posebusters_records(
        [predicted, mirrored],
        reference,
        profile["posebusters"],
        max_workers=1,
        chunk_size=1,
    )
    assert reference.GetNumConformers() == 0
    assert frame["_row_id"].tolist() == [0, 1]
    assert frame["tetrahedral_chirality"].tolist() == [True, False]


def test_parallel_posebusters_rows_are_restored_to_input_order() -> None:
    profile = load_profile()
    reference, predicted = _embedded("C[C@H](O)C(=O)O")
    records = [Chem.Mol(predicted) for _ in range(5)]
    frame = run_posebusters_records(
        records,
        reference,
        profile["posebusters"],
        max_workers=2,
        chunk_size=1,
    )
    assert frame["_row_id"].tolist() == list(range(5))
    assert frame["tetrahedral_chirality"].all()


def test_molecule_with_coordinates_requires_exact_shape() -> None:
    reference = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    with pytest.raises(ValueError, match="Coordinate shape"):
        molecule_with_coordinates(reference, np.zeros((reference.GetNumAtoms() - 1, 3)))


def test_specified_stereo_counts_use_explicit_tags_without_cip_labelling() -> None:
    molecule = Chem.MolFromSmiles("C[C@H](O)/C=C/C")
    assert _specified_stereo_counts(molecule) == (1, 1)


def test_binary_shard_checksums_are_verified(tmp_path: Path) -> None:
    shard = tmp_path / "shard-00000"
    shard.mkdir()
    attempts = np.zeros(1, dtype=ATTEMPT_DTYPE)
    attempts["coord_atoms"] = 2
    coordinates = np.arange(6, dtype="<f4").reshape(2, 3)
    np.save(shard / "attempts.npy", attempts, allow_pickle=False)
    raw = coordinates.tobytes()
    stored = zlib.compress(raw, level=1)
    (shard / "coords.f32.zlib").write_bytes(stored)
    metadata = {
        "format": "binary_v1",
        "n_attempts": 1,
        "n_coord_atoms": 2,
        "n_success": 1,
        "attempts_sha256": hashlib.sha256(attempts.tobytes()).hexdigest(),
        "coords_stored_sha256": hashlib.sha256(stored).hexdigest(),
        "coords_uncompressed_sha256": hashlib.sha256(raw).hexdigest(),
    }
    (shard / "shard.json").write_text(json.dumps(metadata))

    observed_metadata, observed_attempts, observed_coordinates = read_and_verify_shard(shard)
    assert observed_metadata == metadata
    assert np.array_equal(observed_attempts, attempts)
    assert np.array_equal(observed_coordinates, coordinates)

    metadata["coords_uncompressed_sha256"] = "0" * 64
    (shard / "shard.json").write_text(json.dumps(metadata))
    with pytest.raises(RuntimeError, match="Checksum mismatch"):
        read_and_verify_shard(shard)

