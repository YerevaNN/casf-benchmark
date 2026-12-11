import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
from rdkit import Chem

from casf_benchmark.final_generation.storage import (
    ShardWriter,
    SpoolPolicy,
    StorageBackpressure,
    completed_ligands,
    read_zarr_v2,
    select_spool,
    validate_shard,
    _write_zarr_v2,
    validate_zarr_v2,
    topology_molecule,
)
from casf_benchmark.final_generation.transfer import reclaim_verified


def _policies(tmp_path):
    return (
        SpoolPolicy("fs1", tmp_path / "fs1", 20),
        SpoolPolicy("fs2", tmp_path / "fs2", 10),
    )


def test_spool_preference_fallback_and_backpressure(tmp_path):
    policies = _policies(tmp_path)
    assert select_spool(policies, reserve_bytes=30, free_bytes={"fs1": 100, "fs2": 100}).name == "fs1"
    assert select_spool(policies, reserve_bytes=30, free_bytes={"fs1": 40, "fs2": 100}).name == "fs2"
    with pytest.raises(StorageBackpressure):
        select_spool(policies, reserve_bytes=30, free_bytes={"fs1": 40, "fs2": 39})


def test_zarr_edge_chunk_is_padded_for_standard_readers(tmp_path):
    values = np.arange(15, dtype=np.float32).reshape(5, 3)
    path = tmp_path / "coordinates.zarr"
    _write_zarr_v2(path, values, chunk_rows=4)
    assert (path / "1.0").stat().st_size == 4 * 3 * 4
    assert validate_zarr_v2(path) == 5
    np.testing.assert_array_equal(read_zarr_v2(path), values)
    zarr = pytest.importorskip("zarr")
    np.testing.assert_array_equal(zarr.open_array(str(path), mode="r")[:], values)


def test_zarr_chunk_inventory_handles_double_digit_indices(tmp_path):
    values = np.zeros((45, 3), dtype=np.float32)
    path = tmp_path / "coordinates.zarr"
    _write_zarr_v2(path, values, chunk_rows=4)
    assert validate_zarr_v2(path) == 45


def test_success_and_failure_only_shards_share_readable_parquet_schemas(tmp_path):
    import pyarrow.dataset as ds

    shards = []
    for index, status in enumerate(("ok", "parse_error")):
        writer = ShardWriter(
            run_id="schema-test", job_id=index, worker_rank=0,
            spool_policies=_policies(tmp_path), target_shard_bytes=1_000_000,
            maximum_shard_bytes=2_000_000, concurrent_writer_reserve=2_000_000, seed_base=1,
        )
        writer.add_ligand(ligand_id=f"lig-{index}", smiles="C", strict_rotatable_bonds=0,
                          token_ids=[[1]], statuses=[status],
                          coordinates=np.full((1, 1, 3), 0 if status == "ok" else np.nan, dtype=np.float32))
        shards.append(Path(writer.close()[0]["path"]))
    for table in ("attempts.parquet", "ensembles.parquet", "failures.parquet"):
        paths = [str(shard / table) for shard in shards]
        assert pq.read_schema(paths[0]) == pq.read_schema(paths[1])
        assert ds.dataset(paths, format="parquet").to_table().num_rows == (1 if table == "failures.parquet" else 2)


def test_shard_estimate_includes_topology_records(tmp_path):
    writer = ShardWriter(run_id="topology-bytes", job_id=0, worker_rank=0,
                         spool_policies=_policies(tmp_path), target_shard_bytes=1_000_000,
                         maximum_shard_bytes=2_000_000, concurrent_writer_reserve=2_000_000,
                         seed_base=1, token_audit_modulus=0)
    writer.add_ligand(ligand_id="lig", smiles="C", strict_rotatable_bonds=0,
                      token_ids=[[1]], statuses=["ok"], coordinates=np.zeros((1, 1, 3), np.float32))
    assert writer.estimated_bytes == 96 + 12 + len(writer.topologies[0].encode("utf-8"))


def test_complex_rings_keep_stereo_when_default_rdkit_depiction_overlaps():
    smiles = "COC(=O)N1c2c(OC)cccc2[C@@]23CCN4CC[C@H](O)[C@@]5(CC[C@]12[C@](O)(C(=O)OC)[C@H]5O)[C@H]43"
    original = Chem.MolFromSmiles(smiles)
    molecule = topology_molecule("complex-ring", smiles, original.GetNumAtoms())
    recovered = Chem.MolFromMolBlock(Chem.MolToMolBlock(molecule), removeHs=False)
    assert Chem.MolToSmiles(recovered, canonical=False, isomericSmiles=True) == Chem.MolToSmiles(original, canonical=False, isomericSmiles=True)


@pytest.mark.parametrize("smiles", [
    "N#CC(C#N)=c1ccc(=C2NC[C@@H]3CCCN23)cc1",
    "N#CC(C#N)=C1c2ccccc2C(=NN)c2ccccc21",
    "C/C1=C\\CC/C(C)=C/[C@@H](O)[C@]2(C(C)C)CC/C(=C\\CC1)C(=O)O2",
    "CCOC(=O)[C@@H]1[C@@H](O)[C@@]23C=CCN4CC[C@@]5(c6ccccc6N[C@]15CC2)[C@@H]43",
    "O=C1[C@@H]2[C@H]3[C@H]4[C@@H](OCc5ccccc5)[C@H]2[C@H]2[C@@H]1[C@@H]3[C@H](OCc1ccccc1)[C@@H]42",
])
def test_topology_drawing_preserves_assigned_and_unassigned_double_bonds(smiles):
    Chem.SetUseLegacyStereoPerception(False)
    original = Chem.MolFromSmiles(smiles)
    molecule = topology_molecule("stereo-edge", smiles, original.GetNumAtoms())
    recovered = Chem.MolFromMolBlock(Chem.MolToMolBlock(molecule), removeHs=False)
    assert Chem.MolToSmiles(recovered, canonical=False, isomericSmiles=True) == Chem.MolToSmiles(original, canonical=False, isomericSmiles=True)


def test_hybrid_shard_round_trip_and_resume(tmp_path):
    policies = _policies(tmp_path)
    writer = ShardWriter(
        run_id="run-1",
        job_id=3,
        worker_rank=1,
        spool_policies=policies,
        target_shard_bytes=10_000_000,
        maximum_shard_bytes=20_000_000,
        concurrent_writer_reserve=20_000_000,
        seed_base=20261127,
        token_audit_modulus=1,
    )
    coordinates = np.arange(18, dtype=np.float32).reshape(2, 3, 3)
    coordinates[1] = np.nan
    writer.add_ligand(
        ligand_id="lig-1",
        smiles="CCO",
        strict_rotatable_bonds=0,
        token_ids=[[1, 2, 3], [4, 5]],
        statuses=["ok", "parse_error"],
        coordinates=coordinates,
    )
    receipt = writer.close()[0]
    shard = Path(receipt["path"])
    metadata = validate_shard(shard)
    assert metadata["attempts"] == 2
    assert metadata["successes"] == 1
    assert read_zarr_v2(shard / "coordinates.zarr").shape == (3, 3)
    attempts = pq.read_table(shard / "attempts.parquet").to_pylist()
    assert attempts[0]["coordinate_offset"] == 0
    assert attempts[1]["coordinate_offset"] is None
    assert completed_ligands(policies, run_id="run-1", job_id=3, worker_rank=1) == {"lig-1"}


def test_topology_sdf_preserves_connection_table_and_marks_2d_coordinates(tmp_path):
    policies = _policies(tmp_path)
    writer = ShardWriter(
        run_id="run-topology",
        job_id=0,
        worker_rank=0,
        spool_policies=policies,
        target_shard_bytes=1_000_000,
        maximum_shard_bytes=2_000_000,
        concurrent_writer_reserve=2_000_000,
        seed_base=11,
    )
    smiles = "C[C@H](O)C(=O)[O-]"
    writer.add_ligand(
        ligand_id="stereo-anion",
        smiles=smiles,
        strict_rotatable_bonds=1,
        token_ids=[[1, 2, 3]],
        statuses=["ok"],
        coordinates=np.zeros((1, 6, 3), dtype=np.float32),
    )
    shard = Path(writer.close()[0]["path"])

    supplier = Chem.SDMolSupplier(str(shard / "topologies.sdf"), removeHs=False)
    molecule = supplier[0]
    assert molecule is not None
    assert molecule.GetNumAtoms() == 6
    assert molecule.GetNumBonds() == 5
    assert molecule.GetAtomWithIdx(5).GetFormalCharge() == -1
    assert molecule.GetAtomWithIdx(1).GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED
    assert Chem.MolToSmiles(molecule, isomericSmiles=True) == Chem.MolToSmiles(
        Chem.MolFromSmiles(smiles), isomericSmiles=True
    )
    assert molecule.GetProp("LIGAND_ID") == "stereo-anion"
    assert molecule.GetProp("COORDINATE_ROLE").startswith("topology-only 2D depiction")


def test_offload_receipt_preserves_completion_after_local_reclaim(tmp_path):
    policies = _policies(tmp_path)
    root = policies[0].path / "run-1" / "generated_dataset"
    receipts = root / "offload_receipts"
    receipts.mkdir(parents=True)
    (receipts / "shard_j0002_r00_00000.json").write_text(
        json.dumps(
            {
                "state": "verified_at_destination",
                "shard_id": "shard_j0002_r00_00000",
                "ligand_ids": ["a", "b"],
            }
        )
    )
    assert completed_ligands(policies, run_id="run-1", job_id=2, worker_rank=0) == {"a", "b"}

    writer = ShardWriter(
        run_id="run-1",
        job_id=2,
        worker_rank=0,
        spool_policies=policies,
        target_shard_bytes=1_000,
        maximum_shard_bytes=2_000,
        concurrent_writer_reserve=2_000,
        seed_base=1,
    )
    assert writer.sequence == 1


def test_reclaim_requires_matching_verified_receipt(tmp_path):
    policies = _policies(tmp_path)
    writer = ShardWriter(
        run_id="run-2",
        job_id=1,
        worker_rank=0,
        spool_policies=policies,
        target_shard_bytes=1_000_000,
        maximum_shard_bytes=2_000_000,
        concurrent_writer_reserve=2_000_000,
        seed_base=7,
    )
    writer.add_ligand(
        ligand_id="lig",
        smiles="C",
        strict_rotatable_bonds=0,
        token_ids=[[1]],
        statuses=["ok"],
        coordinates=np.zeros((1, 1, 3), dtype=np.float32),
    )
    sealed = writer.close()[0]
    shard = Path(sealed["path"])
    receipt = shard.parent.parent / "offload_receipts" / f"{shard.name}.json"
    receipt.parent.mkdir()
    receipt.write_text(
        json.dumps(
            {
                "state": "verified_at_destination",
                "run_id": "run-2",
                "shard_id": shard.name,
                "ligand_ids": ["lig"],
                "shard_json_sha256": sealed["shard_json_sha256"],
                "checksums_sha256": sealed["checksums_sha256"],
            }
        )
    )
    report = reclaim_verified(policies, run_id="run-2")
    assert report["reclaimed_shards"] == 1
    assert not shard.exists()
    assert (shard.parent.parent / "reclaimed" / f"{shard.name}.json").is_file()
    assert completed_ligands(policies, run_id="run-2", job_id=1, worker_rank=0) == {"lig"}
