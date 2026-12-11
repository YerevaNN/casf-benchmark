from __future__ import annotations

import hashlib
import json
from pathlib import Path
import zlib

import numpy as np
import pandas as pd
from rdkit import Chem
import yaml

from casf_benchmark.validation.canonical_generated_dataset import (
    canonical_shards,
    read_and_verify_canonical_shard,
    read_zarr_coordinates,
    validate_canonical_shard,
)
from casf_benchmark.validation.finalize_canonical_generated_dataset import (
    _source_manifest,
    finalize_canonical_release,
)
from casf_benchmark.validation.generated_conformer_statistics import (
    load_statistics_config,
)
from casf_benchmark.validation.migrate_canonical_validation_descriptors import (
    migrate_descriptor_metadata,
)
from casf_benchmark.validation.normalize_generated_dataset import _write_checksums


def _canonical_dataset(tmp_path: Path) -> tuple[Path, Path, np.ndarray]:
    dataset = tmp_path / "generated_dataset"
    shard = dataset / "shards" / "shard_0000000_0000000_fixture"
    shard.mkdir(parents=True)
    method = "qwen_1p7b_fsq"
    ligand_id = "ligand-a"
    coordinates = np.array([[0.0, 0.0, 0.0], [1.54, 0.0, 0.0]], dtype="<f4")

    attempts = pd.DataFrame(
        {
            "ligand_id": [ligand_id],
            "generator": [method],
            "attempt_id": np.array([0], dtype=np.uint16),
            "seed": np.array([7], dtype=np.uint64),
            "config_hash": ["fixture"],
            "status": ["success"],
            "failure_category": [None],
            "failure_detail": [None],
            "expected_atom_count": np.array([2], dtype=np.uint16),
            "coordinate_offset": np.array([0], dtype=np.uint64),
            "coordinate_count": np.array([2], dtype=np.uint16),
            "target_ordinal": np.array([0], dtype=np.uint32),
            "batch_group": ["production"],
            "run_id": ["run"],
            "shard_id": [shard.name],
            "worker_id": ["worker"],
            "shard_wall_seconds": [1.0],
        }
    )
    attempts.to_parquet(shard / "attempts.parquet", index=False)
    attempts.iloc[0:0].to_parquet(shard / "failures.parquet", index=False)
    pd.DataFrame(
        {
            "ligand_id": [ligand_id],
            "generator": [method],
            "target_ordinal": [0],
            "attempt_start": [0],
            "attempt_stop": [1],
            "scheduled_attempts": [1],
            "valid_conformers": [1],
            "invalid_conformers": [0],
            "coordinate_start": [0],
            "coordinate_atom_rows": [2],
            "expected_atom_count": [2],
            "config_hash": ["fixture"],
            "batch_group": ["production"],
        }
    ).to_parquet(shard / "ensembles.parquet", index=False)

    zarr = shard / "coordinates.zarr"
    zarr.mkdir()
    chunk_shape = (4, 3)
    padded = np.zeros(chunk_shape, dtype="<f4")
    padded[: len(coordinates)] = coordinates
    (zarr / ".zarray").write_text(
        json.dumps(
            {
                "shape": [2, 3],
                "chunks": list(chunk_shape),
                "dtype": "<f4",
                "fill_value": 0.0,
                "order": "C",
                "filters": None,
                "dimension_separator": ".",
                "compressor": {"id": "zlib", "level": 1},
                "zarr_format": 2,
            }
        ),
        encoding="utf-8",
    )
    (zarr / ".zattrs").write_text("{}", encoding="utf-8")
    (zarr / "0.0").write_bytes(zlib.compress(padded.tobytes(), level=1))

    molecule = Chem.MolFromSmiles("CC")
    molecule.SetProp("LIGAND_ID", ligand_id)
    molecule.SetProp("CANONICAL_ISOMERIC_SMILES", "CC")
    molecule.SetProp("EXPECTED_ATOM_COUNT", "2")
    writer = Chem.SDWriter(str(shard / "topologies.sdf"))
    writer.write(molecule)
    writer.close()
    (shard / "production_layout.json").write_text(
        json.dumps(
            {
                "authoritative_attempt_table": "attempts.parquet",
                "coordinate_store": "coordinates.zarr",
            }
        ),
        encoding="utf-8",
    )
    (shard / "shard.json").write_text(
        json.dumps(
            {
                "run_id": "run",
                "method": method,
                "n_attempts": 1,
                "n_success": 1,
                "n_failure": 0,
                "n_coord_atoms": 2,
                "coords_uncompressed_sha256": hashlib.sha256(
                    coordinates.tobytes()
                ).hexdigest(),
            }
        ),
        encoding="utf-8",
    )
    _write_checksums(shard)
    pd.DataFrame(
        {
            "run_id": ["run", "other"],
            "shard_id": [shard.name, "unrelated"],
            "method": [method, "loqi"],
            "attempts": [1, 1],
            "successes": [1, 1],
            "failures": [0, 0],
        }
    ).to_parquet(dataset / "transfer_manifest.parquet", index=False)
    return dataset, shard, coordinates


def test_canonical_reader_preserves_existing_parquet_zarr_shard(tmp_path: Path) -> None:
    dataset, shard, expected_coordinates = _canonical_dataset(tmp_path)
    before = {
        path.relative_to(shard): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in shard.rglob("*")
        if path.is_file()
    }

    assert canonical_shards(dataset, "qwen_1p7b_fsq") == [shard]
    observed, coordinate_hash = read_zarr_coordinates(shard / "coordinates.zarr")
    assert np.array_equal(observed, expected_coordinates)
    assert coordinate_hash == hashlib.sha256(expected_coordinates.tobytes()).hexdigest()
    metadata, attempts, ensembles, coordinates, topologies = (
        read_and_verify_canonical_shard(shard, "qwen_1p7b_fsq")
    )
    assert metadata["n_attempts"] == len(attempts) == 1
    assert len(ensembles) == len(topologies) == 1
    assert np.array_equal(coordinates, expected_coordinates)
    after = {
        path.relative_to(shard): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in shard.rglob("*")
        if path.is_file()
    }
    assert after == before


def test_canonical_reader_accepts_final_b200_native_inventory(tmp_path: Path) -> None:
    dataset, shard, expected_coordinates = _canonical_dataset(tmp_path)
    (dataset / "transfer_manifest.parquet").unlink()
    (dataset / "run_manifest.json").write_text(
        json.dumps({"format_version": 1, "generator": "qwen_1p7b_fsq"}),
        encoding="utf-8",
    )
    (shard / "shard.json").write_text(
        json.dumps(
            {
                "attempts": 1,
                "coordinate_atom_rows": 2,
                "failures": 0,
                "format_version": 1,
                    "job_id": 0,
                "ligand_ids": ["ligand-a"],
                "ligands": 1,
                "run_id": "run",
                "shard_id": shard.name,
                "state": "sealed",
                "successes": 1,
                    "worker_rank": 0,
            }
        ),
        encoding="utf-8",
    )
    checksum_path = shard / "checksums.sha256"
    checksum_path.write_text(
        "\n".join(
            line
            for line in checksum_path.read_text(encoding="utf-8").splitlines()
            if not line.endswith("  shard.json")
        )
        + "\n",
        encoding="utf-8",
    )

    assert canonical_shards(dataset, "qwen_1p7b_fsq") == [shard]
    metadata, attempts, ensembles, coordinates, topologies = (
        read_and_verify_canonical_shard(shard, "qwen_1p7b_fsq")
    )
    assert metadata["n_attempts"] == metadata["attempts"] == 1
    assert metadata["n_success"] == metadata["successes"] == 1
    assert attempts["target_ordinal"].tolist() == [0]
    assert ensembles["target_ordinal"].tolist() == [0]
    assert np.array_equal(coordinates, expected_coordinates)
    assert len(topologies) == 1
    source_manifest = _source_manifest(dataset, "qwen_1p7b_fsq")
    assert source_manifest[["attempts", "successes", "failures", "ligands"]].iloc[
        0
    ].tolist() == [1, 1, 0, 1]


def test_canonical_validation_writes_only_external_sidecars(tmp_path: Path) -> None:
    dataset, shard, _ = _canonical_dataset(tmp_path)
    validation_root = tmp_path / "validation"
    validate_canonical_shard(
        dataset,
        validation_root,
        "qwen_1p7b_fsq",
        shard_index=0,
        max_workers=1,
        chunk_size=1,
    )
    receipt = json.loads(
        (validation_root / "receipts" / f"{shard.name}.json").read_text()
    )
    result = pd.read_parquet(validation_root / "results" / f"{shard.name}.parquet")
    assert receipt["source_format"] == "parquet_zarr_v1"
    assert receipt["attempts"] == len(result) == 1
    assert result["topology_id"].tolist() == ["ligand-a"]
    assert result["coordinate_atom_count"].tolist() == [2]
    assert result["total_atom_count"].tolist() == [8]
    assert not (shard / "validation").exists()

    statistics_config = load_statistics_config()
    statistics_config["bootstrap"]["replicates"] = 5
    statistics_path = tmp_path / "statistics.yaml"
    statistics_path.write_text(yaml.safe_dump(statistics_config), encoding="utf-8")
    staging = tmp_path / "release.staging"
    release = tmp_path / "release"
    published = finalize_canonical_release(
        dataset,
        validation_root,
        staging,
        release,
        "qwen_1p7b_fsq",
        statistics_config_path=statistics_path,
    )
    assert published["source_data_copied_or_reformatted"] is False
    assert (release / "source_manifest.parquet").is_file()
    assert not (release / "generated_dataset").exists()
    assert (release / "COMPLETE").read_text() == "complete\n"


def test_descriptor_migration_splits_coordinate_and_chemical_atom_counts(
    tmp_path: Path,
) -> None:
    dataset, shard, _ = _canonical_dataset(tmp_path)
    legacy = tmp_path / "legacy_validation"
    validate_canonical_shard(
        dataset,
        legacy,
        "qwen_1p7b_fsq",
        shard_index=0,
        max_workers=1,
        chunk_size=1,
    )
    result_path = legacy / "results" / f"{shard.name}.parquet"
    result = pd.read_parquet(result_path).drop(columns="coordinate_atom_count")
    result["total_atom_count"] = 2
    result.to_parquet(result_path, index=False)

    migrated = tmp_path / "migrated_validation"
    receipt = migrate_descriptor_metadata(
        dataset, legacy, migrated, "qwen_1p7b_fsq"
    )
    corrected = pd.read_parquet(migrated / "results" / f"{shard.name}.parquet")
    assert receipt["structural_results_recomputed"] is False
    assert corrected["coordinate_atom_count"].tolist() == [2]
    assert corrected["total_atom_count"].tolist() == [8]
