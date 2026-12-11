from __future__ import annotations

import csv
import gzip
import hashlib
import json
from pathlib import Path
import zlib

import numpy as np
import pandas as pd
from rdkit import Chem

from casf_benchmark.validation.normalize_generated_dataset import (
    ATTEMPT_COLUMNS,
    _decoded_zarr_sha256,
    normalize_shard,
    verify_checksums,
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


def _source_run(tmp_path: Path) -> tuple[Path, np.ndarray]:
    run_root = tmp_path / "run"
    task_name = "task-000"
    shard = run_root / "outputs" / task_name / "shard-00000"
    shard.mkdir(parents=True)
    (run_root / "inputs").mkdir()
    with gzip.open(run_root / "inputs" / f"{task_name}.csv.gz", "wt", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "topology_id",
                "generator_prompt_smiles",
                "total_atom_count",
                "heavy_atom_count",
                "rotatable_bond_count",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "topology_id": "ligand-a",
                "generator_prompt_smiles": "CC",
                "total_atom_count": 8,
                "heavy_atom_count": 2,
                "rotatable_bond_count": 0,
            }
        )

    attempts = np.zeros(2, dtype=ATTEMPT_DTYPE)
    attempts["target_ordinal"] = 7
    attempts["attempt_index"] = [0, 1]
    attempts["seed"] = [11, 12]
    attempts["status"] = [0, 1]
    attempts["detail"] = [0, 1]
    attempts["atom_count"] = 8
    attempts["coord_offset"] = [0, np.iinfo(np.uint64).max]
    attempts["coord_atoms"] = [8, 0]
    np.save(shard / "attempts.npy", attempts, allow_pickle=False)
    coordinates = np.arange(24, dtype="<f4").reshape(8, 3)
    raw = coordinates.tobytes()
    stored = zlib.compress(raw, level=1)
    (shard / "coords.f32.zlib").write_bytes(stored)
    metadata = {
        "schema_version": 1,
        "format": "binary_v1",
        "complete": True,
        "run_id": "test-run",
        "method": "loqi",
        "shard_id": "shard-00000",
        "n_attempts": 2,
        "n_success": 1,
        "n_failure": 1,
        "n_coord_atoms": 8,
        "targets": [
            {
                "target_ordinal": 7,
                "topology_id": "ligand-a",
                "method_attempts": 2,
                "total_atom_count": 8,
                "heavy_atom_count": 2,
                "rotatable_bond_count": 0,
            }
        ],
        "attempts_sha256": hashlib.sha256(attempts.tobytes()).hexdigest(),
        "coords_uncompressed_sha256": hashlib.sha256(raw).hexdigest(),
        "coords_stored_sha256": hashlib.sha256(stored).hexdigest(),
        "config": {"method": "loqi", "n_steps": 25},
        "timings": {"wall_seconds": 1.5},
    }
    (shard / "shard.json").write_text(json.dumps(metadata), encoding="utf-8")
    return run_root, coordinates


def test_normalize_binary_shard_to_parquet_zarr_layout(tmp_path: Path) -> None:
    run_root, coordinates = _source_run(tmp_path)
    staging_root = tmp_path / "release.staging"
    receipt = normalize_shard(run_root, staging_root, 0)
    shard = Path(receipt["destination"])

    verify_checksums(shard)
    attempts = pd.read_parquet(shard / "attempts.parquet")
    failures = pd.read_parquet(shard / "failures.parquet")
    ensembles = pd.read_parquet(shard / "ensembles.parquet")
    assert attempts.columns.tolist() == ATTEMPT_COLUMNS
    assert attempts["status"].tolist() == ["success", "failure"]
    assert failures["failure_category"].tolist() == ["GENERATOR_EXCEPTION"]
    assert ensembles[["scheduled_attempts", "valid_conformers", "invalid_conformers"]].iloc[0].tolist() == [2, 1, 1]
    assert _decoded_zarr_sha256(shard / "coordinates.zarr") == hashlib.sha256(
        coordinates.tobytes()
    ).hexdigest()
    supplier = Chem.SDMolSupplier(str(shard / "topologies.sdf"), removeHs=False)
    assert len(supplier) == 1
    assert supplier[0].GetNumAtoms() == 8
    assert supplier[0].GetProp("ligand_id") == "ligand-a"

    repeated = normalize_shard(run_root, staging_root, 0)
    assert repeated["shard_id"] == receipt["shard_id"]
