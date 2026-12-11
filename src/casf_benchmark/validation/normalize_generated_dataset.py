"""Normalize binary generation shards into the shared Parquet/Zarr layout."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
from typing import Any
import zlib

import numpy as np
import pandas as pd

from .generated_conformers import (
    SUCCESS_STATUS,
    atomic_json,
    read_and_verify_shard,
)


STATUS_NAMES = {
    0: "SUCCESS",
    1: "GENERATOR_EXCEPTION",
    2: "INVALID_COORDINATE_SHAPE",
    3: "NON_FINITE_COORDINATES",
    4: "ATOM_COUNT_MISMATCH",
    5: "BOND_TOPOLOGY_MISMATCH",
    6: "TIMEOUT_OR_RESOURCE",
    7: "OTHER",
}
DETAIL_NAMES = {
    0: "NONE",
    1: "EXCEPTION",
    2: "BAD_SHAPE",
    3: "NON_FINITE",
    4: "ATOM_COUNT",
    5: "GRAPH_MISMATCH",
    6: "TIMEOUT",
    7: "NO_CONFORMER_SPAN",
    8: "SMILES_MISMATCH",
    9: "DECODE_EXCEPTION",
    10: "RESOURCE",
    11: "EMPTY_OUTPUT",
}
ATTEMPT_COLUMNS = [
    "ligand_id",
    "generator",
    "attempt_id",
    "seed",
    "config_hash",
    "status",
    "failure_category",
    "failure_detail",
    "expected_atom_count",
    "coordinate_offset",
    "coordinate_count",
    "target_ordinal",
    "batch_group",
    "run_id",
    "shard_id",
    "worker_id",
    "shard_wall_seconds",
]
ZARR_CHUNK_ROWS = 65_536


def source_shards(run_root: Path) -> list[Path]:
    return sorted(path for path in run_root.glob("outputs/*/shard-*") if path.is_dir())


def source_shard_key(shard: Path) -> str:
    return f"{shard.parent.name}__{shard.name}"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def config_sha256(metadata: dict[str, Any]) -> str:
    config = metadata.get("config", {})
    declared = config.get("config_hash") if isinstance(config, dict) else None
    if declared:
        return str(declared)
    payload = json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def canonical_shard_id(metadata: dict[str, Any], source: Path) -> str:
    ordinals = [int(target["target_ordinal"]) for target in metadata["targets"]]
    identity = "\0".join(
        (
            str(metadata["run_id"]),
            source.parent.name,
            source.name,
            str(metadata["method"]),
            str(metadata["attempts_sha256"]),
            str(metadata["coords_uncompressed_sha256"]),
        )
    ).encode()
    suffix = hashlib.sha256(identity).hexdigest()[:12]
    return f"shard_{min(ordinals):07d}_{max(ordinals):07d}_{suffix}"


def _input_rows(run_root: Path, task_name: str) -> dict[str, dict[str, str]]:
    path = run_root / "inputs" / f"{task_name}.csv.gz"
    with gzip.open(path, "rt") as handle:
        rows = list(csv.DictReader(handle))
    by_id = {row["topology_id"]: row for row in rows}
    if len(by_id) != len(rows):
        raise RuntimeError(f"Duplicate topology_id values in {path}")
    return by_id


def _attempt_frame(
    metadata: dict[str, Any],
    attempts: np.ndarray,
    shard_id: str,
    task_name: str,
) -> pd.DataFrame:
    ligand_by_ordinal = {
        int(target["target_ordinal"]): str(target["topology_id"])
        for target in metadata["targets"]
    }
    ligand_ids = [ligand_by_ordinal[int(value)] for value in attempts["target_ordinal"]]
    statuses = attempts["status"].astype(int)
    details = attempts["detail"].astype(int)
    successful = statuses == SUCCESS_STATUS
    has_coordinates = attempts["coord_atoms"].astype(np.uint64) > 0
    config_hash = config_sha256(metadata)
    wall_seconds = float(metadata.get("timings", {}).get("wall_seconds", np.nan))
    frame = pd.DataFrame(
        {
            "ligand_id": ligand_ids,
            "generator": str(metadata["method"]),
            "attempt_id": attempts["attempt_index"].astype(np.uint32),
            "seed": attempts["seed"].astype(np.uint64),
            "config_hash": config_hash,
            "status": np.where(successful, "success", "failure"),
            "failure_category": [
                "" if value == SUCCESS_STATUS else STATUS_NAMES.get(value, f"STATUS_{value}")
                for value in statuses
            ],
            "failure_detail": [
                "" if value == 0 else DETAIL_NAMES.get(value, f"DETAIL_{value}")
                for value in details
            ],
            "expected_atom_count": attempts["atom_count"].astype(np.uint32),
            "coordinate_offset": pd.array(
                [int(value) if present else pd.NA for value, present in zip(attempts["coord_offset"], has_coordinates)],
                dtype="UInt64",
            ),
            "coordinate_count": pd.array(
                [int(value) if present else pd.NA for value, present in zip(attempts["coord_atoms"], has_coordinates)],
                dtype="UInt32",
            ),
            "target_ordinal": attempts["target_ordinal"].astype(np.uint32),
            "batch_group": task_name,
            "run_id": str(metadata["run_id"]),
            "shard_id": shard_id,
            "worker_id": task_name,
            "shard_wall_seconds": wall_seconds,
        }
    )
    if list(frame.columns) != ATTEMPT_COLUMNS:
        raise AssertionError("Canonical attempt columns changed unexpectedly")
    if frame.duplicated(["ligand_id", "attempt_id"]).any():
        raise RuntimeError(f"Duplicate canonical attempt keys in {task_name}/{shard_id}")
    return frame


def _ensemble_frame(attempts: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (ordinal, ligand_id), group in attempts.groupby(
        ["target_ordinal", "ligand_id"], sort=True, observed=True
    ):
        coordinates = group["coordinate_count"].fillna(0).astype(np.uint64)
        offsets = group["coordinate_offset"].dropna()
        success = group["status"].eq("success")
        rows.append(
            {
                "ligand_id": ligand_id,
                "generator": group["generator"].iloc[0],
                "target_ordinal": int(ordinal),
                "attempt_start": int(group["attempt_id"].min()),
                "attempt_stop": int(group["attempt_id"].max()) + 1,
                "scheduled_attempts": len(group),
                "valid_conformers": int(success.sum()),
                "invalid_conformers": int((~success).sum()),
                "coordinate_start": int(offsets.min()) if len(offsets) else 0,
                "coordinate_atom_rows": int(coordinates.sum()),
                "expected_atom_count": int(group["expected_atom_count"].iloc[0]),
                "config_hash": group["config_hash"].iloc[0],
                "batch_group": group["batch_group"].iloc[0],
            }
        )
    return pd.DataFrame(rows)


def _write_zarr(coordinates: np.ndarray, destination: Path) -> str:
    destination.mkdir(parents=True)
    shape = [int(len(coordinates)), 3]
    metadata = {
        "shape": shape,
        "chunks": [ZARR_CHUNK_ROWS, 3],
        "dtype": "<f4",
        "fill_value": 0.0,
        "order": "C",
        "filters": None,
        "dimension_separator": ".",
        "compressor": {"id": "zlib", "level": 1},
        "zarr_format": 2,
    }
    (destination / ".zarray").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (destination / ".zattrs").write_text("{}\n", encoding="utf-8")
    source = np.ascontiguousarray(coordinates, dtype="<f4")
    for chunk_index, start in enumerate(range(0, len(source), ZARR_CHUNK_ROWS)):
        block = np.zeros((ZARR_CHUNK_ROWS, 3), dtype="<f4")
        selected = source[start : start + ZARR_CHUNK_ROWS]
        block[: len(selected)] = selected
        (destination / f"{chunk_index}.0").write_bytes(
            zlib.compress(block.tobytes(order="C"), level=1)
        )
    observed = _decoded_zarr_sha256(destination)
    expected = hashlib.sha256(source.tobytes(order="C")).hexdigest()
    if observed != expected:
        raise RuntimeError(f"Decoded Zarr checksum mismatch: {observed} != {expected}")
    return observed


def _decoded_zarr_sha256(path: Path) -> str:
    metadata = json.loads((path / ".zarray").read_text(encoding="utf-8"))
    rows = int(metadata["shape"][0])
    chunk_rows = int(metadata["chunks"][0])
    digest = hashlib.sha256()
    for chunk_index, start in enumerate(range(0, rows, chunk_rows)):
        raw = zlib.decompress((path / f"{chunk_index}.0").read_bytes())
        block = np.frombuffer(raw, dtype="<f4").reshape(chunk_rows, 3)
        digest.update(block[: min(chunk_rows, rows - start)].tobytes(order="C"))
    return digest.hexdigest()


def _topology_for_expected_atoms(smiles: str, expected_atoms: int) -> Any:
    from rdkit import Chem

    base = Chem.MolFromSmiles(smiles)
    if base is None:
        raise RuntimeError(f"RDKit could not parse topology: {smiles}")
    candidates = [base, Chem.AddHs(base)]
    for molecule in candidates:
        if molecule.GetNumAtoms() == expected_atoms:
            return molecule
    raise RuntimeError(
        f"Neither prompt ({base.GetNumAtoms()}) nor explicit-H "
        f"({candidates[1].GetNumAtoms()}) topology has {expected_atoms} atoms"
    )


def _write_topologies(
    destination: Path,
    metadata: dict[str, Any],
    attempts: np.ndarray,
    input_rows: dict[str, dict[str, str]],
) -> None:
    from rdkit import Chem

    writer = Chem.SDWriter(str(destination))
    try:
        for target in sorted(metadata["targets"], key=lambda value: value["target_ordinal"]):
            ligand_id = str(target["topology_id"])
            row = input_rows[ligand_id]
            target_attempts = attempts[
                attempts["target_ordinal"] == int(target["target_ordinal"])
            ]
            expected_counts = np.unique(target_attempts["atom_count"])
            if len(expected_counts) != 1:
                raise RuntimeError(
                    f"Inconsistent expected atom counts for {ligand_id}: "
                    f"{expected_counts.tolist()}"
                )
            molecule = _topology_for_expected_atoms(
                row["generator_prompt_smiles"], int(expected_counts[0])
            )
            molecule.SetProp("_Name", ligand_id)
            molecule.SetProp("ligand_id", ligand_id)
            molecule.SetIntProp("target_ordinal", int(target["target_ordinal"]))
            writer.write(molecule)
    finally:
        writer.close()


def _write_checksums(root: Path) -> str:
    files = sorted(
        path for path in root.rglob("*")
        if path.is_file() and path.name != "checksums.sha256"
    )
    lines = [f"{sha256_file(path)}  {path.relative_to(root)}" for path in files]
    payload = "\n".join(lines) + "\n"
    (root / "checksums.sha256").write_text(payload, encoding="utf-8")
    return hashlib.sha256(payload.encode()).hexdigest()


def verify_checksums(root: Path) -> None:
    checksum_path = root / "checksums.sha256"
    for line in checksum_path.read_text(encoding="utf-8").splitlines():
        expected, relative = line.split("  ", maxsplit=1)
        observed = sha256_file(root / relative)
        if observed != expected:
            raise RuntimeError(f"Checksum mismatch for {root / relative}")


def normalize_shard(run_root: Path, staging_root: Path, shard_index: int) -> dict[str, Any]:
    shards = source_shards(run_root)
    if not 0 <= shard_index < len(shards):
        raise ValueError(f"Shard index {shard_index} is outside 0..{len(shards) - 1}")
    source = shards[shard_index]
    key = source_shard_key(source)
    receipt_path = staging_root / "normalization_receipts" / f"{key}.json"
    metadata, binary_attempts, coordinates = read_and_verify_shard(source)
    shard_id = canonical_shard_id(metadata, source)
    destination = staging_root / "generated_dataset" / "shards" / shard_id
    if receipt_path.is_file() and destination.is_dir():
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if (
            receipt.get("state") == "complete"
            and receipt.get("source_shard") == str(source)
            and receipt.get("shard_id") == shard_id
        ):
            verify_checksums(destination)
            print(json.dumps({"state": "already_complete", "shard_id": shard_id}))
            return receipt

    partial = destination.with_name(destination.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)
    if destination.exists():
        raise RuntimeError(f"Refusing to overwrite unverified normalized shard: {destination}")
    partial.mkdir(parents=True)
    try:
        attempts = _attempt_frame(metadata, binary_attempts, shard_id, source.parent.name)
        ensembles = _ensemble_frame(attempts)
        failures = attempts.loc[attempts["status"].eq("failure"), ATTEMPT_COLUMNS]
        attempts.to_parquet(partial / "attempts.parquet", index=False, compression="zstd")
        ensembles.to_parquet(partial / "ensembles.parquet", index=False, compression="zstd")
        failures.to_parquet(partial / "failures.parquet", index=False, compression="zstd")
        shutil.copyfile(source / "attempts.npy", partial / "attempts.npy")
        shutil.copyfile(source / "coords.f32.zlib", partial / "coords.f32.zlib")
        zarr_hash = _write_zarr(coordinates, partial / "coordinates.zarr")
        _write_topologies(
            partial / "topologies.sdf",
            metadata,
            binary_attempts,
            _input_rows(run_root, source.parent.name),
        )
        normalized_metadata = dict(metadata)
        normalized_metadata.update(
            {
                "source_shard_id": metadata["shard_id"],
                "source_shard": str(source),
                "shard_id": shard_id,
                "config_hash": config_sha256(metadata),
                "normalized_storage": "parquet_zarr_v1",
            }
        )
        (partial / "shard.json").write_text(
            json.dumps(normalized_metadata, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        layout = {
            "attempts": len(attempts),
            "authoritative_attempt_table": "attempts.parquet",
            "coordinate_atom_rows": int(len(coordinates)),
            "coordinate_store": "coordinates.zarr",
            "coordinates_dtype": "float32",
            "failed_attempts": int(attempts["status"].eq("failure").sum()),
            "format_version": 1,
            "post_generation_processing": "none",
            "successful_attempts": int(attempts["status"].eq("success").sum()),
        }
        (partial / "production_layout.json").write_text(
            json.dumps(layout, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        checksum_manifest_sha256 = _write_checksums(partial)
        verify_checksums(partial)
        os.replace(partial, destination)
    except Exception:
        raise

    receipt = {
        "state": "complete",
        "source_index": shard_index,
        "source_shard": str(source),
        "source_key": key,
        "source_attempts_sha256": metadata["attempts_sha256"],
        "source_coordinates_sha256": metadata["coords_uncompressed_sha256"],
        "shard_id": shard_id,
        "generator": metadata["method"],
        "config_hash": config_sha256(metadata),
        "attempts": len(attempts),
        "successes": int(attempts["status"].eq("success").sum()),
        "failures": int(attempts["status"].eq("failure").sum()),
        "coordinate_atom_rows": len(coordinates),
        "coordinates_sha256": zarr_hash,
        "checksum_manifest_sha256": checksum_manifest_sha256,
        "destination": str(destination),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    atomic_json(receipt_path, receipt)
    print(json.dumps(receipt, sort_keys=True), flush=True)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--staging-root", required=True, type=Path)
    parser.add_argument("--shard-index", required=True, type=int)
    args = parser.parse_args()
    normalize_shard(
        args.run_root.resolve(), args.staging_root.resolve(), args.shard_index
    )


if __name__ == "__main__":
    main()
