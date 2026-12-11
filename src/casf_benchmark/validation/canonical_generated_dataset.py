"""Read and validate existing Parquet/Zarr generation shards without rewriting them."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import time
from typing import Any
import zlib

import numpy as np
import pandas as pd
import pyarrow as pa

from .generated_conformers import (
    CONFIG_PATH,
    _summarize_boolean,
    atomic_json,
    atomic_parquet,
    load_profile,
    profile_sha256,
    validate_target,
)
from .normalize_generated_dataset import sha256_file, verify_checksums


CANONICAL_FORMAT = "parquet_zarr_v1"


def canonical_shards(dataset_root: Path, method: str) -> list[Path]:
    """Return manifest-selected shards in stable ordinal order."""

    manifest_path = dataset_root / "transfer_manifest.parquet"
    if not manifest_path.is_file():
        run_manifest_path = dataset_root / "run_manifest.json"
        if not run_manifest_path.is_file():
            raise RuntimeError(
                f"Neither transfer_manifest.parquet nor run_manifest.json exists in "
                f"{dataset_root}"
            )
        run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
        generator = str(run_manifest.get("generator", ""))
        if generator != method:
            raise RuntimeError(
                f"Generator mismatch in {run_manifest_path}: {generator!r} != {method!r}"
            )
        shards = sorted(path for path in (dataset_root / "shards").iterdir() if path.is_dir())
        if not shards:
            raise RuntimeError(f"No shard directories found in {dataset_root / 'shards'}")
        for shard in shards:
            metadata_path = shard / "shard.json"
            if not metadata_path.is_file():
                raise RuntimeError(f"Missing shard metadata: {metadata_path}")
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata.get("shard_id") != shard.name:
                raise RuntimeError(f"Shard ID mismatch in {metadata_path}")
            if metadata.get("state") != "sealed":
                raise RuntimeError(f"Unsealed shard in canonical dataset: {shard}")
        return shards

    manifest = pd.read_parquet(manifest_path)
    required = {"shard_id", "method", "attempts", "successes", "failures"}
    missing = required.difference(manifest.columns)
    if missing:
        raise RuntimeError(f"Transfer manifest lacks columns: {sorted(missing)}")
    selected = manifest.loc[manifest["method"].eq(method)].copy()
    if selected.empty:
        raise RuntimeError(f"No {method!r} shards in {manifest_path}")
    if selected["shard_id"].duplicated().any():
        raise RuntimeError(f"Duplicate {method!r} shard IDs in {manifest_path}")
    selected = selected.sort_values("shard_id")
    shards = [dataset_root / "shards" / str(value) for value in selected["shard_id"]]
    missing_paths = [str(path) for path in shards if not path.is_dir()]
    if missing_paths:
        raise RuntimeError(f"Manifest-selected shards are missing: {missing_paths}")
    return shards


def canonical_shard_key(shard: Path) -> str:
    return shard.name


def _decompress_zarr_chunk(payload: bytes, compressor: Any, output_size: int) -> bytes:
    if compressor is None:
        if len(payload) != output_size:
            raise RuntimeError(
                f"Uncompressed Zarr chunk has {len(payload)} bytes, expected {output_size}"
            )
        return payload
    algorithm = compressor.get("id")
    if algorithm == "zstd":
        return pa.Codec("zstd").decompress(payload, output_size)
    if algorithm == "zlib":
        result = zlib.decompress(payload)
        if len(result) != output_size:
            raise RuntimeError(
                f"Zlib Zarr chunk has {len(result)} decoded bytes, expected {output_size}"
            )
        return result
    raise RuntimeError(f"Unsupported Zarr compressor: {algorithm}")


def read_zarr_coordinates(path: Path) -> tuple[np.ndarray, str]:
    """Read the repository's simple 2-D Zarr v2 coordinate arrays."""

    metadata = json.loads((path / ".zarray").read_text(encoding="utf-8"))
    if metadata.get("zarr_format") != 2:
        raise RuntimeError(f"Unsupported Zarr version in {path}")
    shape = tuple(int(value) for value in metadata["shape"])
    chunks = tuple(int(value) for value in metadata["chunks"])
    if len(shape) != 2 or shape[1] != 3 or len(chunks) != 2 or chunks[1] != 3:
        raise RuntimeError(f"Unsupported coordinate Zarr shape/chunks: {shape}/{chunks}")
    if metadata.get("order") != "C" or metadata.get("filters") is not None:
        raise RuntimeError(f"Unsupported filtered/non-C-order Zarr array: {path}")
    dtype = np.dtype(metadata["dtype"])
    if dtype != np.dtype("<f4"):
        raise RuntimeError(f"Expected little-endian float32 coordinates, found {dtype}")

    coordinates = np.empty(shape, dtype=dtype)
    decoded_hash = hashlib.sha256()
    chunk_bytes = int(np.prod(chunks)) * dtype.itemsize
    chunk_count = (shape[0] + chunks[0] - 1) // chunks[0]
    separator = metadata.get("dimension_separator", ".")
    for chunk_index in range(chunk_count):
        chunk_path = path / f"{chunk_index}{separator}0"
        raw = _decompress_zarr_chunk(
            chunk_path.read_bytes(), metadata.get("compressor"), chunk_bytes
        )
        decoded = np.frombuffer(raw, dtype=dtype).reshape(chunks)
        start = chunk_index * chunks[0]
        stop = min(start + chunks[0], shape[0])
        valid = decoded[: stop - start]
        coordinates[start:stop] = valid
        decoded_hash.update(valid.tobytes(order="C"))
    return coordinates, decoded_hash.hexdigest()


def _read_topologies(path: Path) -> list[Any]:
    from rdkit import Chem

    supplier = Chem.SDMolSupplier(str(path), removeHs=False, sanitize=True)
    molecules = list(supplier)
    if any(molecule is None for molecule in molecules):
        bad = [index for index, molecule in enumerate(molecules) if molecule is None]
        raise RuntimeError(f"Unreadable topology records in {path}: {bad}")
    result: list[Any] = []
    for molecule in molecules:
        copy = Chem.Mol(molecule)
        copy.RemoveAllConformers()
        result.append(copy)
    return result


def read_and_verify_canonical_shard(
    shard: Path, expected_method: str
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, np.ndarray, list[Any]]:
    """Verify checksums and relational invariants before structural validation."""

    verify_checksums(shard)
    listed_files = {
        line.split("  ", maxsplit=1)[1]
        for line in (shard / "checksums.sha256").read_text(encoding="utf-8").splitlines()
    }
    actual_files = {
        str(path.relative_to(shard))
        for path in shard.rglob("*")
        if path.is_file() and path.name != "checksums.sha256"
    }
    # Final B200 shards seal the immutable payload inventory first and then write
    # ``shard.json`` as the seal receipt.  That receipt is intentionally outside
    # its own checksum inventory; no other unlisted payload is accepted.
    unlisted_files = actual_files - listed_files
    if unlisted_files not in (set(), {"shard.json"}) or listed_files - actual_files:
        raise RuntimeError(
            f"Checksum inventory mismatch in {shard}: "
            f"missing={sorted(unlisted_files)}, "
            f"stale={sorted(listed_files - actual_files)}"
        )
    source_metadata = json.loads((shard / "shard.json").read_text(encoding="utf-8"))
    metadata = dict(source_metadata)
    layout = json.loads((shard / "production_layout.json").read_text(encoding="utf-8"))
    if layout.get("authoritative_attempt_table") != "attempts.parquet":
        raise RuntimeError(f"Unexpected authoritative attempt table in {shard}")
    if layout.get("coordinate_store") != "coordinates.zarr":
        raise RuntimeError(f"Unexpected authoritative coordinate store in {shard}")
    native_final_schema = "n_attempts" not in metadata
    if native_final_schema:
        metadata.update(
            {
                "method": expected_method,
                "n_attempts": int(source_metadata["attempts"]),
                "n_success": int(source_metadata["successes"]),
                "n_failure": int(source_metadata["failures"]),
                "n_coord_atoms": int(source_metadata["coordinate_atom_rows"]),
            }
        )
    elif metadata.get("method") != expected_method:
        raise RuntimeError(
            f"Method mismatch in {shard}: {metadata.get('method')} != {expected_method}"
        )
    declared_counts = {
        "attempts": int(metadata["n_attempts"]),
        "successful_attempts": int(metadata["n_success"]),
        "failed_attempts": int(metadata["n_failure"]),
        "coordinate_atom_rows": int(metadata["n_coord_atoms"]),
    }
    for name, expected in declared_counts.items():
        if name in layout and int(layout[name]) != expected:
            raise RuntimeError(f"Production-layout {name} mismatch in {shard}")

    attempts = pd.read_parquet(shard / "attempts.parquet")
    ensembles = pd.read_parquet(shard / "ensembles.parquet")
    generators = set(attempts["generator"].astype(str)) | set(
        ensembles["generator"].astype(str)
    )
    if generators != {expected_method}:
        raise RuntimeError(
            f"Generator columns in {shard} contain {sorted(generators)}, expected "
            f"only {expected_method!r}"
        )
    if native_final_schema:
        ensembles = ensembles.copy()
        attempts = attempts.copy()
        expected_target_ordinals = np.arange(len(ensembles), dtype=np.uint32)
        if "target_ordinal" in ensembles:
            if not np.array_equal(
                ensembles["target_ordinal"].to_numpy(dtype=np.uint32),
                expected_target_ordinals,
            ):
                raise RuntimeError(f"Non-canonical target ordinals in {shard}")
        else:
            ensembles.insert(
                ensembles.columns.get_loc("ligand_id") + 1,
                "target_ordinal",
                expected_target_ordinals,
            )
        scheduled = ensembles["scheduled_attempts"].astype(np.int64).to_numpy()
        if int(scheduled.sum()) != len(attempts):
            raise RuntimeError(f"Ensemble attempt spans do not cover {shard}")
        repeated_ordinals = np.repeat(
            ensembles["target_ordinal"].to_numpy(dtype=np.uint32), scheduled
        )
        repeated_ids = np.repeat(ensembles["ligand_id"].astype(str).to_numpy(), scheduled)
        if not np.array_equal(attempts["ligand_id"].astype(str).to_numpy(), repeated_ids):
            raise RuntimeError(f"Attempt rows are not in ensemble/ligand order in {shard}")
        if "target_ordinal" in attempts and not np.array_equal(
            attempts["target_ordinal"].to_numpy(dtype=np.uint32), repeated_ordinals
        ):
            raise RuntimeError(f"Attempt target ordinals do not match ensembles in {shard}")
        attempts["target_ordinal"] = repeated_ordinals
        if "failure_detail" not in attempts:
            attempts["failure_detail"] = ""
        if "batch_group" not in ensembles:
            ensembles["batch_group"] = (
                "strict_rotatable_bonds="
                + ensembles["strict_rotatable_bonds"].astype(str)
                + ";generation_budget="
                + ensembles["generation_budget"].astype(str)
            )
    coordinates, coordinate_hash = read_zarr_coordinates(shard / "coordinates.zarr")
    topologies = _read_topologies(shard / "topologies.sdf")
    declared_coordinate_hash = metadata.get("coords_uncompressed_sha256")
    if declared_coordinate_hash is not None and coordinate_hash != declared_coordinate_hash:
        raise RuntimeError(f"Decoded Zarr hash mismatch in {shard}")
    metadata["coords_uncompressed_sha256"] = coordinate_hash
    if len(attempts) != int(metadata["n_attempts"]):
        raise RuntimeError(f"Attempt row count mismatch in {shard}")
    success = attempts["status"].eq("success")
    if int(success.sum()) != int(metadata["n_success"]):
        raise RuntimeError(f"Success count mismatch in {shard}")
    if int((~success).sum()) != int(metadata["n_failure"]):
        raise RuntimeError(f"Failure count mismatch in {shard}")
    if len(coordinates) != int(metadata["n_coord_atoms"]):
        raise RuntimeError(f"Coordinate row count mismatch in {shard}")
    if len(ensembles) != len(topologies):
        raise RuntimeError(f"Topology/ensemble count mismatch in {shard}")
    if native_final_schema:
        if int(ensembles["valid_conformers"].sum()) != int(metadata["n_success"]):
            raise RuntimeError(f"Ensemble success count mismatch in {shard}")
        if int(ensembles["invalid_conformers"].sum()) != int(metadata["n_failure"]):
            raise RuntimeError(f"Ensemble failure count mismatch in {shard}")
        if metadata.get("ligand_ids") != ensembles["ligand_id"].astype(str).tolist():
            raise RuntimeError(f"Shard ligand inventory mismatch in {shard}")

    successful = attempts.loc[success].sort_values("coordinate_offset")
    offsets = successful["coordinate_offset"].astype(np.uint64).to_numpy()
    counts = successful["coordinate_count"].astype(np.uint64).to_numpy()
    expected_offsets = np.concatenate(
        (np.array([0], dtype=np.uint64), np.cumsum(counts[:-1], dtype=np.uint64))
    )
    if not np.array_equal(offsets, expected_offsets):
        raise RuntimeError(f"Coordinates do not form one contiguous attempt stream in {shard}")
    if int(counts.sum()) != len(coordinates):
        raise RuntimeError(f"Coordinate spans do not cover the Zarr array in {shard}")

    topology_ids: list[str] = []
    for molecule in topologies:
        if not molecule.HasProp("LIGAND_ID"):
            raise RuntimeError(f"Topology lacks LIGAND_ID in {shard}")
        topology_ids.append(molecule.GetProp("LIGAND_ID"))
    ensemble_ids = ensembles.sort_values("target_ordinal")["ligand_id"].astype(str).tolist()
    if topology_ids != ensemble_ids:
        raise RuntimeError(f"Topology ordering mismatch in {shard}")
    return metadata, attempts, ensembles, coordinates, topologies


def _legacy_attempt_array(frame: pd.DataFrame) -> np.ndarray:
    dtype = np.dtype(
        [
            ("attempt_index", "<u4"),
            ("seed", "<u8"),
            ("status", "u1"),
            ("detail", "<u2"),
            ("target_ordinal", "<u4"),
            ("coord_offset", "<u8"),
            ("coord_atoms", "<u4"),
        ]
    )
    result = np.zeros(len(frame), dtype=dtype)
    result["attempt_index"] = frame["attempt_id"].astype(np.uint32)
    result["seed"] = frame["seed"].astype(np.uint64)
    result["status"] = np.where(frame["status"].eq("success"), 0, 1).astype(np.uint8)
    result["target_ordinal"] = frame["target_ordinal"].astype(np.uint32)
    successful = frame["status"].eq("success")
    result["coord_offset"][successful] = frame.loc[
        successful, "coordinate_offset"
    ].astype(np.uint64)
    result["coord_atoms"][successful] = frame.loc[
        successful, "coordinate_count"
    ].astype(np.uint32)
    return result


def _checkpoint_ranges(
    ensembles: pd.DataFrame, checkpoint_attempts: int
) -> list[tuple[int, int]]:
    """Partition whole ligands into restartable, roughly equal attempt batches."""

    result: list[tuple[int, int]] = []
    start = 0
    accumulated = 0
    for stop, attempts in enumerate(
        ensembles["scheduled_attempts"].astype(int).tolist(), start=1
    ):
        if accumulated and accumulated + attempts > checkpoint_attempts:
            result.append((start, stop - 1))
            start = stop - 1
            accumulated = 0
        accumulated += attempts
    if start < len(ensembles):
        result.append((start, len(ensembles)))
    return result


def _batch_part_is_complete(
    path: Path,
    first_ordinal: int,
    last_ordinal: int,
    expected_rows: int,
    expected_profile_sha256: str,
) -> bool:
    if not path.is_file():
        return False
    try:
        frame = pd.read_parquet(
            path,
            columns=[
                "topology_id",
                "target_ordinal",
                "attempt_index",
                "validation_profile_sha256",
            ],
        )
    except Exception:
        return False
    keys = frame[["topology_id", "attempt_index"]]
    return (
        len(frame) == expected_rows
        and int(frame["target_ordinal"].min()) == first_ordinal
        and int(frame["target_ordinal"].max()) == last_ordinal
        and not keys.duplicated().any()
        and frame["validation_profile_sha256"].nunique() == 1
        and frame["validation_profile_sha256"].iloc[0]
        == expected_profile_sha256
    )


def validate_canonical_shard(
    dataset_root: Path,
    validation_root: Path,
    method: str,
    shard_index: int,
    max_workers: int,
    chunk_size: int,
    checkpoint_attempts: int = 50_000,
    limit_targets: int | None = None,
    profile_path: Path = CONFIG_PATH,
) -> None:
    """Validate one existing canonical shard and write separate sidecars."""

    from rdkit import Chem
    from rdkit.Chem import Lipinski

    profile = load_profile(profile_path)
    profile_hash = profile_sha256(profile)
    shards = canonical_shards(dataset_root, method)
    if not 0 <= shard_index < len(shards):
        raise ValueError(f"Shard index {shard_index} is outside 0..{len(shards) - 1}")
    shard = shards[shard_index]
    shard_key = canonical_shard_key(shard)
    final_path = validation_root / "results" / f"{shard_key}.parquet"
    receipt_path = validation_root / "receipts" / f"{shard_key}.json"
    if limit_targets is None and final_path.is_file() and receipt_path.is_file():
        try:
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            receipt = {}
        if (
            receipt.get("state") == "complete"
            and receipt.get("source_shard") == str(shard)
            and receipt.get("validation_profile_sha256") == profile_hash
        ):
            print(json.dumps({"state": "already_complete", "shard": str(shard)}))
            return

    metadata, attempts, ensembles, coordinates, topologies = (
        read_and_verify_canonical_shard(shard, method)
    )
    ordered_ensembles = ensembles.sort_values("target_ordinal").reset_index(drop=True)
    selected_count = len(ordered_ensembles) if limit_targets is None else limit_targets
    ordered_ensembles = ordered_ensembles.iloc[:selected_count].copy()
    ordered_attempts = attempts.sort_values(
        ["target_ordinal", "attempt_id"]
    ).reset_index(drop=True)
    selected_attempt_count = int(ordered_ensembles["scheduled_attempts"].sum())
    ordered_attempts = ordered_attempts.iloc[:selected_attempt_count].copy()
    expected_ordinals = np.repeat(
        ordered_ensembles["target_ordinal"].to_numpy(dtype=np.uint32),
        ordered_ensembles["scheduled_attempts"].to_numpy(dtype=np.int64),
    )
    if not np.array_equal(
        ordered_attempts["target_ordinal"].to_numpy(dtype=np.uint32),
        expected_ordinals,
    ):
        raise RuntimeError(f"Attempt rows do not align with ensemble spans in {shard}")
    attempt_starts = np.concatenate(
        (
            np.array([0], dtype=np.int64),
            np.cumsum(
                ordered_ensembles["scheduled_attempts"].to_numpy(dtype=np.int64),
                dtype=np.int64,
            ),
        )
    )
    parts_directory = validation_root / "parts" / shard_key
    parts_directory.mkdir(parents=True, exist_ok=True)
    ordered_parts: list[Path] = []
    started = time.time()

    for batch_number, (batch_start, batch_stop) in enumerate(
        _checkpoint_ranges(ordered_ensembles, checkpoint_attempts), start=1
    ):
        first_ordinal = int(ordered_ensembles.iloc[batch_start]["target_ordinal"])
        last_ordinal = int(ordered_ensembles.iloc[batch_stop - 1]["target_ordinal"])
        expected_batch_rows = int(attempt_starts[batch_stop] - attempt_starts[batch_start])
        part_path = parts_directory / (
            f"targets_{first_ordinal:07d}_{last_ordinal:07d}.parquet"
        )
        ordered_parts.append(part_path)
        if _batch_part_is_complete(
            part_path,
            first_ordinal,
            last_ordinal,
            expected_batch_rows,
            profile_hash,
        ):
            print(
                json.dumps(
                    {
                        "state": "batch_already_complete",
                        "shard_index": shard_index,
                        "batch": batch_number,
                        "first_target_ordinal": first_ordinal,
                        "last_target_ordinal": last_ordinal,
                        "attempts": expected_batch_rows,
                    }
                ),
                flush=True,
            )
            continue

        batch_started = time.time()
        batch_results: list[pd.DataFrame] = []
        for row_number in range(batch_start, batch_stop):
            ensemble = ordered_ensembles.iloc[row_number]
            reference = topologies[row_number]
            ligand_id = str(ensemble["ligand_id"])
            target_ordinal = int(ensemble["target_ordinal"])
            target_attempts = ordered_attempts.iloc[
                int(attempt_starts[row_number]) : int(attempt_starts[row_number + 1])
            ]
            expected_attempts = int(ensemble["scheduled_attempts"])
            if len(target_attempts) != expected_attempts:
                raise RuntimeError(f"Attempt count mismatch for {ligand_id} in {shard}")
            expected_atoms = int(ensemble["expected_atom_count"])
            if reference.GetNumAtoms() != expected_atoms:
                raise RuntimeError(
                    f"Topology atom count mismatch for {ligand_id} in {shard}"
                )
            if set(target_attempts["ligand_id"].astype(str)) != {ligand_id}:
                raise RuntimeError(
                    f"Attempt ligand identity mismatch for {ligand_id} in {shard}"
                )
            if set(target_attempts["generator"].astype(str)) != {method}:
                raise RuntimeError(f"Attempt generator mismatch for {ligand_id} in {shard}")
            if set(target_attempts["expected_atom_count"].astype(int)) != {
                expected_atoms
            }:
                raise RuntimeError(
                    f"Attempt atom-count metadata mismatch for {ligand_id} in {shard}"
                )

            legacy_attempts = _legacy_attempt_array(target_attempts)
            smiles = (
                reference.GetProp("CANONICAL_ISOMERIC_SMILES")
                if reference.HasProp("CANONICAL_ISOMERIC_SMILES")
                else ""
            )
            row = {
                "topology_id": ligand_id,
                "generator_prompt_smiles": smiles,
                "coordinate_atom_count": expected_atoms,
                "total_atom_count": Chem.AddHs(reference).GetNumAtoms(),
                "heavy_atom_count": reference.GetNumHeavyAtoms(),
                "rotatable_bond_count": Lipinski.NumRotatableBonds(reference),
                "generation_budget": expected_attempts,
                "budget_policy_version": "canonical_production_manifest_v1",
            }
            target = {
                "target_ordinal": target_ordinal,
                "method_attempts": expected_attempts,
                "generation_tier": str(ensemble.get("batch_group", "")),
            }
            result = validate_target(
                row,
                target,
                legacy_attempts,
                coordinates,
                profile,
                max_workers=max_workers,
                chunk_size=chunk_size,
                reference=reference,
            )
            result["generation_failure_category"] = target_attempts[
                "failure_category"
            ].fillna("").astype(str).to_numpy()
            result["generation_failure_detail"] = target_attempts[
                "failure_detail"
            ].fillna("").astype(str).to_numpy()
            result.insert(0, "run_id", str(metadata["run_id"]))
            result.insert(1, "task_name", str(ensemble.get("batch_group", "production")))
            result.insert(2, "shard_id", shard.name)
            result.insert(3, "method", method)
            result.insert(4, "validation_profile", profile["profile_name"])
            result.insert(5, "validation_profile_sha256", profile_hash)
            batch_results.append(result)

        batch = pd.concat(batch_results, ignore_index=True)
        if len(batch) != expected_batch_rows:
            raise RuntimeError(f"Checkpoint row count mismatch in {shard}")
        atomic_parquet(batch, part_path)
        print(
            json.dumps(
                {
                    "state": "batch_complete",
                    "shard_index": shard_index,
                    "batch": batch_number,
                    "first_target_ordinal": first_ordinal,
                    "last_target_ordinal": last_ordinal,
                    "molecules": batch_stop - batch_start,
                    "attempts": len(batch),
                    "generation_succeeded": int(batch["generation_succeeded"].sum()),
                    "structural_valid": int(batch["structural_valid"].sum()),
                    "validator_error_rows": int(batch["validator_error"].ne("").sum()),
                    "seconds": round(time.time() - batch_started, 3),
                }
            ),
            flush=True,
        )

    if limit_targets is not None:
        print(
            json.dumps(
                {
                    "state": "limited_validation_complete",
                    "shard_index": shard_index,
                    "targets": selected_count,
                }
            ),
            flush=True,
        )
        return

    combined = pd.concat([pd.read_parquet(path) for path in ordered_parts], ignore_index=True)
    combined = combined.sort_values(["target_ordinal", "attempt_index"]).reset_index(drop=True)
    if len(combined) != int(metadata["n_attempts"]):
        raise RuntimeError(f"Validated row count mismatch in {shard}")
    atomic_parquet(combined, final_path)
    checks = ["generation_succeeded", *profile["primary_composite"], "structural_valid"]
    receipt = {
        "state": "complete",
        "run_id": str(metadata["run_id"]),
        "source_dataset_root": str(dataset_root),
        "source_shard": str(shard),
        "source_format": CANONICAL_FORMAT,
        "source_hashes": {
            "checksums_sha256": sha256_file(shard / "checksums.sha256"),
            "attempts_parquet_sha256": sha256_file(shard / "attempts.parquet"),
            "coordinates_uncompressed_sha256": metadata["coords_uncompressed_sha256"],
            "topologies_sdf_sha256": sha256_file(shard / "topologies.sdf"),
        },
        "shard_index": shard_index,
        "task_name": "production",
        "shard_id": shard.name,
        "method": method,
        "molecules": len(ordered_ensembles),
        "attempts": len(combined),
        "generation_succeeded": int(combined["generation_succeeded"].sum()),
        "structural_valid": int(combined["structural_valid"].sum()),
        "structural_invalid_or_indeterminate": int((~combined["structural_valid"]).sum()),
        "validator_error_rows": int(combined["validator_error"].ne("").sum()),
        "checks": _summarize_boolean(combined, checks),
        "validation_profile": profile["profile_name"],
        "validation_profile_sha256": profile_hash,
        "software": {
            "numpy": version("numpy"),
            "pandas": version("pandas"),
            "posebusters": version("posebusters"),
            "pyarrow": version("pyarrow"),
            "rdkit": version("rdkit"),
        },
        "max_workers": max_workers,
        "chunk_size": chunk_size,
        "elapsed_seconds": time.time() - started,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "result": str(final_path),
    }
    atomic_json(receipt_path, receipt)
    print(json.dumps(receipt, sort_keys=True), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--validation-root", required=True, type=Path)
    parser.add_argument("--method", required=True)
    parser.add_argument("--shard-index", required=True, type=int)
    parser.add_argument("--max-workers", type=int, default=1)
    parser.add_argument("--chunk-size", type=int, default=8)
    parser.add_argument("--checkpoint-attempts", type=int, default=50_000)
    parser.add_argument("--limit-targets", type=int)
    parser.add_argument("--profile", type=Path, default=CONFIG_PATH)
    args = parser.parse_args()
    if args.max_workers < 1 or args.chunk_size < 1 or args.checkpoint_attempts < 1:
        parser.error("worker and chunk settings must be positive")
    if args.limit_targets is not None and args.limit_targets < 1:
        parser.error("--limit-targets must be positive")
    validate_canonical_shard(
        dataset_root=args.dataset_root.resolve(),
        validation_root=args.validation_root.resolve(),
        method=args.method,
        shard_index=args.shard_index,
        max_workers=args.max_workers,
        chunk_size=args.chunk_size,
        checkpoint_attempts=args.checkpoint_attempts,
        limit_targets=args.limit_targets,
        profile_path=args.profile.resolve(),
    )


if __name__ == "__main__":
    main()
