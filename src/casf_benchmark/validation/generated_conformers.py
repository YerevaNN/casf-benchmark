"""Restartable structural validation for binary conformer-generation shards.

The generator produces coordinates for a fixed molecular topology.  This module
therefore treats the isomeric input SMILES as a coordinate-free identity
reference and asks whether each generated coordinate set realizes that topology
and its specified stereochemistry with plausible local geometry.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime, timezone
import gzip
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import time
from typing import Any, Iterable
import zlib

import numpy as np
import pandas as pd
import yaml


SUCCESS_STATUS = 0
CONFIG_PATH = (
    Path(__file__).resolve().parents[1]
    / "config"
    / "generated_conformer_validation_v1.yaml"
)


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def normalized_column(value: str) -> str:
    return value.lower().replace(" ", "_")


def load_profile(path: Path = CONFIG_PATH) -> dict[str, Any]:
    profile = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(profile, dict) or "posebusters" not in profile:
        raise ValueError(f"Invalid generated-conformer validation profile: {path}")
    expected = expected_check_columns(profile["posebusters"])
    primary = list(profile.get("primary_composite", []))
    if primary != ["coordinate_finite", *expected]:
        raise ValueError(
            "primary_composite must contain coordinate_finite followed by every "
            "PoseBusters binary check in configured order"
        )
    return profile


def canonical_profile_bytes(profile: dict[str, Any]) -> bytes:
    return json.dumps(profile, sort_keys=True, separators=(",", ":")).encode()


def profile_sha256(profile: dict[str, Any]) -> str:
    return sha256_bytes(canonical_profile_bytes(profile))


def expected_check_columns(config: dict[str, Any]) -> list[str]:
    columns: list[str] = []
    for module in config["modules"]:
        renamed = module.get("rename_outputs", {})
        suffix = module.get("rename_suffix", "")
        for output in module.get("chosen_binary_test_output", []):
            columns.append(normalized_column(renamed.get(output, output + suffix)))
    if len(columns) != len(set(columns)):
        raise ValueError(f"PoseBusters check names are not unique: {columns}")
    return columns


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def atomic_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_parquet(temporary, index=False, compression="zstd")
    temporary.replace(path)


def read_input_rows(run_root: Path, task_name: str) -> list[dict[str, str]]:
    path = run_root / "inputs" / f"{task_name}.csv.gz"
    with gzip.open(path, "rt") as handle:
        return list(csv.DictReader(handle))


def read_and_verify_shard(shard: Path) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    metadata = json.loads((shard / "shard.json").read_text(encoding="utf-8"))
    if metadata.get("format") != "binary_v1":
        raise ValueError(f"Unsupported shard format in {shard}: {metadata.get('format')}")

    attempt_path = shard / "attempts.npy"
    coordinate_path = shard / "coords.f32.zlib"
    stored_coordinates = coordinate_path.read_bytes()
    raw_coordinates = zlib.decompress(stored_coordinates)
    attempts = np.load(attempt_path, allow_pickle=False)

    observed_hashes = {
        "attempts_sha256": sha256_bytes(np.asarray(attempts).tobytes()),
        "coords_stored_sha256": sha256_bytes(stored_coordinates),
        "coords_uncompressed_sha256": sha256_bytes(raw_coordinates),
    }
    for key, observed in observed_hashes.items():
        if observed != metadata.get(key):
            raise RuntimeError(
                f"Checksum mismatch for {shard}/{key}: {observed} != {metadata.get(key)}"
            )

    coordinates = np.frombuffer(raw_coordinates, dtype="<f4")
    if coordinates.size % 3:
        raise RuntimeError(f"Coordinate payload is not XYZ-aligned: {shard}")
    coordinates = coordinates.reshape(-1, 3)
    if len(attempts) != int(metadata["n_attempts"]):
        raise RuntimeError(f"Attempt-count mismatch in {shard}")
    if len(coordinates) != int(metadata["n_coord_atoms"]):
        raise RuntimeError(f"Coordinate-count mismatch in {shard}")
    if int(np.count_nonzero(attempts["status"] == SUCCESS_STATUS)) != int(
        metadata["n_success"]
    ):
        raise RuntimeError(f"Successful-attempt count mismatch in {shard}")
    return metadata, attempts, coordinates


def molecule_with_coordinates(base: Any, coordinates: np.ndarray) -> Any:
    from rdkit import Chem

    if coordinates.shape != (base.GetNumAtoms(), 3):
        raise ValueError(
            f"Coordinate shape {coordinates.shape} does not match "
            f"({base.GetNumAtoms()}, 3)"
        )
    conformer = Chem.Conformer(base.GetNumAtoms())
    for atom_index, (x, y, z) in enumerate(coordinates):
        conformer.SetAtomPosition(atom_index, (float(x), float(y), float(z)))
    molecule = Chem.Mol(base)
    molecule.RemoveAllConformers()
    molecule.AddConformer(conformer, assignId=True)
    return molecule


def _empty_check_frame(row_ids: Iterable[int], checks: list[str], error: str) -> pd.DataFrame:
    ids = list(row_ids)
    frame = pd.DataFrame({"_row_id": ids})
    for name in checks:
        frame[name] = pd.Series([pd.NA] * len(ids), dtype="boolean")
    frame["validator_error"] = error
    return frame


def _run_posebusters_chunk(
    row_ids: list[int],
    molecules: list[Any],
    reference: Any,
    config: dict[str, Any],
) -> pd.DataFrame:
    from posebusters import PoseBusters

    checks = expected_check_columns(config)
    runner = PoseBusters(
        config=config,
        max_workers=0,
    )
    frame = runner.bust(molecules, reference, None, full_report=False).reset_index(drop=True)
    missing = set(checks) - set(frame.columns)
    if missing:
        raise RuntimeError(f"PoseBusters omitted expected checks: {sorted(missing)}")
    if len(frame) != len(molecules):
        raise RuntimeError(
            f"PoseBusters returned {len(frame)} rows for {len(molecules)} inputs"
        )

    frame.insert(0, "_row_id", row_ids)
    frame = frame[["_row_id", *checks]]
    for name in checks:
        frame[name] = frame[name].map(
            lambda value: pd.NA if pd.isna(value) else bool(value)
        ).astype("boolean")
    frame["validator_error"] = ""
    return frame


def _run_posebusters_once(
    molecules: list[Any],
    reference: Any,
    config: dict[str, Any],
    max_workers: int,
    chunk_size: int,
) -> pd.DataFrame:
    """Parallelize explicit chunks while retaining stable input row identifiers.

    PoseBusters' own pose-level process pool returns chunks in completion order
    and resets position indices within every chunk. RDKit's default molecule
    pickling also drops ``_Name`` properties, so those indices cannot safely be
    reconstructed. Keeping the row identifiers outside each molecule avoids that
    ambiguity.
    """

    if max_workers <= 1 or len(molecules) <= chunk_size:
        return _run_posebusters_chunk(
            list(range(len(molecules))),
            molecules,
            reference,
            config,
        )

    chunks = [
        (
            list(range(start, min(start + chunk_size, len(molecules)))),
            molecules[start : start + chunk_size],
        )
        for start in range(0, len(molecules), chunk_size)
    ]
    with ProcessPoolExecutor(max_workers=min(max_workers, len(chunks))) as executor:
        futures = [
            executor.submit(
                _run_posebusters_chunk,
                row_ids,
                records,
                reference,
                config,
            )
            for row_ids, records in chunks
        ]
        frames = [future.result() for future in futures]
    return pd.concat(frames, ignore_index=True).sort_values("_row_id").reset_index(drop=True)


def run_posebusters_records(
    molecules: list[Any],
    reference: Any,
    config: dict[str, Any],
    max_workers: int = 1,
    chunk_size: int = 8,
) -> pd.DataFrame:
    """Validate records while isolating a failing record without losing its peers."""

    checks = expected_check_columns(config)
    if not molecules:
        return _empty_check_frame([], checks, "")
    try:
        return _run_posebusters_once(
            molecules,
            reference,
            config,
            max_workers=max_workers,
            chunk_size=chunk_size,
        )
    except Exception as exception:  # noqa: BLE001 - isolate bad external records.
        if len(molecules) == 1:
            error = f"{type(exception).__name__}: {exception}"
            return _empty_check_frame([0], checks, error)

    midpoint = len(molecules) // 2
    left = run_posebusters_records(
        molecules[:midpoint],
        reference,
        config,
        max_workers=max_workers,
        chunk_size=chunk_size,
    )
    right = run_posebusters_records(
        molecules[midpoint:],
        reference,
        config,
        max_workers=max_workers,
        chunk_size=chunk_size,
    )
    right["_row_id"] += midpoint
    return pd.concat([left, right], ignore_index=True).sort_values("_row_id").reset_index(drop=True)


def _specified_stereo_counts(molecule: Any) -> tuple[int, int]:
    from rdkit import Chem

    # Counting the explicit tetrahedral tags is sufficient here: this is a
    # descriptive topology field, not the stereochemistry validation itself.
    # ``FindMolChiralCenters`` runs the full CIP labeller and can raise
    # ``Max Iterations Exceeded`` for large, highly symmetric molecules, which
    # must not abort validation of an otherwise readable generation shard.
    specified_tetrahedral_tags = {
        Chem.ChiralType.CHI_TETRAHEDRAL_CW,
        Chem.ChiralType.CHI_TETRAHEDRAL_CCW,
    }
    tetrahedral = sum(
        atom.GetChiralTag() in specified_tetrahedral_tags
        for atom in molecule.GetAtoms()
    )
    specified_bond_stereo = {
        Chem.BondStereo.STEREOCIS,
        Chem.BondStereo.STEREOTRANS,
        Chem.BondStereo.STEREOE,
        Chem.BondStereo.STEREOZ,
    }
    double_bonds = sum(
        bond.GetBondType() == Chem.BondType.DOUBLE
        and bond.GetStereo() in specified_bond_stereo
        for bond in molecule.GetBonds()
    )
    return tetrahedral, double_bonds


def validate_target(
    row: dict[str, str],
    target: dict[str, Any],
    attempts: np.ndarray,
    coordinates: np.ndarray,
    profile: dict[str, Any],
    max_workers: int,
    chunk_size: int,
    reference: Any | None = None,
) -> pd.DataFrame:
    from rdkit import Chem

    topology_id = row["topology_id"]
    target_ordinal = int(target["target_ordinal"])
    target_attempts = np.sort(
        attempts[attempts["target_ordinal"] == target_ordinal],
        order="attempt_index",
    )
    expected_attempts = int(target.get("method_attempts", len(target_attempts)))
    if len(target_attempts) != expected_attempts:
        raise RuntimeError(
            f"Attempt count for {topology_id}: {len(target_attempts)} != {expected_attempts}"
        )

    topology = (
        Chem.MolFromSmiles(row["generator_prompt_smiles"])
        if reference is None
        else Chem.Mol(reference)
    )
    if topology is None:
        raise RuntimeError(f"RDKit could not construct topology {topology_id}")
    topology.RemoveAllConformers()
    tetrahedral_centers, stereo_double_bonds = _specified_stereo_counts(topology)
    reference = Chem.AddHs(topology) if reference is None else Chem.Mol(topology)
    expected_atoms = int(
        row.get("coordinate_atom_count", row.get("total_atom_count", reference.GetNumAtoms()))
    )
    if reference.GetNumAtoms() != expected_atoms:
        raise RuntimeError(
            f"Explicit-H atom count for {topology_id}: "
            f"{reference.GetNumAtoms()} != {expected_atoms}"
        )
    if reference.GetNumConformers() != 0:
        raise AssertionError("The stereochemical identity reference must be coordinate-free")

    checks = expected_check_columns(profile["posebusters"])
    base = pd.DataFrame(
        {
            "attempt_index": target_attempts["attempt_index"].astype(np.uint32),
            "seed": target_attempts["seed"].astype(np.uint64),
            "generation_status": target_attempts["status"].astype(np.uint8),
            "generation_detail": target_attempts["detail"].astype(np.uint16),
        }
    )
    base["generation_succeeded"] = base["generation_status"].eq(SUCCESS_STATUS)
    base["coordinate_finite"] = pd.Series(pd.NA, index=base.index, dtype="boolean")
    base["coordinate_radius_of_gyration"] = np.nan
    base["coordinate_max_abs"] = np.nan
    for name in checks:
        base[name] = pd.Series(pd.NA, index=base.index, dtype="boolean")
    base["validator_error"] = ""

    valid_rows: list[int] = []
    molecules: list[Any] = []
    for output_row, attempt in enumerate(target_attempts):
        if int(attempt["status"]) != SUCCESS_STATUS:
            continue
        offset = int(attempt["coord_offset"])
        atom_count = int(attempt["coord_atoms"])
        xyz = coordinates[offset : offset + atom_count]
        if xyz.shape != (expected_atoms, 3):
            base.at[output_row, "coordinate_finite"] = False
            base.at[output_row, "validator_error"] = (
                f"coordinate shape {xyz.shape} != ({expected_atoms}, 3)"
            )
            continue
        finite = bool(np.isfinite(xyz).all())
        base.at[output_row, "coordinate_finite"] = finite
        if not finite:
            base.at[output_row, "validator_error"] = "non-finite coordinates"
            continue
        centered = xyz.astype(np.float64) - xyz.mean(axis=0, dtype=np.float64)
        base.at[output_row, "coordinate_radius_of_gyration"] = float(
            np.sqrt(np.square(centered).sum(axis=1).mean())
        )
        base.at[output_row, "coordinate_max_abs"] = float(np.abs(xyz).max())
        valid_rows.append(output_row)
        molecules.append(molecule_with_coordinates(reference, xyz))

    checked = run_posebusters_records(
        molecules,
        reference,
        profile["posebusters"],
        max_workers=max_workers,
        chunk_size=chunk_size,
    )
    for checked_row, output_row in enumerate(valid_rows):
        for name in checks:
            base.at[output_row, name] = checked.at[checked_row, name]
        base.at[output_row, "validator_error"] = checked.at[checked_row, "validator_error"]

    primary = list(profile["primary_composite"])
    base["structural_validity_complete"] = base[primary].notna().all(axis=1)
    base["structural_valid"] = (
        base["generation_succeeded"]
        & base["structural_validity_complete"]
        & base[primary].fillna(False).astype(bool).all(axis=1)
    )
    base.insert(0, "topology_id", topology_id)
    base.insert(1, "target_ordinal", target_ordinal)
    base["coordinate_atom_count"] = expected_atoms
    base["total_atom_count"] = int(row.get("total_atom_count", expected_atoms))
    base["heavy_atom_count"] = int(row.get("heavy_atom_count", topology.GetNumHeavyAtoms()))
    base["rotatable_bond_count"] = int(row.get("rotatable_bond_count", -1))
    base["requested_method_attempts"] = expected_attempts
    base["source_generation_budget"] = int(
        row.get("generation_budget", expected_attempts)
    )
    base["generation_tier"] = str(
        target.get("generation_tier") or row.get("generation_tier", "")
    )
    base["budget_policy_version"] = row.get("budget_policy_version", "")
    base["specified_tetrahedral_centers"] = tetrahedral_centers
    base["specified_stereo_double_bonds"] = stereo_double_bonds
    return base


def part_is_complete(
    path: Path,
    topology_id: str,
    expected_rows: int,
    expected_profile_sha256: str,
) -> bool:
    if not path.is_file():
        return False
    try:
        frame = pd.read_parquet(
            path,
            columns=["topology_id", "attempt_index", "validation_profile_sha256"],
        )
    except Exception:
        return False
    return (
        len(frame) == expected_rows
        and frame["topology_id"].nunique() == 1
        and frame["topology_id"].iloc[0] == topology_id
        and frame["attempt_index"].nunique() == expected_rows
        and frame["validation_profile_sha256"].nunique() == 1
        and frame["validation_profile_sha256"].iloc[0] == expected_profile_sha256
    )


def _summarize_boolean(frame: pd.DataFrame, columns: list[str]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for name in columns:
        values = frame[name]
        summary[name] = {
            "pass": int(values.eq(True).sum()),  # noqa: E712
            "fail": int(values.eq(False).sum()),  # noqa: E712
            "missing": int(values.isna().sum()),
        }
    return summary


def validate_shard(
    run_root: Path,
    validation_root: Path,
    shard_index: int,
    max_workers: int,
    chunk_size: int,
    limit_targets: int | None = None,
    profile_path: Path = CONFIG_PATH,
) -> None:
    profile = load_profile(profile_path)
    profile_hash = profile_sha256(profile)
    shards = sorted(path for path in run_root.glob("outputs/*/shard-*") if path.is_dir())
    if not 0 <= shard_index < len(shards):
        raise ValueError(f"Shard index {shard_index} is outside 0..{len(shards) - 1}")
    shard = shards[shard_index]
    task_name = shard.parent.name
    shard_name = shard.name
    shard_key = f"{task_name}__{shard_name}"
    final_path = validation_root / "results" / f"{shard_key}.parquet"
    receipt_path = validation_root / "receipts" / f"{shard_key}.json"
    if limit_targets is None and final_path.is_file() and receipt_path.is_file():
        try:
            existing_receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            existing_receipt = {}
        if (
            existing_receipt.get("state") == "complete"
            and existing_receipt.get("validation_profile_sha256") == profile_hash
            and existing_receipt.get("source_shard") == str(shard)
        ):
            print(
                json.dumps({"state": "already_complete", "shard": str(shard)}),
                flush=True,
            )
            return

    metadata, attempts, coordinates = read_and_verify_shard(shard)
    start = int(shard_name.split("-")[-1])
    all_rows = read_input_rows(run_root, task_name)
    rows = all_rows[start : start + len(metadata["targets"])]
    if len(rows) != len(metadata["targets"]):
        raise RuntimeError(f"Input rows do not cover metadata targets for {shard}")
    for row, target in zip(rows, metadata["targets"]):
        if row["topology_id"] != target["topology_id"]:
            raise RuntimeError(f"Topology ordering mismatch in {shard}")

    selected = list(zip(rows, metadata["targets"]))
    if limit_targets is not None:
        selected = selected[:limit_targets]
    parts_directory = validation_root / "parts" / shard_key
    parts_directory.mkdir(parents=True, exist_ok=True)
    ordered_parts: list[Path] = []
    started = time.time()

    for row_number, (row, target) in enumerate(selected, start=1):
        topology_id = row["topology_id"]
        target_ordinal = int(target["target_ordinal"])
        expected_attempts = int(target.get("method_attempts", 0))
        part_path = parts_directory / f"{target_ordinal:07d}.parquet"
        ordered_parts.append(part_path)
        if part_is_complete(part_path, topology_id, expected_attempts, profile_hash):
            print(
                json.dumps(
                    {
                        "state": "molecule_already_complete",
                        "shard_index": shard_index,
                        "molecule": row_number,
                        "molecules": len(selected),
                        "topology_id": topology_id,
                    }
                ),
                flush=True,
            )
            continue

        molecule_started = time.time()
        result = validate_target(
            row,
            target,
            attempts,
            coordinates,
            profile,
            max_workers=max_workers,
            chunk_size=chunk_size,
        )
        result.insert(0, "run_id", run_root.name)
        result.insert(1, "task_name", task_name)
        result.insert(2, "shard_id", shard_name)
        result.insert(3, "method", str(metadata["method"]))
        result.insert(4, "validation_profile", profile["profile_name"])
        result.insert(5, "validation_profile_sha256", profile_hash)
        atomic_parquet(result, part_path)
        print(
            json.dumps(
                {
                    "state": "molecule_complete",
                    "shard_index": shard_index,
                    "molecule": row_number,
                    "molecules": len(selected),
                    "topology_id": topology_id,
                    "attempts": len(result),
                    "generation_succeeded": int(result["generation_succeeded"].sum()),
                    "structural_valid": int(result["structural_valid"].sum()),
                    "validator_error_rows": int(result["validator_error"].ne("").sum()),
                    "seconds": round(time.time() - molecule_started, 3),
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
                    "targets": len(selected),
                }
            ),
            flush=True,
        )
        return

    combined = pd.concat([pd.read_parquet(path) for path in ordered_parts], ignore_index=True)
    combined = combined.sort_values(["target_ordinal", "attempt_index"]).reset_index(drop=True)
    if len(combined) != int(metadata["n_attempts"]):
        raise RuntimeError(
            f"Validated row count for {shard}: {len(combined)} != {metadata['n_attempts']}"
        )
    atomic_parquet(combined, final_path)
    checks = ["generation_succeeded", *profile["primary_composite"], "structural_valid"]
    receipt = {
        "state": "complete",
        "run_id": run_root.name,
        "source_shard": str(shard),
        "source_hashes": {
            key: metadata[key]
            for key in (
                "attempts_sha256",
                "coords_stored_sha256",
                "coords_uncompressed_sha256",
            )
        },
        "shard_index": shard_index,
        "task_name": task_name,
        "shard_id": shard_name,
        "method": metadata["method"],
        "molecules": len(rows),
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
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--validation-root", required=True, type=Path)
    parser.add_argument("--shard-index", required=True, type=int)
    parser.add_argument("--max-workers", type=int, default=1)
    parser.add_argument("--chunk-size", type=int, default=8)
    parser.add_argument("--limit-targets", type=int)
    parser.add_argument("--profile", type=Path, default=CONFIG_PATH)
    args = parser.parse_args()
    if args.max_workers < 1:
        parser.error("--max-workers must be positive")
    if args.chunk_size < 1:
        parser.error("--chunk-size must be positive")
    if args.limit_targets is not None and args.limit_targets < 1:
        parser.error("--limit-targets must be positive")
    validate_shard(
        run_root=args.run_root.resolve(),
        validation_root=args.validation_root.resolve(),
        shard_index=args.shard_index,
        max_workers=args.max_workers,
        chunk_size=args.chunk_size,
        limit_targets=args.limit_targets,
        profile_path=args.profile.resolve(),
    )


if __name__ == "__main__":
    main()

