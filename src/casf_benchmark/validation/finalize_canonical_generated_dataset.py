"""Publish validation/statistics sidecars for an existing canonical dataset."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
from typing import Any

import pandas as pd

from .canonical_generated_dataset import canonical_shards
from .finalize_generated_dataset import (
    _validation_ensembles,
    _verify_release_checksums,
    _write_directory_checksums,
)
from .generated_conformers import CONFIG_PATH, atomic_json, atomic_parquet, load_profile, profile_sha256
from .generated_conformer_statistics import (
    STATISTICS_CONFIG_PATH,
    load_statistics_config,
    statistics_config_sha256,
    write_statistics,
)
from .normalize_generated_dataset import sha256_file
from .summarize_generated_conformers import _per_molecule


def summarize_canonical_validation(
    dataset_root: Path,
    validation_root: Path,
    method: str,
    profile_path: Path = CONFIG_PATH,
) -> dict[str, Any]:
    profile = load_profile(profile_path)
    profile_hash = profile_sha256(profile)
    checks = list(profile["primary_composite"])
    aggregate_checks = ["generation_succeeded", *checks, "structural_valid"]
    receipts: list[dict[str, Any]] = []
    result_manifest: list[dict[str, Any]] = []
    molecule_frames: list[pd.DataFrame] = []

    for shard_index, source in enumerate(canonical_shards(dataset_root, method)):
        result_path = validation_root / "results" / f"{source.name}.parquet"
        receipt_path = validation_root / "receipts" / f"{source.name}.json"
        if not result_path.is_file() or not receipt_path.is_file():
            raise RuntimeError(f"Validation output is incomplete for {source}")
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if receipt.get("state") != "complete":
            raise RuntimeError(f"Incomplete validation receipt: {receipt_path}")
        if receipt.get("source_shard") != str(source):
            raise RuntimeError(f"Validation source mismatch: {receipt_path}")
        if receipt.get("validation_profile_sha256") != profile_hash:
            raise RuntimeError(f"Validation profile mismatch: {receipt_path}")
        if int(receipt.get("shard_index", -1)) != shard_index:
            raise RuntimeError(f"Validation shard index mismatch: {receipt_path}")
        frame = pd.read_parquet(result_path)
        if len(frame) != int(receipt["attempts"]):
            raise RuntimeError(f"Validation row count mismatch: {result_path}")
        molecule_frames.append(_per_molecule(frame, checks))
        receipts.append(receipt)
        result_manifest.append(
            {
                "source_shard": str(source),
                "result": str(result_path),
                "result_sha256": sha256_file(result_path),
                "attempts": len(frame),
                "molecules": int(frame["topology_id"].nunique()),
            }
        )

    per_molecule = pd.concat(molecule_frames, ignore_index=True)
    per_molecule = per_molecule.sort_values(
        ["shard_id", "target_ordinal"]
    ).reset_index(drop=True)
    per_molecule_path = validation_root / "summary" / "per_molecule.parquet"
    atomic_parquet(per_molecule, per_molecule_path)
    check_summary = {
        check: {
            state: sum(int(receipt["checks"][check][state]) for receipt in receipts)
            for state in ("pass", "fail", "missing")
        }
        for check in aggregate_checks
    }
    totals = {
        "source_shards": len(receipts),
        "molecules": len(per_molecule),
        "attempts": sum(int(receipt["attempts"]) for receipt in receipts),
        "generation_succeeded": sum(
            int(receipt["generation_succeeded"]) for receipt in receipts
        ),
        "structural_valid": sum(int(receipt["structural_valid"]) for receipt in receipts),
        "molecules_with_any_structural_valid": int(
            per_molecule["any_structural_valid"].sum()
        ),
        "validator_error_rows": sum(
            int(receipt["validator_error_rows"]) for receipt in receipts
        ),
    }
    totals["generation_success_rate"] = totals["generation_succeeded"] / totals["attempts"]
    totals["structural_valid_fraction_of_successful"] = (
        totals["structural_valid"] / totals["generation_succeeded"]
    )
    totals["molecule_any_valid_rate"] = (
        totals["molecules_with_any_structural_valid"] / totals["molecules"]
    )
    summary = {
        "state": "complete",
        "run_id": str(per_molecule["run_id"].iloc[0]),
        "method": method,
        "source_dataset_root": str(dataset_root),
        "validation_profile": profile["profile_name"],
        "validation_profile_sha256": profile_hash,
        "totals": totals,
        "checks": check_summary,
        "result_manifest": result_manifest,
        "per_molecule": str(per_molecule_path),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    atomic_json(validation_root / "summary" / "summary.json", summary)
    return summary


def _source_manifest(dataset_root: Path, method: str) -> pd.DataFrame:
    """Read a transfer manifest or derive one from sealed final-run receipts."""

    manifest_path = dataset_root / "transfer_manifest.parquet"
    if manifest_path.is_file():
        manifest = pd.read_parquet(manifest_path)
        manifest = manifest.loc[manifest["method"].eq(method)].copy()
        return manifest.sort_values("shard_id").reset_index(drop=True)

    rows: list[dict[str, Any]] = []
    for shard in canonical_shards(dataset_root, method):
        metadata = json.loads((shard / "shard.json").read_text(encoding="utf-8"))
        rows.append(
            {
                "run_id": str(metadata["run_id"]),
                "shard_id": shard.name,
                "method": method,
                "attempts": int(metadata["attempts"]),
                "successes": int(metadata["successes"]),
                "failures": int(metadata["failures"]),
                "ligands": int(metadata["ligands"]),
                "coordinate_atom_rows": int(metadata["coordinate_atom_rows"]),
                "job_id": int(metadata["job_id"]),
                "worker_rank": int(metadata["worker_rank"]),
                "source_checksums_sha256": sha256_file(shard / "checksums.sha256"),
                "source_shard_receipt_sha256": sha256_file(shard / "shard.json"),
                "source_bytes": sum(
                    path.stat().st_size for path in shard.rglob("*") if path.is_file()
                ),
                "verification_status": "sealed_and_checksum_verified",
            }
        )
    return pd.DataFrame(rows).sort_values("shard_id").reset_index(drop=True)


def finalize_canonical_release(
    dataset_root: Path,
    validation_root: Path,
    staging_root: Path,
    release_root: Path,
    method: str,
    profile_path: Path = CONFIG_PATH,
    statistics_config_path: Path = STATISTICS_CONFIG_PATH,
) -> dict[str, Any]:
    """Create a reference release; generation data remain in their original shards."""

    if release_root.is_dir() and (release_root / "COMPLETE").is_file():
        _verify_release_checksums(release_root)
        result = json.loads((release_root / "dataset.json").read_text(encoding="utf-8"))
        print(json.dumps({"state": "already_complete", **result}, sort_keys=True))
        return result
    if release_root.exists():
        raise RuntimeError(f"Refusing to overwrite incomplete release: {release_root}")
    staging_root.mkdir(parents=True, exist_ok=True)

    profile = load_profile(profile_path)
    validation_hash = profile_sha256(profile)
    statistics_config = load_statistics_config(statistics_config_path)
    stats_hash = statistics_config_sha256(statistics_config)
    summary = summarize_canonical_validation(
        dataset_root, validation_root, method, profile_path
    )

    source_manifest = _source_manifest(dataset_root, method)
    sidecar_root = (
        staging_root
        / "validation"
        / f"{profile['profile_name']}-{validation_hash}"
        / "shards"
    )
    validation_paths: list[str] = []
    validation_hashes: list[str] = []
    source_paths: list[str] = []
    for source in canonical_shards(dataset_root, method):
        result_path = validation_root / "results" / f"{source.name}.parquet"
        receipt_path = validation_root / "receipts" / f"{source.name}.json"
        destination = sidecar_root / source.name
        destination.mkdir(parents=True, exist_ok=True)
        conformers = pd.read_parquet(result_path).rename(
            columns={
                "method": "generator",
                "topology_id": "ligand_id",
                "attempt_index": "attempt_id",
            }
        )
        conformers["source_shard_id"] = source.name
        conformers = conformers.sort_values(["target_ordinal", "attempt_id"])
        conformer_path = destination / "conformers.parquet"
        ensemble_path = destination / "ensembles.parquet"
        conformers.to_parquet(conformer_path, index=False, compression="zstd")
        _validation_ensembles(conformers).to_parquet(
            ensemble_path, index=False, compression="zstd"
        )
        shutil.copy2(receipt_path, destination / "receipt.json")
        _write_directory_checksums(destination)
        relative = str(conformer_path.relative_to(staging_root))
        validation_paths.append(relative)
        validation_hashes.append(sha256_file(conformer_path))
        source_paths.append(str(source))

    source_manifest["source_path"] = source_paths
    source_manifest["validation_conformers"] = validation_paths
    source_manifest["validation_conformers_sha256"] = validation_hashes
    manifest_path = staging_root / "source_manifest.parquet"
    source_manifest.to_parquet(manifest_path, index=False, compression="zstd")
    write_statistics(
        validation_root, staging_root, profile_path, statistics_config_path
    )
    dataset = {
        "state": "complete",
        "schema_version": 1,
        "storage_format": "parquet_zarr_v1",
        "source_data_copied_or_reformatted": False,
        "source_dataset_root": str(dataset_root),
        "method": method,
        "source_shards": len(source_manifest),
        "molecules": int(summary["totals"]["molecules"]),
        "attempts": int(source_manifest["attempts"].sum()),
        "successes": int(source_manifest["successes"].sum()),
        "failures": int(source_manifest["failures"].sum()),
        "validation_profile": profile["profile_name"],
        "validation_profile_sha256": validation_hash,
        "statistics_profile": statistics_config["profile_name"],
        "statistics_config_sha256": stats_hash,
        "source_manifest": "source_manifest.parquet",
        "source_manifest_sha256": sha256_file(manifest_path),
        "published_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    migration_path = validation_root / "descriptor_migration.json"
    if migration_path.is_file():
        migration = json.loads(migration_path.read_text(encoding="utf-8"))
        dataset["descriptor_schema"] = migration["descriptor_schema"]
        dataset["descriptor_metadata_only_migration"] = True
        dataset["descriptor_migration_receipt"] = str(migration_path)
        dataset["structural_results_recomputed_for_descriptor_migration"] = False
    atomic_json(staging_root / "dataset.json", dataset)
    (staging_root / "COMPLETE").write_text("complete\n", encoding="utf-8")
    _write_directory_checksums(staging_root)
    _verify_release_checksums(staging_root)
    os.replace(staging_root, release_root)
    _verify_release_checksums(release_root)
    print(json.dumps(dataset, sort_keys=True), flush=True)
    return dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--validation-root", required=True, type=Path)
    parser.add_argument("--staging-root", required=True, type=Path)
    parser.add_argument("--release-root", required=True, type=Path)
    parser.add_argument("--method", required=True)
    parser.add_argument("--profile", type=Path, default=CONFIG_PATH)
    parser.add_argument("--statistics-config", type=Path, default=STATISTICS_CONFIG_PATH)
    args = parser.parse_args()
    finalize_canonical_release(
        args.dataset_root.resolve(),
        args.validation_root.resolve(),
        args.staging_root.resolve(),
        args.release_root.resolve(),
        args.method,
        args.profile.resolve(),
        args.statistics_config.resolve(),
    )


if __name__ == "__main__":
    main()
