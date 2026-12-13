"""Attach validation, build release manifests and publish a normalized dataset."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
from typing import Any

import pandas as pd

from .generated_conformers import CONFIG_PATH, atomic_json, load_profile, profile_sha256
from .generated_conformer_statistics import (
    STATISTICS_CONFIG_PATH,
    statistics_config_sha256,
    load_statistics_config,
    write_statistics,
)
from .normalize_generated_dataset import (
    sha256_file,
    source_shard_key,
    source_shards,
    verify_checksums,
)
from .summarize_generated_conformers import summarize_validation


def _tree_sha256(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        relative = str(path.relative_to(root)).encode()
        digest.update(len(relative).to_bytes(8, "little"))
        digest.update(relative)
        digest.update(bytes.fromhex(sha256_file(path)))
    return digest.hexdigest()


def _tree_bytes(root: Path) -> int:
    return sum(path.stat().st_size for path in root.rglob("*") if path.is_file())


def _write_directory_checksums(root: Path) -> None:
    files = sorted(
        path for path in root.rglob("*")
        if path.is_file() and path.name != "checksums.sha256"
    )
    (root / "checksums.sha256").write_text(
        "\n".join(
            f"{sha256_file(path)}  {path.relative_to(root)}" for path in files
        )
        + "\n",
        encoding="utf-8",
    )


def _validation_ensembles(frame: pd.DataFrame) -> pd.DataFrame:
    identity = [
        "run_id",
        "generator",
        "ligand_id",
        "target_ordinal",
        "total_atom_count",
        "heavy_atom_count",
        "rotatable_bond_count",
        "requested_method_attempts",
        "source_generation_budget",
        "budget_policy_version",
        "specified_tetrahedral_centers",
        "specified_stereo_double_bonds",
    ]
    if "generation_tier" in frame:
        identity.append("generation_tier")
    if "coordinate_atom_count" in frame:
        identity.insert(identity.index("total_atom_count"), "coordinate_atom_count")
    rows: list[dict[str, Any]] = []
    for _, group in frame.groupby("ligand_id", sort=True, observed=True):
        row = {column: group[column].iloc[0] for column in identity}
        succeeded = int(group["generation_succeeded"].sum())
        valid = int(group["structural_valid"].sum())
        row.update(
            requested_attempts=len(group),
            successful_generations=succeeded,
            failed_generations=len(group) - succeeded,
            structurally_valid_conformers=valid,
            structurally_invalid_or_indeterminate=len(group) - valid,
            validator_error_rows=int(group["validator_error"].ne("").sum()),
            conditional_structural_validity=(valid / succeeded if succeeded else None),
            end_to_end_valid_yield=(valid / len(group) if len(group) else None),
            any_structural_valid=bool(valid),
        )
        rows.append(row)
    return pd.DataFrame(rows)


def _attach_validation(
    *,
    source_shard: Path,
    normalized_shard: Path,
    validation_root: Path,
    profile: dict[str, Any],
    profile_hash: str,
) -> Path:
    key = source_shard_key(source_shard)
    source_result = validation_root / "results" / f"{key}.parquet"
    source_receipt = validation_root / "receipts" / f"{key}.json"
    if not source_result.is_file() or not source_receipt.is_file():
        raise RuntimeError(f"Validation output is incomplete for {source_shard}")
    receipt = json.loads(source_receipt.read_text(encoding="utf-8"))
    if receipt.get("state") != "complete":
        raise RuntimeError(f"Validation receipt is incomplete: {source_receipt}")
    if receipt.get("validation_profile_sha256") != profile_hash:
        raise RuntimeError(f"Validation profile mismatch: {source_receipt}")
    if receipt.get("source_shard") != str(source_shard):
        raise RuntimeError(f"Validation source mismatch: {source_receipt}")

    name = f"{profile['profile_name']}-{profile_hash}"
    destination = normalized_shard / "validation" / name
    if destination.is_dir():
        _verify_sidecar_checksums(destination)
        return destination
    partial = destination.with_name(destination.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)
    frame = pd.read_parquet(source_result).rename(
        columns={
            "method": "generator",
            "topology_id": "ligand_id",
            "attempt_index": "attempt_id",
        }
    )
    frame["source_shard_id"] = frame["shard_id"]
    frame["shard_id"] = normalized_shard.name
    key_columns = ["run_id", "shard_id", "ligand_id", "attempt_id"]
    if frame.duplicated(key_columns).any():
        raise RuntimeError(f"Duplicate validation keys in {source_result}")
    if len(frame) != int(receipt["attempts"]):
        raise RuntimeError(f"Validation row count mismatch in {source_result}")
    frame = frame.sort_values(["target_ordinal", "attempt_id"]).reset_index(drop=True)
    conformer_path = partial / "conformers.parquet"
    ensemble_path = partial / "ensembles.parquet"
    frame.to_parquet(conformer_path, index=False, compression="zstd")
    ensembles = _validation_ensembles(frame)
    ensembles.to_parquet(ensemble_path, index=False, compression="zstd")
    sidecar_receipt = {
        **receipt,
        "source_validation_result": str(source_result),
        "source_validation_result_sha256": sha256_file(source_result),
        "normalized_shard_id": normalized_shard.name,
        "conformers": "conformers.parquet",
        "conformers_sha256": sha256_file(conformer_path),
        "ensembles": "ensembles.parquet",
        "ensembles_sha256": sha256_file(ensemble_path),
        "attached_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    atomic_json(partial / "receipt.json", sidecar_receipt)
    _write_directory_checksums(partial)
    _verify_sidecar_checksums(partial)
    destination.parent.mkdir(parents=True, exist_ok=True)
    os.replace(partial, destination)
    return destination


def _verify_sidecar_checksums(root: Path) -> None:
    for line in (root / "checksums.sha256").read_text(encoding="utf-8").splitlines():
        expected, relative = line.split("  ", maxsplit=1)
        if sha256_file(root / relative) != expected:
            raise RuntimeError(f"Validation sidecar checksum mismatch: {root / relative}")


def _verify_release_checksums(root: Path) -> None:
    for line in (root / "checksums.sha256").read_text(encoding="utf-8").splitlines():
        expected, relative = line.split("  ", maxsplit=1)
        if sha256_file(root / relative) != expected:
            raise RuntimeError(f"Release checksum mismatch: {root / relative}")


def finalize_release(
    run_root: Path,
    validation_root: Path,
    staging_root: Path,
    release_root: Path,
    profile_path: Path = CONFIG_PATH,
    statistics_config_path: Path = STATISTICS_CONFIG_PATH,
) -> dict[str, Any]:
    if release_root.is_dir() and (release_root / "COMPLETE").is_file():
        _verify_release_checksums(release_root)
        result = json.loads((release_root / "dataset.json").read_text(encoding="utf-8"))
        print(json.dumps({"state": "already_complete", **result}, sort_keys=True))
        return result
    if release_root.exists():
        raise RuntimeError(f"Refusing to overwrite incomplete release: {release_root}")
    if not staging_root.is_dir():
        raise RuntimeError(f"Normalization staging root does not exist: {staging_root}")

    profile = load_profile(profile_path)
    validation_hash = profile_sha256(profile)
    statistics_config = load_statistics_config(statistics_config_path)
    stats_hash = statistics_config_sha256(statistics_config)
    shards = source_shards(run_root)
    manifest_rows: list[dict[str, Any]] = []
    normalized_ids: set[str] = set()
    for index, source in enumerate(shards):
        key = source_shard_key(source)
        receipt_path = staging_root / "normalization_receipts" / f"{key}.json"
        if not receipt_path.is_file():
            raise RuntimeError(f"Normalization receipt is missing: {receipt_path}")
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if receipt.get("state") != "complete" or int(receipt["source_index"]) != index:
            raise RuntimeError(f"Invalid normalization receipt: {receipt_path}")
        if receipt.get("source_shard") != str(source):
            raise RuntimeError(f"Normalization source mismatch: {receipt_path}")
        shard_id = str(receipt["shard_id"])
        if shard_id in normalized_ids:
            raise RuntimeError(f"Duplicate normalized shard ID: {shard_id}")
        normalized_ids.add(shard_id)
        normalized = staging_root / "generated_dataset" / "shards" / shard_id
        verify_checksums(normalized)
        _attach_validation(
            source_shard=source,
            normalized_shard=normalized,
            validation_root=validation_root,
            profile=profile,
            profile_hash=validation_hash,
        )
        final_path = release_root / "generated_dataset" / "shards" / shard_id
        manifest_rows.append(
            {
                "run_id": run_root.name,
                "shard_id": shard_id,
                "method": receipt["generator"],
                "attempts": int(receipt["attempts"]),
                "successes": int(receipt["successes"]),
                "failures": int(receipt["failures"]),
                "bytes": _tree_bytes(normalized),
                "shard_tree_sha256": _tree_sha256(normalized),
                "firebird_path": str(source),
                "ysu_path": str(final_path),
                "verified_at_unix": time.time(),
                "verified": True,
            }
        )

    summarize_validation(run_root, validation_root, profile_path)
    write_statistics(
        validation_root,
        staging_root,
        profile_path,
        statistics_config_path,
    )
    generated_root = staging_root / "generated_dataset"
    transfer_manifest = generated_root / "transfer_manifest.parquet"
    pd.DataFrame(manifest_rows).sort_values("shard_id").to_parquet(
        transfer_manifest, index=False, compression="zstd"
    )
    dataset = {
        "state": "complete",
        "schema_version": 1,
        "storage_format": "parquet_zarr_v1",
        "run_id": run_root.name,
        "source_run_root": str(run_root),
        "source_shards": len(shards),
        "attempts": sum(row["attempts"] for row in manifest_rows),
        "successes": sum(row["successes"] for row in manifest_rows),
        "failures": sum(row["failures"] for row in manifest_rows),
        "validation_profile": profile["profile_name"],
        "validation_profile_sha256": validation_hash,
        "statistics_profile": statistics_config["profile_name"],
        "statistics_config_sha256": stats_hash,
        "transfer_manifest": "generated_dataset/transfer_manifest.parquet",
        "transfer_manifest_sha256": sha256_file(transfer_manifest),
        "published_at_utc": datetime.now(timezone.utc).isoformat(),
    }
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
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--validation-root", required=True, type=Path)
    parser.add_argument("--staging-root", required=True, type=Path)
    parser.add_argument("--release-root", required=True, type=Path)
    parser.add_argument("--profile", type=Path, default=CONFIG_PATH)
    parser.add_argument("--statistics-config", type=Path, default=STATISTICS_CONFIG_PATH)
    args = parser.parse_args()
    finalize_release(
        args.run_root.resolve(),
        args.validation_root.resolve(),
        args.staging_root.resolve(),
        args.release_root.resolve(),
        args.profile.resolve(),
        args.statistics_config.resolve(),
    )


if __name__ == "__main__":
    main()
