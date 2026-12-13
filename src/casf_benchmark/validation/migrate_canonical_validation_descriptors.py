"""Correct descriptor metadata in completed canonical validation sidecars.

Structural check results are copied exactly.  Only the ambiguous legacy
``total_atom_count`` field is split into the stored coordinate count and the
standardized chemical total after adding implicit hydrogens.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import pandas as pd

from .canonical_generated_dataset import _read_topologies, canonical_shards
from .generated_conformers import atomic_json, atomic_parquet
from .normalize_generated_dataset import sha256_file


DESCRIPTOR_SCHEMA = {
    "version": 1,
    "coordinate_atom_count": "number of stored coordinate rows per conformer",
    "heavy_atom_count": "RDKit heavy-atom count on the ordered source topology",
    "total_atom_count": "RDKit atom count after adding implicit hydrogens to the ordered source topology",
}


def migrate_descriptor_metadata(
    dataset_root: Path,
    source_validation_root: Path,
    destination_validation_root: Path,
    method: str,
) -> dict[str, Any]:
    from rdkit import Chem

    if source_validation_root == destination_validation_root:
        raise ValueError("Descriptor migration requires a new validation root")
    manifest_rows: list[dict[str, Any]] = []
    for shard_index, shard in enumerate(canonical_shards(dataset_root, method)):
        source_result = source_validation_root / "results" / f"{shard.name}.parquet"
        source_receipt = source_validation_root / "receipts" / f"{shard.name}.json"
        if not source_result.is_file() or not source_receipt.is_file():
            raise RuntimeError(f"Source validation is incomplete for {shard}")
        receipt = json.loads(source_receipt.read_text(encoding="utf-8"))
        if receipt.get("state") != "complete" or receipt.get("source_shard") != str(shard):
            raise RuntimeError(f"Invalid source validation receipt: {source_receipt}")

        coordinate_counts: dict[str, int] = {}
        heavy_counts: dict[str, int] = {}
        total_counts: dict[str, int] = {}
        for molecule in _read_topologies(shard / "topologies.sdf"):
            ligand_id = molecule.GetProp("LIGAND_ID")
            coordinate_counts[ligand_id] = molecule.GetNumAtoms()
            heavy_counts[ligand_id] = molecule.GetNumHeavyAtoms()
            total_counts[ligand_id] = Chem.AddHs(molecule).GetNumAtoms()

        frame = pd.read_parquet(source_result)
        coordinate = frame["topology_id"].map(coordinate_counts)
        heavy = frame["topology_id"].map(heavy_counts)
        total = frame["topology_id"].map(total_counts)
        if coordinate.isna().any() or heavy.isna().any() or total.isna().any():
            raise RuntimeError(f"Validation contains unknown topology IDs: {source_result}")
        if not frame["total_atom_count"].astype(int).eq(coordinate.astype(int)).all():
            raise RuntimeError(
                f"Source total_atom_count is not the legacy coordinate count: {source_result}"
            )
        if not frame["heavy_atom_count"].astype(int).eq(heavy.astype(int)).all():
            raise RuntimeError(f"Source heavy-atom counts disagree with {shard}")
        frame["coordinate_atom_count"] = coordinate.astype(int)
        frame["total_atom_count"] = total.astype(int)

        destination_result = (
            destination_validation_root / "results" / f"{shard.name}.parquet"
        )
        destination_receipt = (
            destination_validation_root / "receipts" / f"{shard.name}.json"
        )
        atomic_parquet(frame, destination_result)
        migrated_at = datetime.now(timezone.utc).isoformat()
        migrated_receipt = {
            **receipt,
            "shard_index": shard_index,
            "result": str(destination_result),
            "result_sha256": sha256_file(destination_result),
            "descriptor_schema": DESCRIPTOR_SCHEMA,
            "descriptor_metadata_only_migration": True,
            "derived_from_result": str(source_result),
            "derived_from_result_sha256": sha256_file(source_result),
            "descriptor_metadata_migrated_at_utc": migrated_at,
        }
        atomic_json(destination_receipt, migrated_receipt)
        manifest_rows.append(
            {
                "shard_id": shard.name,
                "source_result": str(source_result),
                "source_result_sha256": sha256_file(source_result),
                "destination_result": str(destination_result),
                "destination_result_sha256": sha256_file(destination_result),
                "rows": len(frame),
            }
        )

    migration = {
        "state": "complete",
        "method": method,
        "source_validation_root": str(source_validation_root),
        "destination_validation_root": str(destination_validation_root),
        "descriptor_schema": DESCRIPTOR_SCHEMA,
        "structural_results_recomputed": False,
        "shards": len(manifest_rows),
        "rows": sum(row["rows"] for row in manifest_rows),
        "results": manifest_rows,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    atomic_json(destination_validation_root / "descriptor_migration.json", migration)
    print(json.dumps(migration, sort_keys=True), flush=True)
    return migration


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--source-validation-root", required=True, type=Path)
    parser.add_argument("--destination-validation-root", required=True, type=Path)
    parser.add_argument("--method", required=True)
    args = parser.parse_args()
    migrate_descriptor_metadata(
        args.dataset_root.resolve(),
        args.source_validation_root.resolve(),
        args.destination_validation_root.resolve(),
        args.method,
    )


if __name__ == "__main__":
    main()
