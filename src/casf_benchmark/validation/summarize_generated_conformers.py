"""Finalize and summarize a completed generated-conformer validation run."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .generated_conformers import (
    CONFIG_PATH,
    atomic_json,
    atomic_parquet,
    load_profile,
    profile_sha256,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _per_molecule(frame: pd.DataFrame, checks: list[str]) -> pd.DataFrame:
    if "generation_tier" not in frame:
        frame = frame.copy()
        frame["generation_tier"] = ""
    identity = [
        "run_id",
        "method",
        "validation_profile",
        "validation_profile_sha256",
        "task_name",
        "shard_id",
        "topology_id",
        "target_ordinal",
        "total_atom_count",
        "heavy_atom_count",
        "rotatable_bond_count",
        "requested_method_attempts",
        "source_generation_budget",
        "generation_tier",
        "budget_policy_version",
        "specified_tetrahedral_centers",
        "specified_stereo_double_bonds",
    ]
    if "coordinate_atom_count" in frame:
        identity.insert(identity.index("total_atom_count"), "coordinate_atom_count")
    rows: list[dict[str, Any]] = []
    for _, group in frame.groupby(
        ["run_id", "method", "topology_id"], sort=False, observed=True
    ):
        row = {name: group[name].iloc[0] for name in identity}
        row.update(
            attempts=len(group),
            generation_succeeded=int(group["generation_succeeded"].sum()),
            structural_validity_complete=int(group["structural_validity_complete"].sum()),
            structural_valid=int(group["structural_valid"].sum()),
            any_structural_valid=bool(group["structural_valid"].any()),
            validator_error_rows=int(group["validator_error"].ne("").sum()),
        )
        succeeded = row["generation_succeeded"]
        row["structural_valid_fraction_of_successful"] = (
            row["structural_valid"] / succeeded if succeeded else np.nan
        )
        row["generation_success_fraction"] = (
            succeeded / row["attempts"] if row["attempts"] else np.nan
        )
        row["structural_valid_fraction_of_attempts"] = (
            row["structural_valid"] / row["attempts"]
            if row["attempts"]
            else np.nan
        )
        for check in checks:
            row[f"{check}_pass"] = int(group[check].eq(True).sum())  # noqa: E712
            row[f"{check}_available"] = int(group[check].notna().sum())
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_validation(
    run_root: Path,
    validation_root: Path,
    profile_path: Path = CONFIG_PATH,
) -> dict[str, Any]:
    profile = load_profile(profile_path)
    profile_hash = profile_sha256(profile)
    source_shards = sorted(
        path for path in run_root.glob("outputs/*/shard-*") if path.is_dir()
    )
    checks = list(profile["primary_composite"])
    aggregate_checks = ["generation_succeeded", *checks, "structural_valid"]

    receipts: list[dict[str, Any]] = []
    result_manifest: list[dict[str, Any]] = []
    molecule_frames: list[pd.DataFrame] = []
    for shard_index, source_shard in enumerate(source_shards):
        shard_key = f"{source_shard.parent.name}__{source_shard.name}"
        receipt_path = validation_root / "receipts" / f"{shard_key}.json"
        result_path = validation_root / "results" / f"{shard_key}.parquet"
        if not receipt_path.is_file() or not result_path.is_file():
            raise RuntimeError(f"Validation output is incomplete for {source_shard}")
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if receipt.get("state") != "complete":
            raise RuntimeError(f"Receipt is not complete: {receipt_path}")
        if receipt.get("source_shard") != str(source_shard):
            raise RuntimeError(f"Receipt points to the wrong source shard: {receipt_path}")
        if receipt.get("validation_profile_sha256") != profile_hash:
            raise RuntimeError(f"Validation profile mismatch: {receipt_path}")
        if int(receipt.get("shard_index", -1)) != shard_index:
            raise RuntimeError(f"Shard index mismatch: {receipt_path}")

        frame = pd.read_parquet(result_path)
        if len(frame) != int(receipt["attempts"]):
            raise RuntimeError(f"Result row count disagrees with receipt: {result_path}")
        molecule_frames.append(_per_molecule(frame, checks))
        receipts.append(receipt)
        result_manifest.append(
            {
                "source_shard": str(source_shard),
                "result": str(result_path),
                "result_sha256": sha256_file(result_path),
                "attempts": len(frame),
                "molecules": int(frame["topology_id"].nunique()),
            }
        )

    per_molecule = pd.concat(molecule_frames, ignore_index=True)
    per_molecule = per_molecule.sort_values(
        ["task_name", "target_ordinal"]
    ).reset_index(drop=True)
    per_molecule_path = validation_root / "summary" / "per_molecule.parquet"
    atomic_parquet(per_molecule, per_molecule_path)

    check_summary: dict[str, dict[str, int]] = {}
    for check in aggregate_checks:
        check_summary[check] = {
            state: sum(int(receipt["checks"][check][state]) for receipt in receipts)
            for state in ("pass", "fail", "missing")
        }
    totals = {
        "source_shards": len(source_shards),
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
    totals["generation_success_rate"] = (
        totals["generation_succeeded"] / totals["attempts"]
        if totals["attempts"]
        else None
    )
    totals["structural_valid_fraction_of_successful"] = (
        totals["structural_valid"] / totals["generation_succeeded"]
        if totals["generation_succeeded"]
        else None
    )
    totals["molecule_any_valid_rate"] = (
        totals["molecules_with_any_structural_valid"] / totals["molecules"]
        if totals["molecules"]
        else None
    )

    summary = {
        "state": "complete",
        "run_id": run_root.name,
        "validation_profile": profile["profile_name"],
        "validation_profile_sha256": profile_hash,
        "totals": totals,
        "checks": check_summary,
        "result_manifest": result_manifest,
        "per_molecule": str(per_molecule_path),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    atomic_json(validation_root / "summary" / "summary.json", summary)
    print(json.dumps(summary, sort_keys=True), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--validation-root", required=True, type=Path)
    parser.add_argument("--profile", type=Path, default=CONFIG_PATH)
    args = parser.parse_args()
    summarize_validation(
        run_root=args.run_root.resolve(),
        validation_root=args.validation_root.resolve(),
        profile_path=args.profile.resolve(),
    )


if __name__ == "__main__":
    main()
