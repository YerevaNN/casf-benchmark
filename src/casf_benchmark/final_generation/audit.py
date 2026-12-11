"""Audit compact final-generation coverage after every shard reaches YSU."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import time
from pathlib import Path
from typing import Any, Sequence

import pyarrow.parquet as pq

from casf_benchmark.final_generation.storage import file_sha256


class CompletionAuditError(RuntimeError):
    """The final dataset does not exactly cover the frozen campaign."""


def _expected(campaign_root: Path) -> tuple[dict[str, tuple[int, int, int]], dict[str, Any]]:
    campaign_path = campaign_root / "campaign.json"
    campaign = json.loads(campaign_path.read_text(encoding="utf-8"))
    expected: dict[str, tuple[int, int, int]] = {}
    for job in campaign["jobs"]:
        path = campaign_root / job["path"]
        if file_sha256(path) != job["sha256"]:
            raise CompletionAuditError(f"Campaign job checksum changed: {path}")
        with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                ligand_id = row["topology_id"]
                value = (
                    int(row["generation_budget"]),
                    int(job["job_id"]),
                    int(row["worker_rank"]),
                )
                if ligand_id in expected:
                    raise CompletionAuditError(f"Duplicate campaign ligand {ligand_id}")
                expected[ligand_id] = value
    if len(expected) != int(campaign["ligands"]):
        raise CompletionAuditError("Campaign ligand total disagrees with its job files")
    return expected, campaign


def audit_completion(
    *, campaign_root: Path, destination_root: Path, run_id: str, output: Path,
    job_ids: Sequence[int] | None = None,
) -> dict[str, Any]:
    expected, campaign = _expected(campaign_root)
    selected = None if job_ids is None else set(job_ids)
    known_jobs = {int(job["job_id"]) for job in campaign["jobs"]}
    if selected is not None:
        if not selected or selected - known_jobs:
            raise CompletionAuditError(f"Invalid selected campaign jobs: {sorted(selected)}")
        expected = {ligand_id: value for ligand_id, value in expected.items() if value[1] in selected}
    expected_attempts = (
        int(campaign["attempts"]) if selected is None else sum(value[0] for value in expected.values())
    )
    dataset = destination_root / run_id / "generated_dataset"
    manifest = json.loads((dataset / "run_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("campaign_sha256") != file_sha256(campaign_root / "campaign.json"):
        raise CompletionAuditError("Run manifest refers to a different campaign")
    observed: dict[str, tuple[int, int, int]] = {}
    attempts = successes = failures = coordinate_rows = 0
    audited_shards = 0
    shards = sorted((dataset / "shards").glob("shard_*"))
    if not shards:
        raise CompletionAuditError("Destination has no sealed shards")
    for shard in shards:
        metadata = json.loads((shard / "shard.json").read_text(encoding="utf-8"))
        if selected is not None and int(metadata["job_id"]) not in selected:
            continue
        audited_shards += 1
        receipt_path = dataset / "offload_receipts" / f"{shard.name}.json"
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if (
            receipt.get("state") != "verified_at_destination"
            or receipt.get("shard_id") != shard.name
            or receipt.get("shard_json_sha256") != file_sha256(shard / "shard.json")
            or receipt.get("checksums_sha256") != file_sha256(shard / "checksums.sha256")
        ):
            raise CompletionAuditError(f"Missing or mismatched transfer receipt for {shard.name}")
        table = pq.read_table(
            shard / "ensembles.parquet",
            columns=[
                "ligand_id",
                "scheduled_attempts",
                "valid_conformers",
                "invalid_conformers",
                "generation_budget",
                "job_id",
                "worker_rank",
            ],
        ).to_pydict()
        for index, ligand_id in enumerate(table["ligand_id"]):
            value = (
                int(table["generation_budget"][index]),
                int(table["job_id"][index]),
                int(table["worker_rank"][index]),
            )
            if ligand_id in observed:
                raise CompletionAuditError(f"Duplicate generated ligand {ligand_id}")
            if value != expected.get(ligand_id):
                raise CompletionAuditError(f"Unexpected budget/job/rank for {ligand_id}")
            scheduled = int(table["scheduled_attempts"][index])
            valid = int(table["valid_conformers"][index])
            invalid = int(table["invalid_conformers"][index])
            if scheduled != value[0] or valid + invalid != scheduled:
                raise CompletionAuditError(f"Terminal attempt counts disagree for {ligand_id}")
            observed[ligand_id] = value
            attempts += scheduled
            successes += valid
            failures += invalid
        coordinate_rows += int(metadata["coordinate_atom_rows"])
    missing = set(expected) - set(observed)
    extra = set(observed) - set(expected)
    if missing or extra:
        raise CompletionAuditError(
            f"Coverage differs: missing={len(missing)}, extra={len(extra)}"
        )
    if attempts != expected_attempts:
        raise CompletionAuditError(
            f"Observed {attempts} attempts, expected {expected_attempts}"
        )
    report = {
        "format_version": 1,
        "state": "passed",
        "audit_scope": "campaign" if selected is None else "selected_jobs",
        "job_ids": sorted(known_jobs if selected is None else selected),
        "run_id": run_id,
        "campaign_sha256": file_sha256(campaign_root / "campaign.json"),
        "run_manifest_sha256": file_sha256(dataset / "run_manifest.json"),
        "ligands": len(observed),
        "attempts": attempts,
        "successes": successes,
        "failures": failures,
        "valid_fraction": successes / attempts,
        "coordinate_atom_rows": coordinate_rows,
        "shards": audited_shards,
        "audited_at_unix": time.time(),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".partial")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, output)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-root", type=Path, required=True)
    parser.add_argument("--destination-root", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, nargs="+", help="Audit only these jobs; default requires the complete campaign")
    args = parser.parse_args()
    print(
        json.dumps(
            audit_completion(
                campaign_root=args.campaign_root,
                destination_root=args.destination_root,
                run_id=args.run_id,
                output=args.output,
                job_ids=args.jobs,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
