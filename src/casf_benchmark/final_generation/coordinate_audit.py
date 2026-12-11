"""Verify production coverage and coordinate joins with a standard Zarr reader."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Sequence

import numpy as np
import pyarrow.parquet as pq

from casf_benchmark.final_generation.audit import CompletionAuditError, audit_completion
from casf_benchmark.final_generation.storage import _atomic_json, file_sha256, validate_shard


def _check_coordinate_joins(shard: Path, zarr) -> int:
    metadata = validate_shard(shard)
    coordinates = zarr.open_array(str(shard / "coordinates.zarr"), mode="r")[:]

    def require(condition: bool, message: str) -> None:
        if not condition:
            raise CompletionAuditError(f"{message}: {shard.name}")

    require(coordinates.dtype == np.float32, "Coordinates are not float32")
    require(coordinates.shape == (int(metadata["coordinate_atom_rows"]), 3),
            "Standard-reader coordinate shape disagrees")
    require(bool(np.isfinite(coordinates).all()), "Coordinates are not finite")
    attempts = pq.read_table(shard / "attempts.parquet", columns=[
        "ligand_id", "attempt_id", "status", "expected_atom_count",
        "coordinate_offset", "coordinate_count",
    ])
    ensembles = pq.read_table(shard / "ensembles.parquet", columns=[
        "ligand_id", "scheduled_attempts", "expected_atom_count",
        "valid_conformers", "invalid_conformers", "coordinate_start", "coordinate_atom_rows",
    ])
    budgets = ensembles["scheduled_attempts"].to_numpy().astype(np.int64)
    require(int(budgets.sum()) == len(attempts), "Ensemble/attempt row counts disagree")
    require(np.array_equal(attempts["ligand_id"].to_numpy(),
                           np.repeat(ensembles["ligand_id"].to_numpy(), budgets)),
            "Attempt ligand IDs disagree with ensembles")
    starts = np.cumsum(budgets) - budgets
    expected_ids = np.arange(len(attempts), dtype=np.int64) - np.repeat(starts, budgets)
    require(np.array_equal(attempts["attempt_id"].to_numpy(), expected_ids),
            "Attempt IDs are not contiguous within each ligand")
    atoms = attempts["expected_atom_count"].to_numpy()
    require(np.array_equal(atoms, np.repeat(ensembles["expected_atom_count"].to_numpy(), budgets)),
            "Attempt atom counts disagree with ensembles")
    status = attempts["status"].to_numpy()
    success = status == "success"
    require(bool(np.all(success | (status == "failure"))), "Unknown attempt status")
    require(int(success.sum()) == int(metadata["successes"]), "Success counts disagree")
    require(int((~success).sum()) == int(metadata["failures"]), "Failure counts disagree")
    valid_per_ligand = (
        np.add.reduceat(success.astype(np.int64), starts) if len(starts) else np.empty(0, np.int64)
    )
    require(np.array_equal(valid_per_ligand, ensembles["valid_conformers"].to_numpy())
            and np.array_equal(budgets - valid_per_ligand, ensembles["invalid_conformers"].to_numpy()),
            "Ensemble success/failure counts disagree")
    atom_rows = valid_per_ligand * ensembles["expected_atom_count"].to_numpy()
    require(np.array_equal(atom_rows, ensembles["coordinate_atom_rows"].to_numpy()),
            "Ensemble coordinate row counts disagree")
    has_coordinates = valid_per_ligand > 0
    require(np.array_equal(ensembles["coordinate_start"].is_null().to_numpy(), ~has_coordinates),
            "Invalid ensemble coordinate-start null mask")
    coordinate_starts = ensembles["coordinate_start"].to_numpy()[has_coordinates].astype(np.int64)
    require(np.array_equal((np.cumsum(atom_rows) - atom_rows)[has_coordinates], coordinate_starts),
            "Ensemble coordinate starts disagree")
    for column in ("coordinate_offset", "coordinate_count"):
        require(np.array_equal(attempts[column].is_null().to_numpy(), ~success),
                f"Invalid success/failure null mask for {column}")
    counts = attempts["coordinate_count"].to_numpy()[success].astype(np.int64)
    offsets = attempts["coordinate_offset"].to_numpy()[success].astype(np.int64)
    require(bool(np.all(counts > 0)) and np.array_equal(counts, atoms[success]),
            "Coordinate counts disagree with atom counts")
    expected_offsets = np.cumsum(counts) - counts
    require(np.array_equal(offsets, expected_offsets), "Coordinate offsets are not contiguous")
    require(int(counts.sum()) == len(coordinates), "Coordinate rows are not exactly covered")
    return len(attempts)


def audit_coordinates(
    *, campaign_root: Path, destination_root: Path, run_id: str, output: Path,
    job_ids: Sequence[int] | None = None,
) -> dict:
    # Optional YSU-side dependency; generation's raw Zarr writer does not need it.
    import zarr

    verifier_sha256 = file_sha256(Path(__file__))
    coverage = audit_completion(
        campaign_root=campaign_root, destination_root=destination_root, run_id=run_id,
        output=output.with_name(output.stem + "-coverage.json"), job_ids=job_ids,
    )
    selected = set(coverage["job_ids"])
    dataset = destination_root / run_id / "generated_dataset"
    checked = shards = 0
    # Process one bounded production shard at a time, not the full coordinate set.
    for shard in sorted((dataset / "shards").glob("shard_*")):
        metadata = json.loads((shard / "shard.json").read_text(encoding="utf-8"))
        if int(metadata["job_id"]) not in selected:
            continue
        checked += _check_coordinate_joins(shard, zarr)
        shards += 1
    if checked != coverage["attempts"] or shards != coverage["shards"]:
        raise CompletionAuditError("Coordinate audit scope differs from coverage audit")
    if file_sha256(Path(__file__)) != verifier_sha256:
        raise CompletionAuditError("Verifier source changed during the audit")
    report = {
        "state": "passed", "run_id": run_id, "coverage": coverage,
        "coordinate_joins_checked_attempts": checked, "shards": shards,
        "standard_zarr_version": zarr.__version__, "coordinate_dtype": "float32",
        "verifier_sha256": verifier_sha256,
        "all_coordinates_finite": True, "payload_checksums_verified": True,
        "audited_at_unix": time.time(),
    }
    _atomic_json(output, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-root", type=Path, required=True)
    parser.add_argument("--destination-root", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, nargs="+", help="Default requires the complete campaign")
    args = parser.parse_args()
    print(json.dumps(audit_coordinates(
        campaign_root=args.campaign_root, destination_root=args.destination_root,
        run_id=args.run_id, output=args.output, job_ids=args.jobs,
    ), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
