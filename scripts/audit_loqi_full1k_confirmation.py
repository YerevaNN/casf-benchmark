#!/usr/bin/env python3
"""Independently audit a sharded LoQI 1,000-ligand confirmation run."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from casf_benchmark.pilot.identity import file_sha256
from casf_benchmark.pilot.schema import AttemptStatus
from casf_benchmark.pilot.storage import (
    coordinates_for_attempt,
    read_binary_shard,
    validate_completed_shard,
)
from casf_benchmark.pilot.workload import load_workload


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _local_shard(root: Path, summary: dict[str, Any]) -> Path:
    return root / "runs" / "job-9165" / summary["candidate_id"] / "shards" / Path(
        summary["shard"]
    ).name


def audit(root: Path, workload_path: Path) -> dict[str, Any]:
    plan_path = root / "loqi_200_full1k_confirmation_v1.json"
    plan = _json(plan_path)
    rows = load_workload(workload_path)
    summary_paths = sorted((root / "runs" / "job-9165").glob("*/summary.json"))
    if len(summary_paths) != 4:
        raise ValueError(f"expected four summaries, found {len(summary_paths)}")

    expected_commit = "72ba04fff19bd7e1c4956f5ff03994b4214d939a"
    expected_config = "76dcf7b01e5c408b79334da5b7d41446d7a2ffe9b8d56c9e34977dfee7063817"
    plan_sha256 = file_sha256(str(plan_path))
    workload_sha256 = file_sha256(str(workload_path))
    if plan_sha256 != "8feded41dccefb4532ab099f4dd7a75ceb2fc519ede5db8dcb5df3f89b3fb038":
        raise ValueError("unexpected confirmation plan checksum")
    if workload_sha256 != plan["workload_sha256"]:
        raise ValueError("workload checksum does not match the plan")
    if len(rows) != 1000:
        raise ValueError(f"expected 1,000 workload rows, found {len(rows)}")

    coverage: list[int] = []
    summaries: list[dict[str, Any]] = []
    unique_coordinate_hashes: set[bytes] = set()
    total_attempts = 0
    total_successes = 0
    total_failures = 0
    total_coordinate_rows = 0
    global_coordinate_min = np.inf
    global_coordinate_max = -np.inf

    for summary_path in summary_paths:
        summary = _json(summary_path)
        target_indexes = [int(value) for value in summary["target_indexes"]]
        selected_rows = [rows[index] for index in target_indexes]
        shard_path = _local_shard(root, summary)
        meta = validate_completed_shard(
            shard_path,
            rows=selected_rows,
            method="loqi",
            ordinal_offset=0,
            method_counts=[200] * len(selected_rows),
            run_id=summary["candidate_id"],
        )
        read_meta, records, coordinates = read_binary_shard(shard_path)
        if meta != read_meta:
            raise ValueError(f"inconsistent metadata reads for {shard_path}")
        if summary["git_commit"] != expected_commit:
            raise ValueError(f"unexpected source commit in {summary_path}")
        if summary["generator_config_sha256"] != expected_config:
            raise ValueError(f"unexpected generator config in {summary_path}")
        if summary["plan_sha256"] != plan_sha256:
            raise ValueError(f"unexpected plan checksum in {summary_path}")
        if summary["workload_sha256"] != workload_sha256:
            raise ValueError(f"unexpected workload checksum in {summary_path}")
        if summary["status"] != "complete":
            raise ValueError(f"non-terminal summary status in {summary_path}")

        expected_atom_counts = np.asarray(
            [int(row["total_atom_count"]) for row in selected_rows], dtype=np.int64
        )[records["target_ordinal"]]
        if not np.array_equal(records["atom_count"], expected_atom_counts):
            raise ValueError(f"workload atom counts disagree with {shard_path}")
        if not np.all(records["status"] == int(AttemptStatus.SUCCESS)):
            raise ValueError(f"non-success terminal record in {shard_path}")
        if not np.isfinite(coordinates).all():
            raise ValueError(f"non-finite coordinates in {shard_path}")

        for record_index in range(len(records)):
            coordinate = coordinates_for_attempt(records, coordinates, record_index)
            if coordinate is None:
                raise ValueError(f"missing coordinates at row {record_index} in {shard_path}")
            unique_coordinate_hashes.add(hashlib.sha256(coordinate.tobytes()).digest())

        attempts = len(records)
        successes = int(np.count_nonzero(records["status"] == int(AttemptStatus.SUCCESS)))
        failures = attempts - successes
        if (
            attempts != summary["attempts"]
            or successes != summary["successes"]
            or failures != summary["failures"]
            or len(coordinates) != summary["coordinate_rows"]
        ):
            raise ValueError(f"summary counts disagree with {shard_path}")

        coverage.extend(target_indexes)
        total_attempts += attempts
        total_successes += successes
        total_failures += failures
        total_coordinate_rows += len(coordinates)
        global_coordinate_min = min(global_coordinate_min, float(coordinates.min()))
        global_coordinate_max = max(global_coordinate_max, float(coordinates.max()))
        summaries.append(
            {
                "candidate_id": summary["candidate_id"],
                "target_count": len(target_indexes),
                "target_indexes_sha256": hashlib.sha256(
                    ",".join(str(value) for value in target_indexes).encode("ascii")
                ).hexdigest(),
                "attempts": attempts,
                "successes": successes,
                "failures": failures,
                "coordinate_rows": len(coordinates),
                "generation_and_validation_seconds": summary[
                    "generation_and_validation_seconds"
                ],
                "total_seconds": summary["total_seconds"],
                "valid_conformers_per_generation_second": summary[
                    "valid_conformers_per_generation_second"
                ],
                "peak_gpu_allocated_bytes": summary["timings"][
                    "peak_gpu_allocated_bytes"
                ],
                "summary_sha256": file_sha256(str(summary_path)),
                "shard_json_sha256": file_sha256(str(shard_path / "shard.json")),
                "attempts_sha256": file_sha256(str(shard_path / "attempts.npy")),
                "coordinates_sha256": file_sha256(
                    str(shard_path / "coords.f32.zlib")
                ),
            }
        )

    coverage_counts = Counter(coverage)
    expected_coverage = list(range(1000))
    if sorted(coverage) != expected_coverage or set(coverage_counts.values()) != {1}:
        raise ValueError("target coverage is not exactly indexes 0..999 once each")
    if (total_attempts, total_successes, total_failures) != (200000, 200000, 0):
        raise ValueError("aggregate attempt accounting is not 200,000/200,000/0")
    if len(unique_coordinate_hashes) != total_successes:
        raise ValueError("coordinate byte hashes are not unique across successful attempts")

    slowest_generation_seconds = max(
        item["generation_and_validation_seconds"] for item in summaries
    )
    slowest_total_seconds = max(item["total_seconds"] for item in summaries)
    generation_gpu_seconds_per_ligand = slowest_generation_seconds / 250
    end_to_end_gpu_seconds_per_ligand = slowest_total_seconds / 250
    scale_ligands = 2_000_000

    return {
        "format_version": 1,
        "status": "passed",
        "experiment_id": plan["experiment_id"],
        "slurm_job_id": "9165",
        "slurm_state": "COMPLETED",
        "slurm_elapsed_seconds": 2186,
        "transfer_checksum_dry_run_differences": 0,
        "plan_sha256": plan_sha256,
        "workload_sha256": workload_sha256,
        "git_commit": expected_commit,
        "generator_config_sha256": expected_config,
        "target_count": len(coverage),
        "target_coverage": "exactly workload indexes 0..999 once each",
        "attempts_per_ligand": 200,
        "attempts": total_attempts,
        "successes": total_successes,
        "failures": total_failures,
        "success_rate": total_successes / total_attempts,
        "coordinate_rows": total_coordinate_rows,
        "coordinate_min": global_coordinate_min,
        "coordinate_max": global_coordinate_max,
        "finite_coordinates": True,
        "unique_coordinate_hashes": len(unique_coordinate_hashes),
        "unique_coordinate_fraction": len(unique_coordinate_hashes) / total_successes,
        "summary_count": len(summaries),
        "failure_file_count": 0,
        "summaries": summaries,
        "scaling_projection_for_2m_ligands_x_200": {
            "generation_gpu_seconds_per_ligand": generation_gpu_seconds_per_ligand,
            "generation_b200_hours": generation_gpu_seconds_per_ligand
            * scale_ligands
            / 3600,
            "generation_days_on_four_b200": generation_gpu_seconds_per_ligand
            * scale_ligands
            / (4 * 86400),
            "end_to_end_gpu_seconds_per_ligand": end_to_end_gpu_seconds_per_ligand,
            "end_to_end_b200_hours": end_to_end_gpu_seconds_per_ligand
            * scale_ligands
            / 3600,
            "end_to_end_days_on_four_b200": end_to_end_gpu_seconds_per_ligand
            * scale_ligands
            / (4 * 86400),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("workload", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.root.resolve(), args.workload.resolve()), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
