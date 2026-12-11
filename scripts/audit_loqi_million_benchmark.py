#!/usr/bin/env python3
"""Independently audit a four-way sharded LoQI million-attempt benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from casf_benchmark.pilot.identity import file_sha256
from casf_benchmark.pilot.schema import AttemptStatus, plan_attempts
from casf_benchmark.pilot.storage import (
    coordinates_for_attempt,
    read_binary_shard,
    validate_completed_shard,
)
from casf_benchmark.pilot.workload import load_workload


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def _aggregate_file_checksum(paths: list[Path], root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        relative = path.relative_to(root).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(file_sha256(str(path)).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def audit(
    run_root: Path,
    plan_path: Path,
    workload_path: Path,
    expected_source_commit: str,
) -> dict[str, Any]:
    plan = _json(plan_path)
    rows = load_workload(workload_path)
    candidates = list(plan["candidates"])
    attempts_per_ligand = int(plan["attempts_per_ligand"])
    expected_attempts = len(rows) * attempts_per_ligand
    if len(rows) != 1000 or attempts_per_ligand != 1000:
        raise ValueError(
            "million benchmark must contain 1,000 ligands and 1,000 attempts per ligand"
        )
    if expected_attempts != 1_000_000:
        raise ValueError("million benchmark attempt count is not exactly 1,000,000")
    if len(candidates) != 4:
        raise ValueError("million benchmark must have exactly four GPU shards")
    if file_sha256(str(workload_path)) != plan["workload_sha256"]:
        raise ValueError("workload checksum disagrees with the frozen plan")

    plan_sha256 = file_sha256(str(plan_path))
    coverage: list[int] = []
    total_attempts = 0
    total_successes = 0
    coordinate_rows = 0
    unique_coordinates: set[bytes] = set()
    shard_files: list[Path] = []
    summaries = []
    config_hashes = set()
    source_commits = set()
    atom_count_shards: dict[int, set[str]] = {}

    for candidate in candidates:
        candidate_id = str(candidate["candidate_id"])
        candidate_root = run_root / candidate_id
        summary_path = candidate_root / "summary.json"
        summary = _json(summary_path)
        if summary.get("status") != "complete":
            raise ValueError(f"candidate is not complete: {candidate_id}")
        if summary.get("candidate_id") != candidate_id:
            raise ValueError(f"candidate identity mismatch: {candidate_id}")
        if summary.get("plan_sha256") != plan_sha256:
            raise ValueError(f"plan checksum mismatch: {candidate_id}")
        if summary.get("workload_sha256") != plan["workload_sha256"]:
            raise ValueError(f"workload checksum mismatch: {candidate_id}")
        expected_config_hash = str(candidate["generator_config_sha256"])
        if summary.get("generator_config_sha256") != expected_config_hash:
            raise ValueError(f"config checksum mismatch: {candidate_id}")
        config_hashes.add(expected_config_hash)

        target_indexes = [int(value) for value in summary["candidate_target_indexes"]]
        coverage.extend(target_indexes)
        for target_index in target_indexes:
            atom_count_shards.setdefault(
                int(rows[target_index]["total_atom_count"]), set()
            ).add(candidate_id)
        candidate_attempts = 0
        candidate_successes = 0
        candidate_coordinate_rows = 0
        workers = list(summary["workers"])
        if len(workers) != 1:
            raise ValueError(f"expected one resident worker for {candidate_id}")

        worker = workers[0]
        config_id = str(worker["config_id"])
        report_path = candidate_root / "workers" / config_id / "benchmark.json"
        report = _json(report_path)
        source_commit = str(report["git_commit"])
        source_commits.add(source_commit)
        if source_commit != expected_source_commit:
            raise ValueError(f"source commit mismatch: {candidate_id}")
        if report.get("target_indexes") != target_indexes:
            raise ValueError(f"worker target coverage mismatch: {candidate_id}")
        if int(report.get("attempts_per_target", 0)) != attempts_per_ligand:
            raise ValueError(f"worker attempt count mismatch: {candidate_id}")
        for key, expected in plan["required_config"].items():
            if report.get("config", {}).get(key) != expected:
                raise ValueError(
                    f"worker config {key!r} mismatch for {candidate_id}"
                )

        for result in report["results"]:
            result_indexes = [int(value) for value in result["target_indexes"]]
            if len(result_indexes) != 1:
                raise ValueError("isolated benchmark result contains multiple ligands")
            target_index = result_indexes[0]
            shard = candidate_root / "workers" / config_id / "shards" / Path(
                result["shard"]
            ).name
            metadata = validate_completed_shard(
                shard,
                rows=[rows[target_index]],
                method="loqi",
                ordinal_offset=target_index,
                method_counts=[attempts_per_ligand],
                run_id=config_id,
            )
            read_metadata, records, coordinates = read_binary_shard(shard)
            if metadata != read_metadata:
                raise ValueError(f"inconsistent shard metadata reads: {shard}")
            if len(records) != attempts_per_ligand:
                raise ValueError(f"attempt count mismatch: {shard}")
            if not np.all(records["status"] == int(AttemptStatus.SUCCESS)):
                raise ValueError(f"non-success terminal attempt: {shard}")
            if not np.isfinite(coordinates).all():
                raise ValueError(f"non-finite coordinates: {shard}")
            expected_atom_count = int(rows[target_index]["total_atom_count"])
            if not np.all(records["atom_count"] == expected_atom_count):
                raise ValueError(f"atom count mismatch: {shard}")
            if not np.array_equal(
                records["attempt_index"], np.arange(attempts_per_ligand)
            ):
                raise ValueError(f"attempt indexes are not exactly 0..999: {shard}")
            expected_specs = plan_attempts(
                [rows[target_index]],
                method="loqi",
                n_attempts=attempts_per_ligand,
                ordinal_offset=target_index,
            )
            expected_seeds = np.asarray(
                [spec.seed for spec in expected_specs], dtype=records["seed"].dtype
            )
            if not np.array_equal(records["seed"], expected_seeds):
                raise ValueError(f"attempt seeds disagree with the frozen identity: {shard}")
            for record_index in range(len(records)):
                coordinate = coordinates_for_attempt(
                    records, coordinates, record_index
                )
                if coordinate is None:
                    raise ValueError(f"missing successful coordinates: {shard}")
                unique_coordinates.add(
                    hashlib.sha256(coordinate.tobytes()).digest()
                )

            candidate_attempts += len(records)
            candidate_successes += len(records)
            candidate_coordinate_rows += len(coordinates)
            shard_files.extend(
                path
                for path in shard.iterdir()
                if path.is_file() and path.name != "COMPLETE"
            )

        if candidate_attempts != int(summary["attempts"]):
            raise ValueError(f"summary attempt count mismatch: {candidate_id}")
        if candidate_successes != int(summary["successes"]):
            raise ValueError(f"summary success count mismatch: {candidate_id}")
        if int(summary["failures"]) != 0:
            raise ValueError(f"summary reports failures: {candidate_id}")
        total_attempts += candidate_attempts
        total_successes += candidate_successes
        coordinate_rows += candidate_coordinate_rows
        summaries.append(
            {
                "candidate_id": candidate_id,
                "target_count": len(target_indexes),
                "attempts": candidate_attempts,
                "successes": candidate_successes,
                "wall_seconds": float(summary["wall_seconds"]),
                "attempts_per_gpu_second": float(
                    summary["attempts_per_gpu_second"]
                ),
                "estimated_peak_gpu_allocated_bytes": int(
                    summary["estimated_peak_gpu_allocated_bytes"]
                ),
                "summary_sha256": file_sha256(str(summary_path)),
                "worker_report_sha256": file_sha256(str(report_path)),
            }
        )

    coverage_counts = Counter(coverage)
    if sorted(coverage) != list(range(1000)) or set(coverage_counts.values()) != {1}:
        raise ValueError("target coverage is not exactly indexes 0..999 once each")
    if total_attempts != expected_attempts or total_successes != expected_attempts:
        raise ValueError("aggregate attempt accounting is not 1,000,000 successes")
    if len(unique_coordinates) != total_successes:
        raise ValueError("successful coordinate arrays are not all byte-unique")
    if len(config_hashes) != 1 or len(source_commits) != 1:
        raise ValueError("GPU shards did not use one config and one source commit")
    shard_strategies = {
        str(candidate.get("panel_shard", {}).get("strategy", "balanced_targets_v1"))
        for candidate in candidates
    }
    if "group_total_atom_count_v1" in shard_strategies:
        if shard_strategies != {"group_total_atom_count_v1"}:
            raise ValueError("million benchmark mixed panel shard strategies")
        if any(len(destinations) != 1 for destinations in atom_count_shards.values()):
            raise ValueError("an atom-count compile shape was split across GPU shards")

    wall_seconds = max(item["wall_seconds"] for item in summaries)
    gpu_count = len(candidates)
    return {
        "format_version": 1,
        "status": "passed",
        "experiment_id": plan["experiment_id"],
        "plan_sha256": plan_sha256,
        "workload_sha256": plan["workload_sha256"],
        "source_commit": next(iter(source_commits)),
        "generator_config_sha256": next(iter(config_hashes)),
        "target_count": len(coverage),
        "target_coverage": "exactly workload indexes 0..999 once each",
        "attempts_per_ligand": attempts_per_ligand,
        "attempts": total_attempts,
        "successes": total_successes,
        "failures": 0,
        "finite_coordinates": True,
        "coordinate_rows": coordinate_rows,
        "unique_coordinate_hashes": len(unique_coordinates),
        "shard_payload_file_count": len(shard_files),
        "shard_payload_aggregate_sha256": _aggregate_file_checksum(
            shard_files, run_root
        ),
        "gpu_count": gpu_count,
        "unique_atom_count_shapes": len(atom_count_shards),
        "atom_count_shapes_split_across_gpus": sum(
            len(destinations) > 1 for destinations in atom_count_shards.values()
        ),
        "wall_seconds": wall_seconds,
        "attempts_per_wall_second": total_attempts / wall_seconds,
        "b200_hours": gpu_count * wall_seconds / 3600,
        "wall_seconds_per_ligand": wall_seconds / len(rows),
        "b200_seconds_per_ligand": gpu_count * wall_seconds / len(rows),
        "summaries": summaries,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = audit(
        args.run_root.resolve(),
        args.plan.resolve(),
        args.workload.resolve(),
        args.source_commit,
    )
    _write_json(args.output.resolve(), payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
