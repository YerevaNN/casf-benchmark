#!/usr/bin/env python3
"""Compare LoQI optimization candidates against an upstream coordinate baseline."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from casf_benchmark.pilot.diversity import prefix_coords, summarize_pool
from casf_benchmark.pilot.identity import file_sha256
from casf_benchmark.pilot.qc import (
    QC_ATOM_COUNT,
    QC_BOND_ANGLE,
    QC_BOND_LENGTH,
    QC_DISCONNECTED_GEOMETRY,
    QC_EXTREME_DISTANCE,
    QC_NON_FINITE,
    QC_STERIC_CLASH,
    flag_conformer,
    parse_torsions,
    reference_geometry,
)
from casf_benchmark.pilot.schema import AttemptStatus, plan_attempts
from casf_benchmark.pilot.storage import read_binary_shard


FLAGS = {
    "non_finite": QC_NON_FINITE,
    "atom_count": QC_ATOM_COUNT,
    "extreme_distance": QC_EXTREME_DISTANCE,
    "steric_clash": QC_STERIC_CLASH,
    "bond_length": QC_BOND_LENGTH,
    "bond_angle": QC_BOND_ANGLE,
    "disconnected_geometry": QC_DISCONNECTED_GEOMETRY,
}


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def _workload(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 100:
        raise ValueError(f"expected the frozen 100-ligand workload, found {len(rows)}")
    return rows


def _candidate_shards(
    root: Path, repetition: int, target_indexes: list[int] | None = None
) -> dict[int, Path]:
    matches: dict[int, Path] = {}
    pattern = f"workers/*/shards/target_*_rep_{repetition:02d}"
    for path in sorted(root.glob(pattern)):
        target = int(path.name.split("_", 2)[1])
        if target in matches:
            raise ValueError(f"candidate has duplicate target shard {target}: {root}")
        matches[target] = path
    expected = set(range(100) if target_indexes is None else target_indexes)
    if set(matches) != expected:
        missing = sorted(expected - set(matches))
        extra = sorted(set(matches) - expected)
        raise ValueError(
            f"candidate shard coverage differs from its panel; missing={missing}, extra={extra}"
        )
    return matches


def _map_cohort_to_workload(
    rows: list[dict[str, str]], full_rows: list[dict[str, str]]
) -> dict[int, int]:
    """Match frozen ligand identities even when their workload ordinals differ."""
    full_indexes = {row["topology_id"]: index for index, row in enumerate(full_rows)}
    if len(full_indexes) != len(full_rows):
        raise ValueError("candidate workload has duplicate topology identities")
    mapping = {}
    for index, row in enumerate(rows):
        if row["topology_id"] not in full_indexes:
            raise ValueError(f"frozen cohort ligand is missing: {row['topology_id']}")
        original = full_indexes[row["topology_id"]]
        for field in ("generator_prompt_smiles", "total_atom_count", "heavy_atom_count"):
            if row[field] != full_rows[original][field]:
                raise ValueError(f"candidate workload disagrees on {field}: {row['topology_id']}")
        mapping[original] = index
    if len(mapping) != len(rows):
        raise ValueError("frozen cohort has duplicate topology identities")
    return mapping


def _remapped_candidate_shards(
    root: Path, repetition: int, mapping: dict[int, int]
) -> dict[int, Path]:
    matches = {}
    pattern = f"*/workers/*/shards/target_*_rep_{repetition:02d}"
    for path in sorted(root.glob(pattern)):
        if not (path / "shard.json").is_file():
            continue
        original = int(path.name.split("_", 2)[1])
        if original not in mapping:
            continue
        target = mapping[original]
        if target in matches:
            raise ValueError(f"duplicate frozen-cohort ligand shard: {target}")
        matches[target] = path
    if set(matches) != set(mapping.values()):
        raise ValueError("million run has not sealed every frozen-cohort ligand")
    return matches


def _comparison_prefix(
    metadata: dict[str, Any],
    records: np.ndarray,
    row: dict[str, str],
    *,
    original: int,
    target: int,
    size: int,
) -> np.ndarray:
    targets = metadata["targets"]
    if len(targets) != 1 or targets[0]["topology_id"] != row["topology_id"]:
        raise ValueError("candidate shard ligand identity disagrees with the cohort")
    if targets[0]["target_ordinal"] != original:
        raise ValueError("candidate metadata ordinal disagrees with its workload")
    if not np.all(records["target_ordinal"] == original):
        raise ValueError("candidate record ordinals disagree with its workload")
    selected = records[records["attempt_index"] < size].copy()
    if not np.array_equal(selected["attempt_index"], np.arange(size)):
        raise ValueError("candidate prefix must contain every attempt exactly once")
    expected = plan_attempts([row], method="loqi", n_attempts=size, ordinal_offset=target)
    if not np.array_equal(selected["seed"], [spec.seed for spec in expected]):
        raise ValueError("candidate prefix seeds disagree with the frozen cohort")
    # Only the in-memory comparison key changes; stored records and coordinates
    # retain their original full-workload ordinals and bytes.
    selected["target_ordinal"] = target
    return selected


def _coordinates(records: np.ndarray, coordinates: np.ndarray) -> dict[int, np.ndarray]:
    output = {}
    for record in records:
        if int(record["status"]) != int(AttemptStatus.SUCCESS):
            continue
        start = int(record["coord_offset"])
        count = int(record["coord_atoms"])
        output[int(record["attempt_index"])] = np.asarray(
            coordinates[start : start + count], dtype=np.float32
        )
    return output


def _summarize_candidate(
    root: Path,
    rows: list[dict[str, str]],
    repetition: int,
    *,
    full_workload: Path | None = None,
    target_indexes: list[int] | None = None,
) -> tuple[dict[str, Any], dict[int, tuple[np.ndarray, dict[int, np.ndarray]]]]:
    originals = None
    if full_workload is None:
        shards = _candidate_shards(root, repetition, target_indexes)
    else:
        if target_indexes is not None:
            raise ValueError("full-workload comparison requires the entire frozen cohort")
        with full_workload.open(newline="", encoding="utf-8") as handle:
            full_rows = list(csv.DictReader(handle))
        mapping = _map_cohort_to_workload(rows, full_rows)
        originals = {target: original for original, target in mapping.items()}
        shards = _remapped_candidate_shards(root, repetition, mapping)
    retained = {}
    attempts = 0
    successes = 0
    qc_counts: Counter[str] = Counter()
    diversity = []
    for target, path in shards.items():
        metadata, records, all_coordinates = read_binary_shard(path)
        if originals is not None:
            records = _comparison_prefix(
                metadata, records, rows[target],
                original=originals[target], target=target, size=200,
            )
        coords = _coordinates(records, all_coordinates)
        retained[target] = (np.asarray(records), coords)
        attempts += len(records)
        successes += len(coords)
        row = rows[target]
        heavy, bonds, angles = reference_geometry(row["generator_prompt_smiles"])
        for array in coords.values():
            flags = flag_conformer(
                array,
                heavy_atom_count=heavy,
                bonds=bonds,
                angles=angles,
            )
            for name, bit in FLAGS.items():
                if flags & bit:
                    qc_counts[name] += 1
        pool = prefix_coords(coords, 200, heavy)
        diversity.append(
            summarize_pool(
                pool,
                parse_torsions(row.get("torsion_atoms", "")),
                rng=np.random.default_rng(target),
            )
        )
    pairwise = [
        float(item["mean_pairwise_rmsd"])
        for item in diversity
        if item["mean_pairwise_rmsd"] is not None
    ]
    summary = {
        "root": str(root.resolve()),
        "attempts": attempts,
        "successes": successes,
        "failures": attempts - successes,
        "success_rate": successes / attempts,
        "qc_flag_counts": dict(sorted(qc_counts.items())),
        "qc_flag_rates": {
            name: qc_counts[name] / max(successes, 1) for name in FLAGS
        },
        "mean_pairwise_rmsd": float(np.mean(pairwise)) if pairwise else None,
        "mean_clusters": {
            key: float(np.mean([float(item[key]) for item in diversity]))
            for key in (
                "clusters_rmsd_0.5",
                "clusters_rmsd_1",
                "clusters_rmsd_1.5",
                "clusters_rmsd_2",
            )
        },
    }
    return summary, retained


def _compare(
    baseline: dict[int, tuple[np.ndarray, dict[int, np.ndarray]]],
    candidate: dict[int, tuple[np.ndarray, dict[int, np.ndarray]]],
) -> dict[str, Any]:
    identities_equal = set(baseline) == set(candidate)
    coordinates_compared = 0
    bitwise_equal = 0
    maximum_absolute_delta = 0.0
    squared_delta_sum = 0.0
    delta_values = 0
    identity_fields = (
        "target_ordinal",
        "attempt_index",
        "seed",
        "status",
        "detail",
        "atom_count",
        "coord_atoms",
    )
    for target in sorted(set(baseline) & set(candidate)):
        base_records, base_coords = baseline[target]
        candidate_records, candidate_coords = candidate[target]
        for field in identity_fields:
            if not np.array_equal(base_records[field], candidate_records[field]):
                identities_equal = False
        if set(base_coords) != set(candidate_coords):
            identities_equal = False
        for attempt in sorted(set(base_coords) & set(candidate_coords)):
            left = base_coords[attempt]
            right = candidate_coords[attempt]
            coordinates_compared += 1
            if np.array_equal(left, right):
                bitwise_equal += 1
                continue
            if left.shape != right.shape:
                identities_equal = False
                continue
            delta = np.abs(left.astype(np.float64) - right.astype(np.float64))
            maximum_absolute_delta = max(maximum_absolute_delta, float(delta.max()))
            squared_delta_sum += float(np.square(delta).sum())
            delta_values += int(delta.size)
    return {
        "attempt_identities_equal": identities_equal,
        "coordinates_compared": coordinates_compared,
        "bitwise_equal_coordinates": bitwise_equal,
        "bitwise_equal_fraction": bitwise_equal / max(coordinates_compared, 1),
        "maximum_absolute_coordinate_delta": maximum_absolute_delta,
        "coordinate_delta_rmse": (
            math.sqrt(squared_delta_sum / delta_values) if delta_values else 0.0
        ),
    }


def _quality_gate(
    baseline: dict[str, Any], candidate: dict[str, Any], comparison: dict[str, Any]
) -> tuple[bool, list[str]]:
    reasons = []
    if not comparison["attempt_identities_equal"]:
        reasons.append("attempt_identity_or_status_mismatch")
    if candidate["success_rate"] < baseline["success_rate"] - 0.01:
        reasons.append("success_rate_drop_over_one_percentage_point")
    for name in FLAGS:
        if (
            candidate["qc_flag_rates"][name]
            > baseline["qc_flag_rates"][name] + 0.01
        ):
            reasons.append(f"{name}_rate_increase_over_one_percentage_point")
    baseline_rmsd = baseline["mean_pairwise_rmsd"]
    candidate_rmsd = candidate["mean_pairwise_rmsd"]
    if (
        baseline_rmsd is not None
        and candidate_rmsd is not None
        and candidate_rmsd < 0.95 * baseline_rmsd
    ):
        reasons.append("mean_pairwise_rmsd_drop_over_five_percent")
    for key, baseline_clusters in baseline["mean_clusters"].items():
        if candidate["mean_clusters"][key] + 1.0 < 0.95 * baseline_clusters:
            reasons.append(f"{key}_diversity_drop")
    return not reasons, reasons


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", action="append", required=True)
    parser.add_argument("--candidate-run-root", type=Path)
    parser.add_argument("--candidate-workload", type=Path)
    parser.add_argument("--repetition", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows = _workload(args.workload)
    baseline_summary, baseline_data = _summarize_candidate(
        args.run_root / args.baseline, rows, args.repetition
    )
    results = []
    all_passed = True
    for name in args.candidate:
        candidate_summary, candidate_data = _summarize_candidate(
            (args.candidate_run_root or args.run_root) / name,
            rows,
            args.repetition,
            full_workload=args.candidate_workload,
        )
        comparison = _compare(baseline_data, candidate_data)
        passed, reasons = _quality_gate(
            baseline_summary, candidate_summary, comparison
        )
        all_passed &= passed
        results.append(
            {
                "candidate": name,
                "passed": passed,
                "rejection_reasons": reasons,
                "summary": candidate_summary,
                "comparison_to_baseline": comparison,
            }
        )
    payload = {
        "format_version": 1,
        "status": "passed" if all_passed else "failed",
        "quality_contract": {
            "success_rate_maximum_absolute_drop": 0.01,
            "qc_flag_maximum_absolute_increase": 0.01,
            "mean_pairwise_rmsd_minimum_relative_fraction": 0.95,
            "coordinate_parity_reported": True,
            "coordinates_are_never_modified": True,
        },
        "repetition": args.repetition,
        "workload_sha256": file_sha256(str(args.workload)),
        "candidate_workload_sha256": (
            file_sha256(str(args.candidate_workload))
            if args.candidate_workload is not None else None
        ),
        "candidate_comparison_attempt_prefix": (
            200 if args.candidate_workload is not None else None
        ),
        "baseline": {"candidate": args.baseline, "summary": baseline_summary},
        "candidates": results,
    }
    _write_json(args.output, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if all_passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
