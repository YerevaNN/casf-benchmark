#!/usr/bin/env python3
"""Aggregate one Firebird tuning stage and apply quality gates."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from collections import Counter
from pathlib import Path


_EVIDENCE_PATH_CONFIG_KEYS = frozenset({"token_capture_path"})


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _scientific_config(report: dict) -> dict:
    """Return settings that must agree across workers for one candidate."""
    return {
        key: value
        for key, value in report["config"].items()
        if key not in _EVIDENCE_PATH_CONFIG_KEYS
    }


def _aggregate(paths: list[Path], *, expected_slots: int) -> dict:
    if len(paths) != expected_slots:
        raise ValueError(
            f"tuning candidate needs {expected_slots} GPU reports, found {len(paths)}"
        )
    reports = [json.loads(path.read_text()) for path in paths]
    if any(report.get("status") != "complete" for report in reports):
        raise ValueError("tuning candidate contains an incomplete report")
    identity_keys = (
        "method",
        "git_commit",
        "environment_lock_sha256",
        "artifact_manifest_sha256",
        "workload_sha256",
        "attempts_per_target",
    )
    reference = reports[0]
    for report in reports[1:]:
        for key in identity_keys:
            if report.get(key) != reference.get(key):
                raise ValueError(f"GPU reports disagree on {key}")
        if _scientific_config(report) != _scientific_config(reference):
            raise ValueError("GPU reports disagree on generator config")
    indexes = [index for report in reports for index in report["target_indexes"]]
    if sorted(indexes) != list(range(max(indexes) + 1)):
        raise ValueError("GPU stage target coverage is not exact and gap-free")
    attempts = sum(int(report["summary"]["attempts"]) for report in reports)
    successes = sum(int(report["summary"]["successes"]) for report in reports)
    slot_walls = [
        sum(float(result["end_to_end_seconds"]) for result in report["results"])
        for report in reports
    ]
    node_seconds = max(slot_walls)
    target_rates = [
        float(result["valid_sets_per_node_second"])
        for report in reports
        for result in report["results"]
    ]
    diversity = [
        float(result.get("unique_success_coordinate_fraction", 0.0))
        for report in reports
        for result in report["results"]
        if int(result["successes"]) > 0
    ]
    failure_classes: Counter[str] = Counter()
    peak_hbm = 0
    for report in reports:
        for result in report["results"]:
            failure_classes.update(result.get("failure_classes", {}))
            timings = result.get("timings", {})
            peak_hbm = max(
                peak_hbm,
                int(timings.get("peak_gpu_hbm_bytes") or 0),
                int(timings.get("peak_fsq_decode_gpu_hbm_bytes") or 0),
                int(timings.get("peak_gpu_allocated_bytes") or 0),
            )
    total_hbm = min(
        int(report["hardware"]["gpus"][0]["total_memory_bytes"]) for report in reports
    )
    base = reference["config_id"].rsplit("-slot", 1)[0]
    return {
        "candidate_id": base,
        "gpu_count": expected_slots,
        "method": reference["method"],
        "config": _scientific_config(reference),
        "config_file_sha256": hashlib.sha256(
            json.dumps(
                _scientific_config(reference),
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
        ).hexdigest(),
        "attempts": attempts,
        "successes": successes,
        "failures": attempts - successes,
        "success_rate": successes / attempts,
        "node_seconds": node_seconds,
        "valid_conformers_per_node_second": successes / node_seconds,
        "median_target_valid_conformers_per_gpu_second": statistics.median(target_rates),
        "minimum_unique_success_coordinate_fraction": min(diversity, default=0.0),
        "failure_classes": dict(sorted(failure_classes.items())),
        "peak_hbm_bytes": peak_hbm,
        "total_hbm_bytes": total_hbm,
        "free_hbm_fraction": 1.0 - peak_hbm / total_hbm,
        "maximum_slot_wall_seconds": node_seconds,
        "minimum_slot_wall_seconds": min(slot_walls),
        "slot_imbalance_ratio": max(slot_walls) / max(min(slot_walls), 1e-9),
        "reports": [
            {"path": str(path.resolve()), "sha256": _sha256(path)} for path in paths
        ],
    }


def select_stage(
    root: Path,
    *,
    reference_contains: str,
    promote: int,
    maximum_hbm_fraction: float,
    expected_slots: int = 8,
) -> dict:
    if expected_slots < 1:
        raise ValueError("expected_slots must be positive")
    paths = sorted(root.glob("*-slot*/benchmark.json"))
    grouped: dict[str, list[Path]] = {}
    for path in paths:
        candidate = path.parent.name.rsplit("-slot", 1)[0]
        grouped.setdefault(candidate, []).append(path)
    candidates = [
        _aggregate(grouped[key], expected_slots=expected_slots)
        for key in sorted(grouped)
    ]
    references = [item for item in candidates if reference_contains in item["candidate_id"]]
    if len(references) != 1:
        raise ValueError("exactly one reference candidate must match")
    baseline = references[0]
    baseline_failures = set(baseline["failure_classes"])
    for candidate in candidates:
        reasons = []
        if candidate["peak_hbm_bytes"] > maximum_hbm_fraction * candidate["total_hbm_bytes"]:
            reasons.append("insufficient_hbm_headroom")
        if candidate["success_rate"] < baseline["success_rate"] - 0.01:
            reasons.append("structural_validity_drop_over_one_percentage_point")
        if candidate["minimum_unique_success_coordinate_fraction"] + 0.01 < baseline[
            "minimum_unique_success_coordinate_fraction"
        ]:
            reasons.append("coordinate_diversity_regression")
        new_failures = set(candidate["failure_classes"]) - baseline_failures
        dangerous = {
            name
            for name in new_failures
            if any(
                marker in name
                for marker in (
                    "GENERATOR_EXCEPTION",
                    "TIMEOUT_OR_RESOURCE",
                    "NON_FINITE",
                    "ATOM_COUNT",
                    "BOND_TOPOLOGY",
                )
            )
        }
        if dangerous:
            reasons.append("new_failure_classes:" + ",".join(sorted(dangerous)))
        if not math.isfinite(candidate["valid_conformers_per_node_second"]):
            reasons.append("non_finite_throughput")
        candidate["rejection_reasons"] = reasons
        candidate["eligible"] = not reasons
    eligible = [item for item in candidates if item["eligible"]]
    if not eligible:
        raise ValueError("no tuning candidate passed the quality and safety gates")
    ranked = sorted(
        eligible,
        key=lambda item: (
            item["valid_conformers_per_node_second"],
            item["median_target_valid_conformers_per_gpu_second"],
        ),
        reverse=True,
    )
    return {
        "format_version": 1,
        "status": "passed",
        "selection_metric": (
            f"structurally valid conformers per {expected_slots}-GPU node-second"
        ),
        "gpu_count": expected_slots,
        "maximum_hbm_fraction": maximum_hbm_fraction,
        "reference_candidate": baseline["candidate_id"],
        "candidates": candidates,
        "promoted": [item["candidate_id"] for item in ranked[:promote]],
        "selected": ranked[0]["candidate_id"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-root", type=Path, required=True)
    parser.add_argument("--reference-contains", required=True)
    parser.add_argument("--promote", type=int, default=2)
    parser.add_argument("--maximum-hbm-fraction", type=float, default=0.96)
    parser.add_argument("--expected-slots", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.promote <= 2:
        raise ValueError("--promote must be one or two")
    payload = select_stage(
        args.stage_root,
        reference_contains=args.reference_contains,
        promote=args.promote,
        maximum_hbm_fraction=args.maximum_hbm_fraction,
        expected_slots=args.expected_slots,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".partial")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
