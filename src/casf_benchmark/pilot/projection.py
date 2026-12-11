"""Empirical full-scale cost projection from pilot shard timings.

The eligible-population count from the manifest scan is the scaling
denominator. The 2.409 million structured ChEMBL v34 figure is a labeled
compound-count comparison supplied by the caller. It is not an upper bound
when the enumerated-state population is larger.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from casf_benchmark.pilot.identity import file_sha256


METHODS = ("qwen_1p7b_fsq", "loqi")


@dataclass(frozen=True)
class ShardTiming:
    method: str
    n_attempts: int
    n_success: int
    generate_seconds: float
    heavy_atom_count_mean: float
    stored_bytes: int


def _percentile(values: np.ndarray, q: float) -> float:
    if values.size == 0:
        return float("nan")
    return float(np.percentile(values, q))


def throughput_summary(timings: list[ShardTiming], method: str) -> dict[str, float]:
    rows = [row for row in timings if row.method == method and row.generate_seconds > 0]
    rates = np.array(
        [row.n_attempts / row.generate_seconds for row in rows],
        dtype=np.float64,
    )
    if rates.size == 0:
        raise ValueError(f"No timings for {method}")
    return {
        "n_shards": int(rates.size),
        "attempts": int(sum(row.n_attempts for row in rows)),
        "median_attempts_per_gpu_second": _percentile(rates, 50),
        "p10_attempts_per_gpu_second": _percentile(rates, 10),
        "p90_attempts_per_gpu_second": _percentile(rates, 90),
        "mean_attempts_per_gpu_second": float(rates.mean()),
    }


def fit_attempts_per_second(timings: list[ShardTiming], method: str) -> dict[str, float]:
    """Linear model: attempts/second ~ a + b * mean heavy-atom count.

    With a single shard the slope is zero and the intercept is the observed
    rate. The fit is descriptive. It is not a causal atom-cost model.
    """
    rows = [row for row in timings if row.method == method and row.generate_seconds > 0]
    if not rows:
        raise ValueError(f"No timings for {method}")
    x = np.array([row.heavy_atom_count_mean for row in rows], dtype=np.float64)
    y = np.array([row.n_attempts / row.generate_seconds for row in rows], dtype=np.float64)
    if len(rows) == 1 or float(np.std(x)) == 0.0:
        slope = 0.0
        intercept = float(y.mean())
    else:
        slope, intercept = (float(value) for value in np.polyfit(x, y, 1))
    return {"slope_per_heavy_atom": slope, "intercept": intercept}


def project_scale(
    timings: list[ShardTiming],
    *,
    n_eligible: int,
    attempts_per_target: int,
    qwen_fraction: float,
    bytes_per_success: float,
    success_rate: float,
    molecules_per_shard: int,
    gpu_counts: tuple[int, ...] = (8, 16, 32, 64),
    upper_bound_compounds: int | None = None,
) -> dict[str, object]:
    """Project GPU-hours and storage for one Qwen/LoQI allocation.

    Uncertainty uses the gap between the 10th and 90th percentile shard
    rates. A faster rate lowers the GPU-hour estimate.
    """
    qwen = throughput_summary(timings, "qwen_1p7b_fsq")
    loqi = throughput_summary(timings, "loqi")
    attempts = n_eligible * attempts_per_target
    qwen_attempts = attempts * qwen_fraction
    loqi_attempts = attempts * (1.0 - qwen_fraction)

    def hours(n_attempts: float, per_second: float) -> float:
        if n_attempts == 0:
            return 0.0
        return n_attempts / per_second / 3600.0

    qwen_hours = hours(qwen_attempts, qwen["median_attempts_per_gpu_second"])
    loqi_hours = hours(loqi_attempts, loqi["median_attempts_per_gpu_second"])
    qwen_hours_slow = hours(qwen_attempts, qwen["p10_attempts_per_gpu_second"])
    loqi_hours_slow = hours(loqi_attempts, loqi["p10_attempts_per_gpu_second"])
    qwen_hours_fast = hours(qwen_attempts, qwen["p90_attempts_per_gpu_second"])
    loqi_hours_fast = hours(loqi_attempts, loqi["p90_attempts_per_gpu_second"])
    total = qwen_hours + loqi_hours
    slow = qwen_hours_slow + loqi_hours_slow
    fast = qwen_hours_fast + loqi_hours_fast
    successes = attempts * success_rate
    storage_bytes = successes * bytes_per_success
    # Failures still occupy the attempt table. Budget an extra 64 bytes
    # per attempt for that table on top of successful coordinate payloads.
    storage_bytes += attempts * 64
    shard_count = math.ceil(n_eligible / molecules_per_shard) * (
        (1 if qwen_fraction > 0 else 0) + (1 if qwen_fraction < 1 else 0)
    )
    wall = {
        str(gpus): {
            "median_hours": total / gpus,
            "slow_hours": slow / gpus,
            "fast_hours": fast / gpus,
        }
        for gpus in gpu_counts
    }
    result: dict[str, object] = {
        "n_eligible": n_eligible,
        "attempts_per_target_per_method_present": attempts_per_target,
        "qwen_fraction": qwen_fraction,
        "total_attempts": attempts,
        "gpu_hours_median": total,
        "gpu_hours_slow": slow,
        "gpu_hours_fast": fast,
        "gpu_hours_per_million_attempts": total / (attempts / 1_000_000) if attempts else None,
        "storage_bytes": storage_bytes,
        "expected_successes": successes,
        "expected_shards": shard_count,
        "temporary_storage_bytes": storage_bytes * 1.25,
        "wall_clock_hours": wall,
        "qwen_fit": fit_attempts_per_second(timings, "qwen_1p7b_fsq"),
        "loqi_fit": fit_attempts_per_second(timings, "loqi"),
        "qwen_throughput": qwen,
        "loqi_throughput": loqi,
    }
    if upper_bound_compounds is not None:
        scale = upper_bound_compounds / n_eligible if n_eligible else None
        result["upper_bound_compounds"] = upper_bound_compounds
        result["upper_bound_gpu_hours_median"] = None if scale is None else total * scale
        result["upper_bound_note"] = (
            "The structured-compound count is a labeled comparison, not the "
            "eligible ChEMBL3D topology population. When it is smaller than "
            "n_eligible, the comparison GPU-hours are not an upper bound."
        )
    return result


def _allocate_integer_population(
    tier_counts: dict[str, int], population_size: int
) -> dict[str, int]:
    if population_size < 1:
        raise ValueError("Population sizes must be positive")
    sample_size = sum(tier_counts.values())
    if sample_size < 1:
        raise ValueError("The materialized workload has no targets")
    raw = {
        tier: population_size * count / sample_size
        for tier, count in tier_counts.items()
    }
    allocated = {tier: int(math.floor(value)) for tier, value in raw.items()}
    remainder = population_size - sum(allocated.values())
    order = sorted(
        tier_counts,
        key=lambda tier: (-(raw[tier] - allocated[tier]), tier),
    )
    for tier in order[:remainder]:
        allocated[tier] += 1
    return allocated


def _tier_budgets(rows: list[dict[str, str]]) -> dict[str, dict[str, int]]:
    budgets: dict[str, dict[str, int]] = {}
    for row in rows:
        tier = row["generation_tier"]
        current = {
            "total_attempts": int(row["total_attempts"]),
            "qwen_1p7b_fsq": int(row["qwen_attempts"]),
            "loqi": int(row["loqi_attempts"]),
        }
        previous = budgets.setdefault(tier, current)
        if previous != current:
            raise ValueError(f"Tier {tier!r} mixes materialized budgets")
    return budgets


def load_benchmark_reports(paths: list[Path]) -> list[dict[str, Any]]:
    reports = []
    for path in paths:
        path = Path(path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("status") != "complete":
            raise ValueError(f"Benchmark report is not complete: {path}")
        payload = dict(payload)
        payload["report_path"] = str(path.resolve())
        payload["report_sha256"] = file_sha256(str(path))
        reports.append(payload)
    return reports


def _measurement_summary(
    rows: list[dict[str, str]], reports: list[dict[str, Any]]
) -> tuple[dict[str, dict[str, dict[str, Any]]], dict[str, dict[str, Any]]]:
    observations: dict[tuple[str, str], list[dict[str, float]]] = {}
    evidence: dict[str, dict[str, Any]] = {}
    for report in reports:
        method = str(report.get("method"))
        if method not in METHODS:
            raise ValueError(f"Unsupported benchmark method {method!r}")
        report_results = report.get("results")
        if not isinstance(report_results, list) or not report_results:
            raise ValueError("Benchmark report has no measured results")
        evidence[str(report["config_id"])] = {
            "method": method,
            "git_commit": report.get("git_commit"),
            "environment_lock_sha256": report.get("environment_lock_sha256"),
            "artifact_manifest_sha256": report.get("artifact_manifest_sha256"),
            "report_path": report.get("report_path"),
            "report_sha256": report.get("report_sha256"),
        }
        for result in report_results:
            target_index = int(result["target_index"])
            if not 0 <= target_index < len(rows):
                raise ValueError(f"Benchmark target index {target_index} is outside workload")
            row = rows[target_index]
            if result.get("topology_id") != row["topology_id"]:
                raise ValueError(
                    f"Benchmark target {target_index} does not match the workload"
                )
            attempts = int(result["attempts"])
            successes = int(result["successes"])
            node_seconds = float(result["node_seconds"])
            if attempts < 1 or not 0 <= successes <= attempts or node_seconds <= 0:
                raise ValueError("Benchmark result has invalid attempts or node-seconds")
            bytes_per_attempt = float(result["storage"]["bytes_per_attempt"])
            observations.setdefault((method, row["generation_tier"]), []).append(
                {
                    "scheduled_rate": attempts / node_seconds,
                    "valid_rate": successes / node_seconds,
                    "success_rate": successes / attempts,
                    "bytes_per_attempt": bytes_per_attempt,
                    "target_index": target_index,
                }
            )

    global_observations: dict[str, list[dict[str, float]]] = {
        method: [] for method in METHODS
    }
    for (method, _tier), values in observations.items():
        global_observations[method].extend(values)
    for method in METHODS:
        if not global_observations[method]:
            raise ValueError(f"No benchmark evidence was provided for {method}")

    def summarize(values: list[dict[str, float]], source: str) -> dict[str, Any]:
        return {
            "measurement_source": source,
            "n_observations": len(values),
            "target_indexes": sorted({int(item["target_index"]) for item in values}),
            "scheduled_attempts_per_gpu_second": float(
                np.median([item["scheduled_rate"] for item in values])
            ),
            "valid_sets_per_gpu_second": float(
                np.median([item["valid_rate"] for item in values])
            ),
            "success_rate": float(
                np.median([item["success_rate"] for item in values])
            ),
            "bytes_per_attempt": float(
                np.median([item["bytes_per_attempt"] for item in values])
            ),
        }

    tiers = sorted({row["generation_tier"] for row in rows})
    measured: dict[str, dict[str, dict[str, Any]]] = {}
    for tier in tiers:
        measured[tier] = {}
        for method in METHODS:
            values = observations.get((method, tier))
            if values:
                measured[tier][method] = summarize(values, "tier")
            else:
                measured[tier][method] = summarize(
                    global_observations[method], "method_global_fallback"
                )
    return measured, evidence


def _best_gpu_split(method_gpu_hours: dict[str, float], gpu_count: int) -> dict[str, Any]:
    if gpu_count < 2:
        raise ValueError("Mixed production requires at least two GPUs")
    candidates = []
    for qwen_gpus in range(1, gpu_count):
        loqi_gpus = gpu_count - qwen_gpus
        qwen_wall = method_gpu_hours["qwen_1p7b_fsq"] / qwen_gpus
        loqi_wall = method_gpu_hours["loqi"] / loqi_gpus
        candidates.append(
            {
                "qwen_gpus": qwen_gpus,
                "loqi_gpus": loqi_gpus,
                "projected_wall_hours": max(qwen_wall, loqi_wall),
                "qwen_finish_hours": qwen_wall,
                "loqi_finish_hours": loqi_wall,
            }
        )
    return min(
        candidates,
        key=lambda item: (
            item["projected_wall_hours"],
            abs(item["qwen_finish_hours"] - item["loqi_finish_hours"]),
        ),
    )


def project_materialized_workload(
    rows: list[dict[str, str]],
    reports: list[dict[str, Any]],
    *,
    populations: dict[str, int],
    gpu_count: int = 8,
    offload_batch_bytes: int = 3_000_000_000,
) -> dict[str, Any]:
    """Project explicit tier/method budgets using end-to-end benchmark evidence."""
    if not populations:
        raise ValueError("At least one production population is required")
    if offload_batch_bytes < 1:
        raise ValueError("offload_batch_bytes must be positive")
    tier_counts: dict[str, int] = {}
    for row in rows:
        tier_counts[row["generation_tier"]] = tier_counts.get(row["generation_tier"], 0) + 1
    budgets = _tier_budgets(rows)
    measurements, evidence = _measurement_summary(rows, reports)
    projections: dict[str, Any] = {}
    for population_name, population_size in populations.items():
        population_tiers = _allocate_integer_population(tier_counts, int(population_size))
        by_tier: dict[str, Any] = {}
        method_totals = {
            method: {
                "attempts": 0,
                "expected_successes": 0.0,
                "gpu_hours": 0.0,
                "storage_bytes": 0.0,
            }
            for method in METHODS
        }
        for tier, targets in population_tiers.items():
            tier_entry = {
                "targets": targets,
                "sample_targets": tier_counts[tier],
                "sample_fraction": tier_counts[tier] / len(rows),
                "total_attempts_per_target": budgets[tier]["total_attempts"],
                "methods": {},
            }
            for method in METHODS:
                attempts = targets * budgets[tier][method]
                measured = measurements[tier][method]
                gpu_hours = (
                    attempts / measured["scheduled_attempts_per_gpu_second"] / 3600.0
                )
                expected_successes = attempts * measured["success_rate"]
                storage_bytes = attempts * measured["bytes_per_attempt"]
                values = {
                    "attempts_per_target": budgets[tier][method],
                    "attempts": attempts,
                    "expected_successes": expected_successes,
                    "gpu_hours": gpu_hours,
                    "storage_bytes": storage_bytes,
                    "measurement": measured,
                }
                tier_entry["methods"][method] = values
                for key in ("attempts", "expected_successes", "gpu_hours", "storage_bytes"):
                    method_totals[method][key] += values[key]
            by_tier[tier] = tier_entry
        method_gpu_hours = {
            method: float(values["gpu_hours"]) for method, values in method_totals.items()
        }
        split = _best_gpu_split(method_gpu_hours, gpu_count)
        aggregate_bytes_per_second = 0.0
        for method, gpu_key in (
            ("qwen_1p7b_fsq", "qwen_gpus"),
            ("loqi", "loqi_gpus"),
        ):
            total_attempts = float(method_totals[method]["attempts"])
            total_storage = float(method_totals[method]["storage_bytes"])
            average_bytes = total_storage / total_attempts if total_attempts else 0.0
            method_seconds = float(method_totals[method]["gpu_hours"]) * 3600.0
            rate = total_attempts / method_seconds if method_seconds else 0.0
            aggregate_bytes_per_second += split[gpu_key] * rate * average_bytes
        total_storage = sum(
            float(values["storage_bytes"]) for values in method_totals.values()
        )
        total_attempts = sum(int(values["attempts"]) for values in method_totals.values())
        projections[population_name] = {
            "targets": int(population_size),
            "tier_target_allocation": population_tiers,
            "by_tier": by_tier,
            "by_method": method_totals,
            "total_attempts": total_attempts,
            "total_storage_bytes": total_storage,
            "temporary_storage_bytes_with_25pct_margin": total_storage * 1.25,
            "recommended_starting_gpu_split": split,
            "aggregate_output_bytes_per_second": aggregate_bytes_per_second,
            "offload_batch_bytes": offload_batch_bytes,
            "projected_offload_cadence_seconds": (
                offload_batch_bytes / aggregate_bytes_per_second
                if aggregate_bytes_per_second > 0
                else None
            ),
        }
    return {
        "format_version": 1,
        "selection_metric": "valid decoded coordinate sets per GPU-second",
        "workload_sample_targets": len(rows),
        "workload_tier_counts": tier_counts,
        "tier_budgets": budgets,
        "gpu_count": gpu_count,
        "benchmark_evidence": evidence,
        "projections": projections,
        "population_decision_required": len(populations) > 1,
    }
