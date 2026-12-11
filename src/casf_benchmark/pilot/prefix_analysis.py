"""Bounded deterministic analysis of mixed Qwen/LoQI ceiling prefixes."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from casf_benchmark.pilot.diversity import (
    RMSD_THRESHOLDS,
    mixture_pool,
    parse_torsions,
    summarize_pool,
)
from casf_benchmark.pilot.identity import attempt_seed
from casf_benchmark.pilot.schema import AttemptStatus
from casf_benchmark.pilot.storage import (
    ShardError,
    coordinates_for_attempt,
    read_binary_shard,
)


METHOD_COUNT_COLUMNS = {"qwen_1p7b_fsq": "qwen_attempts", "loqi": "loqi_attempts"}
DEFAULT_BUDGETS = ((192, 64), (375, 125), (750, 250))


class CompleteShardIndex:
    """Map targets to immutable shards while retaining at most one shard payload."""

    def __init__(
        self,
        root: Path,
        *,
        method: str,
        rows: list[dict[str, str]],
        run_id: str | None,
    ) -> None:
        self.root = Path(root)
        self.method = method
        self.rows = rows
        self.run_id = run_id
        self.paths: dict[int, Path] = {}
        self._current_path: Path | None = None
        self._current_attempts: dict[int, dict[int, np.ndarray | None]] = {}
        self._index_metadata()

    def _index_metadata(self) -> None:
        metadata_paths = sorted(self.root.rglob("shard.json")) if self.root.is_dir() else []
        if not metadata_paths:
            raise ShardError(f"No completed {self.method} shards found below {self.root}")
        for metadata_path in metadata_paths:
            shard = metadata_path.parent
            if any(part.endswith(".partial") for part in shard.parts):
                continue
            try:
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ShardError(f"Unreadable shard metadata: {metadata_path}") from exc
            if not metadata.get("complete") or metadata.get("method") != self.method:
                raise ShardError(f"Unexpected incomplete or wrong-method shard: {shard}")
            if self.run_id is not None and metadata.get("run_id") != self.run_id:
                raise ShardError(
                    f"Run id mismatch in {shard}: {metadata.get('run_id')} != {self.run_id}"
                )
            targets = metadata.get("targets")
            if not isinstance(targets, list) or not targets:
                raise ShardError(f"Shard has no target metadata: {shard}")
            for target in targets:
                try:
                    ordinal = int(target["target_ordinal"])
                    method_attempts = int(target["method_attempts"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise ShardError(f"Invalid target metadata in {shard}") from exc
                if not 0 <= ordinal < len(self.rows):
                    raise ShardError(f"Target ordinal {ordinal} is outside the workload")
                row = self.rows[ordinal]
                expected_attempts = int(row[METHOD_COUNT_COLUMNS[self.method]])
                if target.get("topology_id") != row["topology_id"]:
                    raise ShardError(f"Topology mismatch at ordinal {ordinal} in {shard}")
                if method_attempts != expected_attempts:
                    raise ShardError(
                        f"Declared {self.method} count mismatch at ordinal {ordinal}"
                    )
                if ordinal in self.paths:
                    raise ShardError(f"Duplicate {self.method} target ordinal {ordinal}")
                self.paths[ordinal] = shard
        missing = sorted(set(range(len(self.rows))) - set(self.paths))
        if missing:
            raise ShardError(
                f"{self.method} is missing {len(missing)} workload targets; first={missing[:5]}"
            )

    def _load(self, path: Path) -> None:
        metadata, records, coordinates = read_binary_shard(path)
        grouped: dict[int, list[int]] = defaultdict(list)
        for record_index, value in enumerate(records["target_ordinal"]):
            grouped[int(value)].append(record_index)
        expected_ordinals = {int(target["target_ordinal"]) for target in metadata["targets"]}
        if set(grouped) != expected_ordinals:
            raise ShardError(f"Attempt ordinals do not match target metadata in {path}")
        attempts: dict[int, dict[int, np.ndarray | None]] = {}
        for ordinal, record_indexes in grouped.items():
            expected_count = int(self.rows[ordinal][METHOD_COUNT_COLUMNS[self.method]])
            observed_indexes = [
                int(records["attempt_index"][record_index])
                for record_index in record_indexes
            ]
            if observed_indexes != list(range(expected_count)):
                raise ShardError(
                    f"Missing or duplicate {self.method} attempts for ordinal {ordinal}"
                )
            by_attempt: dict[int, np.ndarray | None] = {}
            for record_index in record_indexes:
                attempt_index = int(records["attempt_index"][record_index])
                if int(records["status"][record_index]) == int(AttemptStatus.SUCCESS):
                    by_attempt[attempt_index] = coordinates_for_attempt(
                        records, coordinates, record_index
                    )
                else:
                    by_attempt[attempt_index] = None
            attempts[ordinal] = by_attempt
        self._current_path = path
        self._current_attempts = attempts

    def attempts(self, ordinal: int) -> dict[int, np.ndarray | None]:
        path = self.paths[ordinal]
        if path != self._current_path:
            self._load(path)
        return self._current_attempts[ordinal]


def _ratio(value: int | float, maximum: int | float) -> float | None:
    if maximum == 0:
        return None
    return float(value / maximum)


def _bucket(value: int, first: int, second: int) -> str:
    if value <= first:
        return f"<={first}"
    if value <= second:
        return f"{first + 1}-{second}"
    return f">{second}"


def _strata(row: dict[str, str]) -> dict[str, str]:
    return {
        "tier": row["generation_tier"],
        "heavy_atom_count": _bucket(int(row["heavy_atom_count"]), 20, 35),
        "rotatable_bond_count": _bucket(int(row["rotatable_bond_count"]), 3, 8),
        "macrocycle": "yes" if int(row["macrocycle"]) else "no",
    }


def _median_present(values: list[float | int | None]) -> float | None:
    present = [float(value) for value in values if value is not None]
    return float(np.median(present)) if present else None


def _prefix_metrics(
    row: dict[str, str],
    qwen: dict[int, np.ndarray | None],
    loqi: dict[int, np.ndarray | None],
    budgets: tuple[tuple[int, int], ...],
) -> list[dict[str, Any]]:
    heavy_atoms = int(row["heavy_atom_count"])
    torsions = parse_torsions(row.get("torsion_atoms", ""))
    prefixes = []
    for qwen_k, loqi_k in budgets:
        seed = attempt_seed(
            "prefix_analysis", row["topology_id"], qwen_k + loqi_k
        )
        qwen_pool = mixture_pool(qwen, loqi, qwen_k, 0, heavy_atoms)
        loqi_pool = mixture_pool(qwen, loqi, 0, loqi_k, heavy_atoms)
        mixed_pool = qwen_pool + loqi_pool
        prefixes.append(
            {
                "budget": f"{qwen_k}/{loqi_k}",
                "total_budget": qwen_k + loqi_k,
                "methods": {
                    "qwen_1p7b_fsq": {
                        "scheduled": qwen_k,
                        "valid": len(qwen_pool),
                        "validity": len(qwen_pool) / qwen_k if qwen_k else None,
                        "diversity": summarize_pool(
                            qwen_pool,
                            torsions,
                            rng=np.random.default_rng(seed),
                        ),
                    },
                    "loqi": {
                        "scheduled": loqi_k,
                        "valid": len(loqi_pool),
                        "validity": len(loqi_pool) / loqi_k if loqi_k else None,
                        "diversity": summarize_pool(
                            loqi_pool,
                            torsions,
                            rng=np.random.default_rng(seed + 1),
                        ),
                    },
                },
                "mixed": {
                    "scheduled": qwen_k + loqi_k,
                    "valid": len(mixed_pool),
                    "validity": len(mixed_pool) / (qwen_k + loqi_k),
                    "diversity": summarize_pool(
                        mixed_pool,
                        torsions,
                        rng=np.random.default_rng(seed + 2),
                    ),
                },
            }
        )
    for scope in ("qwen_1p7b_fsq", "loqi", "mixed"):
        ceiling = (
            prefixes[-1]["mixed"]
            if scope == "mixed"
            else prefixes[-1]["methods"][scope]
        )
        previous = None
        for prefix in prefixes:
            current = prefix["mixed"] if scope == "mixed" else prefix["methods"][scope]
            coverage = {
                "valid_coordinates": _ratio(current["valid"], ceiling["valid"]),
            }
            for threshold in RMSD_THRESHOLDS:
                key = f"clusters_rmsd_{threshold:g}"
                coverage[key] = _ratio(
                    current["diversity"][key], ceiling["diversity"][key]
                )
            current["coverage_of_ceiling"] = coverage
            current["marginal_from_previous"] = (
                None
                if previous is None
                else {
                    "valid_coordinates": current["valid"] - previous["valid"],
                    **{
                        f"clusters_rmsd_{threshold:g}": (
                            current["diversity"][f"clusters_rmsd_{threshold:g}"]
                            - previous["diversity"][f"clusters_rmsd_{threshold:g}"]
                        )
                        for threshold in RMSD_THRESHOLDS
                    },
                }
            )
            previous = current
    return prefixes


def _aggregate_strata(details: list[dict[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for dimension in (
        "overall",
        "tier",
        "heavy_atom_count",
        "rotatable_bond_count",
        "macrocycle",
    ):
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for detail in details:
            label = "all" if dimension == "overall" else detail["strata"][dimension]
            groups[label].append(detail)
        output[dimension] = {}
        for label, members in sorted(groups.items()):
            budgets: dict[str, Any] = {}
            for budget_index, prefix in enumerate(members[0]["prefixes"]):
                selected = [member["prefixes"][budget_index] for member in members]
                mixed_scheduled = sum(item["mixed"]["scheduled"] for item in selected)
                mixed_valid = sum(item["mixed"]["valid"] for item in selected)
                by_method = {}
                for method in METHOD_COUNT_COLUMNS:
                    scheduled = sum(item["methods"][method]["scheduled"] for item in selected)
                    valid = sum(item["methods"][method]["valid"] for item in selected)
                    by_method[method] = {
                        "scheduled": scheduled,
                        "valid": valid,
                        "validity": valid / scheduled if scheduled else None,
                        "median_ceiling_coverage_valid_coordinates": _median_present(
                            [
                                item["methods"][method]["coverage_of_ceiling"][
                                    "valid_coordinates"
                                ]
                                for item in selected
                            ]
                        ),
                        "median_pairwise_rmsd": _median_present(
                            [
                                item["methods"][method]["diversity"][
                                    "mean_pairwise_rmsd"
                                ]
                                for item in selected
                            ]
                        ),
                        "median_marginal_valid_coordinates": _median_present(
                            [
                                item["methods"][method]["marginal_from_previous"][
                                    "valid_coordinates"
                                ]
                                if item["methods"][method]["marginal_from_previous"]
                                is not None
                                else None
                                for item in selected
                            ]
                        ),
                        **{
                            f"median_clusters_rmsd_{threshold:g}": float(
                                np.median(
                                    [
                                        item["methods"][method]["diversity"][
                                            f"clusters_rmsd_{threshold:g}"
                                        ]
                                        for item in selected
                                    ]
                                )
                            )
                            for threshold in RMSD_THRESHOLDS
                        },
                        **{
                            f"median_ceiling_coverage_rmsd_{threshold:g}": _median_present(
                                [
                                    item["methods"][method]["coverage_of_ceiling"][
                                        f"clusters_rmsd_{threshold:g}"
                                    ]
                                    for item in selected
                                ]
                            )
                            for threshold in RMSD_THRESHOLDS
                        },
                        **{
                            f"median_marginal_clusters_rmsd_{threshold:g}": _median_present(
                                [
                                    item["methods"][method]["marginal_from_previous"][
                                        f"clusters_rmsd_{threshold:g}"
                                    ]
                                    if item["methods"][method]["marginal_from_previous"]
                                    is not None
                                    else None
                                    for item in selected
                                ]
                            )
                            for threshold in RMSD_THRESHOLDS
                        },
                    }
                budgets[prefix["budget"]] = {
                    "targets": len(members),
                    "methods": by_method,
                    "mixed": {
                        "scheduled": mixed_scheduled,
                        "valid": mixed_valid,
                        "validity": mixed_valid / mixed_scheduled,
                        "median_pairwise_rmsd": _median_present(
                            [
                                item["mixed"]["diversity"]["mean_pairwise_rmsd"]
                                for item in selected
                            ]
                        ),
                        "median_ceiling_coverage_valid_coordinates": _median_present(
                            [
                                item["mixed"]["coverage_of_ceiling"]["valid_coordinates"]
                                for item in selected
                            ]
                        ),
                        "median_marginal_valid_coordinates": _median_present(
                            [
                                item["mixed"]["marginal_from_previous"][
                                    "valid_coordinates"
                                ]
                                if item["mixed"]["marginal_from_previous"] is not None
                                else None
                                for item in selected
                            ]
                        ),
                        **{
                            f"median_clusters_rmsd_{threshold:g}": float(
                                np.median(
                                    [
                                        item["mixed"]["diversity"][
                                            f"clusters_rmsd_{threshold:g}"
                                        ]
                                        for item in selected
                                    ]
                                )
                            )
                            for threshold in RMSD_THRESHOLDS
                        },
                        **{
                            f"median_marginal_clusters_rmsd_{threshold:g}": _median_present(
                                [
                                    item["mixed"]["marginal_from_previous"][
                                        f"clusters_rmsd_{threshold:g}"
                                    ]
                                    if item["mixed"]["marginal_from_previous"] is not None
                                    else None
                                    for item in selected
                                ]
                            )
                            for threshold in RMSD_THRESHOLDS
                        },
                        **{
                            f"median_ceiling_coverage_rmsd_{threshold:g}": _median_present(
                                [
                                    item["mixed"]["coverage_of_ceiling"][
                                        f"clusters_rmsd_{threshold:g}"
                                    ]
                                    for item in selected
                                ]
                            )
                            for threshold in RMSD_THRESHOLDS
                        },
                    },
                }
            output[dimension][label] = budgets
    return output


def _calibration_subset(
    details: list[dict[str, Any]], *, threshold: float, limit: int
) -> tuple[list[dict[str, Any]], list[float]]:
    scored = []
    all_scores = []
    for detail in details:
        final = detail["prefixes"][-1]["mixed"]
        marginal = final["marginal_from_previous"] or {}
        denominator = max(int(final["diversity"]["clusters_rmsd_1"]), 1)
        score = max(int(marginal.get("clusters_rmsd_1", 0)), 0) / denominator
        all_scores.append(score)
        if score > threshold:
            scored.append(
                {
                    "topology_id": detail["topology_id"],
                    "tier": detail["strata"]["tier"],
                    "heavy_atom_count": detail["heavy_atom_count"],
                    "rotatable_bond_count": detail["rotatable_bond_count"],
                    "macrocycle": detail["macrocycle"],
                    "last_increment_relative_cluster_gain_rmsd_1": score,
                }
            )
    scored.sort(
        key=lambda item: (
            -item["last_increment_relative_cluster_gain_rmsd_1"],
            item["topology_id"],
        )
    )
    if len(scored) <= limit:
        return scored, all_scores
    selected = []
    remaining = list(scored)
    tiers = sorted({item["tier"] for item in remaining})
    for tier in tiers:
        item = next(candidate for candidate in remaining if candidate["tier"] == tier)
        selected.append(item)
        remaining.remove(item)
    selected.extend(remaining[: max(0, limit - len(selected))])
    return selected[:limit], all_scores


def analyze_ceiling_prefixes(
    *,
    ceiling_rows: list[dict[str, str]],
    tiered_rows: list[dict[str, str]],
    qwen_root: Path,
    loqi_root: Path,
    run_id: str | None,
    budgets: tuple[tuple[int, int], ...] = DEFAULT_BUDGETS,
    plateau_relative_cluster_gain: float = 0.05,
    minimum_plateau_fraction: float = 0.9,
    calibration_subset_size: int = 24,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Validate a complete ceiling run and analyze deterministic attempt prefixes."""
    if not ceiling_rows:
        raise ValueError("Ceiling workload is empty")
    if len(ceiling_rows) != len(tiered_rows) or any(
        left["topology_id"] != right["topology_id"]
        for left, right in zip(ceiling_rows, tiered_rows)
    ):
        raise ValueError("Ceiling and tiered workloads do not have identical target order")
    if not budgets or any(qwen < 0 or loqi < 0 for qwen, loqi in budgets):
        raise ValueError("Prefix budgets must be nonnegative")
    if any(
        budgets[index][0] >= budgets[index + 1][0]
        or budgets[index][1] >= budgets[index + 1][1]
        for index in range(len(budgets) - 1)
    ):
        raise ValueError("Both method prefix budgets must be strictly increasing")
    if plateau_relative_cluster_gain < 0:
        raise ValueError("plateau_relative_cluster_gain must be nonnegative")
    if not 0 <= minimum_plateau_fraction <= 1:
        raise ValueError("minimum_plateau_fraction must be in [0, 1]")
    if calibration_subset_size < 1:
        raise ValueError("calibration_subset_size must be positive")
    ceiling_counts = {
        (int(row["qwen_attempts"]), int(row["loqi_attempts"]))
        for row in ceiling_rows
    }
    if len(ceiling_counts) != 1:
        raise ValueError("Ceiling workload must declare one uniform method budget")
    qwen_ceiling, loqi_ceiling = next(iter(ceiling_counts))
    if budgets[-1] != (qwen_ceiling, loqi_ceiling):
        raise ValueError("The final prefix must equal the workload ceiling")
    undeclared_tier_budgets = sorted(
        {
            (int(row["qwen_attempts"]), int(row["loqi_attempts"]))
            for row in tiered_rows
        }
        - set(budgets)
    )
    if undeclared_tier_budgets:
        raise ValueError(
            "Tiered workload contains budgets absent from the prefix analysis: "
            f"{undeclared_tier_budgets}"
        )
    qwen_index = CompleteShardIndex(
        qwen_root,
        method="qwen_1p7b_fsq",
        rows=ceiling_rows,
        run_id=run_id,
    )
    loqi_index = CompleteShardIndex(
        loqi_root,
        method="loqi",
        rows=ceiling_rows,
        run_id=run_id,
    )
    details = []
    for ordinal, (ceiling_row, tiered_row) in enumerate(
        zip(ceiling_rows, tiered_rows)
    ):
        analysis_row = dict(ceiling_row)
        analysis_row["generation_tier"] = tiered_row["generation_tier"]
        details.append(
            {
                "target_ordinal": ordinal,
                "topology_id": analysis_row["topology_id"],
                "heavy_atom_count": int(analysis_row["heavy_atom_count"]),
                "rotatable_bond_count": int(analysis_row["rotatable_bond_count"]),
                "macrocycle": int(analysis_row["macrocycle"]),
                "strata": _strata(analysis_row),
                "prefixes": _prefix_metrics(
                    analysis_row,
                    qwen_index.attempts(ordinal),
                    loqi_index.attempts(ordinal),
                    budgets,
                ),
            }
        )
    calibration, scores = _calibration_subset(
        details,
        threshold=plateau_relative_cluster_gain,
        limit=calibration_subset_size,
    )
    plateau_fraction = float(
        np.mean([score <= plateau_relative_cluster_gain for score in scores])
    )
    summary = {
        "format_version": 1,
        "run_id": run_id,
        "targets": len(details),
        "budgets": [
            {"qwen_attempts": qwen, "loqi_attempts": loqi, "total_attempts": qwen + loqi}
            for qwen, loqi in budgets
        ],
        "stratified": _aggregate_strata(details),
        "coverage_metrics": [
            "valid-coordinate coverage relative to the same molecule's ceiling",
            "greedy heavy-atom RMSD cluster coverage at 0.5, 1.0, 1.5, and 2.0 A "
            "using a deterministic maximum-80-conformer sample",
            "sampled mean pairwise heavy-atom RMSD",
            "sampled mean rotatable-torsion deviation",
        ],
        "plateau_assessment": {
            "metric": "last increment cluster gain at 1.0 A / ceiling clusters",
            "maximum_relative_gain": plateau_relative_cluster_gain,
            "minimum_target_fraction": minimum_plateau_fraction,
            "observed_plateau_fraction": plateau_fraction,
            "median_relative_gain": float(np.median(scores)),
            "calibration_required": plateau_fraction < minimum_plateau_fraction,
            "calibration_subset": calibration,
            "calibration_contract": (
                "run 1,000 attempts per method under a separate run ID; never append "
                "those attempts to the 750/250 primary ceiling"
            ),
        },
        "coordinate_statement": (
            "raw generator output without post-generation physical-energy minimization"
        ),
    }
    return summary, details
