"""Versioned molecule-level generation budgets.

The budget policy is evaluated once against frozen manifest descriptors.  Both
generators consume the resulting explicit counts; they never infer a tier while
running.  Workload CSV rows retain every source-manifest field so downstream QC
and analysis do not need a parallel identity representation.
"""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from casf_benchmark.pilot.identity import file_sha256
from casf_benchmark.pilot.manifest import MANIFEST_COLUMNS, ManifestBuildError, load_manifest

WORKLOAD_SCHEMA_VERSION = 1
WORKLOAD_COLUMNS = MANIFEST_COLUMNS + (
    "workload_schema_version",
    "source_manifest_sha256",
    "budget_policy_version",
    "budget_policy_sha256",
    "method_ratio_qwen",
    "method_ratio_loqi",
    "generation_tier",
    "total_attempts",
    "qwen_attempts",
    "loqi_attempts",
)
DESCRIPTOR_FIELDS = (
    "heavy_atom_count",
    "rotatable_bond_count",
    "macrocycle",
)
METHOD_COUNT_COLUMNS = {
    "qwen_1p7b_fsq": "qwen_attempts",
    "loqi": "loqi_attempts",
}
OPERATORS = {
    "eq": lambda left, right: left == right,
    "ne": lambda left, right: left != right,
    "lt": lambda left, right: left < right,
    "le": lambda left, right: left <= right,
    "gt": lambda left, right: left > right,
    "ge": lambda left, right: left >= right,
}


class BudgetPolicyError(ValueError):
    """A policy is ambiguous, incomplete, or arithmetically invalid."""


@dataclass(frozen=True)
class Condition:
    field: str
    operator: str
    value: int

    def matches(self, descriptors: dict[str, int]) -> bool:
        return bool(OPERATORS[self.operator](descriptors[self.field], self.value))


@dataclass(frozen=True)
class TierRule:
    name: str
    all_conditions: tuple[Condition, ...]
    any_conditions: tuple[Condition, ...]
    total_attempts: int
    qwen_attempts: int
    loqi_attempts: int

    def matches(self, descriptors: dict[str, int]) -> bool:
        all_match = all(condition.matches(descriptors) for condition in self.all_conditions)
        any_match = not self.any_conditions or any(
            condition.matches(descriptors) for condition in self.any_conditions
        )
        return all_match and any_match


@dataclass(frozen=True)
class BudgetPolicy:
    schema_version: int
    policy_version: str
    sha256: str
    qwen_ratio: int
    loqi_ratio: int
    rules: tuple[TierRule, ...]

    def assign(self, row: dict[str, Any]) -> TierRule:
        descriptors = _descriptors(row)
        matches = [rule for rule in self.rules if rule.matches(descriptors)]
        if len(matches) != 1:
            names = [rule.name for rule in matches]
            raise BudgetPolicyError(
                f"{row.get('topology_id', '<row>')} matches {len(matches)} tiers: {names}"
            )
        return matches[0]


def _condition(payload: Any, *, rule_name: str) -> Condition:
    if not isinstance(payload, dict):
        raise BudgetPolicyError(f"Tier {rule_name} condition must be a mapping")
    if set(payload) != {"field", "operator", "value"}:
        raise BudgetPolicyError(
            f"Tier {rule_name} condition requires exactly field, operator, value"
        )
    field = str(payload["field"])
    operator = str(payload["operator"])
    if field not in DESCRIPTOR_FIELDS:
        raise BudgetPolicyError(f"Tier {rule_name} uses unsupported field {field!r}")
    if operator not in OPERATORS:
        raise BudgetPolicyError(f"Tier {rule_name} uses unsupported operator {operator!r}")
    value = payload["value"]
    if isinstance(value, bool) or not isinstance(value, int):
        raise BudgetPolicyError(f"Tier {rule_name} condition values must be integers")
    if value < 0 or (field == "macrocycle" and value not in (0, 1)):
        raise BudgetPolicyError(f"Tier {rule_name} has invalid {field} value {value}")
    return Condition(field, operator, value)


def _rule(payload: Any, *, qwen_ratio: int, loqi_ratio: int) -> TierRule:
    if not isinstance(payload, dict):
        raise BudgetPolicyError("Each tier must be a mapping")
    required = {"name", "match", "total_attempts", "qwen_attempts", "loqi_attempts"}
    if set(payload) != required:
        raise BudgetPolicyError(f"Tier keys must be exactly {sorted(required)}")
    name = str(payload["name"]).strip()
    if not name:
        raise BudgetPolicyError("Tier names must be nonempty")
    match = payload["match"]
    if not isinstance(match, dict) or not set(match).issubset({"all", "any"}):
        raise BudgetPolicyError(f"Tier {name} match must contain only all/any lists")
    all_payload = match.get("all", [])
    any_payload = match.get("any", [])
    if not isinstance(all_payload, list) or not isinstance(any_payload, list):
        raise BudgetPolicyError(f"Tier {name} all/any conditions must be lists")
    all_conditions = tuple(_condition(item, rule_name=name) for item in all_payload)
    any_conditions = tuple(_condition(item, rule_name=name) for item in any_payload)
    counts = []
    for key in ("total_attempts", "qwen_attempts", "loqi_attempts"):
        value = payload[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise BudgetPolicyError(f"Tier {name} {key} must be a nonnegative integer")
        counts.append(value)
    total, qwen, loqi = counts
    if total % 4 != 0:
        raise BudgetPolicyError(f"Tier {name} total {total} is not divisible by four")
    if total % (qwen_ratio + loqi_ratio) != 0:
        raise BudgetPolicyError(
            f"Tier {name} total {total} is not divisible by the declared ratio sum"
        )
    if qwen + loqi != total:
        raise BudgetPolicyError(f"Tier {name} method counts do not sum to total")
    unit = total // (qwen_ratio + loqi_ratio)
    if qwen != qwen_ratio * unit or loqi != loqi_ratio * unit:
        raise BudgetPolicyError(f"Tier {name} method counts do not match the declared ratio")
    return TierRule(name, all_conditions, any_conditions, total, qwen, loqi)


def _representative_domain(rules: tuple[TierRule, ...]) -> dict[str, list[int]]:
    """Values spanning every integer comparison region in the policy."""
    domain: dict[str, set[int]] = {
        "heavy_atom_count": {0},
        "rotatable_bond_count": {0},
        "macrocycle": {0, 1},
    }
    for rule in rules:
        for condition in rule.all_conditions + rule.any_conditions:
            if condition.field == "macrocycle":
                continue
            for candidate in (condition.value - 1, condition.value, condition.value + 1):
                if candidate >= 0:
                    domain[condition.field].add(candidate)
    for field in ("heavy_atom_count", "rotatable_bond_count"):
        domain[field].add(max(domain[field]) + 1)
    return {field: sorted(values) for field, values in domain.items()}


def _validate_partition(rules: tuple[TierRule, ...]) -> None:
    domain = _representative_domain(rules)
    for heavy, rotors, macrocycle in itertools.product(
        domain["heavy_atom_count"],
        domain["rotatable_bond_count"],
        domain["macrocycle"],
    ):
        descriptors = {
            "heavy_atom_count": heavy,
            "rotatable_bond_count": rotors,
            "macrocycle": macrocycle,
        }
        matches = [rule.name for rule in rules if rule.matches(descriptors)]
        if len(matches) != 1:
            raise BudgetPolicyError(
                "Policy tiers do not form an exact partition at "
                f"{descriptors}: matched {matches}"
            )


def load_budget_policy(path: Path) -> BudgetPolicy:
    path = Path(path)
    raw = path.read_bytes()
    payload = yaml.safe_load(raw)
    if not isinstance(payload, dict):
        raise BudgetPolicyError(f"{path} must contain a mapping")
    required = {"schema_version", "policy_version", "method_ratio", "tiers"}
    if set(payload) != required:
        raise BudgetPolicyError(f"Policy keys must be exactly {sorted(required)}")
    if payload["schema_version"] != WORKLOAD_SCHEMA_VERSION:
        raise BudgetPolicyError(f"Unsupported policy schema {payload['schema_version']!r}")
    version = str(payload["policy_version"]).strip()
    if not version:
        raise BudgetPolicyError("policy_version must be nonempty")
    ratio = payload["method_ratio"]
    if not isinstance(ratio, dict) or set(ratio) != {"qwen", "loqi"}:
        raise BudgetPolicyError("method_ratio must contain exactly qwen and loqi")
    qwen_ratio, loqi_ratio = ratio["qwen"], ratio["loqi"]
    if any(isinstance(value, bool) or not isinstance(value, int) or value < 1 for value in ratio.values()):
        raise BudgetPolicyError("method_ratio values must be positive integers")
    tiers = payload["tiers"]
    if not isinstance(tiers, list) or not tiers:
        raise BudgetPolicyError("tiers must be a nonempty list")
    rules = tuple(
        _rule(item, qwen_ratio=qwen_ratio, loqi_ratio=loqi_ratio) for item in tiers
    )
    names = [rule.name for rule in rules]
    if len(set(names)) != len(names):
        raise BudgetPolicyError("Tier names must be unique")
    _validate_partition(rules)
    return BudgetPolicy(
        schema_version=WORKLOAD_SCHEMA_VERSION,
        policy_version=version,
        sha256=hashlib.sha256(raw).hexdigest(),
        qwen_ratio=qwen_ratio,
        loqi_ratio=loqi_ratio,
        rules=rules,
    )


def _descriptors(row: dict[str, Any]) -> dict[str, int]:
    values: dict[str, int] = {}
    for field in DESCRIPTOR_FIELDS:
        try:
            value = int(row[field])
        except (KeyError, TypeError, ValueError) as exc:
            raise BudgetPolicyError(f"Invalid or missing descriptor {field}") from exc
        if value < 0 or (field == "macrocycle" and value not in (0, 1)):
            raise BudgetPolicyError(f"Invalid descriptor {field}={value}")
        values[field] = value
    return values


def workload_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    tiers: dict[str, dict[str, int]] = {}
    totals = {"targets": 0, "total_attempts": 0, "qwen_attempts": 0, "loqi_attempts": 0}
    for row in rows:
        name = str(row["generation_tier"])
        entry = tiers.setdefault(
            name,
            {"targets": 0, "total_attempts": 0, "qwen_attempts": 0, "loqi_attempts": 0},
        )
        entry["targets"] += 1
        totals["targets"] += 1
        for key in ("total_attempts", "qwen_attempts", "loqi_attempts"):
            value = int(row[key])
            entry[key] += value
            totals[key] += value
    return {"by_tier": tiers, "totals": totals}


def materialize_workload(
    manifest_path: Path,
    policy_path: Path,
    output_path: Path,
    *,
    summary_path: Path | None = None,
) -> dict[str, Any]:
    source_rows = load_manifest(manifest_path)
    source_sha = file_sha256(str(manifest_path))
    policy = load_budget_policy(policy_path)
    rows: list[dict[str, Any]] = []
    for source in source_rows:
        rule = policy.assign(source)
        row: dict[str, Any] = dict(source)
        row.update(
            {
                "workload_schema_version": WORKLOAD_SCHEMA_VERSION,
                "source_manifest_sha256": source_sha,
                "budget_policy_version": policy.policy_version,
                "budget_policy_sha256": policy.sha256,
                "method_ratio_qwen": policy.qwen_ratio,
                "method_ratio_loqi": policy.loqi_ratio,
                "generation_tier": rule.name,
                "total_attempts": rule.total_attempts,
                "qwen_attempts": rule.qwen_attempts,
                "loqi_attempts": rule.loqi_attempts,
            }
        )
        rows.append(row)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=WORKLOAD_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, output_path)
    summary = {
        "workload_schema_version": WORKLOAD_SCHEMA_VERSION,
        "workload_path": str(output_path),
        "workload_sha256": file_sha256(str(output_path)),
        "source_manifest_path": str(manifest_path),
        "source_manifest_sha256": source_sha,
        "budget_policy_path": str(policy_path),
        "budget_policy_version": policy.policy_version,
        "budget_policy_sha256": policy.sha256,
        **workload_summary(rows),
    }
    if summary_path is not None:
        summary_path = Path(summary_path)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_summary = summary_path.with_suffix(summary_path.suffix + ".tmp")
        temporary_summary.write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.replace(temporary_summary, summary_path)
    return summary


def load_workload(path: Path, *, validate_rows: bool = True) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != WORKLOAD_COLUMNS:
            raise ManifestBuildError(f"Unexpected workload columns in {path}")
        rows = list(reader)
    if validate_rows:
        validate_workload_rows(rows)
    return rows


def validate_workload_rows(rows: list[dict[str, str]]) -> None:
    if not rows:
        raise BudgetPolicyError("Workload must contain at least one row")
    seen: set[str] = set()
    policy_versions: set[str] = set()
    policy_hashes: set[str] = set()
    source_hashes: set[str] = set()
    ratios: set[tuple[int, int]] = set()
    for row in rows:
        identity = row["topology_id"]
        if identity in seen:
            raise BudgetPolicyError(f"Duplicate workload topology_id {identity}")
        seen.add(identity)
        if int(row["workload_schema_version"]) != WORKLOAD_SCHEMA_VERSION:
            raise BudgetPolicyError(f"Unsupported workload schema for {identity}")
        policy_versions.add(row["budget_policy_version"])
        policy_hashes.add(row["budget_policy_sha256"])
        source_hashes.add(row["source_manifest_sha256"])
        counts = [int(row[key]) for key in ("total_attempts", "qwen_attempts", "loqi_attempts")]
        total, qwen, loqi = counts
        qwen_ratio = int(row["method_ratio_qwen"])
        loqi_ratio = int(row["method_ratio_loqi"])
        ratios.add((qwen_ratio, loqi_ratio))
        if any(value < 0 for value in counts):
            raise BudgetPolicyError(f"Negative budget for {identity}")
        if qwen_ratio < 1 or loqi_ratio < 1:
            raise BudgetPolicyError(f"Invalid method ratio for {identity}")
        ratio_sum = qwen_ratio + loqi_ratio
        if total % 4 != 0 or total % ratio_sum != 0 or qwen + loqi != total:
            raise BudgetPolicyError(f"Invalid materialized budget for {identity}")
        unit = total // ratio_sum
        if qwen != unit * qwen_ratio or loqi != unit * loqi_ratio:
            raise BudgetPolicyError(f"Materialized split does not match its ratio for {identity}")
        _descriptors(row)
    if (
        len(policy_versions) != 1
        or len(policy_hashes) != 1
        or len(source_hashes) != 1
        or len(ratios) != 1
    ):
        raise BudgetPolicyError("Workload mixes policy versions, ratios, or source/policy hashes")


def validate_workload(
    path: Path,
    *,
    policy_path: Path | None = None,
    source_manifest_path: Path | None = None,
) -> dict[str, Any]:
    rows = load_workload(path)
    if policy_path is not None:
        policy = load_budget_policy(policy_path)
        if any(row["budget_policy_sha256"] != policy.sha256 for row in rows):
            raise BudgetPolicyError("Workload policy hash does not match the policy file")
        if any(row["budget_policy_version"] != policy.policy_version for row in rows):
            raise BudgetPolicyError("Workload policy version does not match the policy file")
        if any(
            (int(row["method_ratio_qwen"]), int(row["method_ratio_loqi"]))
            != (policy.qwen_ratio, policy.loqi_ratio)
            for row in rows
        ):
            raise BudgetPolicyError("Workload method ratio does not match the policy file")
        for row in rows:
            rule = policy.assign(row)
            actual = (
                row["generation_tier"],
                int(row["total_attempts"]),
                int(row["qwen_attempts"]),
                int(row["loqi_attempts"]),
            )
            expected = (
                rule.name,
                rule.total_attempts,
                rule.qwen_attempts,
                rule.loqi_attempts,
            )
            if actual != expected:
                raise BudgetPolicyError(f"Materialized budget mismatch for {row['topology_id']}")
    if source_manifest_path is not None:
        digest = file_sha256(str(source_manifest_path))
        if any(row["source_manifest_sha256"] != digest for row in rows):
            raise BudgetPolicyError("Workload source hash does not match the source manifest")
    return {
        "workload_sha256": file_sha256(str(path)),
        "budget_policy_version": rows[0]["budget_policy_version"],
        "budget_policy_sha256": rows[0]["budget_policy_sha256"],
        "source_manifest_sha256": rows[0]["source_manifest_sha256"],
        **workload_summary(rows),
    }


def method_attempts(row: dict[str, Any], method: str, fixed_override: int | None = None) -> int:
    if method not in METHOD_COUNT_COLUMNS:
        raise ValueError(f"Unknown generation method {method!r}")
    if fixed_override is not None:
        count = int(fixed_override)
        if count < 0:
            raise ValueError("fixed attempt override must be nonnegative")
        return count
    column = METHOD_COUNT_COLUMNS[method]
    if column not in row or str(row[column]).strip() == "":
        raise ValueError(
            f"Row {row.get('topology_id', '<row>')} has no {column}; "
            "use a materialized workload or an explicit fixed-count override"
        )
    count = int(row[column])
    if count < 0:
        raise ValueError(f"Negative {column} for {row.get('topology_id', '<row>')}")
    return count
