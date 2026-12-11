"""Checksummed expected-byte policy for bounded production shards."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import yaml

from casf_benchmark.pilot.identity import file_sha256
from casf_benchmark.pilot.scheduler import METHODS


def load_shard_sizing(path: Path, method: str) -> dict[str, Any]:
    path = Path(path)
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or int(payload.get("schema_version", 0)) != 1:
        raise ValueError("Shard sizing policy must have schema_version: 1")
    if method not in METHODS:
        raise ValueError(f"Unsupported shard sizing method {method!r}")
    target = int(payload["target_shard_bytes"])
    minimum = int(payload["minimum_shard_bytes"])
    maximum = int(payload["maximum_shard_bytes"])
    if not 0 < minimum <= target <= maximum:
        raise ValueError("Shard byte bounds must satisfy 0 < minimum <= target <= maximum")
    declaration = payload.get("methods", {}).get(method)
    if not isinstance(declaration, dict):
        raise ValueError(f"Shard sizing policy has no declaration for {method}")
    expected_bytes = int(declaration["expected_bytes_per_attempt"])
    max_items = int(declaration["max_items_per_shard"])
    if expected_bytes < 1 or max_items < 1:
        raise ValueError("Expected bytes and maximum items must be positive")
    max_attempts = max(1, math.ceil(target / expected_bytes))
    if declaration.get("max_attempts_per_shard") is not None:
        explicit_cap = int(declaration["max_attempts_per_shard"])
        if explicit_cap < 1:
            raise ValueError("Explicit maximum attempts must be positive")
        max_attempts = min(max_attempts, explicit_cap)
    return {
        "schema_version": 1,
        "policy_path": str(path.resolve()),
        "policy_sha256": file_sha256(str(path)),
        "method": method,
        "target_shard_bytes": target,
        "minimum_shard_bytes": minimum,
        "maximum_shard_bytes": maximum,
        "expected_bytes_per_attempt": expected_bytes,
        "max_attempts_per_shard": max_attempts,
        "max_items_per_shard": max_items,
        "estimated_bytes_at_attempt_cap": max_attempts * expected_bytes,
        "measurement_source": str(declaration["measurement_source"]),
        "bounded_chunk_reason": declaration.get("bounded_chunk_reason"),
    }
