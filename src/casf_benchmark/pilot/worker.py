"""Resident queue worker that writes bounded immutable mixed-method shards."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

from casf_benchmark.pilot.identity import file_sha256
from casf_benchmark.pilot.scheduler import QueueState, WorkItem
from casf_benchmark.pilot.schema import plan_attempts
from casf_benchmark.pilot.storage import (
    IncrementalShardWriter,
    ShardError,
    discard_partial,
    validate_binary_shard,
)


def shard_tree_sha256(path: Path) -> str:
    entries = []
    for file_path in sorted(Path(path).rglob("*")):
        if file_path.is_file():
            entries.append(
                {
                    "path": file_path.relative_to(path).as_posix(),
                    "size": file_path.stat().st_size,
                    "sha256": file_sha256(str(file_path)),
                }
            )
    payload = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _specs(item: WorkItem, *, seed_namespace: str):
    all_specs = plan_attempts(
        [item.row],
        method=item.method,
        ordinal_offset=item.target_ordinal,
        seed_namespace=seed_namespace,
    )
    chosen = all_specs[item.attempt_start : item.attempt_stop]
    if [spec.attempt_index for spec in chosen] != list(
        range(item.attempt_start, item.attempt_stop)
    ):
        raise RuntimeError(f"Work item range is outside its declared budget: {item.item_id}")
    return chosen


def _target(item: WorkItem) -> dict[str, Any]:
    row = item.row
    return {
        "topology_id": item.topology_id,
        "target_ordinal": item.target_ordinal,
        "heavy_atom_count": int(row["heavy_atom_count"]),
        "total_atom_count": int(row["total_atom_count"]),
        "rotatable_bond_count": int(row["rotatable_bond_count"]),
        "method_attempts": item.n_attempts,
        "attempt_start": item.attempt_start,
        "attempt_stop": item.attempt_stop,
        "total_attempts": int(row["total_attempts"]),
        "qwen_attempts": int(row["qwen_attempts"]),
        "loqi_attempts": int(row["loqi_attempts"]),
        "generation_tier": row["generation_tier"],
    }


def validate_work_item_shard(
    path: Path,
    *,
    items: list[WorkItem],
    method: str,
    run_id: str,
) -> dict[str, Any]:
    meta, records = validate_binary_shard(path)
    if meta.get("method") != method or meta.get("run_id") != run_id:
        raise ShardError(f"Method or run mismatch in {path}")
    targets = meta.get("targets")
    if not isinstance(targets, list) or len(targets) != len(items):
        raise ShardError(f"Work-item target count mismatch in {path}")
    expected: dict[int, list[int]] = {}
    for item in items:
        expected.setdefault(item.target_ordinal, []).extend(
            range(item.attempt_start, item.attempt_stop)
        )
    for ordinal, attempt_ids in expected.items():
        if len(attempt_ids) != len(set(attempt_ids)):
            raise ShardError(f"Overlapping work-item attempts for target {ordinal}")
    observed: dict[int, list[int]] = {ordinal: [] for ordinal in expected}
    for record in records:
        ordinal = int(record["target_ordinal"])
        if ordinal not in observed:
            raise ShardError(f"Unexpected target ordinal {ordinal} in {path}")
        observed[ordinal].append(int(record["attempt_index"]))
    for target, item in zip(targets, items):
        if (
            target.get("topology_id") != item.topology_id
            or int(target.get("target_ordinal", -1)) != item.target_ordinal
            or int(target.get("attempt_start", -1)) != item.attempt_start
            or int(target.get("attempt_stop", -1)) != item.attempt_stop
            or int(target.get("method_attempts", -1)) != item.n_attempts
        ):
            raise ShardError(f"Work-item metadata mismatch for {item.item_id}")
    for ordinal, attempt_ids in expected.items():
        if sorted(observed[ordinal]) != sorted(attempt_ids):
            raise ShardError(
                f"Missing or duplicate work-item attempts for target {ordinal}"
            )
    return meta


def _snapshot(generator: Any) -> dict[str, Any]:
    if hasattr(generator, "timing_snapshot"):
        return dict(generator.timing_snapshot())
    return {
        "model_generate_seconds": getattr(generator, "generate_seconds", 0.0),
        "decode_seconds": getattr(generator, "decode_seconds", 0.0),
        "load_seconds": getattr(generator, "load_seconds", None),
        "warmup_seconds": getattr(generator, "warmup_seconds", None),
    }


def _snapshot_delta(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    result = {}
    for key, value in after.items():
        previous = before.get(key)
        cumulative = (
            key.endswith("_seconds")
            or key.endswith("_tokens")
            or (key.endswith("_bytes") and not key.startswith("peak_"))
            or key in {"output_tokens", "fsq_batches", "double_buffer_chunks"}
        ) and key not in {"load_seconds", "warmup_seconds"}
        if cumulative and isinstance(value, (int, float)) and isinstance(
            previous, (int, float)
        ):
            result[key] = value - previous
        elif isinstance(value, dict) and isinstance(previous, dict):
            result[key] = {
                item_key: item_value
                for item_key, item_value in value.items()
                if previous.get(item_key) != item_value
            }
        else:
            result[key] = value
    return result


def _shard_id(items: list[WorkItem]) -> str:
    digest = hashlib.sha256("\n".join(item.item_id for item in items).encode()).hexdigest()
    return (
        f"shard_{items[0].target_ordinal:07d}_{items[-1].target_ordinal:07d}_"
        f"{digest[:12]}"
    )


def run_claimed_shard(
    state: QueueState,
    items: list[WorkItem],
    *,
    worker_id: str,
    generator: Any,
    spool_root: Path,
    run_id: str,
    config: dict[str, Any],
    lease_seconds: int = 3600,
) -> dict[str, Any]:
    if not items:
        raise ValueError("Cannot run an empty claimed shard")
    method = items[0].method
    if any(item.method != method for item in items):
        raise ValueError("One shard cannot mix methods")
    if any(item.config_hash != items[0].config_hash for item in items):
        raise ValueError("One shard cannot mix generator configuration hashes")
    configured_hash = str(config.get("config_hash") or "")
    if configured_hash and configured_hash != items[0].config_hash:
        raise ValueError(
            f"Claimed config hash {items[0].config_hash} differs from {configured_hash}"
        )
    shard_id = _shard_id(items)
    production_storage = config.get("production_storage") == "parquet_zarr_v1"
    output_root = (
        Path(spool_root) / run_id / "generated_dataset" / "shards"
        if production_storage
        else Path(spool_root) / run_id / worker_id / method
    )
    output_root.mkdir(parents=True, exist_ok=True)
    destination = output_root / shard_id
    item_ids = [item.item_id for item in items]
    relative = destination.relative_to(Path(spool_root)).as_posix()
    if destination.is_dir() and (destination / "shard.json").is_file():
        validate_work_item_shard(
            destination, items=items, method=method, run_id=run_id
        )
        if production_storage:
            from casf_benchmark.pilot.production_storage import (
                validate_production_layout,
            )

            validate_production_layout(destination)
        digest = shard_tree_sha256(destination)
        state.complete(
            item_ids,
            worker_id,
            shard_path=relative,
            shard_sha256=digest,
        )
        return {"status": "recovered_complete", "shard": relative, "sha256": digest}
    partial = destination.with_name(destination.name + ".partial")
    discard_partial(partial)
    writer = IncrementalShardWriter(
        destination,
        expected_attempts=sum(item.n_attempts for item in items),
        run_id=run_id,
        method=method,
        shard_id=shard_id,
        targets=[_target(item) for item in items],
        config={
            **config,
            "queue_manifest_sha256": state.summary()["queue_manifest_sha256"],
            "worker_id": worker_id,
            "work_item_ids": item_ids,
        },
    )
    before = _snapshot(generator)
    started = time.perf_counter()
    capture_active = False
    try:
        if production_storage and method == "qwen_1p7b_fsq" and hasattr(
            generator, "begin_token_capture"
        ):
            generator.begin_token_capture(
                writer.partial / "token_streams" / "token_ids.jsonl",
                capture_all=all(item.batch_group == "optimization" for item in items),
                audit_percent=int(config.get("token_audit_percent", 1)),
            )
            capture_active = True
        work_batches: list[tuple[list[WorkItem], list[Any]]] = []
        if (
            method == "qwen_1p7b_fsq"
            and config.get("ligand_scheduling") == "limited_mixed"
        ):
            work_batches.append(
                (
                    items,
                    [
                        spec
                        for item in items
                        for spec in _specs(item, seed_namespace=run_id)
                    ],
                )
            )
        else:
            work_batches.extend(
                ([item], _specs(item, seed_namespace=run_id)) for item in items
            )
        for batch_items, specs in work_batches:
            results = list(generator.generate(specs))
            expected = [
                (spec.target_ordinal, spec.attempt_index) for spec in specs
            ]
            actual = [
                (result.spec.target_ordinal, result.spec.attempt_index)
                for result in results
            ]
            if actual != expected:
                raise RuntimeError(
                    f"{method} dropped, duplicated, or reordered "
                    f"{','.join(item.item_id for item in batch_items)}"
                )
            writer.append(results)
            refreshed = state.heartbeat(worker_id, lease_seconds=lease_seconds)
            if refreshed < len(items):
                raise RuntimeError(
                    f"Lease heartbeat refreshed {refreshed} of {len(items)} items"
                )
        timings = {
            "wall_seconds": time.perf_counter() - started,
            **_snapshot_delta(before, _snapshot(generator)),
        }
        if capture_active:
            generator.end_token_capture()
            capture_active = False
        sidecar_writer = None
        if production_storage:
            from casf_benchmark.pilot.production_storage import write_production_layout

            sidecar_writer = lambda partial, meta: write_production_layout(
                partial, meta, items=items
            )
        writer.finalize(timings=timings, sidecar_writer=sidecar_writer)
        validate_work_item_shard(
            destination, items=items, method=method, run_id=run_id
        )
        if production_storage:
            from casf_benchmark.pilot.production_storage import (
                validate_production_layout,
            )

            validate_production_layout(destination)
        digest = shard_tree_sha256(destination)
        state.complete(
            item_ids,
            worker_id,
            shard_path=relative,
            shard_sha256=digest,
        )
    except Exception as exc:
        if capture_active:
            generator.end_token_capture()
        writer.close_incomplete()
        state.release(worker_id, item_ids, f"{type(exc).__name__}: {str(exc)[:300]}")
        raise
    return {
        "status": "complete",
        "method": method,
        "worker_id": worker_id,
        "shard": relative,
        "sha256": digest,
        "items": item_ids,
        "attempts": sum(item.n_attempts for item in items),
    }
