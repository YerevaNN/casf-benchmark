"""Shard a manifest and store one result per planned attempt."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

from casf_benchmark.pilot.schema import AttemptResult, plan_attempts
from casf_benchmark.pilot.workload import method_attempts
from casf_benchmark.pilot.storage import (
    IncrementalShardWriter,
    completed_topology_ids,
    discard_partial,
    validate_completed_shard,
    write_columnar_npz,
)


def shard_rows(rows: list[dict[str, str]], molecules_per_shard: int) -> list[list[dict[str, str]]]:
    if molecules_per_shard < 1:
        raise ValueError("molecules_per_shard must be positive")
    return [
        rows[start : start + molecules_per_shard]
        for start in range(0, len(rows), molecules_per_shard)
    ]


def shard_rows_by_attempts(
    rows: list[dict[str, str]],
    *,
    method: str,
    max_attempts_per_shard: int,
    n_attempts: int | None = None,
) -> list[list[dict[str, str]]]:
    """Greedily bound shards by declared method attempts, never splitting a target."""
    if max_attempts_per_shard < 1:
        raise ValueError("max_attempts_per_shard must be positive")
    planned: list[list[dict[str, str]]] = []
    current: list[dict[str, str]] = []
    current_attempts = 0
    for row in rows:
        count = method_attempts(row, method, fixed_override=n_attempts)
        if current and current_attempts + count > max_attempts_per_shard:
            planned.append(current)
            current = []
            current_attempts = 0
        current.append(row)
        current_attempts += count
    if current:
        planned.append(current)
    return planned


def _planned_shards(
    rows: list[dict[str, str]],
    *,
    method: str | None,
    molecules_per_shard: int | None,
    max_attempts_per_shard: int | None,
    n_attempts: int | None,
) -> list[tuple[str, int, list[dict[str, str]]]]:
    if max_attempts_per_shard is not None:
        if method is None:
            raise ValueError("method is required for attempt-bounded shards")
        chunks = shard_rows_by_attempts(
            rows,
            method=method,
            max_attempts_per_shard=max_attempts_per_shard,
            n_attempts=n_attempts,
        )
    else:
        chunks = shard_rows(rows, int(molecules_per_shard or 0))
    planned = []
    offset = 0
    for index, chunk in enumerate(chunks):
        planned.append((f"shard_{index:05d}", offset, chunk))
        offset += len(chunk)
    return planned


def run_shard(
    rows: list[dict[str, str]],
    *,
    method: str,
    n_attempts: int | None = None,
    generate,
    output_dir: Path,
    shard_id: str,
    run_id: str,
    config: dict,
    ordinal_offset: int = 0,
    also_write_npz: bool = False,
    timing_supplier: Callable[[], dict] | None = None,
) -> Path | None:
    """Generate one target buffer at a time into an incremental partial shard."""
    output_dir = Path(output_dir)
    destination = output_dir / shard_id
    counts = [method_attempts(row, method, fixed_override=n_attempts) for row in rows]
    if destination.is_dir() and (destination / "shard.json").is_file():
        validate_completed_shard(
            destination,
            rows=rows,
            method=method,
            ordinal_offset=ordinal_offset,
            method_counts=counts,
            run_id=run_id,
        )
        return None
    discard_partial(Path(str(destination) + ".partial"))
    targets = []
    for index, (row, count) in enumerate(zip(rows, counts)):
        targets.append({
            "topology_id": row["topology_id"],
            "target_ordinal": ordinal_offset + index,
            "heavy_atom_count": int(row["heavy_atom_count"]),
            "total_atom_count": int(row["total_atom_count"]),
            "rotatable_bond_count": int(row["rotatable_bond_count"]),
            "method_attempts": count,
            "total_attempts": int(row["total_attempts"]) if "total_attempts" in row else count,
            "qwen_attempts": int(row["qwen_attempts"]) if "qwen_attempts" in row else (count if method == "qwen_1p7b_fsq" else 0),
            "loqi_attempts": int(row["loqi_attempts"]) if "loqi_attempts" in row else (count if method == "loqi" else 0),
            "generation_tier": row.get("generation_tier"),
        })
    writer = IncrementalShardWriter(
        destination,
        expected_attempts=sum(counts),
        run_id=run_id,
        method=method,
        shard_id=shard_id,
        targets=targets,
        config={key: value for key, value in config.items() if key != "timings"},
    )
    retained_results: list[AttemptResult] | None = [] if also_write_npz else None
    run_started = time.perf_counter()
    generate_seconds = 0.0
    try:
        for index, row in enumerate(rows):
            specs = plan_attempts(
                [row],
                method=method,
                n_attempts=n_attempts,
                ordinal_offset=ordinal_offset + index,
            )
            generate_started = time.perf_counter()
            results: list[AttemptResult] = list(generate(specs))
            generate_seconds += time.perf_counter() - generate_started
            expected_keys = [
                (spec.target_ordinal, spec.attempt_index) for spec in specs
            ]
            actual_keys = [
                (result.spec.target_ordinal, result.spec.attempt_index)
                for result in results
            ]
            if actual_keys != expected_keys:
                raise RuntimeError(
                    f"{method} dropped, duplicated, or reordered attempt indexes for "
                    f"{row['topology_id']}"
                )
            writer.append(results)
            if retained_results is not None:
                retained_results.extend(results)
        timings = {
            "wall_seconds": time.perf_counter() - run_started,
            "generate_seconds": generate_seconds,
        }
        for key, value in config.get("timings", {}).items():
            timings.setdefault(key, value)
        if timing_supplier is not None:
            timings.update(timing_supplier())
        path = writer.finalize(timings=timings)
    except Exception:
        writer.close_incomplete()
        raise
    if also_write_npz:
        write_columnar_npz(output_dir / f"{shard_id}.columnar.npz", retained_results or [])
    return path


def pending_shards(
    rows: list[dict[str, str]],
    method_root: Path,
    molecules_per_shard: int | None = None,
    *,
    method: str | None = None,
    n_attempts: int | None = None,
    max_attempts_per_shard: int | None = None,
    run_id: str | None = None,
) -> list[tuple[str, int, list[dict[str, str]]]]:
    planned = _planned_shards(
        rows,
        method=method,
        molecules_per_shard=molecules_per_shard,
        max_attempts_per_shard=max_attempts_per_shard,
        n_attempts=n_attempts,
    )
    if method is None:
        done = completed_topology_ids(method_root)
        return [
            item
            for item in planned
            if not all(row["topology_id"] in done for row in item[2])
        ]
    pending = []
    for shard_id, offset, shard in planned:
        destination = Path(method_root) / shard_id
        if destination.exists():
            counts = [
                method_attempts(row, method, fixed_override=n_attempts) for row in shard
            ]
            validate_completed_shard(
                destination,
                rows=shard,
                method=method,
                ordinal_offset=offset,
                method_counts=counts,
                run_id=run_id,
            )
            continue
        pending.append((shard_id, offset, shard))
    return pending


def apply_batch_overrides(
    config: dict,
    *,
    batch_size: int | None = None,
    reference_batch_size: int | None = None,
) -> dict:
    """Return a copy of ``config`` with optional batch overrides applied.

    Tuning jobs pass these instead of editing the frozen pilot YAML. A changed
    batch size is a different sample and must use its own run id.
    """
    updated = dict(config)
    if batch_size is not None:
        updated["batch_size"] = int(batch_size)
    if reference_batch_size is not None:
        updated["reference_batch_size"] = int(reference_batch_size)
    return updated


def write_run_stamp(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
