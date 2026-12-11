#!/usr/bin/env python3
"""Profile one frozen LoQI ligand and report aggregated CPU/CUDA operators."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import yaml

from casf_benchmark.pilot.loqi import LoqiGenerator
from casf_benchmark.pilot.schema import plan_attempts
from casf_benchmark.pilot.workload import load_workload


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def _event_time(event: Any, name: str) -> float:
    value = getattr(event, name, None)
    if value is None and "device" in name:
        value = getattr(event, name.replace("device", "cuda"), 0.0)
    return float(value or 0.0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generator-config", type=Path, required=True)
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--target-index", type=int, required=True)
    parser.add_argument("--attempts", type=int, required=True)
    parser.add_argument("--preprofile-repetitions", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import torch
    from torch.profiler import ProfilerActivity, profile

    if not torch.cuda.is_available():
        raise RuntimeError("LoQI operator profiling requires an assigned CUDA GPU")
    rows = load_workload(args.workload)
    row = rows[args.target_index]
    config = yaml.safe_load(args.generator_config.read_text(encoding="utf-8"))
    config["artifact_root"] = os.environ["CASF_ARTIFACT_ROOT"]
    generator = LoqiGenerator(config)
    warmup_spec = plan_attempts(
        [row], method="loqi", n_attempts=1, ordinal_offset=args.target_index
    )[0]
    generator.warmup(warmup_spec)
    specs = plan_attempts(
        [row],
        method="loqi",
        n_attempts=args.attempts,
        ordinal_offset=args.target_index,
    )

    if args.preprofile_repetitions < 0:
        raise ValueError("preprofile repetitions must be nonnegative")
    preprofile_started = time.perf_counter()
    for _ in range(args.preprofile_repetitions):
        preprofile_results = generator.generate(specs)
        preprofile_failures = [
            result for result in preprofile_results if result.coords is None
        ]
        if preprofile_failures:
            raise RuntimeError(
                "preprofile generation produced "
                f"{len(preprofile_failures)} failures"
            )
    torch.cuda.synchronize()
    preprofile_seconds = time.perf_counter() - preprofile_started

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        results = generator.generate(specs)
    torch.cuda.synchronize()
    wall_seconds = time.perf_counter() - started
    failures = [result for result in results if result.coords is None]
    if failures:
        raise RuntimeError(f"profile generation produced {len(failures)} failures")

    events = []
    for event in prof.key_averages():
        events.append(
            {
                "key": str(event.key),
                "count": int(event.count),
                "self_cpu_time_us": _event_time(event, "self_cpu_time_total"),
                "cpu_time_us": _event_time(event, "cpu_time_total"),
                "self_device_time_us": _event_time(
                    event, "self_device_time_total"
                ),
                "device_time_us": _event_time(event, "device_time_total"),
            }
        )
    events.sort(key=lambda item: item["self_device_time_us"], reverse=True)
    payload = {
        "format_version": 1,
        "status": "complete",
        "generator_config": str(args.generator_config.resolve()),
        "config": config,
        "workload": str(args.workload.resolve()),
        "target_index": args.target_index,
        "topology_id": row["topology_id"],
        "total_atom_count": int(row["total_atom_count"]),
        "attempts": args.attempts,
        "successes": len(results),
        "preprofile_repetitions": args.preprofile_repetitions,
        "preprofile_seconds": preprofile_seconds,
        "wall_seconds": wall_seconds,
        "attempts_per_second": len(results) / wall_seconds,
        "peak_gpu_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "timings": generator.timing_snapshot(),
        "device": torch.cuda.get_device_properties(0).name,
        "torch_version": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "operators_by_self_device_time": events,
        "profiler_table": prof.key_averages().table(
            sort_by="self_cuda_time_total", row_limit=80
        ),
    }
    _write_json(args.output, payload)
    print(
        json.dumps(
            {
                key: payload[key]
                for key in (
                    "status",
                    "target_index",
                    "total_atom_count",
                    "attempts",
                    "wall_seconds",
                    "attempts_per_second",
                    "peak_gpu_allocated_bytes",
                )
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
