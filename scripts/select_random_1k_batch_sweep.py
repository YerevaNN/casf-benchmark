#!/usr/bin/env python3
"""Select memory-safe random-1k batch finalists from completed screen reports."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _peak_hbm(report: dict) -> int:
    keys = (
        "peak_gpu_hbm_bytes",
        "peak_fsq_decode_gpu_hbm_bytes",
        "peak_gpu_allocated_bytes",
    )
    return max(
        int(result.get("timings", {}).get(key) or 0)
        for result in report["results"]
        for key in keys
    )


def _candidate(path: Path) -> dict:
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("status") != "complete":
        raise ValueError(f"incomplete benchmark report: {path}")
    total_hbm = int(report["hardware"]["gpus"][0]["total_memory_bytes"])
    peak_hbm = _peak_hbm(report)
    summary = report["summary"]
    return {
        "method": report["method"],
        "config_id": report["config_id"],
        "config": report["config"],
        "attempts": int(summary["attempts"]),
        "successes": int(summary["successes"]),
        "success_rate": float(summary["success_rate"]),
        "node_seconds": float(summary["node_seconds"]),
        "valid_sets_per_node_second": float(
            summary["valid_sets_per_node_second"]
        ),
        "scheduled_attempts_per_node_second": (
            float(summary["attempts"]) / float(summary["node_seconds"])
        ),
        "observed_peak_hbm_bytes": peak_hbm,
        "total_hbm_bytes": total_hbm,
        "free_hbm_fraction": 1.0 - peak_hbm / total_hbm,
        "report": str(path.resolve()),
        "report_sha256": _sha256(path),
    }


def _select(
    candidates: list[dict],
    method: str,
    maximum_hbm_fraction: float,
    *,
    required_precision: str | None = None,
) -> dict:
    eligible = [
        item
        for item in candidates
        if item["method"] == method
        and item["observed_peak_hbm_bytes"]
        <= maximum_hbm_fraction * item["total_hbm_bytes"]
        and (
            required_precision is None
            or item["config"].get("precision") == required_precision
        )
    ]
    if len(eligible) < 2:
        raise ValueError(f"need at least two memory-safe {method} candidates")
    return max(eligible, key=lambda item: item["valid_sets_per_node_second"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen-root", type=Path, required=True)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--maximum-hbm-fraction", type=float, default=0.90)
    parser.add_argument("--loqi-required-precision", default="float32")
    args = parser.parse_args()
    if not 0.0 < args.maximum_hbm_fraction < 1.0:
        raise ValueError("--maximum-hbm-fraction must be between zero and one")
    paths = sorted(
        args.screen_root.glob(f"{args.prefix}-*-screen/benchmark.json")
    )
    candidates = [_candidate(path) for path in paths]
    selected = {
        "qwen_1p7b_fsq": _select(
            candidates, "qwen_1p7b_fsq", args.maximum_hbm_fraction
        ),
        "loqi": _select(
            candidates,
            "loqi",
            args.maximum_hbm_fraction,
            required_precision=args.loqi_required_precision,
        ),
    }
    payload = {
        "format_version": 1,
        "status": "complete",
        "selection_metric": "valid decoded coordinate sets per GPU-second",
        "maximum_hbm_fraction": args.maximum_hbm_fraction,
        "quality_gates": {
            "loqi_required_precision": args.loqi_required_precision,
        },
        "candidates": sorted(
            candidates,
            key=lambda item: (item["method"], item["config_id"]),
        ),
        "selected": selected,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".partial")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
