#!/usr/bin/env python3
"""Compare scoped BF16 candidates sequentially on one assigned GPU."""

from __future__ import annotations

import argparse
import json
import time

from audit_loqi_optimization_quality import (
    _compare,
    _quality_gate,
    _summarize_candidate,
)
from run_loqi_process_screen import (
    _load_workload,
    _panel_from_plan,
    _parser,
    _sha256,
    _write_json,
    run,
)


def main() -> int:
    args = _parser().parse_args()
    plan = json.loads(args.plan.read_text())
    rows = _load_workload(args.workload)
    indexes = _panel_from_plan(rows, plan["panel"])
    candidates = sorted(plan["candidates"], key=lambda item: int(item["slot"]))
    if any(int(item["process_count"]) != 1 for item in candidates):
        raise ValueError("precision diagnostic requires one worker per candidate")
    if candidates[0]["candidate_id"] != plan["baseline_candidate"]:
        raise ValueError("the first sequential candidate must be the FP32 control")

    started = time.monotonic()
    results = []
    baseline = None
    baseline_data = None
    for candidate in candidates:
        candidate_id = str(candidate["candidate_id"])
        selected_args = argparse.Namespace(**vars(args))
        selected_args.slot = int(candidate["slot"])
        try:
            summary = run(selected_args)
            quality, data = _summarize_candidate(
                args.output_root / candidate_id, rows, 0, target_indexes=indexes
            )
            if baseline is None:
                baseline = quality
                baseline_data = data
            comparison = _compare(baseline_data, data)
            passed, reasons = _quality_gate(baseline, quality, comparison)
            results.append(
                {
                    "candidate_id": candidate_id,
                    "status": "complete",
                    "quality_passed": passed,
                    "rejection_reasons": reasons,
                    "wall_seconds": summary["wall_seconds"],
                    "target_attempts_per_gpu_second": summary["repetition_metrics"][0][
                        "valid_conformers_per_gpu_second"
                    ],
                    "repetition_metrics": summary["repetition_metrics"],
                    "quality_checked_repetitions": [0],
                    "quality": quality,
                    "comparison_to_fp32": comparison,
                }
            )
        except (RuntimeError, ValueError, OSError, KeyError) as exc:
            results.append(
                {
                    "candidate_id": candidate_id,
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
        _write_json(
            args.output_root / "diagnostic_summary.json",
            {
                "status": "complete" if len(results) == len(candidates) else "running",
                "experiment_id": plan["experiment_id"],
                "plan_sha256": _sha256(args.plan),
                "target_indexes": indexes,
                "wall_seconds": time.monotonic() - started,
                "candidates": results,
                "promotion_allowed": False,
                "next_gate": "Full frozen 100-ligand paired quality screen before promotion",
            },
        )
        if baseline is None:
            raise RuntimeError("FP32 diagnostic control failed; cannot compare BF16")
    print(json.dumps(results, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
