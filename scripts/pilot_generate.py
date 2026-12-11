#!/usr/bin/env python3
"""Generate one resumable pilot shard for Qwen 1.7B FSQ or LoQI."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import yaml

from casf_benchmark.pilot.benchmark import _delta_timing
from casf_benchmark.pilot.execute import (
    apply_batch_overrides,
    pending_shards,
    run_shard,
    write_run_stamp,
)
from casf_benchmark.pilot.manifest import load_manifest
from casf_benchmark.pilot.identity import file_sha256
from casf_benchmark.pilot.workload import load_workload

REPO_ROOT = Path(__file__).resolve().parents[1]


def _gpu_snapshot() -> dict[str, int | None]:
    """Peak allocated bytes and one utilization sample, when a GPU is visible."""
    peak = None
    utilization = None
    try:
        import torch

        if torch.cuda.is_available():
            peak = int(torch.cuda.max_memory_allocated())
    except Exception:
        peak = None
    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        if completed.returncode == 0 and completed.stdout.strip():
            utilization = int(completed.stdout.strip().splitlines()[0].strip())
    except Exception:
        utilization = None
    return {
        "peak_allocated_bytes": peak,
        "gpu_utilization_percent_sample": utilization,
    }


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


def _load_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise SystemExit(f"{path} did not contain a mapping")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("qwen_1p7b_fsq", "loqi"), required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--workload", type=Path)
    inputs.add_argument(
        "--manifest",
        type=Path,
        help="legacy manifest; requires an explicit fixed --n-attempts override",
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--n-attempts", type=int, default=None)
    parser.add_argument("--molecules-per-shard", type=int, default=None)
    parser.add_argument("--attempts-per-shard", type=int, default=None)
    parser.add_argument("--shard-index", type=int, default=None)
    parser.add_argument("--limit-molecules", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--reference-batch-size", type=int, default=None)
    args = parser.parse_args()
    config = apply_batch_overrides(
        _load_yaml(args.config),
        batch_size=args.batch_size,
        reference_batch_size=args.reference_batch_size,
    )
    run_id = args.run_id or str(config.get("run_id", "pilot-v1"))
    configured_attempts = config.get("n_attempts")
    n_attempts = (
        int(args.n_attempts)
        if args.n_attempts is not None
        else (int(configured_attempts) if configured_attempts is not None else None)
    )
    molecules_per_shard = int(args.molecules_per_shard or config.get("molecules_per_shard", 50))
    attempts_per_shard = (
        int(args.attempts_per_shard)
        if args.attempts_per_shard is not None
        else (
            int(config["attempts_per_shard"])
            if config.get("attempts_per_shard") is not None
            else None
        )
    )
    input_path = args.workload or args.manifest
    if args.workload is not None:
        rows = load_workload(args.workload)
    else:
        if n_attempts is None:
            raise SystemExit("A legacy --manifest requires an explicit fixed --n-attempts override")
        rows = load_manifest(args.manifest)
    if args.limit_molecules is not None:
        rows = rows[: args.limit_molecules]
    method_root = args.data_root / run_id / args.method
    method_root.mkdir(parents=True, exist_ok=True)
    config = dict(config)
    config["git_commit"] = _git_commit()
    config["fixed_attempt_override"] = n_attempts
    config["molecules_per_shard"] = molecules_per_shard
    config["attempts_per_shard"] = attempts_per_shard
    config["workload_or_manifest"] = str(input_path.resolve())
    config["workload_or_manifest_sha256"] = file_sha256(str(input_path))
    if rows and "budget_policy_sha256" in rows[0]:
        config["budget_policy_version"] = rows[0]["budget_policy_version"]
        config["budget_policy_sha256"] = rows[0]["budget_policy_sha256"]
    write_run_stamp(method_root / "run_config.json", config)

    if args.method == "qwen_1p7b_fsq":
        from casf_benchmark.pilot.qwen import QwenFsqGenerator

        generator = QwenFsqGenerator(config)
        batch_size = int(config.get("batch_size", 512))

        def generate(specs):
            return generator.generate(specs, batch_size=batch_size)

    else:
        from casf_benchmark.pilot.loqi import LoqiGenerator

        generator = LoqiGenerator(config)

        def generate(specs):
            return generator.generate(specs)

    pending = pending_shards(
        rows,
        method_root,
        molecules_per_shard,
        method=args.method,
        n_attempts=n_attempts,
        max_attempts_per_shard=attempts_per_shard,
        run_id=run_id,
    )
    if args.shard_index is not None:
        pending = [item for item in pending if item[0] == f"shard_{args.shard_index:05d}"]
    if not pending:
        print(json.dumps({"status": "complete", "run_id": run_id, "method": args.method}))
        return
    written = []
    for shard_id, offset, shard_rows in pending:
        if hasattr(generator, "timing_snapshot"):
            before_timing = generator.timing_snapshot()
        else:
            before_timing = {
                "model_generate_seconds": getattr(generator, "generate_seconds", 0.0),
                "decode_seconds": getattr(generator, "decode_seconds", 0.0),
            }

        def timed_generate(specs, _generate=generate):
            return _generate(specs)

        def timing_snapshot():
            if hasattr(generator, "timing_snapshot"):
                current = generator.timing_snapshot()
            else:
                current = {
                    "model_generate_seconds": getattr(generator, "generate_seconds", 0.0),
                    "decode_seconds": getattr(generator, "decode_seconds", 0.0),
                    "load_seconds": getattr(generator, "load_seconds", None),
                    "warmup_seconds": getattr(generator, "warmup_seconds", None),
                }
            shard_timing = _delta_timing(before_timing, current)
            return {**shard_timing, **_gpu_snapshot()}

        path = run_shard(
            shard_rows,
            method=args.method,
            n_attempts=n_attempts,
            generate=timed_generate,
            output_dir=method_root,
            shard_id=shard_id,
            run_id=run_id,
            config=config,
            ordinal_offset=offset,
            timing_supplier=timing_snapshot,
        )
        if path is not None:
            written.append(str(path))
    print(json.dumps({"status": "wrote", "shards": written}, indent=2))


if __name__ == "__main__":
    main()
