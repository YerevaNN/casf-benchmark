#!/usr/bin/env python3
"""Run and validate concurrent resident LoQI workers on one assigned GPU."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


class ScreenError(RuntimeError):
    """The screen plan, execution, or terminal evidence is invalid."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def _require_project_path(path: Path, project_root: Path, label: str) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(project_root)
    except ValueError as exc:
        raise ScreenError(f"{label} must remain below {project_root}: {resolved}") from exc
    return resolved


def _load_workload(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    required = {"selection_rank", "topology_id", "total_atom_count"}
    if not rows or not required.issubset(rows[0]):
        raise ScreenError(f"workload is empty or missing {sorted(required)}: {path}")
    return rows


def _quantile_panel(rows: list[dict[str, str]], size: int) -> list[int]:
    if size < 2 or size > len(rows):
        raise ScreenError("panel size must be between 2 and the workload row count")
    ranked = sorted(
        enumerate(rows),
        key=lambda item: (
            int(item[1]["total_atom_count"]),
            int(item[1]["selection_rank"]),
            item[0],
        ),
    )
    denominator = size - 1
    return [
        ranked[(position * (len(ranked) - 1) + denominator // 2) // denominator][0]
        for position in range(size)
    ]


def _panel_from_plan(
    rows: list[dict[str, str]], panel_plan: dict[str, Any]
) -> list[int]:
    algorithm = str(panel_plan["algorithm"])
    size = int(panel_plan["size"])
    if algorithm.startswith("sort(total_atom_count,selection_rank,target_index)"):
        panel = _quantile_panel(rows, size)
        if panel != [int(value) for value in panel_plan["target_indexes"]]:
            raise ScreenError(
                "recomputed stratified panel disagrees with the frozen plan"
            )
        return panel
    if algorithm == "all_workload_target_indexes_v1":
        if size != len(rows):
            raise ScreenError("all-workload panel size disagrees with the workload")
        panel = list(range(len(rows)))
        digest = hashlib.sha256(
            ",".join(str(index) for index in panel).encode("ascii")
        ).hexdigest()
        if digest != panel_plan["target_indexes_sha256"]:
            raise ScreenError("all-workload panel checksum disagrees with the plan")
        return panel
    raise ScreenError(f"unsupported panel selection algorithm: {algorithm}")


def _partition_panel(
    panel: list[int], rows: list[dict[str, str]], process_count: int
) -> list[list[int]]:
    if process_count < 1 or process_count > len(panel):
        raise ScreenError("process_count must be positive and no larger than the panel")
    bins: list[list[int]] = [[] for _ in range(process_count)]
    loads = [0] * process_count
    ranked = sorted(
        panel,
        key=lambda index: (-int(rows[index]["total_atom_count"]) ** 2, index),
    )
    for index in ranked:
        destination = min(range(process_count), key=lambda slot: (loads[slot], slot))
        bins[destination].append(index)
        loads[destination] += int(rows[index]["total_atom_count"]) ** 2
    for indexes in bins:
        indexes.sort()
    if sorted(index for indexes in bins for index in indexes) != sorted(panel):
        raise ScreenError("internal panel partitioning error")
    return bins


def _partition_panel_by_atom_count(
    panel: list[int], rows: list[dict[str, str]], process_count: int
) -> list[list[int]]:
    """Balance work without compiling one atom-count shape on multiple GPUs."""
    if process_count < 1 or process_count > len(panel):
        raise ScreenError("process_count must be positive and no larger than the panel")
    groups: dict[int, list[int]] = {}
    for index in panel:
        atom_count = int(rows[index]["total_atom_count"])
        groups.setdefault(atom_count, []).append(index)
    if len(groups) < process_count:
        raise ScreenError(
            "atom-count grouped partition has fewer shape groups than destinations"
        )

    bins: list[list[int]] = [[] for _ in range(process_count)]
    loads = [0] * process_count
    ranked_groups = sorted(
        groups.items(),
        key=lambda item: (-(item[0] ** 2 * len(item[1])), -item[0]),
    )
    for atom_count, indexes in ranked_groups:
        destination = min(range(process_count), key=lambda slot: (loads[slot], slot))
        bins[destination].extend(indexes)
        loads[destination] += atom_count ** 2 * len(indexes)
    for indexes in bins:
        indexes.sort()
    if sorted(index for indexes in bins for index in indexes) != sorted(panel):
        raise ScreenError("internal atom-count grouped partitioning error")
    atom_destinations: dict[int, set[int]] = {}
    for destination, indexes in enumerate(bins):
        for index in indexes:
            atom_destinations.setdefault(
                int(rows[index]["total_atom_count"]), set()
            ).add(destination)
    if any(len(destinations) != 1 for destinations in atom_destinations.values()):
        raise ScreenError("atom-count group was split across destinations")
    return bins


def _peak_allocated(report: dict[str, Any]) -> int:
    values = [
        int(result.get("timings", {}).get("peak_gpu_allocated_bytes") or 0)
        for result in report.get("results", [])
    ]
    return max(values, default=0)


def _validate_report(
    path: Path,
    *,
    expected_indexes: list[int],
    attempts: int,
    repetitions: int,
    required_config: dict[str, Any],
    workload_sha256: str,
) -> dict[str, Any]:
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ScreenError(f"cannot load worker report {path}: {exc}") from exc
    if report.get("status") != "complete" or report.get("method") != "loqi":
        raise ScreenError(f"worker report is not a complete LoQI benchmark: {path}")
    if report.get("target_indexes") != expected_indexes:
        raise ScreenError(f"worker target indexes disagree with its partition: {path}")
    if int(report.get("attempts_per_target", 0)) != attempts:
        raise ScreenError(f"worker attempt count disagrees with the plan: {path}")
    if int(report.get("repetitions", 0)) != repetitions:
        raise ScreenError(f"worker repetition count disagrees with the plan: {path}")
    if report.get("workload_sha256") != workload_sha256:
        raise ScreenError(f"worker workload checksum disagrees with the plan: {path}")
    for key, expected in required_config.items():
        actual = report.get("config", {}).get(key)
        if actual != expected:
            raise ScreenError(
                f"worker config {key!r} is {actual!r}, expected {expected!r}: {path}"
            )
    expected_attempts = attempts * len(expected_indexes) * repetitions
    if int(report.get("summary", {}).get("attempts", 0)) != expected_attempts:
        raise ScreenError(f"worker did not account for every scheduled attempt: {path}")
    return report


def _candidate_for_slot(plan: dict[str, Any], slot: int) -> dict[str, Any]:
    matches = [item for item in plan["candidates"] if int(item["slot"]) == slot]
    if len(matches) != 1:
        raise ScreenError(f"plan must contain exactly one candidate for slot {slot}")
    return matches[0]


def _command(
    args: argparse.Namespace,
    *,
    config_id: str,
    indexes: list[int],
    attempts: int,
    repetitions: int,
    warmup_target: int,
    output: Path,
    config: Path,
) -> list[str]:
    return [
        str(args.command),
        "benchmark",
        "--method",
        "loqi",
        "--config-id",
        config_id,
        "--generator-config",
        str(config),
        "--artifact-root",
        str(args.artifact_root),
        "--artifact-manifest",
        str(args.artifact_manifest),
        "--workload",
        str(args.workload),
        "--lock-file",
        str(args.environment_lock),
        "--repo-root",
        str(args.repo_root),
        "--output",
        str(output),
        "--target-indexes",
        ",".join(str(index) for index in indexes),
        "--attempts",
        str(attempts),
        "--repetitions",
        str(repetitions),
        "--gpus-used",
        "1",
        "--warmup-target-index",
        str(warmup_target),
    ]


def run(args: argparse.Namespace) -> dict[str, Any]:
    project_root = Path(os.environ.get("CASF_PROJECT_ROOT", "/mnt/fs2/casf-chembl34")).resolve()
    if project_root != Path("/mnt/fs2/casf-chembl34"):
        raise ScreenError(f"unexpected Firebird project root: {project_root}")
    for label in (
        "plan",
        "command",
        "repo_root",
        "artifact_root",
        "artifact_manifest",
        "workload",
        "environment_lock",
        "output_root",
    ):
        value = Path(getattr(args, label))
        setattr(args, label, _require_project_path(value, project_root, label))

    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    if int(plan.get("format_version", 0)) != 1:
        raise ScreenError("unsupported screen plan format")
    plan_sha256 = _sha256(args.plan)
    rows = _load_workload(args.workload)
    workload_sha256 = _sha256(args.workload)
    if workload_sha256 != plan["workload_sha256"]:
        raise ScreenError("workload checksum disagrees with the frozen screen plan")
    panel = _panel_from_plan(rows, plan["panel"])

    candidate = _candidate_for_slot(plan, args.slot)
    candidate_id = str(candidate["candidate_id"])
    process_count = int(candidate["process_count"])
    attempts = int(plan["attempts_per_ligand"])
    repetitions = int(candidate.get("repetitions", plan.get("repetitions", 1)))
    if repetitions < 1:
        raise ScreenError("candidate repetitions must be positive")
    candidate_panel = panel
    panel_shard = candidate.get("panel_shard")
    if panel_shard is not None:
        shard_count = int(panel_shard["count"])
        shard_index = int(panel_shard["index"])
        if shard_count < 1 or not 0 <= shard_index < shard_count:
            raise ScreenError("invalid candidate panel_shard")
        strategy = str(panel_shard.get("strategy", "balanced_targets_v1"))
        if strategy == "balanced_targets_v1":
            shards = _partition_panel(panel, rows, shard_count)
        elif strategy == "group_total_atom_count_v1":
            shards = _partition_panel_by_atom_count(panel, rows, shard_count)
        else:
            raise ScreenError(f"unsupported candidate panel_shard strategy: {strategy}")
        candidate_panel = shards[shard_index]
    expected_total = attempts * len(candidate_panel) * repetitions
    partitions = _partition_panel(candidate_panel, rows, process_count)
    config = _require_project_path(
        args.plan.parent / str(candidate["generator_config"]),
        project_root,
        "generator_config",
    )
    if _sha256(config) != candidate["generator_config_sha256"]:
        raise ScreenError("generator config checksum disagrees with the frozen plan")

    candidate_root = args.output_root / candidate_id
    worker_root = candidate_root / "workers"
    log_root = candidate_root / "logs"
    log_root.mkdir(parents=True, exist_ok=True)
    summary_path = candidate_root / "summary.json"
    if summary_path.exists():
        previous = json.loads(summary_path.read_text(encoding="utf-8"))
        if (
            previous.get("status") == "complete"
            and previous.get("plan_sha256") == plan_sha256
            and previous.get("candidate_id") == candidate_id
        ):
            return previous
        raise ScreenError(f"refusing to overwrite incompatible summary {summary_path}")

    children: list[subprocess.Popen[bytes]] = []
    log_handles: list[Any] = []

    def terminate_children(_signum: int, _frame: Any) -> None:
        for child in children:
            if child.poll() is None:
                child.terminate()

    signal.signal(signal.SIGTERM, terminate_children)
    signal.signal(signal.SIGINT, terminate_children)
    signal.signal(signal.SIGUSR1, terminate_children)

    started_epoch = time.time()
    started = time.monotonic()
    worker_records = []
    try:
        for worker, indexes in enumerate(partitions):
            config_id = f"{candidate_id}-worker-{worker:02d}"
            stdout_path = log_root / f"worker-{worker:02d}.out"
            stderr_path = log_root / f"worker-{worker:02d}.err"
            stdout_handle = stdout_path.open("wb")
            stderr_handle = stderr_path.open("wb")
            log_handles.extend([stdout_handle, stderr_handle])
            command = _command(
                args,
                config_id=config_id,
                indexes=indexes,
                attempts=attempts,
                repetitions=repetitions,
                warmup_target=int(plan["warmup_target_index"]),
                output=worker_root,
                config=config,
            )
            worker_environment = os.environ.copy()
            cache_base = candidate.get("compiler_cache_root")
            worker_cache = (
                _require_project_path(Path(cache_base), project_root, "compiler_cache_root")
                / f"worker-{worker:02d}"
                if cache_base is not None else candidate_root / "cache" / f"worker-{worker:02d}"
            )
            for cache_name in ("torchinductor", "triton", "cuda"):
                (worker_cache / cache_name).mkdir(parents=True, exist_ok=True)
            worker_environment.update(
                {
                    "TORCHINDUCTOR_CACHE_DIR": str(worker_cache / "torchinductor"),
                    "TRITON_CACHE_DIR": str(worker_cache / "triton"),
                    "CUDA_CACHE_PATH": str(worker_cache / "cuda"),
                }
            )
            child = subprocess.Popen(
                command,
                stdout=stdout_handle,
                stderr=stderr_handle,
                env=worker_environment,
                start_new_session=True,
            )
            children.append(child)
            worker_records.append(
                {
                    "worker": worker,
                    "pid": child.pid,
                    "config_id": config_id,
                    "target_indexes": indexes,
                    "stdout": str(stdout_path),
                    "stderr": str(stderr_path),
                    "cache_root": str(worker_cache),
                }
            )
        return_codes = [child.wait() for child in children]
    finally:
        for handle in log_handles:
            handle.close()
    wall_seconds = time.monotonic() - started
    if any(code != 0 for code in return_codes):
        failures = {
            record["worker"]: code
            for record, code in zip(worker_records, return_codes)
            if code != 0
        }
        raise ScreenError(f"LoQI worker processes failed: {failures}")

    reports = []
    failure_classes: dict[str, int] = {}
    for record in worker_records:
        report_path = worker_root / record["config_id"] / "benchmark.json"
        report = _validate_report(
            report_path,
            expected_indexes=record["target_indexes"],
            attempts=attempts,
            repetitions=repetitions,
            required_config={
                **plan["required_config"],
                **candidate.get("required_config", {}),
            },
            workload_sha256=workload_sha256,
        )
        attempts_observed = int(report["summary"]["attempts"])
        successes = int(report["summary"]["successes"])
        for result in report["results"]:
            for key, count in result.get("failure_classes", {}).items():
                failure_classes[key] = failure_classes.get(key, 0) + int(count)
        record.update(
            {
                "return_code": 0,
                "report": str(report_path),
                "report_sha256": _sha256(report_path),
                "attempts": attempts_observed,
                "successes": successes,
                "failures": attempts_observed - successes,
                "summed_target_seconds": sum(
                    float(item["end_to_end_seconds"]) for item in report["results"]
                ),
                "peak_gpu_allocated_bytes": _peak_allocated(report),
            }
        )
        reports.append(report)

    observed_indexes = sorted(
        index for record in worker_records for index in record["target_indexes"]
    )
    attempts_observed = sum(record["attempts"] for record in worker_records)
    successes = sum(record["successes"] for record in worker_records)
    failures = attempts_observed - successes
    repetition_metrics = []
    for repetition in range(repetitions):
        worker_seconds = []
        repetition_attempts = 0
        repetition_successes = 0
        for report in reports:
            selected = [
                result
                for result in report["results"]
                if int(result["repetition"]) == repetition
            ]
            worker_seconds.append(
                sum(float(result["end_to_end_seconds"]) for result in selected)
            )
            repetition_attempts += sum(int(result["attempts"]) for result in selected)
            repetition_successes += sum(
                int(result["successes"]) for result in selected
            )
        estimated_wall = max(worker_seconds, default=0.0)
        repetition_metrics.append(
            {
                "repetition": repetition,
                "attempts": repetition_attempts,
                "successes": repetition_successes,
                "failures": repetition_attempts - repetition_successes,
                "estimated_target_wall_seconds": estimated_wall,
                "valid_conformers_per_gpu_second": (
                    repetition_successes / estimated_wall
                    if estimated_wall > 0
                    else None
                ),
            }
        )
    if observed_indexes != sorted(candidate_panel) or len(observed_indexes) != len(
        set(observed_indexes)
    ):
        raise ScreenError(
            "terminal worker reports do not cover the candidate panel exactly once"
        )
    if attempts_observed != expected_total:
        raise ScreenError(
            f"candidate accounted for {attempts_observed} attempts, expected {expected_total}"
        )
    if failures > int(plan["maximum_failures"]):
        raise ScreenError(
            f"candidate produced {failures} failures, above {plan['maximum_failures']}"
        )
    summary = {
        "format_version": 1,
        "status": "complete",
        "experiment_id": plan["experiment_id"],
        "candidate_id": candidate_id,
        "slot": args.slot,
        "process_count": process_count,
        "selection_metric": "valid conformers per assigned-GPU wall-second",
        "plan": str(args.plan),
        "plan_sha256": plan_sha256,
        "generator_config": str(config),
        "generator_config_sha256": _sha256(config),
        "workload": str(args.workload),
        "workload_sha256": workload_sha256,
        "panel_selection": plan["panel"],
        "panel_shard": panel_shard,
        "candidate_target_indexes": candidate_panel,
        "attempts_per_ligand": attempts,
        "repetitions": repetitions,
        "repetition_metrics": repetition_metrics,
        "attempts": attempts_observed,
        "successes": successes,
        "failures": failures,
        "failure_classes": failure_classes,
        "success_rate": successes / attempts_observed,
        "wall_seconds": wall_seconds,
        "valid_conformers_per_gpu_second": successes / wall_seconds,
        "attempts_per_gpu_second": attempts_observed / wall_seconds,
        "estimated_peak_gpu_allocated_bytes": sum(
            record["peak_gpu_allocated_bytes"] for record in worker_records
        ),
        "started_epoch": started_epoch,
        "finished_epoch": time.time(),
        "scheduler": {
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "slurm_step_id": os.environ.get("SLURM_STEP_ID"),
            "slurm_localid": os.environ.get("SLURM_LOCALID"),
            "slurm_procid": os.environ.get("SLURM_PROCID"),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
        "workers": worker_records,
    }
    _write_json(summary_path, summary)
    return summary


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--slot", type=int, required=True)
    parser.add_argument("--command", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--artifact-manifest", type=Path, required=True)
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--environment-lock", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser


def main() -> int:
    args = _parser().parse_args()
    try:
        summary = run(args)
    except (ScreenError, KeyError, ValueError, OSError, json.JSONDecodeError) as exc:
        print(f"LoQI process screen failed: {exc}", file=sys.stderr)
        try:
            plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
            if bool(plan.get("allow_candidate_failures", False)):
                candidate = _candidate_for_slot(plan, args.slot)
                failure_path = (
                    Path(args.output_root)
                    / str(candidate["candidate_id"])
                    / "failure.json"
                )
                _write_json(
                    failure_path,
                    {
                        "format_version": 1,
                        "status": "failed",
                        "experiment_id": plan["experiment_id"],
                        "candidate_id": candidate["candidate_id"],
                        "slot": args.slot,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "observed_epoch": time.time(),
                        "scheduler": {
                            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                            "slurm_step_id": os.environ.get("SLURM_STEP_ID"),
                            "cuda_visible_devices": os.environ.get(
                                "CUDA_VISIBLE_DEVICES"
                            ),
                        },
                    },
                )
                return 0
        except Exception as record_exc:
            print(
                f"Could not record permitted candidate failure: {record_exc}",
                file=sys.stderr,
            )
        return 2
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
