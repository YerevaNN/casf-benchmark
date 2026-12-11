"""End-to-end resident-worker benchmark execution and raw result capture."""

from __future__ import annotations

import hashlib
import json
import os
import re
import socket
import subprocess
import time
from pathlib import Path
from typing import Callable

import numpy as np

from casf_benchmark.pilot.artifacts import load_artifact_manifest
from casf_benchmark.pilot.execute import run_shard
from casf_benchmark.pilot.identity import file_sha256
from casf_benchmark.pilot.schema import (
    AttemptDetail,
    AttemptStatus,
    expected_atoms,
    plan_attempts,
)
from casf_benchmark.pilot.storage import read_binary_shard, shard_storage_report
from casf_benchmark.pilot.workload import load_workload


class BenchmarkError(RuntimeError):
    """A benchmark configuration or result is invalid."""


def _git_commit(repo_root: Path) -> str:
    explicit = os.environ.get("CASF_SOURCE_COMMIT")
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_root,
        capture_output=True,
        text=True,
    )
    if completed.returncode == 0:
        commit = completed.stdout.strip()
        if explicit is not None and explicit != commit:
            raise BenchmarkError(
                "CASF_SOURCE_COMMIT disagrees with the benchmark Git checkout"
            )
    elif explicit is not None:
        commit = explicit
    else:
        raise BenchmarkError(
            "Benchmark source is not a Git checkout; set CASF_SOURCE_COMMIT to "
            "the sealed release commit"
        )
    if re.fullmatch(r"[0-9a-f]{40}", commit) is None:
        raise BenchmarkError("source commit must be a full lowercase SHA-1")
    return commit


def _python_source_digest(root: Path) -> str:
    """Hash importable Python sources without environment-specific metadata."""
    root = Path(root).resolve()
    files = sorted(
        path for path in root.rglob("*.py") if "__pycache__" not in path.parts
    )
    if not files:
        raise BenchmarkError(f"No Python sources found below {root}")
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _source_provenance(repo_root: Path) -> dict[str, str]:
    import casf_benchmark

    repository_source = (Path(repo_root) / "src/casf_benchmark").resolve()
    installed_source = Path(casf_benchmark.__file__).resolve().parent
    repository_sha256 = _python_source_digest(repository_source)
    installed_sha256 = _python_source_digest(installed_source)
    if installed_sha256 != repository_sha256:
        raise BenchmarkError(
            "Installed casf_benchmark sources do not match the benchmark checkout; "
            "force-reinstall the root package from the recorded commit"
        )
    return {
        "repository_source": str(repository_source),
        "installed_source": str(installed_source),
        "python_source_sha256": repository_sha256,
    }


def _gpu_metadata() -> dict[str, object]:
    try:
        import torch
    except ImportError:
        return {
            "torch_version": None,
            "torch_cuda_runtime": None,
            "cuda_available": False,
            "driver_version": None,
            "gpus": [],
        }

    gpus = []
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            gpus.append(
                {
                    "index": index,
                    "name": properties.name,
                    "total_memory_bytes": properties.total_memory,
                    "compute_capability": f"{properties.major}.{properties.minor}",
                }
            )
    driver = None
    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=driver_version",
                "--format=csv,noheader",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        driver = completed.stdout.strip().splitlines()[0]
    except Exception:
        pass
    return {
        "torch_version": torch.__version__,
        "torch_cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "driver_version": driver,
        "gpus": gpus,
    }


def _delta_timing(before: dict, after: dict) -> dict:
    result = {}
    state_metrics = {
        "effective_batch_sizes",
        "kv_cache_num_blocks",
        "kv_cache_block_size_tokens",
        "kv_cache_capacity_tokens",
        "kv_cache_estimated_bytes",
    }
    for key, value in after.items():
        old = before.get(key)
        if key in state_metrics:
            result[key] = value
            continue
        cumulative = (
            key.endswith("_seconds")
            or key.endswith("_tokens")
            or (key.endswith("_bytes") and not key.startswith("peak_"))
            or key in {"output_tokens", "fsq_batches", "double_buffer_chunks"}
        ) and key not in {"load_seconds", "warmup_seconds"}
        if cumulative and isinstance(value, (int, float)) and isinstance(old, (int, float)):
            result[key] = value - old
        elif isinstance(value, dict) and isinstance(old, dict):
            result[key] = {
                nested_key: nested_value
                for nested_key, nested_value in value.items()
                if old.get(nested_key) != nested_value
            }
        else:
            result[key] = value
    return result


def compare_qwen_layout_reports(
    replica_paths: list[Path],
    split_paths: list[Path],
    double_buffer_paths: list[Path] | None = None,
) -> dict[str, object]:
    """Compare concurrent replicas, double buffers, and split candidates."""
    if len(replica_paths) != 2 or not split_paths:
        raise BenchmarkError("Layout comparison requires two replicas and split reports")
    double_buffer_paths = double_buffer_paths or []
    if double_buffer_paths and len(double_buffer_paths) != 2:
        raise BenchmarkError("Double-buffer comparison requires exactly two reports")

    def load(path: Path) -> dict:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("status") != "complete" or payload.get("method") != "qwen_1p7b_fsq":
            raise BenchmarkError(f"Invalid Qwen layout report: {path}")
        payload = dict(payload)
        payload["report_path"] = str(Path(path).resolve())
        payload["report_sha256"] = file_sha256(str(path))
        return payload

    replicas = [load(path) for path in replica_paths]
    splits = [load(path) for path in split_paths]
    double_buffers = [load(path) for path in double_buffer_paths]
    identity_keys = (
        "git_commit",
        "environment_lock_sha256",
        "artifact_manifest_sha256",
        "workload_sha256",
        "warmup_workload_sha256",
        "warmup_target_index",
        "target_indexes",
        "attempts_per_target",
        "repetitions",
    )
    reference = replicas[0]
    for report in [*replicas[1:], *double_buffers, *splits]:
        mismatched = [key for key in identity_keys if report.get(key) != reference.get(key)]
        if mismatched:
            raise BenchmarkError(f"Layout reports differ in {mismatched}")
    if any(int(report.get("gpus_used", 0)) != 1 for report in replicas):
        raise BenchmarkError("Replicated reports must each charge one GPU")
    if any(int(report.get("gpus_used", 0)) != 2 for report in splits):
        raise BenchmarkError("Split reports must each charge two GPUs")
    if any(int(report.get("gpus_used", 0)) != 1 for report in double_buffers):
        raise BenchmarkError("Double-buffer reports must each charge one GPU")
    if replicas[0].get("config") != replicas[1].get("config"):
        raise BenchmarkError("Replicated reports must use the same generator config")
    if double_buffers:
        if double_buffers[0].get("config") != double_buffers[1].get("config"):
            raise BenchmarkError(
                "Double-buffer reports must use the same generator config"
            )
        if any(
            report.get("config", {}).get("pipeline_mode") != "double_buffer"
            for report in double_buffers
        ):
            raise BenchmarkError(
                "Double-buffer reports must declare pipeline_mode=double_buffer"
            )
    all_layout_reports = [*replicas, *double_buffers, *splits]
    slurm_values = [
        report.get("scheduler", {}).get("slurm_job_id")
        for report in all_layout_reports
    ]
    if any(not value for value in slurm_values):
        raise BenchmarkError("Layout reports are missing Slurm allocation identity")
    slurm_jobs = {str(value) for value in slurm_values}
    if len(slurm_jobs) != 1:
        raise BenchmarkError("Layout reports were not produced in one Slurm allocation")

    replica_wall = [
        sum(float(item["end_to_end_seconds"]) for item in report["results"])
        for report in replicas
    ]
    replica_successes = sum(int(report["summary"]["successes"]) for report in replicas)
    replica_attempts = sum(int(report["summary"]["attempts"]) for report in replicas)
    replica_node_seconds = 2.0 * max(replica_wall)
    candidates: list[dict[str, object]] = [
        {
            "layout": "replicated",
            "config_ids": [report["config_id"] for report in replicas],
            "attempts": replica_attempts,
            "successes": replica_successes,
            "success_rate": replica_successes / replica_attempts,
            "wall_seconds": max(replica_wall),
            "node_seconds": replica_node_seconds,
            "valid_sets_per_two_gpu_node_second": (
                replica_successes / replica_node_seconds
            ),
            "reports": [
                {
                    "path": report["report_path"],
                    "sha256": report["report_sha256"],
                }
                for report in replicas
            ],
        }
    ]
    if double_buffers:
        double_buffer_wall = [
            sum(float(item["end_to_end_seconds"]) for item in report["results"])
            for report in double_buffers
        ]
        double_buffer_successes = sum(
            int(report["summary"]["successes"]) for report in double_buffers
        )
        double_buffer_attempts = sum(
            int(report["summary"]["attempts"]) for report in double_buffers
        )
        double_buffer_node_seconds = 2.0 * max(double_buffer_wall)
        candidates.append(
            {
                "layout": "co_resident_double_buffer",
                "config_ids": [report["config_id"] for report in double_buffers],
                "pipeline_chunk_size": double_buffers[0]["config"].get(
                    "pipeline_chunk_size"
                ),
                "attempts": double_buffer_attempts,
                "successes": double_buffer_successes,
                "success_rate": double_buffer_successes / double_buffer_attempts,
                "wall_seconds": max(double_buffer_wall),
                "node_seconds": double_buffer_node_seconds,
                "valid_sets_per_two_gpu_node_second": (
                    double_buffer_successes / double_buffer_node_seconds
                ),
                "reports": [
                    {
                        "path": report["report_path"],
                        "sha256": report["report_sha256"],
                    }
                    for report in double_buffers
                ],
            }
        )
    for report in splits:
        attempts = int(report["summary"]["attempts"])
        successes = int(report["summary"]["successes"])
        node_seconds = float(report["summary"]["node_seconds"])
        candidates.append(
            {
                "layout": "split",
                "config_id": report["config_id"],
                "transfer_mode": report["config"].get("fsq_transfer_mode"),
                "attempts": attempts,
                "successes": successes,
                "success_rate": successes / attempts,
                "wall_seconds": node_seconds / 2.0,
                "node_seconds": node_seconds,
                "valid_sets_per_two_gpu_node_second": successes / node_seconds,
                "report": {
                    "path": report["report_path"],
                    "sha256": report["report_sha256"],
                },
            }
        )
    winner = max(
        candidates,
        key=lambda item: float(item["valid_sets_per_two_gpu_node_second"]),
    )
    replicated_rate = float(candidates[0]["valid_sets_per_two_gpu_node_second"])
    for candidate in candidates[1:]:
        candidate["rate_relative_to_replicated"] = (
            float(candidate["valid_sets_per_two_gpu_node_second"]) / replicated_rate
        )
    return {
        "format_version": 1,
        "selection_metric": "valid decoded coordinate sets per two-GPU node-second",
        "git_commit": reference["git_commit"],
        "environment_lock_sha256": reference["environment_lock_sha256"],
        "artifact_manifest_sha256": reference["artifact_manifest_sha256"],
        "workload_sha256": reference["workload_sha256"],
        "slurm_job_id": next(iter(slurm_jobs), None),
        "candidates": candidates,
        "winner": {
            "layout": winner["layout"],
            "config_id": winner.get("config_id"),
            "config_ids": winner.get("config_ids"),
            "transfer_mode": winner.get("transfer_mode"),
            "valid_sets_per_two_gpu_node_second": winner[
                "valid_sets_per_two_gpu_node_second"
            ],
        },
        "split_wins": winner["layout"] == "split",
        "double_buffer_wins": winner["layout"] == "co_resident_double_buffer",
    }


def compare_loqi_scaling_reports(
    standalone_path: Path,
    replica_paths: list[Path],
    *,
    minimum_efficiency: float = 0.9,
) -> dict[str, object]:
    """Compare one standalone LoQI worker with two concurrent replicas."""
    if len(replica_paths) != 2:
        raise BenchmarkError("LoQI scaling comparison requires exactly two replicas")
    if not 0 < minimum_efficiency <= 1:
        raise BenchmarkError("LoQI minimum scaling efficiency must be in (0, 1]")

    def load(path: Path) -> dict:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("status") != "complete" or payload.get("method") != "loqi":
            raise BenchmarkError(f"Invalid LoQI scaling report: {path}")
        payload = dict(payload)
        payload["report_path"] = str(Path(path).resolve())
        payload["report_sha256"] = file_sha256(str(path))
        return payload

    standalone = load(standalone_path)
    replicas = [load(path) for path in replica_paths]
    identity_keys = (
        "git_commit",
        "environment_lock_sha256",
        "artifact_manifest_sha256",
        "workload_sha256",
        "warmup_workload_sha256",
        "warmup_target_index",
        "target_indexes",
        "attempts_per_target",
        "repetitions",
    )
    for report in replicas:
        mismatched = [
            key for key in identity_keys if report.get(key) != standalone.get(key)
        ]
        if mismatched:
            raise BenchmarkError(f"LoQI scaling reports differ in {mismatched}")
    reports = [standalone, *replicas]
    if any(int(report.get("gpus_used", 0)) != 1 for report in reports):
        raise BenchmarkError("Every LoQI scaling report must charge one GPU")
    if any(report.get("config") != standalone.get("config") for report in replicas):
        raise BenchmarkError("LoQI scaling reports must use one generator config")
    slurm_values = [
        report.get("scheduler", {}).get("slurm_job_id") for report in reports
    ]
    if any(not value for value in slurm_values):
        raise BenchmarkError("LoQI scaling reports are missing Slurm allocation identity")
    slurm_jobs = {str(value) for value in slurm_values}
    if len(slurm_jobs) != 1:
        raise BenchmarkError("LoQI scaling reports were not produced in one allocation")

    standalone_wall = sum(
        float(item["end_to_end_seconds"]) for item in standalone["results"]
    )
    replica_wall = [
        sum(float(item["end_to_end_seconds"]) for item in report["results"])
        for report in replicas
    ]
    standalone_successes = int(standalone["summary"]["successes"])
    standalone_attempts = int(standalone["summary"]["attempts"])
    replica_successes = sum(int(report["summary"]["successes"]) for report in replicas)
    replica_attempts = sum(int(report["summary"]["attempts"]) for report in replicas)
    concurrent_wall = max(replica_wall)
    if (
        standalone_wall <= 0
        or concurrent_wall <= 0
        or standalone_attempts < 1
        or replica_attempts < 1
        or standalone_successes < 1
    ):
        raise BenchmarkError("LoQI scaling reports have no measurable valid rate")
    standalone_rate = standalone_successes / standalone_wall
    concurrent_node_seconds = 2.0 * concurrent_wall
    concurrent_rate_per_gpu = replica_successes / concurrent_node_seconds
    aggregate_rate = replica_successes / concurrent_wall
    scaling_efficiency = concurrent_rate_per_gpu / standalone_rate
    return {
        "format_version": 1,
        "selection_metric": "valid decoded coordinate sets per two-GPU node-second",
        "git_commit": standalone["git_commit"],
        "environment_lock_sha256": standalone["environment_lock_sha256"],
        "artifact_manifest_sha256": standalone["artifact_manifest_sha256"],
        "workload_sha256": standalone["workload_sha256"],
        "slurm_job_id": next(iter(slurm_jobs), None),
        "minimum_scaling_efficiency": minimum_efficiency,
        "standalone": {
            "config_id": standalone["config_id"],
            "attempts": standalone_attempts,
            "successes": standalone_successes,
            "wall_seconds": standalone_wall,
            "valid_sets_per_gpu_second": standalone_rate,
            "report": {
                "path": standalone["report_path"],
                "sha256": standalone["report_sha256"],
            },
        },
        "two_concurrent_replicas": {
            "config_ids": [report["config_id"] for report in replicas],
            "attempts": replica_attempts,
            "successes": replica_successes,
            "wall_seconds": concurrent_wall,
            "node_seconds": concurrent_node_seconds,
            "aggregate_valid_sets_per_second": aggregate_rate,
            "valid_sets_per_two_gpu_node_second": concurrent_rate_per_gpu,
            "scaling_efficiency": scaling_efficiency,
            "reports": [
                {"path": report["report_path"], "sha256": report["report_sha256"]}
                for report in replicas
            ],
        },
        "scaling_check_passed": scaling_efficiency >= minimum_efficiency,
    }


def _default_generator(method: str, config: dict):
    if method == "qwen_1p7b_fsq":
        from casf_benchmark.pilot.qwen import QwenFsqGenerator

        return QwenFsqGenerator(config)
    if method == "loqi":
        from casf_benchmark.pilot.loqi import LoqiGenerator

        return LoqiGenerator(config)
    raise BenchmarkError(f"Unsupported method {method!r}")


def run_benchmark(
    *,
    method: str,
    config: dict,
    config_id: str,
    workload_path: Path,
    target_indexes: list[int],
    attempts: int,
    repetitions: int,
    output_root: Path,
    artifact_manifest: Path,
    environment_lock: Path,
    repo_root: Path,
    gpus_used: int = 1,
    warmup: bool = True,
    warmup_workload_path: Path | None = None,
    warmup_target_index: int | None = None,
    generator_factory: Callable[[str, dict], object] = _default_generator,
) -> dict:
    """Run one frozen configuration and rank it by valid sets/node-second."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", config_id):
        raise BenchmarkError(f"Unsafe config_id {config_id!r}")
    if attempts < 1 or repetitions < 1 or gpus_used < 1:
        raise BenchmarkError("attempts, repetitions, and gpus_used must be positive")
    rows = load_workload(workload_path)
    resolved_warmup_workload = (
        Path(workload_path)
        if warmup_workload_path is None
        else Path(warmup_workload_path)
    )
    warmup_rows = (
        rows
        if resolved_warmup_workload.resolve() == Path(workload_path).resolve()
        else load_workload(resolved_warmup_workload)
    )
    if not target_indexes or any(index < 0 or index >= len(rows) for index in target_indexes):
        raise BenchmarkError("target_indexes are empty or outside the workload")
    if warmup_target_index is not None and not (
        0 <= warmup_target_index < len(warmup_rows)
    ):
        raise BenchmarkError("warmup_target_index is outside the warmup workload")
    manifest = load_artifact_manifest(artifact_manifest)
    if not environment_lock.is_file():
        raise BenchmarkError(f"Environment lock is missing: {environment_lock}")
    source_provenance = _source_provenance(repo_root)
    output_root = Path(output_root) / config_id
    output_root.mkdir(parents=True, exist_ok=True)

    load_started = time.perf_counter()
    generator = generator_factory(method, config)
    observed_load_seconds = time.perf_counter() - load_started
    warmup_seconds = 0.0
    resolved_warmup_index = (
        target_indexes[0] if warmup_target_index is None else warmup_target_index
    )
    if warmup:
        spec = plan_attempts(
            [warmup_rows[resolved_warmup_index]],
            method=method,
            n_attempts=1,
            ordinal_offset=resolved_warmup_index,
        )[0]
        started = time.perf_counter()
        generator.warmup(spec)
        warmup_seconds = time.perf_counter() - started

    mixed = method == "qwen_1p7b_fsq" and config.get("ligand_scheduling") == "limited_mixed"
    request_chunk_size = config.get("benchmark_request_chunk_size")
    if request_chunk_size is not None:
        if method != "loqi":
            raise BenchmarkError(
                "benchmark_request_chunk_size is only supported for LoQI"
            )
        if (
            isinstance(request_chunk_size, bool)
            or not isinstance(request_chunk_size, int)
            or request_chunk_size < 1
        ):
            raise BenchmarkError(
                "benchmark_request_chunk_size must be a positive integer"
            )
    if mixed and target_indexes != list(range(target_indexes[0], target_indexes[-1] + 1)):
        raise BenchmarkError("Mixed-ligand benchmark target indexes must be contiguous")
    target_groups = [target_indexes] if mixed else [[index] for index in target_indexes]
    results = []
    for repetition in range(repetitions):
        for target_group in target_groups:
            selected_rows = [rows[index] for index in target_group]
            target_index = target_group[0]
            if len(target_group) == 1:
                shard_id = f"target_{target_index:04d}_rep_{repetition:02d}"
            else:
                shard_id = (
                    f"targets_{target_group[0]:04d}_{target_group[-1]:04d}_"
                    f"rep_{repetition:02d}"
                )
            before = generator.timing_snapshot()

            def generate(specs):
                if method == "qwen_1p7b_fsq":
                    return generator.generate(
                        specs, batch_size=int(config.get("batch_size", attempts))
                    )
                if request_chunk_size is not None:
                    generated = []
                    for start in range(0, len(specs), request_chunk_size):
                        generated.extend(
                            generator.generate(specs[start : start + request_chunk_size])
                        )
                    return generated
                return generator.generate(specs)

            def timing_supplier():
                return _delta_timing(before, generator.timing_snapshot())

            started = time.perf_counter()
            path = run_shard(
                selected_rows,
                method=method,
                n_attempts=attempts,
                generate=generate,
                output_dir=output_root / "shards",
                shard_id=shard_id,
                run_id=config_id,
                config=config,
                ordinal_offset=target_index,
                timing_supplier=timing_supplier,
            )
            if path is None:
                raise BenchmarkError(f"Benchmark shard already exists: {shard_id}")
            reader_started = time.perf_counter()
            metadata, records, coordinates = read_binary_shard(path)
            reader_seconds = time.perf_counter() - reader_started
            end_to_end_seconds = time.perf_counter() - started
            valid = int(np.count_nonzero(records["status"] == int(AttemptStatus.SUCCESS)))
            failure_classes: dict[str, int] = {}
            coordinate_hashes: set[str] = set()
            for record in records:
                status = AttemptStatus(int(record["status"]))
                detail = AttemptDetail(int(record["detail"]))
                if status is AttemptStatus.SUCCESS:
                    offset = int(record["coord_offset"])
                    count = int(record["coord_atoms"])
                    coordinate_hashes.add(
                        hashlib.sha256(coordinates[offset : offset + count].tobytes()).hexdigest()
                    )
                else:
                    key = f"{status.name}:{detail.name}"
                    failure_classes[key] = failure_classes.get(key, 0) + 1
            expected_attempts = attempts * len(selected_rows)
            if len(records) != expected_attempts:
                raise BenchmarkError(
                    f"{shard_id} stored {len(records)} of {expected_attempts} attempts"
                )
            node_seconds = end_to_end_seconds * gpus_used
            uncompressed_bytes = int(metadata["uncompressed_coord_bytes"])
            compression_seconds = float(
                metadata["timings"].get("storage_compression_seconds", 0.0)
            )
            checksum_seconds = float(
                metadata["timings"].get("storage_checksum_seconds", 0.0)
            )
            results.append(
                {
                    "target_index": target_index,
                    "target_indexes": target_group,
                    "topology_id": selected_rows[0]["topology_id"],
                    "topology_ids": [row["topology_id"] for row in selected_rows],
                    "heavy_atom_count": max(int(row["heavy_atom_count"]) for row in selected_rows),
                    "total_atom_count": max(int(row["total_atom_count"]) for row in selected_rows),
                    "rotatable_bond_count": max(int(row["rotatable_bond_count"]) for row in selected_rows),
                    "macrocycle": max(int(row["macrocycle"]) for row in selected_rows),
                    "generation_tier": selected_rows[0]["generation_tier"],
                    "repetition": repetition,
                    "attempts": expected_attempts,
                    "successes": valid,
                    "failures": expected_attempts - valid,
                    "success_rate": valid / expected_attempts,
                    "unique_success_coordinate_fraction": (
                        len(coordinate_hashes) / valid if valid else 0.0
                    ),
                    "failure_classes": failure_classes,
                    "coordinate_rows": int(len(coordinates)),
                    "end_to_end_seconds": end_to_end_seconds,
                    "gpus_used": gpus_used,
                    "node_seconds": node_seconds,
                    "valid_sets_per_node_second": valid / node_seconds,
                    "bytes_written": sum(
                        child.stat().st_size for child in path.iterdir() if child.is_file()
                    ),
                    "storage": shard_storage_report(path),
                    "storage_throughput": {
                        "compression_bytes_per_second": (
                            uncompressed_bytes / compression_seconds
                            if compression_seconds > 0
                            else None
                        ),
                        "checksum_bytes_per_second": (
                            uncompressed_bytes / checksum_seconds
                            if checksum_seconds > 0
                            else None
                        ),
                        "reader_seconds": reader_seconds,
                        "decompression_bytes_per_second": (
                            uncompressed_bytes / reader_seconds
                            if reader_seconds > 0
                            else None
                        ),
                        "reader_compatibility_validated": True,
                    },
                    "timings": metadata["timings"],
                    "shard": str(path),
                }
            )

    total_valid = sum(item["successes"] for item in results)
    total_attempts = sum(item["attempts"] for item in results)
    total_node_seconds = sum(item["node_seconds"] for item in results)
    report = {
        "format_version": 1,
        "status": "complete",
        "config_id": config_id,
        "method": method,
        "config": config,
        "git_commit": _git_commit(repo_root),
        "source_provenance": source_provenance,
        "environment_lock": str(environment_lock),
        "environment_lock_sha256": file_sha256(str(environment_lock)),
        "artifact_manifest_sha256": manifest["manifest_sha256"],
        "workload": str(workload_path),
        "workload_sha256": file_sha256(str(workload_path)),
        "target_indexes": target_indexes,
        "attempts_per_target": attempts,
        "repetitions": repetitions,
        "gpus_used": gpus_used,
        "warmup_workload": str(resolved_warmup_workload) if warmup else None,
        "warmup_workload_sha256": (
            file_sha256(str(resolved_warmup_workload)) if warmup else None
        ),
        "warmup_target_index": resolved_warmup_index if warmup else None,
        "warmup_topology_id": (
            warmup_rows[resolved_warmup_index]["topology_id"] if warmup else None
        ),
        "load_seconds": getattr(generator, "load_seconds", observed_load_seconds),
        "observed_constructor_seconds": observed_load_seconds,
        "warmup_seconds": warmup_seconds,
        "hardware": _gpu_metadata(),
        "scheduler": {
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "slurm_step_id": os.environ.get("SLURM_STEP_ID"),
            "slurm_job_nodelist": os.environ.get("SLURM_JOB_NODELIST"),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "hostname": socket.gethostname(),
        },
        "results": results,
        "summary": {
            "attempts": total_attempts,
            "successes": total_valid,
            "failures": total_attempts - total_valid,
            "success_rate": total_valid / total_attempts,
            "node_seconds": total_node_seconds,
            "valid_sets_per_node_second": total_valid / total_node_seconds,
            "bytes_written": sum(item["bytes_written"] for item in results),
        },
    }
    output = output_root / "benchmark.json"
    temporary = output.with_suffix(".json.partial")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, output)
    return report
