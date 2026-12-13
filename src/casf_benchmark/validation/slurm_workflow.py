"""Submit and reconcile a self-running CPU Slurm validation/release workflow."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
from typing import Any

from .finalize_generated_dataset import finalize_release
from .generated_conformers import CONFIG_PATH, atomic_json, load_profile, profile_sha256
from .generated_conformer_statistics import STATISTICS_CONFIG_PATH
from .normalize_generated_dataset import source_shard_key, source_shards, verify_checksums


def _complete_validation(
    source: Path,
    validation_root: Path,
    expected_profile_hash: str,
) -> bool:
    key = source_shard_key(source)
    receipt_path = validation_root / "receipts" / f"{key}.json"
    result_path = validation_root / "results" / f"{key}.parquet"
    if not receipt_path.is_file() or not result_path.is_file():
        return False
    try:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return (
        receipt.get("state") == "complete"
        and receipt.get("source_shard") == str(source)
        and receipt.get("validation_profile_sha256") == expected_profile_hash
        and int(receipt.get("attempts", -1)) >= 0
    )


def _complete_normalization(source: Path, staging_root: Path) -> bool:
    key = source_shard_key(source)
    receipt_path = staging_root / "normalization_receipts" / f"{key}.json"
    if not receipt_path.is_file():
        return False
    try:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        destination = staging_root / "generated_dataset" / "shards" / receipt["shard_id"]
        if receipt.get("state") != "complete" or receipt.get("source_shard") != str(source):
            return False
        verify_checksums(destination)
    except (OSError, ValueError, KeyError, json.JSONDecodeError, RuntimeError):
        return False
    return True


def pending_indices(
    run_root: Path,
    validation_root: Path,
    staging_root: Path,
    profile_path: Path,
) -> list[int]:
    expected_profile_hash = profile_sha256(load_profile(profile_path))
    pending: list[int] = []
    for index, source in enumerate(source_shards(run_root)):
        if not _complete_validation(source, validation_root, expected_profile_hash):
            pending.append(index)
            continue
        if not _complete_normalization(source, staging_root):
            pending.append(index)
    return pending


def slurm_array_spec(indices: list[int]) -> str:
    if not indices:
        return ""
    ordered = sorted(set(indices))
    spans: list[str] = []
    start = previous = ordered[0]
    for value in ordered[1:]:
        if value == previous + 1:
            previous = value
            continue
        spans.append(str(start) if start == previous else f"{start}-{previous}")
        start = previous = value
    spans.append(str(start) if start == previous else f"{start}-{previous}")
    return ",".join(spans)


def slurm_array_batches(
    indices: list[int],
    max_array_size: int,
) -> list[tuple[int, list[int]]]:
    """Map global shard indices to scheduler-safe local array indices."""
    if max_array_size < 1:
        raise ValueError("max_array_size must be positive")
    batches: dict[int, list[int]] = {}
    for index in sorted(set(indices)):
        if index < 0:
            raise ValueError("Slurm array indices must be non-negative")
        offset = (index // max_array_size) * max_array_size
        batches.setdefault(offset, []).append(index - offset)
    return sorted(batches.items())


def _sbatch(arguments: list[str]) -> str:
    completed = subprocess.run(
        ["sbatch", "--parsable", *arguments],
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip().split(";", maxsplit=1)[0]


def _export_argument(values: dict[str, str | int]) -> str:
    for name, value in values.items():
        if "," in str(value):
            raise ValueError(f"Slurm export value contains a comma: {name}")
    return "ALL," + ",".join(f"{name}={value}" for name, value in values.items())


def _state_path(validation_root: Path) -> Path:
    return validation_root / "workflow.json"


def _update_state(
    validation_root: Path,
    *,
    state: str,
    round_number: int,
    pending: list[int],
    array_job_id: str | None = None,
    array_job_ids: list[str] | None = None,
    controller_job_id: str | None = None,
    release_root: Path | None = None,
) -> dict[str, Any]:
    path = _state_path(validation_root)
    try:
        current = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    except json.JSONDecodeError:
        current = {}
    history = list(current.get("history", []))
    event = {
        "state": state,
        "round": round_number,
        "pending_indices": pending,
        "array_job_id": array_job_id,
        "array_job_ids": array_job_ids or ([array_job_id] if array_job_id else []),
        "controller_job_id": controller_job_id,
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    history.append(event)
    result = {
        "state": state,
        "round": round_number,
        "pending_indices": pending,
        "array_job_id": array_job_id,
        "array_job_ids": array_job_ids or ([array_job_id] if array_job_id else []),
        "controller_job_id": controller_job_id,
        "release_root": str(release_root) if release_root else current.get("release_root"),
        "history": history,
    }
    atomic_json(path, result)
    return result


def _submit_round(
    *,
    repo_root: Path,
    run_root: Path,
    validation_root: Path,
    staging_root: Path,
    release_root: Path,
    profile_path: Path,
    statistics_config_path: Path,
    round_number: int,
    max_retries: int,
    max_parallel: int,
    pending: list[int],
) -> tuple[list[str], str]:
    logs = validation_root / "logs" / "workflow"
    logs.mkdir(parents=True, exist_ok=True)
    exported = {
        "CASF_REPO_ROOT": str(repo_root),
        "CASF_RUN_ROOT": str(run_root),
        "CASF_VALIDATION_ROOT": str(validation_root),
        "CASF_STAGING_ROOT": str(staging_root),
        "CASF_RELEASE_ROOT": str(release_root),
        "CASF_VALIDATION_PROFILE": str(profile_path),
        "CASF_STATISTICS_CONFIG": str(statistics_config_path),
        "CASF_WORKFLOW_ROUND": round_number,
        "CASF_MAX_RETRIES": max_retries,
        "CASF_MAX_PARALLEL": max_parallel,
    }
    job_slug = run_root.name[:32]
    max_array_size = int(os.environ.get("CASF_SLURM_MAX_ARRAY_SIZE", "1001"))
    batches = slurm_array_batches(pending, max_array_size)
    if len(batches) > max_parallel:
        raise ValueError(
            "More scheduler array batches than allowed parallel tasks; increase "
            "CASF_MAX_PARALLEL or CASF_SLURM_MAX_ARRAY_SIZE"
        )
    parallel_limits = [max_parallel // len(batches)] * len(batches)
    for index in range(max_parallel % len(batches)):
        parallel_limits[index] += 1
    array_job_ids: list[str] = []
    for batch_number, ((offset, local_indices), parallel_limit) in enumerate(
        zip(batches, parallel_limits, strict=True)
    ):
        batch_exported = {**exported, "CASF_SHARD_INDEX_OFFSET": offset}
        array_job_ids.append(
            _sbatch(
                [
                    f"--job-name={job_slug}-validate-r{round_number}-b{batch_number}",
                    f"--array={slurm_array_spec(local_indices)}%{parallel_limit}",
                    f"--output={logs}/%A_%a.out",
                    f"--error={logs}/%A_%a.err",
                    f"--export={_export_argument(batch_exported)}",
                    str(repo_root / "scripts" / "run_generated_dataset_shard.sbatch"),
                ]
            )
        )
    controller_job_id = _sbatch(
        [
            f"--job-name={job_slug}-reconcile-r{round_number}",
            f"--dependency=afterany:{':'.join(array_job_ids)}",
            f"--output={logs}/%j-reconcile.out",
            f"--error={logs}/%j-reconcile.err",
            f"--export={_export_argument(exported)}",
            str(repo_root / "scripts" / "reconcile_generated_dataset.sbatch"),
        ]
    )
    _update_state(
        validation_root,
        state="submitted" if round_number == 0 else "retry_submitted",
        round_number=round_number,
        pending=pending,
        array_job_id=array_job_ids[0],
        array_job_ids=array_job_ids,
        controller_job_id=controller_job_id,
        release_root=release_root,
    )
    return array_job_ids, controller_job_id


def submit_workflow(
    *,
    repo_root: Path,
    run_root: Path,
    validation_root: Path,
    release_root: Path,
    profile_path: Path,
    statistics_config_path: Path,
    max_retries: int,
    max_parallel: int,
) -> dict[str, Any]:
    staging_root = Path(str(release_root) + ".staging")
    if release_root.is_dir() and (release_root / "COMPLETE").is_file():
        result = _update_state(
            validation_root,
            state="complete",
            round_number=0,
            pending=[],
            release_root=release_root,
        )
        print(json.dumps(result, sort_keys=True))
        return result
    staging_root.mkdir(parents=True, exist_ok=True)
    pending = pending_indices(run_root, validation_root, staging_root, profile_path)
    if not pending:
        finalize_release(
            run_root,
            validation_root,
            staging_root,
            release_root,
            profile_path,
            statistics_config_path,
        )
        result = _update_state(
            validation_root,
            state="complete",
            round_number=0,
            pending=[],
            release_root=release_root,
        )
        print(json.dumps(result, sort_keys=True))
        return result
    array_job_ids, controller_job_id = _submit_round(
        repo_root=repo_root,
        run_root=run_root,
        validation_root=validation_root,
        staging_root=staging_root,
        release_root=release_root,
        profile_path=profile_path,
        statistics_config_path=statistics_config_path,
        round_number=0,
        max_retries=max_retries,
        max_parallel=max_parallel,
        pending=pending,
    )
    result = {
        "state": "submitted",
        "array_job_id": array_job_ids[0],
        "array_job_ids": array_job_ids,
        "controller_job_id": controller_job_id,
        "pending_indices": pending,
    }
    print(json.dumps(result, sort_keys=True))
    return result


def reconcile_workflow(
    *,
    repo_root: Path,
    run_root: Path,
    validation_root: Path,
    staging_root: Path,
    release_root: Path,
    profile_path: Path,
    statistics_config_path: Path,
    round_number: int,
    max_retries: int,
    max_parallel: int,
) -> dict[str, Any]:
    pending = pending_indices(run_root, validation_root, staging_root, profile_path)
    if pending:
        if round_number >= max_retries:
            result = _update_state(
                validation_root,
                state="failed",
                round_number=round_number,
                pending=pending,
                release_root=release_root,
            )
            raise RuntimeError(
                f"Workflow still has incomplete shard indices after retries: {pending}"
            )
        next_round = round_number + 1
        array_job_ids, controller_job_id = _submit_round(
            repo_root=repo_root,
            run_root=run_root,
            validation_root=validation_root,
            staging_root=staging_root,
            release_root=release_root,
            profile_path=profile_path,
            statistics_config_path=statistics_config_path,
            round_number=next_round,
            max_retries=max_retries,
            max_parallel=max_parallel,
            pending=pending,
        )
        result = {
            "state": "retry_submitted",
            "round": next_round,
            "array_job_id": array_job_ids[0],
            "array_job_ids": array_job_ids,
            "controller_job_id": controller_job_id,
            "pending_indices": pending,
        }
        print(json.dumps(result, sort_keys=True))
        return result

    finalize_release(
        run_root,
        validation_root,
        staging_root,
        release_root,
        profile_path,
        statistics_config_path,
    )
    result = _update_state(
        validation_root,
        state="complete",
        round_number=round_number,
        pending=[],
        release_root=release_root,
    )
    print(json.dumps(result, sort_keys=True))
    return result


def _common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--repo-root", required=True, type=Path)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--validation-root", required=True, type=Path)
    parser.add_argument("--release-root", required=True, type=Path)
    parser.add_argument("--profile", type=Path, default=CONFIG_PATH)
    parser.add_argument("--statistics-config", type=Path, default=STATISTICS_CONFIG_PATH)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--max-parallel", type=int, default=32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    submit = subparsers.add_parser("submit")
    _common_arguments(submit)
    reconcile = subparsers.add_parser("reconcile")
    _common_arguments(reconcile)
    reconcile.add_argument("--staging-root", required=True, type=Path)
    reconcile.add_argument("--round", required=True, type=int)
    args = parser.parse_args()
    common = {
        "repo_root": args.repo_root.resolve(),
        "run_root": args.run_root.resolve(),
        "validation_root": args.validation_root.resolve(),
        "release_root": args.release_root.resolve(),
        "profile_path": args.profile.resolve(),
        "statistics_config_path": args.statistics_config.resolve(),
        "max_retries": args.max_retries,
        "max_parallel": args.max_parallel,
    }
    if args.max_retries < 0 or args.max_parallel < 1:
        parser.error("retry and parallelism settings must be non-negative/positive")
    if args.command == "submit":
        submit_workflow(**common)
    else:
        reconcile_workflow(
            **common,
            staging_root=args.staging_root.resolve(),
            round_number=args.round,
        )


if __name__ == "__main__":
    main()
