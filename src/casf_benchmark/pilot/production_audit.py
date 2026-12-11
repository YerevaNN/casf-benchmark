"""Production provenance capture and exact two-million-attempt completion audit."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import socket
import subprocess
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from casf_benchmark.pilot.artifacts import load_artifact_manifest
from casf_benchmark.pilot.identity import file_sha256
from casf_benchmark.pilot.production_storage import validate_production_layout
from casf_benchmark.pilot.storage import validate_binary_shard
from casf_benchmark.pilot.worker import shard_tree_sha256
from casf_benchmark.pilot.workload import load_workload


class CompletionAuditError(RuntimeError):
    """A production provenance or exact-coverage invariant failed."""


def _imports():
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise CompletionAuditError("Production audit requires pyarrow") from exc
    return pa, pq


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def _command(command: list[str]) -> str | None:
    try:
        return subprocess.check_output(command, text=True, timeout=20).strip()
    except Exception:
        return None


def _installed_versions() -> dict[str, str | None]:
    names = (
        "casf-benchmark",
        "torch",
        "vllm",
        "transformers",
        "tokenizers",
        "torch-geometric",
        "torch-scatter",
        "torch-sparse",
        "pyarrow",
        "zarr",
    )
    result: dict[str, str | None] = {}
    for name in names:
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def write_run_manifest(
    *,
    output: Path,
    run_id: str,
    phase: str,
    repo_root: Path,
    artifact_manifest: Path,
    workload: Path,
    optimization_workload: Path,
    qwen_config: Path,
    loqi_config: Path,
    qwen_lock: Path,
    loqi_lock: Path,
    queue_manifest_sha256: str,
    source_commit: str | None = None,
) -> dict[str, Any]:
    """Create or append one allocation to an immutable run-level manifest."""
    artifact = load_artifact_manifest(artifact_manifest)
    immutable = {
        "run_id": run_id,
        "source_commit": source_commit
        or _command(["git", "-C", str(repo_root), "rev-parse", "HEAD"]),
        "source_tree_clean": not bool(
            _command(["git", "-C", str(repo_root), "status", "--porcelain"])
        ),
        "artifact_manifest": str(Path(artifact_manifest).resolve()),
        "artifact_manifest_sha256": artifact["manifest_sha256"],
        "workload": str(Path(workload).resolve()),
        "workload_sha256": file_sha256(str(workload)),
        "optimization_workload": str(Path(optimization_workload).resolve()),
        "optimization_workload_sha256": file_sha256(str(optimization_workload)),
        "qwen_config": str(Path(qwen_config).resolve()),
        "qwen_config_sha256": file_sha256(str(qwen_config)),
        "loqi_config": str(Path(loqi_config).resolve()),
        "loqi_config_sha256": file_sha256(str(loqi_config)),
        "qwen_lock_sha256": file_sha256(str(qwen_lock)),
        "loqi_lock_sha256": file_sha256(str(loqi_lock)),
        "queue_manifest_sha256": queue_manifest_sha256,
        "attempt_contract": {
            "ligands": 1000,
            "qwen_attempts_per_ligand": 1000,
            "loqi_attempts_per_ligand": 1000,
            "post_generation_processing": "none",
        },
    }
    allocation = {
        "phase": phase,
        "recorded_at_unix": time.time(),
        "hostname": socket.gethostname(),
        "slurm": {
            key: os.environ.get(key)
            for key in (
                "SLURM_JOB_ID",
                "SLURM_JOB_NAME",
                "SLURM_JOB_NODELIST",
                "SLURM_JOB_PARTITION",
                "SLURM_JOB_QOS",
                "SLURM_CPUS_PER_TASK",
                "SLURM_NTASKS",
                "SLURM_MEM_PER_NODE",
                "CUDA_VISIBLE_DEVICES",
            )
        },
        "gpu_inventory": _command(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,name,driver_version,memory.total",
                "--format=csv,noheader,nounits",
            ]
        ),
        "cpu_binding": _command(["taskset", "-pc", str(os.getpid())]),
        "versions": _installed_versions(),
    }
    output = Path(output)
    if output.is_file():
        payload = json.loads(output.read_text())
        for key, value in immutable.items():
            if payload.get(key) != value:
                raise CompletionAuditError(f"Run manifest immutable field changed: {key}")
    else:
        payload = {"format_version": 1, **immutable, "allocations": []}
    allocation_identity = (
        allocation["phase"],
        allocation["slurm"].get("SLURM_JOB_ID"),
    )
    existing = {
        (item["phase"], item.get("slurm", {}).get("SLURM_JOB_ID"))
        for item in payload["allocations"]
    }
    if allocation_identity not in existing:
        payload["allocations"].append(allocation)
    _atomic_json(output, payload)
    return payload


def _token_audit_selected(ligand_id: str, attempt_id: int) -> bool:
    digest = hashlib.sha256(
        f"qwen-token-audit-v1|{ligand_id}|{attempt_id}".encode()
    ).digest()
    return int.from_bytes(digest[:8], "big") % 100 < 1


def _captured_token_identities(path: Path) -> set[tuple[str, int]]:
    if not path.is_file():
        raise CompletionAuditError(f"Qwen token capture is missing: {path}")
    identities: set[tuple[str, int]] = set()
    with path.open(encoding="utf-8") as handle:
        try:
            header = json.loads(next(handle))
        except (StopIteration, json.JSONDecodeError) as exc:
            raise CompletionAuditError(f"Invalid token capture header: {path}") from exc
        if header.get("record_type") != "header" or header.get("stop_token_id") != 151672:
            raise CompletionAuditError(f"Wrong Qwen token capture contract: {path}")
        for line in handle:
            record = json.loads(line)
            checksum = record.pop("stream_sha256", None)
            expected = hashlib.sha256(
                json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
            if checksum != expected:
                raise CompletionAuditError(f"Token stream checksum mismatch: {path}")
            spec = record["spec"]
            identity = (str(spec["topology_id"]), int(spec["attempt_index"]))
            if identity in identities:
                raise CompletionAuditError(f"Duplicate token stream {identity}")
            identities.add(identity)
    return identities


def audit_completed_run(
    *,
    run_root: Path,
    workload: Path,
    qwen_config: Path,
    loqi_config: Path,
    expected_attempts_per_method: int = 1000,
) -> dict[str, Any]:
    """Validate exact terminal coverage, coordinates, receipts, and Qwen tokens."""
    pa, pq = _imports()
    run_root = Path(run_root).resolve()
    rows = load_workload(workload)
    if len(rows) != 1000:
        raise CompletionAuditError(f"Primary workload has {len(rows)} rows, expected 1000")
    ligand_ids = [str(row["topology_id"]) for row in rows]
    if len(set(ligand_ids)) != len(ligand_ids):
        raise CompletionAuditError("Primary workload contains duplicate ligand IDs")
    ordinal_by_ligand = {ligand_id: index for index, ligand_id in enumerate(ligand_ids)}
    methods = ("qwen_1p7b_fsq", "loqi")
    expected_hashes = {
        "qwen_1p7b_fsq": file_sha256(str(qwen_config)),
        "loqi": file_sha256(str(loqi_config)),
    }
    coverage = {
        method: np.zeros((len(rows), expected_attempts_per_method), dtype=np.bool_)
        for method in methods
    }
    counts = {
        method: np.zeros((len(rows), 2), dtype=np.uint32) for method in methods
    }
    failure_classes: Counter[tuple[str, str, str]] = Counter()
    shards = sorted((run_root / "generated_dataset" / "shards").glob("shard_*"))
    if not shards:
        raise CompletionAuditError("No sealed production shards are present on YSU")
    receipt_path = run_root / "generated_dataset" / "transfer_manifest.parquet"
    if not receipt_path.is_file():
        raise CompletionAuditError("Transfer manifest is missing")
    receipt_rows = pq.read_table(receipt_path).to_pylist()
    receipts = {str(row["shard_id"]): row for row in receipt_rows}
    if len(receipts) != len(receipt_rows):
        raise CompletionAuditError("Transfer manifest contains duplicate shard receipts")
    total_rows = 0
    for shard in shards:
        name = shard.name
        receipt = receipts.get(name)
        if receipt is None or receipt.get("verified") is not True:
            raise CompletionAuditError(f"Shard lacks a verified transfer receipt: {name}")
        if shard_tree_sha256(shard) != receipt["shard_tree_sha256"]:
            raise CompletionAuditError(f"Transferred shard tree checksum mismatch: {name}")
        meta, _records = validate_binary_shard(shard)
        layout = validate_production_layout(shard)
        table = pq.read_table(shard / "attempts.parquet")
        if table.num_rows != int(layout["attempts"]):
            raise CompletionAuditError(f"Shard row count mismatch: {name}")
        columns = table.to_pydict()
        token_identities: set[tuple[str, int]] = set()
        if meta["method"] == "qwen_1p7b_fsq":
            token_identities = _captured_token_identities(
                shard / "token_streams" / "token_ids.jsonl"
            )
        for index in range(table.num_rows):
            ligand_id = str(columns["ligand_id"][index])
            method = str(columns["generator"][index])
            attempt_id = int(columns["attempt_id"][index])
            ordinal = ordinal_by_ligand.get(ligand_id)
            if method not in coverage or ordinal is None:
                raise CompletionAuditError(f"Unexpected terminal identity in {name}")
            if not 0 <= attempt_id < expected_attempts_per_method:
                raise CompletionAuditError(f"Attempt ID outside 0..999 in {name}")
            if coverage[method][ordinal, attempt_id]:
                raise CompletionAuditError(
                    f"Duplicate terminal attempt {ligand_id}:{method}:{attempt_id}"
                )
            if str(columns["config_hash"][index]) != expected_hashes[method]:
                raise CompletionAuditError(f"Config hash mismatch in {name}")
            coverage[method][ordinal, attempt_id] = True
            status = str(columns["status"][index])
            if status == "success":
                counts[method][ordinal, 0] += 1
            elif status == "failure":
                category = columns["failure_category"][index]
                detail = columns["failure_detail"][index]
                if not category or not detail:
                    raise CompletionAuditError(f"Untyped failed attempt in {name}")
                counts[method][ordinal, 1] += 1
                failure_classes[(method, str(category), str(detail))] += 1
            else:
                raise CompletionAuditError(f"Nonterminal attempt state {status!r}")
            if method == "qwen_1p7b_fsq":
                required_token = (
                    str(columns["batch_group"][index]) == "optimization"
                    or status == "failure"
                    or _token_audit_selected(ligand_id, attempt_id)
                )
                if required_token and (ligand_id, attempt_id) not in token_identities:
                    raise CompletionAuditError(
                        f"Required Qwen token stream missing for {ligand_id}:{attempt_id}"
                    )
        total_rows += table.num_rows
    for method in methods:
        missing = int(coverage[method].size - coverage[method].sum())
        if missing:
            raise CompletionAuditError(f"{method} has {missing} missing terminal attempts")
    expected_total = len(rows) * expected_attempts_per_method * len(methods)
    if total_rows != expected_total:
        raise CompletionAuditError(f"Observed {total_rows} rows, expected {expected_total}")
    per_ligand = []
    for ordinal, ligand_id in enumerate(ligand_ids):
        for method in methods:
            per_ligand.append(
                {
                    "ligand_id": ligand_id,
                    "target_ordinal": ordinal,
                    "generator": method,
                    "scheduled_attempts": expected_attempts_per_method,
                    "valid_conformers": int(counts[method][ordinal, 0]),
                    "failed_attempts": int(counts[method][ordinal, 1]),
                }
            )
    per_ligand_path = run_root / "generated_dataset" / "per_ligand_counts.parquet"
    temporary = per_ligand_path.with_suffix(".parquet.partial")
    pq.write_table(pa.Table.from_pylist(per_ligand), temporary, compression="zstd")
    os.replace(temporary, per_ligand_path)
    report = {
        "format_version": 1,
        "status": "passed",
        "audited_at_unix": time.time(),
        "workload_sha256": file_sha256(str(workload)),
        "ligands": len(rows),
        "attempts_per_ligand_per_method": expected_attempts_per_method,
        "terminal_attempts": total_rows,
        "expected_terminal_attempts": expected_total,
        "shards": len(shards),
        "receipts": len(receipts),
        "config_hashes": expected_hashes,
        "method_counts": {
            method: {
                "scheduled": int(counts[method].sum()),
                "successes": int(counts[method][:, 0].sum()),
                "failures": int(counts[method][:, 1].sum()),
            }
            for method in methods
        },
        "failure_classes": [
            {"generator": key[0], "category": key[1], "detail": key[2], "count": value}
            for key, value in sorted(failure_classes.items())
        ],
        "per_ligand_counts": str(per_ligand_path),
        "per_ligand_counts_sha256": file_sha256(str(per_ligand_path)),
        "transfer_manifest_sha256": file_sha256(str(receipt_path)),
    }
    output = run_root / "completion_audit.json"
    _atomic_json(output, report)
    return report

