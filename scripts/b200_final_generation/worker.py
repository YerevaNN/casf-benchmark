#!/usr/bin/env python3
"""Run one independent V22 Qwen/CoordToken replica for a planned campaign job."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Sequence

import yaml

from casf_benchmark.final_generation.qualification import validate_qualification, validate_rows

from casf_benchmark.final_generation.storage import (
    ShardWriter,
    SpoolPolicy,
    StorageBackpressure,
    completed_ligands,
    file_sha256,
    select_spool,
)


def group_size_for_budget(
    budget: int, *, target_requests: int, maximum_ligands: int, active_sequences: int
) -> int:
    """Fill the V22 request window while keeping every group in one budget tier."""
    if min(budget, target_requests, maximum_ligands, active_sequences) < 1:
        raise ValueError("Grouping inputs must be positive")
    return max(1, min(maximum_ligands, target_requests // budget, active_sequences // budget))


def _load_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ValueError("Deployment config must have schema_version: 1")
    return payload


def _load_job(
    campaign_root: Path, job_id: int, rank: int, deployment: dict[str, Any]
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    campaign_path = campaign_root / "campaign.json"
    campaign_contract = deployment["campaign"]
    if file_sha256(campaign_path) != campaign_contract["sha256"]:
        raise ValueError("Campaign manifest does not match the frozen v4 campaign")
    campaign = json.loads(campaign_path.read_text(encoding="utf-8"))
    index_contract = deployment["index"]
    qualification = validate_qualification(deployment, campaign)
    expected_campaign = {
        "source_index_version": index_contract["version"],
        "source_index": index_contract["qwen_input"],
        "source_index_sha256": index_contract["sha256"],
        "ligands": int(campaign_contract["ligands"] if qualification else index_contract["molecules"]),
        "required_id_prefix": index_contract["resolved_id_prefix"],
        "attempts": int(campaign_contract["attempts"]),
    }
    for key, expected in expected_campaign.items():
        if campaign.get(key) != expected:
            raise ValueError(f"Campaign does not match the v4 index contract for {key}")
    source_contract = campaign.get("source_index_contract", {})
    if source_contract.get("legacy_stereo_perception") is not False:
        raise ValueError("Campaign was not planned with modern RDKit stereo perception")
    if source_contract.get("remove_hs") is not False:
        raise ValueError("Campaign planning removed explicit hydrogens")
    if source_contract.get("rdkit_version") != index_contract["rdkit_version"]:
        raise ValueError("Campaign was planned with the wrong RDKit release")
    if len(campaign.get("jobs", [])) != int(campaign_contract["jobs"]):
        raise ValueError("Campaign job count differs from the frozen v4 campaign")
    try:
        job = next(item for item in campaign["jobs"] if int(item["job_id"]) == job_id)
    except StopIteration as exc:
        raise ValueError(f"Campaign has no job {job_id}") from exc
    path = campaign_root / job["path"]
    if file_sha256(path) != job["sha256"]:
        raise ValueError(f"Campaign job checksum changed: {path}")
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if int(row["worker_rank"]) == rank]
    rows.sort(key=lambda row: int(row["rank_sequence"]))
    if not rows:
        raise ValueError(f"Job {job_id} has no work for rank {rank}")
    budgets = {int(row["generation_budget"]) for row in rows}
    if budgets != {int(job["budget"])}:
        raise ValueError("Job rows and campaign budget disagree")
    if len({row["topology_id"] for row in rows}) != len(rows):
        raise ValueError("Job contains duplicate topology IDs")
    prefix = str(index_contract["resolved_id_prefix"])
    if any(not row["topology_id"].startswith(prefix) for row in rows):
        raise ValueError("Job contains an ID outside the v4 resolved-ID namespace")
    if qualification:
        validate_rows(rows)
    return job, rows


def _spool_policies(deployment: dict[str, Any]) -> tuple[SpoolPolicy, ...]:
    return tuple(
        SpoolPolicy(
            name=str(item["name"]),
            path=Path(item["path"]),
            minimum_free_bytes=int(item["minimum_free_bytes"]),
            mount_point=Path(item["mount_point"]) if item.get("mount_point") else None,
        )
        for item in deployment["storage"]["spools"]
    )


def _hardware_identity(rank: int, world_size: int) -> dict[str, str]:
    if int(os.environ.get("SLURM_NTASKS", "0")) != world_size:
        raise ValueError(f"Expected exactly {world_size} Slurm tasks")
    if int(os.environ.get("SLURM_PROCID", "-1")) != rank:
        raise ValueError("Worker rank differs from SLURM_PROCID")
    assigned = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not assigned or "," in assigned:
        raise ValueError("Each worker must see exactly one assigned B200")
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            assigned,
            "--query-gpu=uuid,name,memory.total",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    parts = output.split(", ")
    if len(parts) != 3 or "B200" not in parts[1]:
        raise ValueError(f"Expected one B200, observed {output!r}")
    return {"gpu_uuid": parts[0], "gpu_name": parts[1], "gpu_memory_mib": parts[2]}


def _wait_for_space(
    policies: Sequence[SpoolPolicy], deployment: dict[str, Any]
) -> dict[str, Any]:
    storage = deployment["storage"]
    began = time.monotonic()
    timeout = int(storage["backpressure_timeout_seconds"])
    poll = int(storage["backpressure_poll_seconds"])
    while True:
        try:
            policy = select_spool(
                policies,
                reserve_bytes=int(storage["concurrent_writer_reserve_bytes"]),
            )
            return {
                "spool": policy.name,
                "wait_seconds": time.monotonic() - began,
                "free_bytes": shutil.disk_usage(policy.path).free,
            }
        except StorageBackpressure:
            if time.monotonic() - began >= timeout:
                raise
            time.sleep(poll)


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def run_worker(
    *,
    deployment_path: Path,
    resolved_config_path: Path,
    campaign_root: Path,
    run_id: str,
    job_id: int,
    control_root: Path,
    max_ligands_per_worker: int | None = None,
    preflight_only: bool = False,
) -> dict[str, Any]:
    deployment = _load_yaml(deployment_path)
    generation = deployment["generation"]
    world_size = int(generation["world_size"])
    rank = int(os.environ["SLURM_PROCID"])
    identity = _hardware_identity(rank, world_size)
    job, rows = _load_job(campaign_root, job_id, rank, deployment)
    if max_ligands_per_worker is not None:
        if max_ligands_per_worker < 1:
            raise ValueError("Pilot ligand limit must be positive")
        selected_rows = rows[:max_ligands_per_worker]
        pilot = True
    else:
        selected_rows = rows
        pilot = False
    policies = _spool_policies(deployment)
    resolved = json.loads(resolved_config_path.read_text(encoding="utf-8"))
    if resolved.get("production_v22_source_commit") != deployment["v22"]["source_commit"]:
        raise ValueError("Resolved runtime does not identify the pinned V22 source")
    if rank == 0 and not preflight_only:
        run_manifest = {
            "format_version": 1,
            "run_id": run_id,
            "generator": "qwen_1p7b_fsq_v22",
            "source_commit": os.environ.get("CASF_SOURCE_COMMIT", "unknown"),
            "v22_source_commit": deployment["v22"]["source_commit"],
            "deployment_config_sha256": file_sha256(deployment_path),
            "resolved_config_sha256": file_sha256(resolved_config_path),
            "campaign_sha256": file_sha256(campaign_root / "campaign.json"),
            "campaign_source_index_sha256": json.loads(
                (campaign_root / "campaign.json").read_text(encoding="utf-8")
            )["source_index_sha256"],
            "index_version": deployment["index"]["version"],
            "resolved_id_prefix": deployment["index"]["resolved_id_prefix"],
            "legacy_stereo_perception": False,
            "remove_explicit_hydrogens": False,
            "seed_base": int(generation["seed_base"]),
            "budgets_by_strict_rotatable_bonds": generation[
                "budgets_by_strict_rotatable_bonds"
            ],
            "model_weight_sha256": deployment["v22"]["model_weight_sha256"],
            "decoder_sha256": deployment["v22"]["decoder_sha256"],
            "post_generation_processing": "none",
            "storage_format": "SDF topology + flat float32 Zarr + Parquet attempt tables",
            "pilot_max_ligands_per_worker": max_ligands_per_worker,
            "qualification_only": bool(deployment.get("qualification")),
        }
        for policy in policies:
            policy.validate()
            manifest_path = policy.path / run_id / "generated_dataset" / "run_manifest.json"
            if manifest_path.is_file():
                if json.loads(manifest_path.read_text(encoding="utf-8")) != run_manifest:
                    raise ValueError(f"Run manifest changed at {manifest_path}")
            else:
                _atomic_json(manifest_path, run_manifest)
    finished = completed_ligands(policies, run_id=run_id, job_id=job_id, worker_rank=rank)
    expected_ids = {row["topology_id"] for row in selected_rows}
    unexpected = finished - expected_ids
    if unexpected:
        raise ValueError(f"Completion receipts contain unexpected job ligands: {sorted(unexpected)[:3]}")
    remaining_rows = [row for row in selected_rows if row["topology_id"] not in finished]
    worker_root = control_root / run_id / f"job-{job_id:04d}" / f"rank-{rank:02d}"
    if not remaining_rows:
        report = {
            "state": "complete",
            "run_id": run_id,
            "job_id": job_id,
            "worker_rank": rank,
            "ligands": len(selected_rows),
            "attempts": len(selected_rows) * int(job["budget"]),
            "resumed_without_generation": True,
            "pilot": pilot,
        }
        _atomic_json(worker_root / ("PILOT_COMPLETE.json" if pilot else "COMPLETE.json"), report)
        return report

    _wait_for_space(policies, deployment)
    stage = Path(deployment["v22"]["runtime_stage"])
    sys.path.insert(0, str(stage / "v22"))
    runtime = str(Path(deployment["v22"]["molgen_runtime_path"]))
    if runtime not in sys.path:
        sys.path.insert(0, runtime)

    from rdkit import Chem

    Chem.SetUseLegacyStereoPerception(False)

    # These imports intentionally resolve from the exact staged V22 commit.
    from core import Parser, topology
    from models import DeviceMemory, VLLM, precision_setup
    from optimized_decoder import OptimizedDecoder
    from package_distribution_cache import during_tokenizer_import
    import torch

    precision_setup()
    if torch.cuda.is_initialized():
        raise RuntimeError("Parent CUDA initialized before the deferred V22 engine")
    with during_tokenizer_import(resolved):
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            resolved["model_path"], local_files_only=True, padding_side="left"
        )
    tokenizer.pad_token = tokenizer.eos_token
    tops = [topology(row) for row in remaining_rows]
    budget = int(job["budget"])
    group_size = group_size_for_budget(
        budget,
        target_requests=int(generation["target_requests_per_group"]),
        maximum_ligands=int(generation["maximum_ligands_per_group"]),
        active_sequences=int(resolved["active_sequences"]),
    )
    parser = Parser(tokenizer)
    engine = VLLM(resolved, tokenizer)
    decoder = OptimizedDecoder(resolved)
    memory = DeviceMemory(resolved.get("memory_monitor_backend", "nvml"))
    memory.start()
    if preflight_only:
        _atomic_json(worker_root / "PREFLIGHT_INPUT.json", {
            "run_id": run_id, "job_id": job_id, "worker_rank": rank, "hardware": identity,
            "source_commit": os.environ.get("CASF_SOURCE_COMMIT"), "new_qwen_attempts": 0,
            "decoder_width_counts": dict(Counter((len(top.tokens) + 7) // 8 * 8 for top in tops)),
        })
    decoder.prepare(tops, int(resolved["decoder_chunk"]), bool(resolved["decoder_graph"]))
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        preflight = decoder.memory_preflight(
            tops, int(resolved["decoder_chunk"]), bool(resolved["decoder_graph"])
        )
    minimum = memory.assert_floor(float(resolved["minimum_free_vram_fraction"]))
    child_minimum = engine.model.collective_rpc(
        "throughput_assert_memory_floor",
        args=(float(resolved["minimum_free_vram_fraction"]),),
    )
    if len(child_minimum) != 1:
        raise RuntimeError("Missing V22 engine memory coverage")
    preflight["minimum_free_vram_fraction"] = min(minimum, child_minimum[0])
    engine.reset_prefix_cache()

    if preflight_only:
        minimum_free = min(memory.stop(), *engine.model.collective_rpc("throughput_finish_memory"))
        if minimum_free < float(resolved["minimum_free_vram_fraction"]):
            raise RuntimeError("Decoder memory preflight crossed the free-VRAM floor")
        report = {"state": "preflight_complete", "run_id": run_id, "job_id": job_id,
                  "worker_rank": rank, "hardware": identity, "ligands": len(tops),
                  "new_qwen_attempts": 0, "minimum_free_vram_fraction": minimum_free,
                  "decoder_preflight": preflight}
        _atomic_json(worker_root / "PREFLIGHT_COMPLETE.json", report)
        return report

    storage = deployment["storage"]
    writer = ShardWriter(
        run_id=run_id,
        job_id=job_id,
        worker_rank=rank,
        spool_policies=policies,
        target_shard_bytes=int(storage["target_shard_bytes"]),
        maximum_shard_bytes=int(storage["maximum_shard_bytes"]),
        concurrent_writer_reserve=int(storage["concurrent_writer_reserve_bytes"]),
        seed_base=int(generation["seed_base"]),
        token_audit_modulus=int(storage["token_audit_modulus"]),
    )
    began = time.perf_counter()
    started_at = time.time()
    pending = deque()
    committed: list[str] = []
    receipts: list[dict[str, Any]] = []
    status_counts: Counter[str] = Counter()
    generation_seconds = 0.0
    backpressure_seconds = 0.0

    def process(group, generated, interval, seconds):
        group_receipts = []
        group_ids = []
        group_counts: Counter[str] = Counter()
        with torch.cuda.stream(stream):
            for top, token_ids in zip(group, generated):
                parsed, parse_seconds = parser.batch(token_ids, top)
                statuses, xyz, metrics = decoder.batched(top, parsed)
                metrics.update(
                    {
                        "parse_seconds": parse_seconds,
                        "generation_group_seconds": seconds,
                        "generation_group_size": len(group),
                        "generation_group_interval": interval,
                    }
                )
                group_receipts.extend(
                    writer.add_ligand(
                        ligand_id=top.row["topology_id"],
                        smiles=top.row["generator_prompt_smiles"],
                        strict_rotatable_bonds=int(top.row["strict_rotatable_bonds"]),
                        token_ids=token_ids,
                        statuses=statuses,
                        coordinates=xyz,
                        metrics=metrics,
                    )
                )
                group_ids.append(top.row["topology_id"])
                group_counts.update(statuses)
        return group_ids, group_receipts, group_counts

    def collect(future) -> None:
        group_ids, group_receipts, group_counts = future.result()
        committed.extend(group_ids)
        receipts.extend(group_receipts)
        status_counts.update(group_counts)
        print(
            json.dumps(
                {
                    "job_id": job_id,
                    "worker_rank": rank,
                    "committed_ligands": len(finished) + len(committed),
                    "total_ligands": len(selected_rows),
                    "sealed_shards": len(receipts),
                }
            ),
            flush=True,
        )

    try:
        with ThreadPoolExecutor(max_workers=1) as decoder_worker:
            for begin in range(0, len(tops), group_size):
                while pending and (pending[0].done() or len(pending) >= 2):
                    collect(pending.popleft())
                space = _wait_for_space(policies, deployment)
                backpressure_seconds += float(space["wait_seconds"])
                memory.assert_floor(float(resolved["minimum_free_vram_fraction"]))
                group = tops[begin : begin + group_size]
                generation_begin = time.perf_counter()
                generated = engine.generate_many(group, 0, budget)
                generation_end = time.perf_counter()
                seconds = generation_end - generation_begin
                generation_seconds += seconds
                pending.append(
                    decoder_worker.submit(
                        process,
                        group,
                        generated,
                        [generation_begin, generation_end],
                        seconds,
                    )
                )
            while pending:
                collect(pending.popleft())
            receipts.extend(writer.close())
        observed = committed
        expected = [top.row["topology_id"] for top in tops]
        if observed != expected:
            raise RuntimeError("Committed ligand order or coverage changed")
        allocation = engine.allocation_info(require_exercised=True)
        minimum_free = memory.stop()
        child_minima = engine.model.collective_rpc("throughput_finish_memory")
        if len(child_minima) != 1:
            raise RuntimeError("Missing V22 final engine memory coverage")
        minimum_free = min(minimum_free, child_minima[0])
    except BaseException:
        try:
            memory.stop()
        except BaseException:
            pass
        raise

    successes = status_counts.pop("ok", 0)
    report = {
        "state": "pilot_complete" if pilot else "complete",
        "run_id": run_id,
        "job_id": job_id,
        "worker_rank": rank,
        "hardware": identity,
        "v22_source_commit": deployment["v22"]["source_commit"],
        "resolved_config_sha256": file_sha256(resolved_config_path),
        "campaign_job_sha256": job["sha256"],
        "budget": budget,
        "dynamic_ligand_group_size": group_size,
        "ligands": len(selected_rows),
        "previously_completed_ligands": len(finished),
        "new_ligands": len(committed),
        "attempts": len(selected_rows) * budget,
        "new_attempts": len(committed) * budget,
        "new_successes": successes,
        "new_failure_counts": dict(status_counts),
        "sealed_shards": [receipt["shard_id"] for receipt in receipts],
        "generation_seconds": generation_seconds,
        "backpressure_seconds": backpressure_seconds,
        "worker_wall_seconds": time.perf_counter() - began,
        "started_at_unix": started_at,
        "finished_at_unix": time.time(),
        "minimum_free_vram_fraction": minimum_free,
        "decoder_preflight": preflight,
        "decode_allocation": allocation,
        "post_generation_processing": "none",
        "pilot": pilot,
        "pilot_max_ligands_per_worker": max_ligands_per_worker,
    }
    _atomic_json(worker_root / ("PILOT_COMPLETE.json" if pilot else "COMPLETE.json"), report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deployment", type=Path, required=True)
    parser.add_argument("--resolved-config", type=Path, required=True)
    parser.add_argument("--campaign-root", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--job-id", type=int, required=True)
    parser.add_argument("--control-root", type=Path, required=True)
    parser.add_argument("--max-ligands-per-worker", type=int)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    report = run_worker(
        deployment_path=args.deployment,
        resolved_config_path=args.resolved_config,
        campaign_root=args.campaign_root,
        run_id=args.run_id,
        job_id=args.job_id,
        control_root=args.control_root,
        max_ligands_per_worker=args.max_ligands_per_worker,
        preflight_only=args.preflight_only,
    )
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
