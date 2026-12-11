"""Installed command for ChEMBL conformer inference and deployment."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import yaml

from casf_benchmark.pilot.artifacts import (
    materialize_artifact_manifest,
    stage_artifacts,
    stage_registry_snapshot,
    verify_artifact_root,
)
from casf_benchmark.pilot.benchmark import (
    compare_loqi_scaling_reports,
    compare_qwen_layout_reports,
    run_benchmark,
)
from casf_benchmark.pilot.offload import (
    LocalTransferTransport,
    OffloadConfig,
    OffloadManager,
    RsyncSshTransport,
    load_transfer_manifest,
    validate_receipt,
)
from casf_benchmark.pilot.firebird_transfer import pull_firebird_shards
from casf_benchmark.pilot.production_audit import (
    audit_completed_run,
    write_run_manifest,
)
from casf_benchmark.pilot.execute import run_shard
from casf_benchmark.pilot.identity import file_sha256
from casf_benchmark.pilot.preflight import run_preflight
from casf_benchmark.pilot.prefix_analysis import analyze_ceiling_prefixes
from casf_benchmark.pilot.projection import (
    load_benchmark_reports,
    project_materialized_workload,
)
from casf_benchmark.pilot.release import (
    build_release_bundle,
    rehearse_source_clone,
    verify_release_bundle,
)
from casf_benchmark.pilot.storage import read_binary_shard
from casf_benchmark.pilot.storage_benchmark import benchmark_storage_formats
from casf_benchmark.pilot.scheduler import (
    materialize_work_queues,
    open_queue,
    serve_queue_coordinator,
)
from casf_benchmark.pilot.shard_sizing import load_shard_sizing
from casf_benchmark.pilot.schema import plan_attempts
from casf_benchmark.pilot.worker import run_claimed_shard
from casf_benchmark.pilot.workload import (
    load_workload,
    materialize_workload,
    validate_workload,
)


def _materialize(args: argparse.Namespace) -> int:
    summary = materialize_workload(
        args.manifest,
        args.policy,
        args.output,
        summary_path=args.summary,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _project(args: argparse.Namespace) -> int:
    summary = validate_workload(
        args.workload,
        policy_path=args.policy,
        source_manifest_path=args.source_manifest,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _project_production(args: argparse.Namespace) -> int:
    rows = load_workload(args.workload)
    populations: dict[str, int] = {}
    for value in args.population:
        if "=" not in value:
            raise ValueError(f"Population must be NAME=COUNT: {value!r}")
        name, raw_count = value.split("=", 1)
        if not name or name in populations:
            raise ValueError(f"Population name is empty or duplicated: {name!r}")
        populations[name] = int(raw_count)
    report = project_materialized_workload(
        rows,
        load_benchmark_reports(args.benchmark_report),
        populations=populations,
        gpu_count=args.gpu_count,
        offload_batch_bytes=args.offload_batch_bytes,
    )
    report["workload"] = str(args.workload.resolve())
    report["workload_sha256"] = file_sha256(str(args.workload))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".partial")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, args.output)
    _json(report)
    return 0


def _analyze_prefixes(args: argparse.Namespace) -> int:
    budgets = []
    for value in args.budgets.split(","):
        parts = value.strip().split("/")
        if len(parts) != 2:
            raise ValueError(f"Prefix budget must be QWEN/LOQI: {value!r}")
        budgets.append((int(parts[0]), int(parts[1])))
    summary, details = analyze_ceiling_prefixes(
        ceiling_rows=load_workload(args.ceiling_workload),
        tiered_rows=load_workload(args.tiered_workload),
        qwen_root=args.qwen_root,
        loqi_root=args.loqi_root,
        run_id=args.run_id,
        budgets=tuple(budgets),
        plateau_relative_cluster_gain=args.plateau_relative_cluster_gain,
        minimum_plateau_fraction=args.minimum_plateau_fraction,
        calibration_subset_size=args.calibration_subset_size,
    )
    summary.update(
        {
            "ceiling_workload": str(args.ceiling_workload.resolve()),
            "ceiling_workload_sha256": file_sha256(str(args.ceiling_workload)),
            "tiered_workload": str(args.tiered_workload.resolve()),
            "tiered_workload_sha256": file_sha256(str(args.tiered_workload)),
            "details_output": str(args.details_output.resolve()),
        }
    )
    for path, payload in ((args.output, summary), (args.details_output, details)):
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".partial")
        temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        os.replace(temporary, path)
    _json(summary)
    return 0


def _json(payload: object) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True))


def _yaml(path: Path) -> dict:
    with Path(path).open(encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a mapping")
    return payload


def _materialize_queues(args: argparse.Namespace) -> int:
    config_hashes = None
    if args.qwen_config is not None or args.loqi_config is not None:
        if args.qwen_config is None or args.loqi_config is None:
            raise ValueError("Provide both --qwen-config and --loqi-config")
        config_hashes = {
            "qwen_1p7b_fsq": file_sha256(str(args.qwen_config)),
            "loqi": file_sha256(str(args.loqi_config)),
        }
    optimization_ids: set[str] = set()
    if args.optimization_workload is not None:
        optimization_ids = {
            row["topology_id"] for row in load_workload(args.optimization_workload)
        }
    _json(
        materialize_work_queues(
            args.workload,
            args.output,
            config_hashes=config_hashes,
            optimization_ligand_ids=optimization_ids,
            attempts_per_item=args.attempts_per_item,
        )
    )
    return 0


def _queue_status(args: argparse.Namespace) -> int:
    state = open_queue(args.queue)
    summary = state.summary()
    _json(summary)
    if args.require_complete and not summary["complete"]:
        raise RuntimeError("Queue is not complete")
    if args.require_method_complete is not None and not state.method_complete(
        args.require_method_complete, batch_group=args.batch_group
    ):
        suffix = f" group {args.batch_group}" if args.batch_group else ""
        raise RuntimeError(f"Queue method {args.require_method_complete}{suffix} is not complete")
    return 0


def _queue_next_method(args: argparse.Namespace) -> int:
    method = open_queue(args.queue).method_with_pending(args.current_method)
    if args.plain:
        print(method or "")
    else:
        _json({"current_method": args.current_method, "next_method": method})
    return 0


def _set_worker_role(args: argparse.Namespace) -> int:
    state = open_queue(args.queue)
    state.set_worker_role(
        args.worker_id,
        args.method,
        previous_model_unloaded=args.previous_model_unloaded,
        next_model_validated=args.next_model_validated,
    )
    _json(state.summary())
    return 0


def _release_worker_items(args: argparse.Namespace) -> int:
    state = open_queue(args.queue)
    item_ids = state.release_worker(args.worker_id, args.reason)
    _json(
        {
            "worker_id": args.worker_id,
            "released_count": len(item_ids),
            "released_items": item_ids,
            "queue": state.summary(),
        }
    )
    return 0


def _queue_coordinator(args: argparse.Namespace) -> int:
    serve_queue_coordinator(args.queue, args.socket)
    return 0


def _offload_config(path: Path, *, spool_override: Path | None = None) -> tuple[OffloadConfig, dict]:
    payload = _yaml(path)
    spool = spool_override
    if spool is None:
        env_name = str(payload.get("local_spool_env", "CASF_LOCAL_SPOOL"))
        value = os.environ.get(env_name)
        if not value:
            raise ValueError(f"Set {env_name} to the node-local spool path")
        spool = Path(value)
    config = OffloadConfig(
        local_spool=spool,
        spool_capacity_bytes=int(payload["spool_capacity_bytes"]),
        transfer_start_watermark_bytes=int(payload["transfer_start_watermark_bytes"]),
        generation_pause_watermark_bytes=int(payload["generation_pause_watermark_bytes"]),
        generation_resume_watermark_bytes=int(payload["generation_resume_watermark_bytes"]),
        minimum_free_bytes=int(payload["minimum_free_bytes"]),
        target_batch_min_bytes=int(payload["target_batch_min_bytes"]),
        target_batch_max_bytes=int(payload["target_batch_max_bytes"]),
    )
    config.validate()
    return config, payload


def _spool_status(args: argparse.Namespace) -> int:
    config, _payload = _offload_config(args.config, spool_override=args.spool)
    # Local transport is unused for status-only calls.
    manager = OffloadManager(config, LocalTransferTransport(config.local_spool / ".unused"))
    _json(manager.admission_status())
    return 0


def _offload_once(args: argparse.Namespace) -> int:
    if args.drain and args.continuous:
        raise ValueError("--drain and --continuous are mutually exclusive")
    if args.test_interrupt_after_files is not None:
        if args.test_interrupt_after_files < 1:
            raise ValueError("--test-interrupt-after-files must be positive")
        if args.local_destination is None:
            raise ValueError(
                "--test-interrupt-after-files is restricted to local rehearsal mode"
            )
        if args.drain or args.continuous:
            raise ValueError(
                "--test-interrupt-after-files requires a single non-continuous batch"
            )
    config, payload = _offload_config(args.config, spool_override=args.spool)
    if args.local_destination is not None:
        transport = LocalTransferTransport(
            args.local_destination,
            interrupt_after_files=args.test_interrupt_after_files,
        )
    else:
        destination_env = str(
            payload.get("ssh_destination_env", "CASF_OFFLOAD_SSH_DESTINATION")
        )
        remote_env = str(
            payload.get("remote_run_root_env", "CASF_OFFLOAD_REMOTE_RUN_ROOT")
        )
        destination = os.environ.get(destination_env)
        remote_root = os.environ.get(remote_env)
        if not destination or not remote_root:
            raise ValueError(f"Set {destination_env} and {remote_env} for SSH offload")
        transport = RsyncSshTransport(destination, remote_root)
    manager = OffloadManager(config, transport)
    if args.drain:
        completed = 0
        while True:
            result = manager.run_once(force=True)
            if result is None:
                break
            completed += 1
            _json(result)
        _json({"status": "drained", "completed_batches": completed})
        return 0
    if not args.continuous:
        result = manager.run_once(force=args.force)
        _json(result or {"status": "nothing_to_transfer"})
        return 0
    completed = 0
    try:
        while args.max_batches == 0 or completed < args.max_batches:
            result = manager.run_once(force=args.force)
            if result is not None:
                completed += 1
                _json(result)
            else:
                time.sleep(args.poll_seconds)
    except KeyboardInterrupt:
        _json({"status": "stopped", "completed_batches": completed})
    return 0


def _verify_receipt(args: argparse.Namespace) -> int:
    manifest = load_transfer_manifest(args.control)
    receipt = validate_receipt(args.receipt.read_bytes(), manifest)
    _json(receipt)
    return 0


def _inventory_artifacts(args: argparse.Namespace) -> int:
    _json(materialize_artifact_manifest(args.spec, args.output))
    return 0


def _stage_artifacts(args: argparse.Namespace) -> int:
    if args.mode == "registry":
        if not args.registry_repository or not args.registry_revision:
            raise ValueError(
                "Registry mode requires --registry-repository and --registry-revision"
            )
        result = stage_registry_snapshot(
            args.manifest,
            args.artifact_root,
            repository=args.registry_repository,
            revision=args.registry_revision,
            token=os.environ.get(args.registry_token_env),
        )
    else:
        result = stage_artifacts(
            args.manifest,
            args.artifact_root,
            source_root=args.source_root,
        )
    _json(result)
    return 0


def _verify_artifacts(args: argparse.Namespace) -> int:
    _json(verify_artifact_root(args.manifest, args.artifact_root))
    return 0


def _write_production_manifest(args: argparse.Namespace) -> int:
    state = open_queue(args.queue)
    summary = state.summary()
    _json(
        write_run_manifest(
            output=args.output,
            run_id=args.run_id,
            phase=args.phase,
            repo_root=args.repo_root,
            artifact_manifest=args.artifact_manifest,
            workload=args.workload,
            optimization_workload=args.optimization_workload,
            qwen_config=args.qwen_config,
            loqi_config=args.loqi_config,
            qwen_lock=args.qwen_lock,
            loqi_lock=args.loqi_lock,
            queue_manifest_sha256=str(summary["queue_manifest_sha256"]),
            source_commit=args.source_commit,
        )
    )
    return 0


def _pull_firebird(args: argparse.Namespace) -> int:
    _json(
        pull_firebird_shards(
            host=args.host,
            remote_run_root=args.remote_run_root,
            destination_run_root=args.destination_run_root,
            identity_file=args.identity_file,
            prune_verified_remote=not args.keep_remote,
            maximum_shards=args.maximum_shards,
        )
    )
    return 0


def _completion_audit(args: argparse.Namespace) -> int:
    _json(
        audit_completed_run(
            run_root=args.run_root,
            workload=args.workload,
            qwen_config=args.qwen_config,
            loqi_config=args.loqi_config,
            expected_attempts_per_method=args.attempts_per_method,
        )
    )
    return 0


def _build_release(args: argparse.Namespace) -> int:
    population_name = None
    population_count = None
    if args.production_population is not None:
        if "=" not in args.production_population:
            raise ValueError("Production population must be NAME=COUNT")
        population_name, raw_count = args.production_population.split("=", 1)
        population_count = int(raw_count)
    _json(
        build_release_bundle(
            repo_root=args.repo_root,
            artifact_root=args.artifact_root,
            artifact_manifest_path=args.artifact_manifest,
            inventory_path=args.inventory,
            output=args.output,
            remote_name=args.remote_name,
            release_ref=args.release_ref,
            uv_version=args.uv_version,
            artifact_mode=args.artifact_mode,
            production_population_name=population_name,
            production_population_count=population_count,
            production_workload_path=args.production_workload,
        )
    )
    return 0


def _verify_release(args: argparse.Namespace) -> int:
    _json(verify_release_bundle(args.release_root))
    return 0


def _rehearse_release_source(args: argparse.Namespace) -> int:
    _json(
        rehearse_source_clone(
            release_root=args.release_root,
            destination=args.destination,
        )
    )
    return 0


def _preflight(args: argparse.Namespace) -> int:
    report = run_preflight(
        method=args.method,
        artifact_manifest=args.artifact_manifest,
        artifact_root=args.artifact_root,
        workload=args.workload,
        lock_file=args.lock_file,
        spool=args.spool,
        minimum_free_bytes=args.minimum_free_bytes,
        require_cuda=not args.allow_cpu,
        ssh_destination=args.ssh_destination,
    )
    config = _yaml(args.generator_config)
    config["artifact_root"] = str(args.artifact_root.resolve())
    row = load_workload(args.workload)[args.target_index]
    spec = plan_attempts(
        [row], method=args.method, n_attempts=1, ordinal_offset=args.target_index
    )[0]
    started = time.perf_counter()
    generator = _generator(args.method, config)
    result = generator.warmup(spec)
    report["method_checks"]["resident_model_validation"] = {
        "topology_id": spec.topology_id,
        "attempt_index": spec.attempt_index,
        "status": result.status.name,
        "coordinate_atoms": result.stored_atom_count(),
        "wall_seconds": time.perf_counter() - started,
        "timings": generator.timing_snapshot(),
    }
    _json(report)
    return 0


def _smoke_generation(args: argparse.Namespace) -> int:
    if args.attempts < 1:
        raise ValueError("--attempts must be positive")
    rows = load_workload(args.workload)
    if not 0 <= args.target_index < len(rows):
        raise ValueError(f"--target-index must be in [0, {len(rows)})")
    row = rows[args.target_index]
    config = _yaml(args.generator_config)
    config["artifact_root"] = str(args.artifact_root.resolve())
    generator = _generator(args.method, config)
    destination = args.output / args.run_id / args.method

    def generate(specs):
        if args.method == "qwen_1p7b_fsq":
            return generator.generate(specs, batch_size=args.attempts)
        return generator.generate(specs)

    path = run_shard(
        [row],
        method=args.method,
        n_attempts=args.attempts,
        generate=generate,
        output_dir=destination,
        shard_id=f"smoke_target_{args.target_index:04d}",
        run_id=args.run_id,
        config=config,
        ordinal_offset=args.target_index,
        timing_supplier=generator.timing_snapshot,
    )
    completed = destination / f"smoke_target_{args.target_index:04d}"
    metadata, records, coordinates = read_binary_shard(completed)
    result = {
        "status": "wrote" if path is not None else "verified_existing",
        "shard": str(completed),
        "method": args.method,
        "topology_id": row["topology_id"],
        "n_attempts": len(records),
        "n_success": metadata["n_success"],
        "coordinate_rows": len(coordinates),
        "timings": metadata["timings"],
    }
    _json(result)
    if int(metadata["n_success"]) < 1:
        raise RuntimeError(
            "Smoke generation produced no valid coordinates; "
            f"timings={metadata['timings']}"
        )
    return 0


def _benchmark(args: argparse.Namespace) -> int:
    config = _yaml(args.generator_config)
    for override in args.set_values:
        if "=" not in override:
            raise ValueError(f"Benchmark override must be key=value: {override!r}")
        key, raw_value = override.split("=", 1)
        if not key or key not in config:
            raise ValueError(f"Benchmark override key is not declared in config: {key!r}")
        config[key] = yaml.safe_load(raw_value)
    config["artifact_root"] = str(args.artifact_root.resolve())
    report = run_benchmark(
        method=args.method,
        config=config,
        config_id=args.config_id,
        workload_path=args.workload,
        target_indexes=[int(value) for value in args.target_indexes.split(",")],
        attempts=args.attempts,
        repetitions=args.repetitions,
        output_root=args.output,
        artifact_manifest=args.artifact_manifest,
        environment_lock=args.lock_file,
        repo_root=args.repo_root,
        gpus_used=args.gpus_used,
        warmup=not args.no_warmup,
        warmup_workload_path=args.warmup_workload,
        warmup_target_index=args.warmup_target_index,
    )
    _json(report)
    return 0


def _compare_qwen_layouts(args: argparse.Namespace) -> int:
    report = compare_qwen_layout_reports(
        args.replica_report,
        args.split_report,
        args.double_buffer_report,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".partial")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, args.output)
    _json(report)
    return 0


def _benchmark_storage(args: argparse.Namespace) -> int:
    report = benchmark_storage_formats(
        args.shard,
        args.alternative_output,
        repetitions=args.repetitions,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".partial")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, args.output)
    _json(report)
    return 0


def _compare_loqi_scaling(args: argparse.Namespace) -> int:
    report = compare_loqi_scaling_reports(
        args.standalone_report,
        args.replica_report,
        minimum_efficiency=args.minimum_efficiency,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".partial")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, args.output)
    _json(report)
    return 0


def _fsq_replay_benchmark(args: argparse.Namespace) -> int:
    from transformers import AutoTokenizer

    from casf_benchmark.pilot.qwen import _import_molgen
    from casf_benchmark.pilot.token_replay import (
        benchmark_fsq_replay,
        load_token_capture,
    )

    config = _yaml(args.generator_config)
    artifact_root = args.artifact_root.resolve()
    tokenizer_path = artifact_root / str(config["tokenizer_path"])
    fsq_path = artifact_root / str(config["fsq_ckpt_path"])
    if not tokenizer_path.is_dir() or not fsq_path.is_file():
        raise FileNotFoundError("Custom tokenizer or FSQ decoder artifact is missing")
    modules = _import_molgen()
    tokenizer = AutoTokenizer.from_pretrained(
        str(tokenizer_path), trust_remote_code=True, local_files_only=True
    )
    fsq = modules["MolFSQModel"].load_from_checkpoint(
        str(fsq_path), map_location="cpu", device=args.device
    )
    fsq.eval()
    _header, records = load_token_capture(args.capture)
    batch_sizes = []
    for value in args.batch_sizes.split(","):
        value = value.strip().lower()
        batch_sizes.append(len(records) if value == "full" else int(value))
    report = benchmark_fsq_replay(
        args.capture,
        tokenizer=tokenizer,
        fsq=fsq,
        modules=modules,
        batch_sizes=batch_sizes,
        tolerance=args.tolerance,
    )
    report["artifact_root_recorded"] = str(artifact_root)
    report["device"] = args.device
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".partial")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, args.output)
    _json(report)
    return 0


def _generator(method: str, config: dict):
    if method == "qwen_1p7b_fsq":
        from casf_benchmark.pilot.qwen import QwenFsqGenerator

        return QwenFsqGenerator(config)
    from casf_benchmark.pilot.loqi import LoqiGenerator

    return LoqiGenerator(config)


def _run_worker(args: argparse.Namespace) -> int:
    if args.max_shards < 1 or args.lease_seconds < 1:
        raise ValueError("--max-shards and --lease-seconds must be positive")
    config = _yaml(args.generator_config)
    config["config_hash"] = file_sha256(str(args.generator_config))
    if args.artifact_root is not None:
        config["artifact_root"] = str(args.artifact_root)
    if args.shard_sizing_config is not None:
        if (
            args.max_items_per_shard is not None
            or args.max_attempts_per_shard is not None
        ):
            raise ValueError(
                "Use either --shard-sizing-config or manual shard limits, not both"
            )
        shard_sizing = load_shard_sizing(args.shard_sizing_config, args.method)
        max_items_per_shard = int(shard_sizing["max_items_per_shard"])
        max_attempts_per_shard = int(shard_sizing["max_attempts_per_shard"])
        config["shard_sizing"] = shard_sizing
    else:
        manual_limits = (
            args.max_items_per_shard is not None,
            args.max_attempts_per_shard is not None,
        )
        if any(manual_limits) and not all(manual_limits):
            raise ValueError(
                "Manual shard sizing requires both item and attempt limits"
            )
        max_items_per_shard = int(
            50 if args.max_items_per_shard is None else args.max_items_per_shard
        )
        max_attempts_per_shard = int(
            20_000
            if args.max_attempts_per_shard is None
            else args.max_attempts_per_shard
        )
        if max_items_per_shard < 1 or max_attempts_per_shard < 1:
            raise ValueError("Manual shard limits must be positive")
        config["shard_sizing"] = {
            "mode": "manual_or_compatibility_default",
            "max_items_per_shard": max_items_per_shard,
            "max_attempts_per_shard": max_attempts_per_shard,
        }
    config["lease_seconds"] = args.lease_seconds
    generator = _generator(args.method, config)
    state = open_queue(args.queue)
    validation_item = next(
        item
        for item in sorted(
            state.items.values(), key=lambda value: (value.target_ordinal, value.item_id)
        )
        if item.method == args.method
    )
    validation_spec = plan_attempts(
        [validation_item.row],
        method=args.method,
        n_attempts=1,
        ordinal_offset=validation_item.target_ordinal,
    )[0]
    generator.warmup(validation_spec)
    state.set_worker_role(
        args.worker_id,
        args.method,
        previous_model_unloaded=args.previous_model_unloaded,
        next_model_validated=True,
    )
    outputs = []
    for _index in range(args.max_shards):
        if args.stop_file is not None and args.stop_file.exists():
            break
        if args.offload_config is not None:
            offload_config, _payload = _offload_config(
                args.offload_config, spool_override=args.spool
            )
            status = OffloadManager(
                offload_config,
                LocalTransferTransport(args.spool / ".unused"),
            ).admission_status()
            if status["paused"]:
                _json({"status": "paused_by_backpressure", "spool": status})
                return 75
        items = state.claim(
            args.method,
            args.worker_id,
            limit=max_items_per_shard,
            max_attempts=max_attempts_per_shard,
            lease_seconds=args.lease_seconds,
            batch_group=args.batch_group,
        )
        if not items:
            break
        outputs.append(
            run_claimed_shard(
                state,
                items,
                worker_id=args.worker_id,
                generator=generator,
                spool_root=args.spool,
                run_id=args.run_id,
                config=config,
                lease_seconds=args.lease_seconds,
            )
        )
    _json(
        {
            "status": "wrote" if outputs else "method_drained",
            "outputs": outputs,
            "queue": state.summary(),
            "method_complete": state.method_complete(
                args.method, batch_group=args.batch_group
            ),
        }
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    materialize = commands.add_parser(
        "materialize-workload", help="freeze per-molecule Qwen and LoQI budgets"
    )
    materialize.add_argument("--manifest", type=Path, required=True)
    materialize.add_argument("--policy", type=Path, required=True)
    materialize.add_argument("--output", type=Path, required=True)
    materialize.add_argument("--summary", type=Path)
    materialize.set_defaults(handler=_materialize)

    project = commands.add_parser(
        "project-workload", help="validate and summarize a materialized workload"
    )
    project.add_argument("--workload", type=Path, required=True)
    project.add_argument("--policy", type=Path)
    project.add_argument("--source-manifest", type=Path)
    project.set_defaults(handler=_project)

    production_projection = commands.add_parser(
        "project-production",
        help="project materialized tier budgets from end-to-end benchmark reports",
    )
    production_projection.add_argument("--workload", type=Path, required=True)
    production_projection.add_argument(
        "--benchmark-report", type=Path, action="append", required=True
    )
    production_projection.add_argument(
        "--population",
        action="append",
        required=True,
        help="labeled candidate population as NAME=COUNT",
    )
    production_projection.add_argument("--gpu-count", type=int, default=8)
    production_projection.add_argument(
        "--offload-batch-bytes", type=int, default=3_000_000_000
    )
    production_projection.add_argument("--output", type=Path, required=True)
    production_projection.set_defaults(handler=_project_production)

    prefixes = commands.add_parser(
        "analyze-prefixes",
        help="validate a complete ceiling run and analyze deterministic mixed prefixes",
    )
    prefixes.add_argument("--ceiling-workload", type=Path, required=True)
    prefixes.add_argument("--tiered-workload", type=Path, required=True)
    prefixes.add_argument("--qwen-root", type=Path, required=True)
    prefixes.add_argument("--loqi-root", type=Path, required=True)
    prefixes.add_argument("--run-id", required=True)
    prefixes.add_argument("--budgets", default="192/64,375/125,750/250")
    prefixes.add_argument(
        "--plateau-relative-cluster-gain", type=float, default=0.05
    )
    prefixes.add_argument("--minimum-plateau-fraction", type=float, default=0.9)
    prefixes.add_argument("--calibration-subset-size", type=int, default=24)
    prefixes.add_argument("--output", type=Path, required=True)
    prefixes.add_argument("--details-output", type=Path, required=True)
    prefixes.set_defaults(handler=_analyze_prefixes)

    queues = commands.add_parser(
        "materialize-queues", help="freeze disjoint Qwen and LoQI work items"
    )
    queues.add_argument("--workload", type=Path, required=True)
    queues.add_argument("--output", type=Path, required=True)
    queues.add_argument("--qwen-config", type=Path)
    queues.add_argument("--loqi-config", type=Path)
    queues.add_argument("--optimization-workload", type=Path)
    queues.add_argument(
        "--attempts-per-item",
        type=int,
        help="split each ligand/method attempt space into exact bounded ranges",
    )
    queues.set_defaults(handler=_materialize_queues)

    queue_status = commands.add_parser("queue-status", help="report queue completeness")
    queue_status.add_argument("--queue", type=Path, required=True)
    queue_status.add_argument("--require-complete", action="store_true")
    queue_status.add_argument(
        "--require-method-complete", choices=("qwen_1p7b_fsq", "loqi")
    )
    queue_status.add_argument("--batch-group", choices=("all", "optimization", "production"))
    queue_status.set_defaults(handler=_queue_status)

    coordinator = commands.add_parser(
        "queue-coordinator", help="serve the sole mutable queue-state writer"
    )
    coordinator.add_argument("--queue", type=Path, required=True)
    coordinator.add_argument("--socket", type=Path, required=True)
    coordinator.set_defaults(handler=_queue_coordinator)

    queue_next = commands.add_parser(
        "queue-next-method", help="select a pending queue after one method drains"
    )
    queue_next.add_argument("--queue", type=Path, required=True)
    queue_next.add_argument(
        "--current-method", choices=("qwen_1p7b_fsq", "loqi"), required=True
    )
    queue_next.add_argument("--plain", action="store_true")
    queue_next.set_defaults(handler=_queue_next_method)

    role = commands.add_parser("set-worker-role", help="record a controlled model role")
    role.add_argument("--queue", type=Path, required=True)
    role.add_argument("--worker-id", required=True)
    role.add_argument("--method", choices=("qwen_1p7b_fsq", "loqi"), required=True)
    role.add_argument("--previous-model-unloaded", action="store_true")
    role.add_argument("--next-model-validated", action="store_true")
    role.set_defaults(handler=_set_worker_role)

    release_worker = commands.add_parser(
        "release-worker-items",
        help="return every running item owned by a stopped worker to pending",
    )
    release_worker.add_argument("--queue", type=Path, required=True)
    release_worker.add_argument("--worker-id", required=True)
    release_worker.add_argument("--reason", required=True)
    release_worker.set_defaults(handler=_release_worker_items)

    worker = commands.add_parser(
        "production-generate", help="run one resident method worker from the queue"
    )
    worker.add_argument("--queue", type=Path, required=True)
    worker.add_argument("--spool", type=Path, required=True)
    worker.add_argument("--run-id", required=True)
    worker.add_argument("--worker-id", required=True)
    worker.add_argument("--method", choices=("qwen_1p7b_fsq", "loqi"), required=True)
    worker.add_argument("--generator-config", type=Path, required=True)
    worker.add_argument("--artifact-root", type=Path)
    worker.add_argument("--shard-sizing-config", type=Path)
    worker.add_argument("--max-items-per-shard", type=int)
    worker.add_argument("--max-attempts-per-shard", type=int)
    worker.add_argument("--max-shards", type=int, default=1)
    worker.add_argument("--lease-seconds", type=int, default=21_600)
    worker.add_argument("--previous-model-unloaded", action="store_true")
    worker.add_argument("--offload-config", type=Path)
    worker.add_argument("--batch-group", choices=("all", "optimization", "production"))
    worker.add_argument("--stop-file", type=Path)
    worker.set_defaults(handler=_run_worker)

    spool = commands.add_parser("spool-status", help="evaluate disk backpressure")
    spool.add_argument("--config", type=Path, required=True)
    spool.add_argument("--spool", type=Path)
    spool.set_defaults(handler=_spool_status)

    offload = commands.add_parser("offload", help="transfer one verified shard batch")
    offload.add_argument("--config", type=Path, required=True)
    offload.add_argument("--spool", type=Path)
    offload.add_argument("--force", action="store_true")
    offload.add_argument("--local-destination", type=Path)
    offload.add_argument("--continuous", action="store_true")
    offload.add_argument("--drain", action="store_true")
    offload.add_argument("--poll-seconds", type=float, default=30.0)
    offload.add_argument(
        "--test-interrupt-after-files",
        type=int,
        help="local-rehearsal fault injection; fail after copying this many files",
    )
    offload.add_argument(
        "--max-batches", type=int, default=0, help="zero means no batch limit"
    )
    offload.set_defaults(handler=_offload_once)

    receipt = commands.add_parser("verify-receipt", help="verify a returned receipt")
    receipt.add_argument("--control", type=Path, required=True)
    receipt.add_argument("--receipt", type=Path, required=True)
    receipt.set_defaults(handler=_verify_receipt)

    production_manifest = commands.add_parser(
        "write-run-manifest", help="record immutable run and allocation provenance"
    )
    production_manifest.add_argument("--output", type=Path, required=True)
    production_manifest.add_argument("--run-id", required=True)
    production_manifest.add_argument("--phase", required=True)
    production_manifest.add_argument("--repo-root", type=Path, required=True)
    production_manifest.add_argument("--artifact-manifest", type=Path, required=True)
    production_manifest.add_argument("--workload", type=Path, required=True)
    production_manifest.add_argument(
        "--optimization-workload", type=Path, required=True
    )
    production_manifest.add_argument("--qwen-config", type=Path, required=True)
    production_manifest.add_argument("--loqi-config", type=Path, required=True)
    production_manifest.add_argument("--qwen-lock", type=Path, required=True)
    production_manifest.add_argument("--loqi-lock", type=Path, required=True)
    production_manifest.add_argument("--queue", type=Path, required=True)
    production_manifest.add_argument("--source-commit")
    production_manifest.set_defaults(handler=_write_production_manifest)

    pull = commands.add_parser(
        "pull-firebird-shards",
        help="pull, verify, receipt, and optionally prune sealed Firebird shards",
    )
    pull.add_argument("--host", required=True)
    pull.add_argument("--remote-run-root", required=True)
    pull.add_argument("--destination-run-root", type=Path, required=True)
    pull.add_argument("--identity-file", type=Path)
    pull.add_argument("--keep-remote", action="store_true")
    pull.add_argument("--maximum-shards", type=int, default=0)
    pull.set_defaults(handler=_pull_firebird)

    completion = commands.add_parser(
        "completion-audit", help="verify the exact two-method production contract"
    )
    completion.add_argument("--run-root", type=Path, required=True)
    completion.add_argument("--workload", type=Path, required=True)
    completion.add_argument("--qwen-config", type=Path, required=True)
    completion.add_argument("--loqi-config", type=Path, required=True)
    completion.add_argument("--attempts-per-method", type=int, default=1000)
    completion.set_defaults(handler=_completion_audit)

    inventory = commands.add_parser(
        "inventory-artifacts", help="hash declared model and decoder sources"
    )
    inventory.add_argument("--spec", type=Path, required=True)
    inventory.add_argument("--output", type=Path, required=True)
    inventory.set_defaults(handler=_inventory_artifacts)

    staging = commands.add_parser(
        "stage-artifacts", help="resumably stage and verify the artifact bundle"
    )
    staging.add_argument("--manifest", type=Path, required=True)
    staging.add_argument("--artifact-root", type=Path, required=True)
    staging.add_argument("--mode", choices=("rsync", "registry"), default="rsync")
    staging.add_argument(
        "--source-root",
        help="portable local or user@host:/remote bundle root; omit for source envs",
    )
    staging.add_argument("--registry-repository")
    staging.add_argument("--registry-revision")
    staging.add_argument("--registry-token-env", default="HF_TOKEN")
    staging.set_defaults(handler=_stage_artifacts)

    verification = commands.add_parser(
        "verify-artifacts", help="independently verify every staged artifact"
    )
    verification.add_argument("--manifest", type=Path, required=True)
    verification.add_argument("--artifact-root", type=Path, required=True)
    verification.set_defaults(handler=_verify_artifacts)

    release = commands.add_parser(
        "build-release", help="assemble an immutable checksummed deployment bundle"
    )
    release.add_argument("--repo-root", type=Path, required=True)
    release.add_argument("--artifact-root", type=Path, required=True)
    release.add_argument("--artifact-manifest", type=Path, required=True)
    release.add_argument("--inventory", type=Path, required=True)
    release.add_argument("--output", type=Path, required=True)
    release.add_argument("--remote-name", choices=("origin", "personal"), required=True)
    release.add_argument("--release-ref", required=True)
    release.add_argument("--uv-version", required=True)
    release.add_argument(
        "--artifact-mode", choices=("copy", "hardlink"), default="copy"
    )
    release.add_argument(
        "--production-population",
        help="selected production population as NAME=COUNT",
    )
    release.add_argument(
        "--production-workload",
        type=Path,
        help="frozen materialized workload whose rows equal the population count",
    )
    release.set_defaults(handler=_build_release)

    release_verification = commands.add_parser(
        "verify-release", help="verify exact coverage of release payload checksums"
    )
    release_verification.add_argument("--release-root", type=Path, required=True)
    release_verification.set_defaults(handler=_verify_release)

    source_rehearsal = commands.add_parser(
        "rehearse-release-source",
        help="verify a release and clone its exact bundled source commit",
    )
    source_rehearsal.add_argument("--release-root", type=Path, required=True)
    source_rehearsal.add_argument("--destination", type=Path, required=True)
    source_rehearsal.set_defaults(handler=_rehearse_release_source)

    preflight = commands.add_parser(
        "preflight", help="validate hardware, environment, artifacts, workload, and disk"
    )
    preflight.add_argument(
        "--method", choices=("qwen_1p7b_fsq", "loqi"), required=True
    )
    preflight.add_argument("--artifact-manifest", type=Path, required=True)
    preflight.add_argument("--artifact-root", type=Path, required=True)
    preflight.add_argument("--workload", type=Path, required=True)
    preflight.add_argument("--lock-file", type=Path, required=True)
    preflight.add_argument("--generator-config", type=Path, required=True)
    preflight.add_argument("--target-index", type=int, default=0)
    preflight.add_argument("--spool", type=Path, required=True)
    preflight.add_argument("--minimum-free-bytes", type=int, default=20_000_000_000)
    preflight.add_argument("--ssh-destination")
    preflight.add_argument("--allow-cpu", action="store_true")
    preflight.set_defaults(handler=_preflight)

    smoke = commands.add_parser(
        "smoke-generation", help="generate and independently validate one target shard"
    )
    smoke.add_argument("--method", choices=("qwen_1p7b_fsq", "loqi"), required=True)
    smoke.add_argument("--workload", type=Path, required=True)
    smoke.add_argument("--generator-config", type=Path, required=True)
    smoke.add_argument("--artifact-root", type=Path, required=True)
    smoke.add_argument("--output", type=Path, required=True)
    smoke.add_argument("--run-id", required=True)
    smoke.add_argument("--target-index", type=int, default=0)
    smoke.add_argument("--attempts", type=int, default=1)
    smoke.set_defaults(handler=_smoke_generation)

    benchmark = commands.add_parser(
        "benchmark", help="measure valid decoded coordinates per node-second"
    )
    benchmark.add_argument(
        "--method", choices=("qwen_1p7b_fsq", "loqi"), required=True
    )
    benchmark.add_argument("--config-id", required=True)
    benchmark.add_argument("--generator-config", type=Path, required=True)
    benchmark.add_argument("--artifact-root", type=Path, required=True)
    benchmark.add_argument("--artifact-manifest", type=Path, required=True)
    benchmark.add_argument("--workload", type=Path, required=True)
    benchmark.add_argument("--lock-file", type=Path, required=True)
    benchmark.add_argument("--repo-root", type=Path, required=True)
    benchmark.add_argument("--output", type=Path, required=True)
    benchmark.add_argument("--target-indexes", required=True)
    benchmark.add_argument("--attempts", type=int, required=True)
    benchmark.add_argument("--repetitions", type=int, default=1)
    benchmark.add_argument("--gpus-used", type=int, default=1)
    benchmark.add_argument(
        "--set",
        dest="set_values",
        action="append",
        default=[],
        help="override one declared generator setting as key=YAML-value",
    )
    benchmark.add_argument("--no-warmup", action="store_true")
    benchmark.add_argument(
        "--warmup-workload",
        type=Path,
        help="optional frozen workload containing the known-good warmup target",
    )
    benchmark.add_argument(
        "--warmup-target-index",
        type=int,
        default=None,
        help="validate residency on this target before timing the requested targets",
    )
    benchmark.set_defaults(handler=_benchmark)

    layout_comparison = commands.add_parser(
        "compare-qwen-layouts",
        help="compare concurrent replicas, double buffers, and split candidates",
    )
    layout_comparison.add_argument(
        "--replica-report", type=Path, action="append", required=True
    )
    layout_comparison.add_argument(
        "--split-report", type=Path, action="append", required=True
    )
    layout_comparison.add_argument(
        "--double-buffer-report", type=Path, action="append", default=[]
    )
    layout_comparison.add_argument("--output", type=Path, required=True)
    layout_comparison.set_defaults(handler=_compare_qwen_layouts)

    storage_benchmark = commands.add_parser(
        "benchmark-storage",
        help="compare canonical zlib and columnar NPZ on an identical shard",
    )
    storage_benchmark.add_argument("--shard", type=Path, required=True)
    storage_benchmark.add_argument(
        "--alternative-output", type=Path, required=True
    )
    storage_benchmark.add_argument("--repetitions", type=int, default=3)
    storage_benchmark.add_argument("--output", type=Path, required=True)
    storage_benchmark.set_defaults(handler=_benchmark_storage)

    loqi_scaling = commands.add_parser(
        "compare-loqi-scaling",
        help="compare one LoQI worker with two same-allocation replicas",
    )
    loqi_scaling.add_argument("--standalone-report", type=Path, required=True)
    loqi_scaling.add_argument(
        "--replica-report", type=Path, action="append", required=True
    )
    loqi_scaling.add_argument("--minimum-efficiency", type=float, default=0.9)
    loqi_scaling.add_argument("--output", type=Path, required=True)
    loqi_scaling.set_defaults(handler=_compare_loqi_scaling)

    replay = commands.add_parser(
        "benchmark-fsq-replay",
        help="compare scalar and batched FSQ decoding on identical saved streams",
    )
    replay.add_argument("--capture", type=Path, required=True)
    replay.add_argument("--generator-config", type=Path, required=True)
    replay.add_argument("--artifact-root", type=Path, required=True)
    replay.add_argument("--batch-sizes", default="128,256,512,full")
    replay.add_argument("--tolerance", type=float, default=0.0)
    replay.add_argument("--device", default="cuda")
    replay.add_argument("--output", type=Path, required=True)
    replay.set_defaults(handler=_fsq_replay_benchmark)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
