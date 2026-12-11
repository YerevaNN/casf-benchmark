#!/usr/bin/env python3
"""Benchmark deterministic cost-packed multi-topology LoQI batches on one GPU."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from casf_benchmark.pilot.artifacts import load_artifact_manifest
from casf_benchmark.pilot.benchmark import (
    _git_commit,
    _gpu_metadata,
    _source_provenance,
)
from casf_benchmark.pilot.identity import file_sha256
from casf_benchmark.pilot.loqi import LoqiGenerator, _group_by_atom_bucket
from casf_benchmark.pilot.loqi_graph import (
    collate_graphs,
    molecule_to_graph,
    prepare_molecule,
)
from casf_benchmark.pilot.schema import AttemptStatus, plan_attempts
from casf_benchmark.pilot.storage import (
    IncrementalShardWriter,
    discard_partial,
    read_binary_shard,
    shard_storage_report,
)
from casf_benchmark.pilot.workload import load_workload


class MixedBatchError(RuntimeError):
    """The mixed-batch candidate or its terminal evidence is invalid."""


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def _project_path(path: Path, project_root: Path, label: str) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(project_root)
    except ValueError as exc:
        raise MixedBatchError(
            f"{label} must remain below {project_root}: {resolved}"
        ) from exc
    return resolved


def _candidate(plan: dict[str, Any], slot: int) -> dict[str, Any]:
    matches = [item for item in plan["candidates"] if int(item["slot"]) == slot]
    if len(matches) != 1:
        raise MixedBatchError(
            f"plan must contain exactly one mixed-batch candidate for slot {slot}"
        )
    return matches[0]


def _pack_groups(
    groups: list[list[Any]], *, cost_limit: int, max_graphs: int
) -> list[list[Any]]:
    """Pack ordered attempt specs by squared atom cost without reordering."""
    if cost_limit < 1 or max_graphs < 1:
        raise ValueError("mixed batch cost and graph limits must be positive")
    batches: list[list[Any]] = []
    current: list[Any] = []
    current_cost = 0
    for group in groups:
        for spec in group:
            cost = int(spec.total_atom_count) ** 2
            if cost > cost_limit:
                raise ValueError(
                    f"single graph cost {cost} exceeds mixed batch limit {cost_limit}"
                )
            if current and (
                current_cost + cost > cost_limit or len(current) >= max_graphs
            ):
                batches.append(current)
                current = []
                current_cost = 0
            current.append(spec)
            current_cost += cost
    if current:
        batches.append(current)
    flattened = [spec for batch in batches for spec in batch]
    expected = [spec for group in groups for spec in group]
    if flattened != expected:
        raise RuntimeError("mixed batch packing changed attempt order")
    return batches


def _partition_indexes(
    indexes: list[int], rows: list[dict[str, Any]], count: int
) -> list[list[int]]:
    if count < 1 or count > len(indexes):
        raise ValueError("panel shard count must be positive and no larger than the panel")
    shards: list[list[int]] = [[] for _ in range(count)]
    loads = [0] * count
    ranked = sorted(
        indexes,
        key=lambda index: (-int(rows[index]["total_atom_count"]) ** 2, index),
    )
    for index in ranked:
        destination = min(range(count), key=lambda slot: (loads[slot], slot))
        shards[destination].append(index)
        loads[destination] += int(rows[index]["total_atom_count"]) ** 2
    for shard in shards:
        shard.sort(key=lambda index: (int(rows[index]["total_atom_count"]), index))
    if sorted(index for shard in shards for index in shard) != sorted(indexes):
        raise RuntimeError("panel sharding changed target coverage")
    return shards


def _panel_indexes(plan: dict[str, Any], rows: list[dict[str, Any]]) -> list[int]:
    panel = plan["panel"]
    if panel["algorithm"] == "all_workload_target_indexes_v1":
        if int(panel["size"]) != len(rows):
            raise MixedBatchError("all-workload panel size disagrees with workload")
        indexes = list(range(len(rows)))
        digest = hashlib.sha256(
            ",".join(str(index) for index in indexes).encode("ascii")
        ).hexdigest()
        if digest != panel["target_indexes_sha256"]:
            raise MixedBatchError("all-workload target checksum disagrees with plan")
        return indexes
    indexes = [int(value) for value in panel["target_indexes"]]
    if len(indexes) != int(panel["size"]):
        raise MixedBatchError("mixed-batch panel size disagrees with its indexes")
    return indexes


class CostPackedLoqiGenerator(LoqiGenerator):
    """One LoQI model that packs multiple topology templates into each call."""

    def generate(self, specs):
        if self.config.get("topology_batching", "isolated") == "isolated":
            return super().generate(specs)
        if self.config.get("topology_batching") != "cost_packed":
            raise ValueError("topology_batching must be isolated or cost_packed")
        if not specs:
            return []

        groups = _group_by_atom_bucket(
            specs, int(self.config.get("atom_bucket_width", 1))
        )
        templates = {}
        terminal = {}
        valid_groups = []
        for group in groups:
            first = group[0]
            prepared = prepare_molecule(
                first.smiles, add_hs=bool(self.config["add_hs"])
            )
            self._record("smiles_parsing_seconds", prepared.parse_seconds)
            self._record("add_hydrogens_seconds", prepared.add_hydrogens_seconds)
            if prepared.error or prepared.molecule is None:
                for result in self._failure(
                    group,
                    AttemptStatus.GENERATOR_EXCEPTION,
                    self._detail_exception(),
                    prepared.error or "LoQI molecule preparation failed",
                ):
                    terminal[(result.spec.target_ordinal, result.spec.attempt_index)] = result
                continue
            actual_atoms = int(prepared.molecule.GetNumAtoms())
            if actual_atoms != first.total_atom_count:
                for result in self._failure(
                    group,
                    AttemptStatus.ATOM_COUNT_MISMATCH,
                    self._detail_atom_count(),
                    f"manifest total_atom_count={first.total_atom_count}, "
                    f"RDKit explicit-H count={actual_atoms}",
                ):
                    terminal[(result.spec.target_ordinal, result.spec.attempt_index)] = result
                continue
            graph_started = time.perf_counter()
            templates[first.topology_id] = molecule_to_graph(
                prepared.molecule,
                use_stereo_bonds=bool(self.config["use_stereo_bonds"]),
            )
            self._record(
                "graph_preparation_seconds", time.perf_counter() - graph_started
            )
            valid_groups.append(group)

        batches = _pack_groups(
            valid_groups,
            cost_limit=int(self.config["mixed_batch_cost_limit"]),
            max_graphs=int(self.config["mixed_batch_max_graphs"]),
        )
        batch_sizes = []
        batch_costs = []
        for batch_specs in batches:
            graph_started = time.perf_counter()
            batch = collate_graphs(
                [templates[spec.topology_id] for spec in batch_specs]
            )
            self._record(
                "graph_collation_seconds", time.perf_counter() - graph_started
            )
            batch_sizes.append(len(batch_specs))
            batch_costs.append(
                sum(int(spec.total_atom_count) ** 2 for spec in batch_specs)
            )
            for result in self._sample_batch(
                batch, batch_specs, record_timing=True
            ):
                key = (result.spec.target_ordinal, result.spec.attempt_index)
                if key in terminal:
                    raise RuntimeError(f"duplicate mixed LoQI result identity {key}")
                terminal[key] = result
        self._latest_metrics.update(
            {
                "mixed_batch_count": len(batches),
                "mixed_batch_min_graphs": min(batch_sizes, default=0),
                "mixed_batch_max_graphs": max(batch_sizes, default=0),
                "mixed_batch_mean_graphs": (
                    sum(batch_sizes) / len(batch_sizes) if batch_sizes else 0.0
                ),
                "mixed_batch_peak_cost": max(batch_costs, default=0),
            }
        )
        if len(terminal) != len(specs):
            raise RuntimeError(
                f"mixed LoQI accounted for {len(terminal)} of {len(specs)} attempts"
            )
        return [
            terminal[(spec.target_ordinal, spec.attempt_index)] for spec in specs
        ]

    @staticmethod
    def _detail_exception():
        from casf_benchmark.pilot.schema import AttemptDetail

        return AttemptDetail.EXCEPTION

    @staticmethod
    def _detail_atom_count():
        from casf_benchmark.pilot.schema import AttemptDetail

        return AttemptDetail.ATOM_COUNT


def _generate_cohort(rows, *, attempts: int, generate):
    """Generate the entire selected cohort in one call and preserve identities."""
    specs = plan_attempts(
        rows,
        method="loqi",
        n_attempts=attempts,
        ordinal_offset=0,
    )
    started = time.perf_counter()
    results = list(generate(specs))
    generation_seconds = time.perf_counter() - started
    expected_keys = [
        (spec.target_ordinal, spec.attempt_index) for spec in specs
    ]
    actual_keys = [
        (result.spec.target_ordinal, result.spec.attempt_index)
        for result in results
    ]
    if actual_keys != expected_keys:
        raise MixedBatchError(
            "cohort generation dropped, duplicated, or reordered attempt identities"
        )
    return results, generation_seconds


def _run_cohort_shard(
    rows,
    *,
    attempts: int,
    generate,
    output_dir: Path,
    shard_id: str,
    run_id: str,
    config: dict[str, Any],
    timing_supplier,
) -> Path:
    """Write a cohort generated in one call to one atomic binary shard."""
    destination = Path(output_dir) / shard_id
    if destination.exists():
        raise MixedBatchError(f"refusing to overwrite completed shard {destination}")
    discard_partial(destination.with_name(destination.name + ".partial"))
    targets = []
    for index, row in enumerate(rows):
        targets.append(
            {
                "topology_id": row["topology_id"],
                "target_ordinal": index,
                "heavy_atom_count": int(row["heavy_atom_count"]),
                "total_atom_count": int(row["total_atom_count"]),
                "rotatable_bond_count": int(row["rotatable_bond_count"]),
                "method_attempts": attempts,
                "total_attempts": int(row.get("total_attempts", attempts)),
                "qwen_attempts": int(row.get("qwen_attempts", 0)),
                "loqi_attempts": int(row.get("loqi_attempts", attempts)),
                "generation_tier": row.get("generation_tier"),
            }
        )
    writer = IncrementalShardWriter(
        destination,
        expected_attempts=attempts * len(rows),
        run_id=run_id,
        method="loqi",
        shard_id=shard_id,
        targets=targets,
        config={key: value for key, value in config.items() if key != "timings"},
    )
    try:
        results, generate_seconds = _generate_cohort(
            rows,
            attempts=attempts,
            generate=generate,
        )
        writer.append(results)
        timings = {
            "wall_seconds": generate_seconds,
            "generate_seconds": generate_seconds,
            **timing_supplier(),
        }
        return writer.finalize(timings=timings)
    except Exception:
        writer.close_incomplete()
        raise


def run(args: argparse.Namespace) -> dict[str, Any]:
    project_root = Path(
        os.environ.get("CASF_PROJECT_ROOT", "/mnt/fs2/casf-chembl34")
    ).resolve()
    if project_root != Path("/mnt/fs2/casf-chembl34"):
        raise MixedBatchError(f"unexpected Firebird project root: {project_root}")
    for label in (
        "plan",
        "repo_root",
        "artifact_root",
        "artifact_manifest",
        "workload",
        "environment_lock",
        "output_root",
    ):
        setattr(
            args,
            label,
            _project_path(Path(getattr(args, label)), project_root, label),
        )

    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    if int(plan.get("format_version", 0)) != 1:
        raise MixedBatchError("unsupported mixed-batch plan format")
    candidate = _candidate(plan, args.slot)
    candidate_id = str(candidate["candidate_id"])
    output_root = args.output_root / candidate_id
    summary_path = output_root / "summary.json"
    if summary_path.exists():
        previous = json.loads(summary_path.read_text(encoding="utf-8"))
        if previous.get("status") == "complete":
            return previous
        raise MixedBatchError(f"refusing to overwrite {summary_path}")

    if file_sha256(str(args.workload)) != plan["workload_sha256"]:
        raise MixedBatchError("workload checksum disagrees with the mixed-batch plan")
    rows = load_workload(args.workload)
    target_indexes = _panel_indexes(plan, rows)
    panel_shard = candidate.get("panel_shard")
    if panel_shard is not None:
        shard_count = int(panel_shard["count"])
        shard_index = int(panel_shard["index"])
        if shard_count < 1 or not 0 <= shard_index < shard_count:
            raise MixedBatchError("invalid candidate panel_shard")
        target_indexes = _partition_indexes(
            target_indexes, rows, shard_count
        )[shard_index]
    selected_rows = [rows[index] for index in target_indexes]
    atom_counts = [int(row["total_atom_count"]) for row in selected_rows]
    if panel_shard is None and [min(atom_counts), max(atom_counts)] != plan["panel"]["explicit_atom_range"]:
        raise MixedBatchError("mixed-batch panel atom range disagrees with the plan")

    config_path = _project_path(
        args.plan.parent / str(candidate["generator_config"]),
        project_root,
        "generator_config",
    )
    config_sha256 = file_sha256(str(config_path))
    if config_sha256 != candidate["generator_config_sha256"]:
        raise MixedBatchError("generator config checksum disagrees with the plan")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    for key, expected in plan["required_config"].items():
        if config.get(key) != expected:
            raise MixedBatchError(
                f"generator config {key!r} is {config.get(key)!r}, expected {expected!r}"
            )
    config["artifact_root"] = str(args.artifact_root)
    config["config_hash"] = config_sha256
    config_id = candidate_id
    attempts = int(plan["attempts_per_ligand"])
    expected_attempts = attempts * len(selected_rows)

    # Resolve immutable source provenance before loading a model or generating
    # attempts. A sealed source archive has no .git directory, so its submitter
    # must provide CASF_SOURCE_COMMIT and should fail before expensive GPU work
    # if that contract is missing or inconsistent.
    git_commit = _git_commit(args.repo_root)
    source_provenance = _source_provenance(args.repo_root)

    overall_started = time.perf_counter()
    constructor_started = time.perf_counter()
    generator = CostPackedLoqiGenerator(config)
    constructor_seconds = time.perf_counter() - constructor_started
    warmup_spec = plan_attempts(
        [rows[int(plan["warmup_target_index"])]],
        method="loqi",
        n_attempts=1,
        ordinal_offset=int(plan["warmup_target_index"]),
    )[0]
    warmup_started = time.perf_counter()
    generator.warmup(warmup_spec)
    warmup_seconds = time.perf_counter() - warmup_started

    generation_started = time.perf_counter()
    shard_path = _run_cohort_shard(
        selected_rows,
        attempts=attempts,
        generate=generator.generate,
        output_dir=output_root / "shards",
        shard_id=f"panel_{len(selected_rows):04d}_rep_00",
        run_id=config_id,
        config=config,
        timing_supplier=generator.timing_snapshot,
    )
    generation_seconds = time.perf_counter() - generation_started
    metadata, records, coordinates = read_binary_shard(shard_path)
    total_seconds = time.perf_counter() - overall_started
    successes = int(np.count_nonzero(records["status"] == int(AttemptStatus.SUCCESS)))
    failures = len(records) - successes
    if len(records) != expected_attempts:
        raise MixedBatchError(
            f"candidate stored {len(records)} of {expected_attempts} attempts"
        )
    if failures > int(plan["maximum_failures"]):
        raise MixedBatchError(
            f"candidate produced {failures} failures, above {plan['maximum_failures']}"
        )
    if not np.isfinite(coordinates).all():
        raise MixedBatchError("candidate stored non-finite coordinates")

    manifest = load_artifact_manifest(args.artifact_manifest)
    summary = {
        "format_version": 1,
        "status": "complete",
        "experiment_id": plan["experiment_id"],
        "candidate_id": candidate_id,
        "slot": args.slot,
        "selection_metric": "valid conformers per assigned-GPU generation-second",
        "plan": str(args.plan),
        "plan_sha256": file_sha256(str(args.plan)),
        "generator_config": str(config_path),
        "generator_config_sha256": config_sha256,
        "config": config,
        "git_commit": git_commit,
        "source_provenance": source_provenance,
        "environment_lock": str(args.environment_lock),
        "environment_lock_sha256": file_sha256(str(args.environment_lock)),
        "artifact_manifest_sha256": manifest["manifest_sha256"],
        "workload": str(args.workload),
        "workload_sha256": file_sha256(str(args.workload)),
        "target_indexes": target_indexes,
        "panel_shard": panel_shard,
        "attempts_per_ligand": attempts,
        "attempts": len(records),
        "successes": successes,
        "failures": failures,
        "success_rate": successes / len(records),
        "constructor_seconds": constructor_seconds,
        "warmup_seconds": warmup_seconds,
        "generation_and_validation_seconds": generation_seconds,
        "total_seconds": total_seconds,
        "valid_conformers_per_generation_second": successes / generation_seconds,
        "valid_conformers_per_total_second": successes / total_seconds,
        "coordinate_rows": len(coordinates),
        "timings": metadata["timings"],
        "shard": str(shard_path),
        "shard_report": shard_storage_report(shard_path),
        "hardware": _gpu_metadata(),
        "scheduler": {
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "slurm_step_id": os.environ.get("SLURM_STEP_ID"),
            "slurm_localid": os.environ.get("SLURM_LOCALID"),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "hostname": socket.gethostname(),
        },
    }
    _write_json(summary_path, summary)
    return summary


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--slot", type=int, required=True)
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
    except Exception as exc:
        print(f"LoQI mixed-batch screen failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        try:
            plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
            if bool(plan.get("allow_candidate_failures", False)):
                candidate = _candidate(plan, args.slot)
                _write_json(
                    Path(args.output_root)
                    / str(candidate["candidate_id"])
                    / "failure.json",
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
                f"Could not record permitted mixed-batch failure: {record_exc}",
                file=sys.stderr,
            )
        return 2
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
