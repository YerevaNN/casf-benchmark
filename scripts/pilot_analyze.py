#!/usr/bin/env python3
"""Diversity, failure rates, and full-scale projection from pilot shards."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from casf_benchmark.pilot.diversity import (
    MIXTURES,
    PREFIXES,
    RMSD_THRESHOLDS,
    cross_method_overlap,
    mixture_pool,
    parse_torsions,
    summarize_pool,
)
from casf_benchmark.pilot.manifest import load_manifest
from casf_benchmark.pilot.projection import ShardTiming, project_scale
from casf_benchmark.pilot.storage import coordinates_for_attempt, read_binary_shard, shard_storage_report


def _load_method(method_root: Path) -> tuple[list[ShardTiming], dict[str, dict[int, np.ndarray | None]], list[dict]]:
    timings = []
    by_target: dict[str, dict[int, np.ndarray | None]] = defaultdict(dict)
    reports = []
    if not method_root.is_dir():
        return timings, by_target, reports
    for shard in sorted(method_root.glob("shard_*")):
        if not (shard / "shard.json").is_file():
            continue
        meta, records, coords = read_binary_shard(shard)
        reports.append(shard_storage_report(shard))
        unique_ordinals = list(dict.fromkeys(int(value) for value in records["target_ordinal"]))
        ordinal_to_id = {
            ordinal: meta["targets"][index]["topology_id"]
            for index, ordinal in enumerate(unique_ordinals)
            if index < len(meta["targets"])
        }
        heavy_values = [int(target.get("heavy_atom_count", 0)) for target in meta["targets"]]
        generate_seconds = float(meta.get("timings", {}).get("generate_seconds") or 0.0)
        wall_seconds = float(meta.get("timings", {}).get("wall_seconds") or 0.0)
        timings.append(
            ShardTiming(
                method=str(meta["method"]),
                n_attempts=int(meta["n_attempts"]),
                n_success=int(meta["n_success"]),
                generate_seconds=generate_seconds or wall_seconds,
                heavy_atom_count_mean=float(np.mean(heavy_values) if heavy_values else 0.0),
                stored_bytes=int(sum(path.stat().st_size for path in shard.iterdir() if path.is_file())),
            )
        )
        for row_index in range(records.shape[0]):
            identity = ordinal_to_id.get(int(records["target_ordinal"][row_index]))
            if identity is None:
                continue
            attempt = int(records["attempt_index"][row_index])
            if int(records["status"][row_index]) != 0:
                by_target[identity][attempt] = None
                continue
            by_target[identity][attempt] = coordinates_for_attempt(records, coords, row_index)
    return timings, by_target, reports


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--population-summary", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--run-id", default="pilot-v1")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-molecules", type=int, default=100)
    args = parser.parse_args()
    rows = load_manifest(args.manifest)[: args.max_molecules]
    population = json.loads(args.population_summary.read_text(encoding="utf-8"))
    qwen_root = args.data_root / args.run_id / "qwen_1p7b_fsq"
    loqi_root = args.data_root / args.run_id / "loqi"
    qwen_timings, qwen_coords, qwen_storage = _load_method(qwen_root)
    loqi_timings, loqi_coords, loqi_storage = _load_method(loqi_root)
    diversity = []
    rng = np.random.default_rng(0)
    for row in rows:
        identity = row["topology_id"]
        torsions = parse_torsions(row.get("torsion_atoms", ""))
        heavy = int(row["heavy_atom_count"])
        qwen = qwen_coords.get(identity, {})
        loqi = loqi_coords.get(identity, {})
        if not qwen and not loqi:
            continue
        entry: dict = {
            "topology_id": identity,
            "heavy_atom_count": heavy,
            "rotatable_bond_count": int(row["rotatable_bond_count"]),
            "formal_charge": int(row["formal_charge"]),
            "macrocycle": int(row["macrocycle"]),
            "prefixes": {},
            "mixtures": {},
        }
        for k in PREFIXES:
            if k > max(len(qwen), len(loqi), 0):
                continue
            entry["prefixes"][str(k)] = {
                "qwen_1p7b_fsq": summarize_pool(
                    mixture_pool(qwen, loqi, k, 0, heavy), torsions, rng=rng
                ),
                "loqi": summarize_pool(
                    mixture_pool(qwen, loqi, 0, k, heavy), torsions, rng=rng
                ),
            }
        for qwen_k, loqi_k in MIXTURES:
            pool = mixture_pool(qwen, loqi, qwen_k, loqi_k, heavy)
            entry["mixtures"][f"{qwen_k}/{loqi_k}"] = summarize_pool(pool, torsions, rng=rng)
        qwen_pool = mixture_pool(qwen, loqi, 100, 0, heavy)
        loqi_pool = mixture_pool(qwen, loqi, 0, 100, heavy)
        entry["cross_method_rmsd_1.0"] = cross_method_overlap(
            qwen_pool, loqi_pool, RMSD_THRESHOLDS[1]
        )
        diversity.append(entry)

    allocations = {}
    if qwen_timings and loqi_timings:
        success_bytes = []
        success_rates = []
        for report in qwen_storage + loqi_storage:
            success_bytes.append(float(report["bytes_per_success"]))
        for timing in qwen_timings + loqi_timings:
            if timing.n_attempts:
                success_rates.append(timing.n_success / timing.n_attempts)
        bytes_per_success = float(np.median(success_bytes)) if success_bytes else 650.0
        success_rate = float(np.mean(success_rates)) if success_rates else 1.0
        for label, fraction in (("100/0", 1.0), ("75/25", 0.75), ("50/50", 0.5), ("25/75", 0.25), ("0/100", 0.0)):
            allocations[label] = project_scale(
                qwen_timings + loqi_timings,
                n_eligible=int(population["n_eligible"]),
                attempts_per_target=1000,
                qwen_fraction=fraction,
                bytes_per_success=bytes_per_success,
                success_rate=success_rate,
                molecules_per_shard=50,
                upper_bound_compounds=int(population["upper_bound_chembl_v34_structured_compounds"]),
            )
    summary = {
        "run_id": args.run_id,
        "n_molecules_in_diversity": len(diversity),
        "population": {
            "n_eligible": population.get("n_eligible"),
            "n_index_rows": population.get("n_index_rows"),
            "n_excluded": population.get("n_excluded"),
            "exclusion_counts": population.get("exclusion_counts"),
        },
        "storage": {"qwen_1p7b_fsq": qwen_storage, "loqi": loqi_storage},
        "allocations": allocations,
        "diversity": diversity,
        "statement": "raw generator output without post-generation physical-energy minimization",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"wrote": str(args.output), "molecules": len(diversity), "allocations": list(allocations)}, indent=2))


if __name__ == "__main__":
    main()
