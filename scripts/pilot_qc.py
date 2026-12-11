#!/usr/bin/env python3
"""Flag raw conformers. This does not edit coordinates or attempt status."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from casf_benchmark.pilot.manifest import load_manifest
from casf_benchmark.pilot.qc import (
    QC_ATOM_COUNT,
    QC_BOND_ANGLE,
    QC_BOND_LENGTH,
    QC_DISCONNECTED_GEOMETRY,
    QC_EXACT_DUPLICATE,
    QC_EXTREME_DISTANCE,
    QC_NEAR_DUPLICATE,
    QC_NON_FINITE,
    QC_STERIC_CLASH,
    duplicate_flags,
    flag_conformer,
    heavy_coords,
    reference_geometry,
)
from casf_benchmark.pilot.storage import coordinates_for_attempt, read_binary_shard

FLAG_NAMES = {
    QC_NON_FINITE: "non_finite",
    QC_ATOM_COUNT: "atom_count",
    QC_EXTREME_DISTANCE: "extreme_distance",
    QC_STERIC_CLASH: "steric_clash",
    QC_BOND_LENGTH: "bond_length",
    QC_BOND_ANGLE: "bond_angle",
    QC_DISCONNECTED_GEOMETRY: "disconnected_geometry",
    QC_EXACT_DUPLICATE: "exact_duplicate",
    QC_NEAR_DUPLICATE: "near_duplicate",
}


def _bucket(value: int, edges: tuple[int, ...]) -> str:
    previous = 0
    for edge in edges:
        if value < edge:
            return f"{previous}-{edge - 1}"
        previous = edge
    return f">={previous}"


def qc_method(method_root: Path, manifest_rows: list[dict[str, str]], output: Path) -> dict:
    by_id = {row["topology_id"]: row for row in manifest_rows}
    geometry_cache: dict[str, tuple] = {}
    counts: Counter[str] = Counter()
    by_heavy: Counter[str] = Counter()
    checked = 0
    sidecar_root = method_root / "_sidecars" / "qc"
    for shard in sorted(method_root.glob("shard_*")):
        if not (shard / "shard.json").is_file():
            continue
        _meta, records, coords = read_binary_shard(shard)
        flags = np.zeros(records.shape[0], dtype=np.uint32)
        # Duplicate checks are per target, in attempt order.
        groups: dict[int, list[int]] = {}
        for row_index, ordinal in enumerate(records["target_ordinal"]):
            groups.setdefault(int(ordinal), []).append(row_index)
        target_for_ordinal = {
            int(records["target_ordinal"][index]): None for index in range(records.shape[0])
        }
        # topology id is constant per ordinal inside a shard; recover it from meta order.
        meta = json.loads((shard / "shard.json").read_text(encoding="utf-8"))
        ordinals = []
        for target in meta["targets"]:
            ordinals.append(target["topology_id"])
        # records were sorted by ordinal. The first ordinal in the shard is
        # the manifest offset stored by the executor, which may not be zero.
        unique_ordinals = list(dict.fromkeys(int(value) for value in records["target_ordinal"]))
        ordinal_to_id = {
            ordinal: ordinals[index]
            for index, ordinal in enumerate(unique_ordinals)
            if index < len(ordinals)
        }
        for ordinal, row_indexes in groups.items():
            identity = ordinal_to_id.get(ordinal)
            row = by_id.get(identity or "")
            if row is None:
                continue
            smiles = row["generator_prompt_smiles"]
            if smiles not in geometry_cache:
                geometry_cache[smiles] = reference_geometry(smiles)
            heavy, bonds, angles = geometry_cache[smiles]
            conformers = []
            conformer_rows = []
            for row_index in row_indexes:
                array = coordinates_for_attempt(records, coords, row_index)
                if array is None:
                    continue
                original = array.copy()
                flags[row_index] |= flag_conformer(
                    array, heavy_atom_count=heavy, bonds=bonds, angles=angles
                )
                if not np.array_equal(array, original):
                    raise RuntimeError("QC mutated coordinates")
                if int(records["status"][row_index]) == 0:
                    conformers.append(heavy_coords(array, heavy))
                    conformer_rows.append(row_index)
                    checked += 1
                    heavy_count = int(row["heavy_atom_count"])
                    bucket = _bucket(heavy_count, (10, 20, 30, 40, 60))
                    by_heavy[bucket] += 1
            dupes = duplicate_flags(conformers, heavy)
            for row_index, dupe in zip(conformer_rows, dupes):
                flags[row_index] |= dupe
        sidecar_root.mkdir(parents=True, exist_ok=True)
        np.save(sidecar_root / f"{shard.name}.qc_flags.npy", flags)
        for value in flags:
            for bit, name in FLAG_NAMES.items():
                if int(value) & bit:
                    counts[name] += 1
    summary = {
        "n_success_checked": checked,
        "flag_counts": dict(counts),
        "successes_by_heavy_bucket": dict(by_heavy),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--method-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = qc_method(args.method_root, load_manifest(args.manifest), args.output)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
