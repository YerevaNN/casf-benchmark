#!/usr/bin/env python3
"""Build a reproducible uniform sample of unique ChEMBL parent compounds."""

from __future__ import annotations

import argparse
import csv
import hashlib
import heapq
import json
import os
from pathlib import Path

from casf_benchmark.pilot.descriptors import describe_index_row
from casf_benchmark.pilot.identity import (
    chembl_parent_and_state,
    file_sha256,
    topology_id,
)
from casf_benchmark.pilot.manifest import MANIFEST_COLUMNS, _record_row
from casf_benchmark.pilot.workload import materialize_workload

PARENT_SELECTION_VERSION = "chembl34-parent-random-1k-v1"
STATE_SELECTION_VERSION = "chembl34-parent-state-v1"
INDEX_COLUMNS = (
    "group",
    "mol_id",
    "original_topology_smiles",
    "isomeric_canonical_smiles",
    "heavy_atom_count",
    "rotatable_bond_count",
    "conformer_count",
)


def _score(version: str, identity: str) -> str:
    payload = f"{version}|{identity}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def select_parent_rows(
    index_path: Path,
    *,
    sample_size: int,
    progress_every: int = 500_000,
) -> tuple[list[tuple[str, str, str, dict[str, str]]], dict[str, int]]:
    """Select parents uniformly, then one deterministic state per parent.

    A parent's score is independent of its number of enumerated topology states.
    The representative state is the minimum independent state hash for that parent.
    """
    if sample_size < 1:
        raise ValueError("sample_size must be positive")
    seen_parents: set[str] = set()
    selected: dict[str, dict[str, object]] = {}
    # Negative score makes heapq pop the largest (worst) retained score.
    heap: list[tuple[int, str]] = []
    counts = {
        "index_rows": 0,
        "seven_column_rows": 0,
        "non_seven_column_rows": 0,
        "unique_parents": 0,
    }

    with Path(index_path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if tuple(item.strip() for item in (header or ())) != INDEX_COLUMNS:
            raise ValueError(f"unexpected index header: {header}")
        for row_number, fields in enumerate(reader, start=2):
            counts["index_rows"] += 1
            if progress_every and counts["index_rows"] % progress_every == 0:
                print(
                    f"scanned {counts['index_rows']} rows; "
                    f"unique parents {counts['unique_parents']}",
                    flush=True,
                )
            if len(fields) != len(INDEX_COLUMNS):
                counts["non_seven_column_rows"] += 1
                continue
            counts["seven_column_rows"] += 1
            row = dict(zip(INDEX_COLUMNS, fields))
            _chembl_id, parent_id, _state_id = chembl_parent_and_state(row["mol_id"])
            if not parent_id:
                raise ValueError(f"missing parent id at index line {row_number}")
            stable_topology_id = topology_id(
                row["group"], row["mol_id"], row["original_topology_smiles"]
            )
            state_score = _score(STATE_SELECTION_VERSION, stable_topology_id)

            if parent_id in seen_parents:
                retained = selected.get(parent_id)
                if retained is not None and state_score < retained["state_score"]:
                    retained["state_score"] = state_score
                    retained["row"] = row
                continue

            seen_parents.add(parent_id)
            counts["unique_parents"] += 1
            parent_score = _score(PARENT_SELECTION_VERSION, parent_id)
            score_integer = int(parent_score, 16)
            selected[parent_id] = {
                "parent_score": parent_score,
                "state_score": state_score,
                "row": row,
            }
            heapq.heappush(heap, (-score_integer, parent_id))
            if len(heap) > sample_size:
                _inverted_score, evicted_parent = heapq.heappop(heap)
                del selected[evicted_parent]
            # The retained threshold only decreases as new parents arrive. A
            # parent rejected at its first state can therefore never enter later.

    if len(selected) != sample_size:
        raise ValueError(
            f"selected {len(selected)} parents, expected {sample_size}"
        )
    rows = [
        (
            str(payload["parent_score"]),
            parent_id,
            str(payload["state_score"]),
            payload["row"],
        )
        for parent_id, payload in selected.items()
    ]
    rows.sort(key=lambda item: (item[0], item[1]))
    return rows, counts


def write_parent_manifest(
    selected: list[tuple[str, str, str, dict[str, str]]],
    output_path: Path,
    *,
    index_sha256: str,
) -> dict[str, object]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".partial")
    parent_ids: set[str] = set()
    topology_ids: set[str] = set()
    detail_digest = hashlib.sha256()
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=MANIFEST_COLUMNS, lineterminator="\n"
        )
        writer.writeheader()
        for rank, (parent_score, parent_id, state_score, source_row) in enumerate(
            selected, start=1
        ):
            record = describe_index_row(source_row)
            if not record.eligible:
                raise ValueError(
                    f"selected ineligible topology {record.topology_id}: "
                    f"{record.exclusion_reason}"
                )
            if record.parent_id != parent_id:
                raise ValueError(f"parent mismatch for {record.topology_id}")
            if parent_id in parent_ids or record.topology_id in topology_ids:
                raise ValueError("parent or topology identity was selected twice")
            parent_ids.add(parent_id)
            topology_ids.add(record.topology_id)
            row = _record_row(
                record,
                cohort="parent_random",
                rank=rank,
                score=parent_score,
                index_sha256=index_sha256,
            )
            row["selection_version"] = PARENT_SELECTION_VERSION
            writer.writerow(row)
            detail_digest.update(
                f"{parent_score}\t{parent_id}\t{state_score}\t"
                f"{record.topology_id}\n".encode("utf-8")
            )
    os.replace(temporary, output_path)
    return {
        "targets": len(selected),
        "unique_parent_ids": len(parent_ids),
        "unique_topology_ids": len(topology_ids),
        "manifest_sha256": file_sha256(str(output_path)),
        "selection_detail_sha256": detail_digest.hexdigest(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sample-size", type=int, default=1000)
    parser.add_argument(
        "--policy",
        type=Path,
        default=Path("src/casf_benchmark/config/budget_policy_ceiling_v1.yaml"),
    )
    args = parser.parse_args()
    selected, scan_counts = select_parent_rows(
        args.index, sample_size=args.sample_size
    )
    index_sha256 = file_sha256(str(args.index))
    manifest_path = args.output_dir / "manifest_parent_random_1k.csv"
    workload_path = args.output_dir / "workload_parent_random_1k_ceiling_v1.csv"
    manifest = write_parent_manifest(
        selected, manifest_path, index_sha256=index_sha256
    )
    workload = materialize_workload(
        manifest_path,
        args.policy,
        workload_path,
        summary_path=workload_path.with_suffix(".summary.json"),
    )
    summary = {
        "format_version": 1,
        "source_release": "ChEMBL34",
        "index_path": str(args.index),
        "index_sha256": index_sha256,
        "parent_selection_version": PARENT_SELECTION_VERSION,
        "parent_score_encoding": (
            'hex(SHA256(UTF-8("chembl34-parent-random-1k-v1|" + parent_id)))'
        ),
        "representative_state_selection_version": STATE_SELECTION_VERSION,
        "representative_state_score_encoding": (
            'hex(SHA256(UTF-8("chembl34-parent-state-v1|" + topology_id)))'
        ),
        "scan_counts": scan_counts,
        "manifest": manifest,
        "workload": workload,
    }
    summary_path = args.output_dir / "parent_random_1k_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
