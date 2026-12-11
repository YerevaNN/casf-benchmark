"""Deterministic ChEMBL 34 ligand selection for the Firebird B200 pilot.

The authoritative generation index is opened read-only.  Selection scores are
SHA-256 digests over an explicit selection identifier and the permanent
``ligand_id``; keeping the smallest scores makes the result independent of the
SQLite traversal order.
"""

from __future__ import annotations

import csv
import hashlib
import heapq
import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from casf_benchmark.pilot.identity import file_sha256
from casf_benchmark.pilot.manifest import MANIFEST_COLUMNS
from casf_benchmark.pilot.workload import materialize_workload

INDEX_VERSION = "chembl34-parent-isomeric-v1"
PRIMARY_SELECTION_ID = (
    "chembl34-parent-isomeric-v1:firebird-b200-pilot-primary-1k:v1"
)
OPTIMIZATION_SELECTION_ID = (
    "chembl34-parent-isomeric-v1:firebird-b200-pilot-optimization-100:v1"
)
SELECTION_ALGORITHM = "smallest SHA256(UTF-8(selection_id + '|' + ligand_id))"
ELIGIBLE_STEREO_STATUSES = ("none", "fully_specified")
POLICY_RELATIVE_PATH = "src/casf_benchmark/config/budget_policy_firebird_1000_each_v1.yaml"
SOURCE_FILES = (
    "generation_smiles.smi",
    "generation_index.csv.gz",
    "chembl34_generation_index.sqlite",
    "parent_aliases.csv.gz",
    "exclusions.csv.gz",
    "selection_policy.yaml",
    "build_summary.json",
)
SELECTION_COLUMNS = (
    "selection_id",
    "index_version",
    "selection_rank",
    "primary_selection_rank",
    "hash_score",
    "primary_hash_score",
    "ligand_id",
    "canonical_isomeric_smiles",
    "smiles_sha256",
    "representative_chembl_id",
    "formal_charge",
    "heavy_atom_count",
    "total_atom_count_with_hydrogen",
    "rotatable_bond_count",
    "ring_count",
    "max_ring_size",
    "molecular_weight",
    "qwen_fsq_token_count",
    "specified_atom_stereo",
    "unspecified_atom_stereo",
    "specified_double_bond_stereo",
    "unspecified_double_bond_stereo",
    "stereo_status",
)
DATABASE_COLUMNS = (
    "ligand_id",
    "canonical_isomeric_smiles",
    "smiles_sha256",
    "representative_chembl_id",
    "formal_charge",
    "heavy_atom_count",
    "total_atom_count_with_hydrogen",
    "rotatable_bond_count",
    "ring_count",
    "max_ring_size",
    "molecular_weight",
    "qwen_fsq_token_count",
    "specified_atom_stereo",
    "unspecified_atom_stereo",
    "specified_double_bond_stereo",
    "unspecified_double_bond_stereo",
    "stereo_status",
)


class FirebirdSelectionError(RuntimeError):
    """The authoritative selection or its provenance is invalid."""


def selection_score(selection_id: str, ligand_id: str) -> str:
    return hashlib.sha256(f"{selection_id}|{ligand_id}".encode("utf-8")).hexdigest()


def _inverted_hex(value: str) -> str:
    return "".join(f"{15 - int(char, 16):x}" for char in value)


def _select_smallest(
    rows: Iterable[dict[str, Any]], *, selection_id: str, count: int
) -> list[tuple[str, dict[str, Any]]]:
    if count < 1:
        raise FirebirdSelectionError("Selection count must be positive")
    heap: list[tuple[str, str, dict[str, Any]]] = []
    observed = 0
    for row in rows:
        observed += 1
        ligand_id = str(row["ligand_id"])
        score = selection_score(selection_id, ligand_id)
        heapq.heappush(heap, (_inverted_hex(score), ligand_id, dict(row)))
        if len(heap) > count:
            heapq.heappop(heap)
    if observed < count:
        raise FirebirdSelectionError(
            f"Only {observed} eligible ligands are available; need {count}"
        )
    return sorted(
        ((selection_score(selection_id, row["ligand_id"]), row) for _, _, row in heap),
        key=lambda item: (item[0], item[1]["ligand_id"]),
    )


def _read_eligible(database: Path) -> tuple[Iterable[dict[str, Any]], sqlite3.Connection]:
    database = Path(database).resolve()
    connection = sqlite3.connect(f"file:{database}?mode=ro&immutable=1", uri=True)
    connection.row_factory = sqlite3.Row
    columns = ",".join(DATABASE_COLUMNS)
    placeholders = ",".join("?" for _ in ELIGIBLE_STEREO_STATUSES)
    cursor = connection.execute(
        f"SELECT {columns} FROM ligands WHERE stereo_status IN ({placeholders})",
        ELIGIBLE_STEREO_STATUSES,
    )
    return (dict(row) for row in cursor), connection


def _selection_rows(
    selected: list[tuple[str, dict[str, Any]]],
    *,
    selection_id: str,
    primary_ranks: dict[str, tuple[int, str]] | None = None,
) -> list[dict[str, Any]]:
    rows = []
    for rank, (score, source) in enumerate(selected, start=1):
        ligand_id = str(source["ligand_id"])
        primary_rank, primary_score = (
            primary_ranks[ligand_id] if primary_ranks is not None else (rank, score)
        )
        rows.append(
            {
                "selection_id": selection_id,
                "index_version": INDEX_VERSION,
                "selection_rank": rank,
                "primary_selection_rank": primary_rank,
                "hash_score": score,
                "primary_hash_score": primary_score,
                **{name: source[name] for name in DATABASE_COLUMNS},
            }
        )
    return rows


def _write_csv(path: Path, columns: tuple[str, ...], rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    digest = file_sha256(str(temporary))
    os.replace(temporary, path)
    return digest


def _quantiles(values: list[float]) -> dict[str, float | int]:
    ordered = sorted(values)

    def quantile(fraction: float) -> float:
        position = (len(ordered) - 1) * fraction
        low = int(position)
        high = min(low + 1, len(ordered) - 1)
        weight = position - low
        return ordered[low] * (1.0 - weight) + ordered[high] * weight

    return {
        "min": ordered[0],
        "p25": quantile(0.25),
        "median": quantile(0.5),
        "p75": quantile(0.75),
        "max": ordered[-1],
        "mean": sum(ordered) / len(ordered),
    }


def descriptor_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise FirebirdSelectionError("Cannot summarize an empty selection")
    numeric = (
        "heavy_atom_count",
        "total_atom_count_with_hydrogen",
        "rotatable_bond_count",
        "formal_charge",
        "molecular_weight",
        "qwen_fsq_token_count",
    )
    statuses: dict[str, int] = {}
    for row in rows:
        status = str(row["stereo_status"])
        statuses[status] = statuses.get(status, 0) + 1
    return {
        "ligands": len(rows),
        "descriptors": {
            name: _quantiles([float(row[name]) for row in rows]) for name in numeric
        },
        "stereo_status_counts": dict(sorted(statuses.items())),
        "range_checks": {
            "multiple_heavy_atom_counts": len({int(row["heavy_atom_count"]) for row in rows}) > 1,
            "multiple_rotatable_bond_counts": len(
                {int(row["rotatable_bond_count"]) for row in rows}
            )
            > 1,
        },
    }


def _runtime_manifest_rows(rows: list[dict[str, Any]], *, index_sha256: str) -> list[dict[str, Any]]:
    runtime = []
    for row in rows:
        smiles = str(row["canonical_isomeric_smiles"])
        max_ring_size = int(row["max_ring_size"])
        values: dict[str, Any] = {column: "" for column in MANIFEST_COLUMNS}
        values.update(
            {
                "cohort": "primary" if row["selection_id"] == PRIMARY_SELECTION_ID else "optimization",
                "selection_version": row["selection_id"],
                "selection_rank": row["selection_rank"],
                "hash_score": row["hash_score"],
                "topology_id": row["ligand_id"],
                "mol_id": row["ligand_id"],
                "chembl_id": row["representative_chembl_id"],
                "parent_id": row["ligand_id"],
                "isomeric_smiles": smiles,
                "original_topology_smiles": smiles,
                "formal_charge": row["formal_charge"],
                "heavy_atom_count": row["heavy_atom_count"],
                "total_atom_count": row["total_atom_count_with_hydrogen"],
                "rotatable_bond_count": row["rotatable_bond_count"],
                "rotatable_bond_definition": "authoritative ChEMBL 34 generation index",
                "index_rotatable_bond_count": row["rotatable_bond_count"],
                "ring_count": row["ring_count"],
                "max_ring_size": max_ring_size,
                "macrocycle": int(max_ring_size >= 12),
                "macrocycle_definition": "maximum ring size >= 12",
                "stereocenter_count": int(row["specified_atom_stereo"]),
                "index_conformer_count": 0,
                "prompt_atom_count": row["heavy_atom_count"],
                "smiles_char_length": len(smiles),
                "source_release": INDEX_VERSION,
                "index_sha256": index_sha256,
                "generator_prompt_smiles": smiles,
                "qwen_atom_order": "MolFromSmiles(canonical_isomeric_smiles) atom order",
                "loqi_atom_order": "AddHs(MolFromSmiles(canonical_isomeric_smiles)): heavy atoms then hydrogens",
            }
        )
        runtime.append(values)
    return runtime


def _write_json(path: Path, payload: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def _freeze_one(
    root: Path,
    rows: list[dict[str, Any]],
    *,
    source_checksums: dict[str, str],
    index_sha256: str,
    selection_timestamp: str,
    policy_path: Path,
) -> dict[str, Any]:
    root.mkdir(parents=True, exist_ok=False)
    selection_path = root / "selection.csv"
    selection_sha = _write_csv(selection_path, SELECTION_COLUMNS, rows)
    runtime_manifest = root / "runtime_manifest.csv"
    runtime_manifest_sha = _write_csv(
        runtime_manifest,
        MANIFEST_COLUMNS,
        _runtime_manifest_rows(rows, index_sha256=index_sha256),
    )
    workload_path = root / "workload.csv"
    workload_summary = materialize_workload(
        runtime_manifest,
        policy_path,
        workload_path,
    )
    workload_summary.update(
        {
            "workload_path": "workload.csv",
            "source_manifest_path": "runtime_manifest.csv",
            "budget_policy_path": POLICY_RELATIVE_PATH,
        }
    )
    _write_json(root / "workload.summary.json", workload_summary)
    descriptors = descriptor_summary(rows)
    _write_json(root / "descriptor_summary.json", descriptors)
    metadata = {
        "format_version": 1,
        "selection_id": rows[0]["selection_id"],
        "index_version": INDEX_VERSION,
        "selection_timestamp": selection_timestamp,
        "algorithm": SELECTION_ALGORITHM,
        "salt": rows[0]["selection_id"],
        "population_filters": {
            "stereo_status_in": list(ELIGIBLE_STEREO_STATUSES),
        },
        "source_checksums_sha256": source_checksums,
        "selection_manifest": {
            "path": "selection.csv",
            "sha256": selection_sha,
            "rows": len(rows),
            "unique_ligand_ids": len({row["ligand_id"] for row in rows}),
        },
        "runtime_manifest": {
            "path": "runtime_manifest.csv",
            "sha256": runtime_manifest_sha,
        },
        "workload": workload_summary,
        "descriptor_summary": descriptors,
    }
    _write_json(root / "selection_metadata.json", metadata)
    return metadata


def build_firebird_workloads(
    *,
    index_root: Path,
    output_root: Path,
    repo_root: Path,
    selection_timestamp: str | None = None,
    primary_count: int = 1000,
    optimization_count: int = 100,
) -> dict[str, Any]:
    """Freeze the primary selection, its nested optimization subset, and workloads."""
    index_root = Path(index_root).resolve()
    output_root = Path(output_root).resolve()
    repo_root = Path(repo_root).resolve()
    if output_root.exists() or output_root.with_name(output_root.name + ".partial").exists():
        raise FirebirdSelectionError(f"Output already exists: {output_root}")
    if optimization_count > primary_count:
        raise FirebirdSelectionError("Optimization selection must fit in primary selection")
    source_checksums = {}
    for name in SOURCE_FILES:
        path = index_root / name
        if not path.is_file():
            raise FirebirdSelectionError(f"Authoritative index file is missing: {path}")
        source_checksums[name] = file_sha256(str(path))
    database = index_root / "chembl34_generation_index.sqlite"
    eligible_rows, connection = _read_eligible(database)
    try:
        primary_selected = _select_smallest(
            eligible_rows, selection_id=PRIMARY_SELECTION_ID, count=primary_count
        )
    finally:
        connection.close()
    primary_rows = _selection_rows(
        primary_selected, selection_id=PRIMARY_SELECTION_ID
    )
    optimization_selected = _select_smallest(
        (row for row in primary_rows),
        selection_id=OPTIMIZATION_SELECTION_ID,
        count=optimization_count,
    )
    primary_ranks = {
        str(row["ligand_id"]): (int(row["selection_rank"]), str(row["hash_score"]))
        for row in primary_rows
    }
    optimization_rows = _selection_rows(
        optimization_selected,
        selection_id=OPTIMIZATION_SELECTION_ID,
        primary_ranks=primary_ranks,
    )
    timestamp = selection_timestamp or datetime.now(timezone.utc).isoformat()
    policy_path = repo_root / POLICY_RELATIVE_PATH
    partial = output_root.with_name(output_root.name + ".partial")
    partial.mkdir(parents=True)
    try:
        primary_meta = _freeze_one(
            partial / "primary_1k",
            primary_rows,
            source_checksums=source_checksums,
            index_sha256=source_checksums["chembl34_generation_index.sqlite"],
            selection_timestamp=timestamp,
            policy_path=policy_path,
        )
        optimization_meta = _freeze_one(
            partial / "optimization_100",
            optimization_rows,
            source_checksums=source_checksums,
            index_sha256=source_checksums["chembl34_generation_index.sqlite"],
            selection_timestamp=timestamp,
            policy_path=policy_path,
        )
        audit = validate_firebird_workloads(
            partial,
            primary_count=primary_count,
            optimization_count=optimization_count,
        )
        _write_json(partial / "selection_audit.json", audit)
        os.replace(partial, output_root)
    except Exception:
        # Preserve the partial tree as evidence; callers decide whether to remove it.
        raise
    return {
        "primary": primary_meta,
        "optimization": optimization_meta,
        "audit": audit,
        "output_root": str(output_root),
    }


def _load_selection(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != SELECTION_COLUMNS:
            raise FirebirdSelectionError(f"Unexpected selection columns in {path}")
        return list(reader)


def validate_firebird_workloads(
    root: Path, *, primary_count: int = 1000, optimization_count: int = 100
) -> dict[str, Any]:
    root = Path(root)
    primary = _load_selection(root / "primary_1k" / "selection.csv")
    optimization = _load_selection(root / "optimization_100" / "selection.csv")
    for label, rows, expected, selection_id in (
        ("primary", primary, primary_count, PRIMARY_SELECTION_ID),
        ("optimization", optimization, optimization_count, OPTIMIZATION_SELECTION_ID),
    ):
        if len(rows) != expected or len({row["ligand_id"] for row in rows}) != expected:
            raise FirebirdSelectionError(f"{label} selection count/identity mismatch")
        previous: tuple[str, str] | None = None
        for rank, row in enumerate(rows, start=1):
            if row["selection_id"] != selection_id or row["index_version"] != INDEX_VERSION:
                raise FirebirdSelectionError(f"{label} selection identity mismatch")
            if row["stereo_status"] not in ELIGIBLE_STEREO_STATUSES:
                raise FirebirdSelectionError(f"Ineligible stereo status in {label}")
            score = selection_score(selection_id, row["ligand_id"])
            if row["hash_score"] != score or int(row["selection_rank"]) != rank:
                raise FirebirdSelectionError(f"{label} hash/rank mismatch")
            key = (score, row["ligand_id"])
            if previous is not None and key < previous:
                raise FirebirdSelectionError(f"{label} selection is not hash-ranked")
            previous = key
    primary_by_id = {row["ligand_id"]: row for row in primary}
    for row in optimization:
        source = primary_by_id.get(row["ligand_id"])
        if source is None:
            raise FirebirdSelectionError("Optimization selection is not nested")
        if int(row["primary_selection_rank"]) != int(source["selection_rank"]):
            raise FirebirdSelectionError("Optimization primary rank mismatch")
        if row["primary_hash_score"] != source["hash_score"]:
            raise FirebirdSelectionError("Optimization primary score mismatch")
        for field in DATABASE_COLUMNS:
            if row[field] != source[field]:
                raise FirebirdSelectionError(
                    f"Optimization row changed authoritative field {field}"
                )
    return {
        "status": "passed",
        "primary_rows": len(primary),
        "optimization_rows": len(optimization),
        "optimization_nested": True,
        "primary_selection_sha256": file_sha256(
            str(root / "primary_1k" / "selection.csv")
        ),
        "optimization_selection_sha256": file_sha256(
            str(root / "optimization_100" / "selection.csv")
        ),
    }
