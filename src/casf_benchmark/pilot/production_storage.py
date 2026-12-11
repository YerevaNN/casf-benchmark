"""Parquet/Zarr production sidecars and completion audit for sealed shards."""

from __future__ import annotations

import hashlib
import json
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from casf_benchmark.pilot.identity import file_sha256
from casf_benchmark.pilot.schema import (
    ATTEMPT_DTYPE,
    MISSING_COORD_OFFSET,
    AttemptDetail,
    AttemptStatus,
)
from casf_benchmark.pilot.scheduler import WorkItem

PRODUCTION_STORAGE_VERSION = 1


class ProductionStorageError(RuntimeError):
    """A required production sidecar is incomplete or inconsistent."""


def _imports():
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
        import zarr
        from rdkit import Chem
    except ImportError as exc:
        raise ProductionStorageError(
            "Production storage requires pyarrow, zarr, and rdkit"
        ) from exc
    return pa, pq, zarr, Chem


def _read_coordinates(partial: Path) -> np.ndarray:
    try:
        raw = zlib.decompress((partial / "coords.f32.zlib").read_bytes())
    except (OSError, zlib.error) as exc:
        raise ProductionStorageError("Cannot decode the canonical coordinate payload") from exc
    return np.frombuffer(raw, dtype=np.float32).reshape(-1, 3)


def _expected_atoms(item: WorkItem) -> int:
    if item.method == "loqi":
        return int(item.row["total_atom_count"])
    return int(item.row.get("prompt_atom_count") or item.row["heavy_atom_count"])


def _write_topologies(path: Path, items: list[WorkItem], method: str, Chem: Any) -> None:
    writer = Chem.SDWriter(str(path))
    if writer is None:
        raise ProductionStorageError(f"Cannot create topology SDF {path}")
    try:
        seen: set[int] = set()
        for item in sorted(items, key=lambda value: value.target_ordinal):
            if item.target_ordinal in seen:
                continue
            seen.add(item.target_ordinal)
            smiles = item.row["generator_prompt_smiles"]
            molecule = Chem.MolFromSmiles(smiles)
            if molecule is None:
                raise ProductionStorageError(f"Cannot parse topology {item.topology_id}")
            if method == "loqi":
                molecule = Chem.AddHs(molecule)
                atom_order = "AddHs input order: heavy atoms then explicit hydrogens"
            else:
                atom_order = "MolFromSmiles input atom order"
            if molecule.GetNumAtoms() != _expected_atoms(item):
                raise ProductionStorageError(
                    f"Topology atom count mismatch for {item.topology_id}: "
                    f"{molecule.GetNumAtoms()} != {_expected_atoms(item)}"
                )
            molecule.SetProp("LIGAND_ID", item.topology_id)
            molecule.SetProp("CANONICAL_ISOMERIC_SMILES", smiles)
            molecule.SetProp("GENERATOR", method)
            molecule.SetProp("ATOM_ORDER", atom_order)
            molecule.SetIntProp("EXPECTED_ATOM_COUNT", _expected_atoms(item))
            writer.write(molecule)
    finally:
        writer.close()


def _write_checksums(root: Path) -> None:
    lines = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name in {"checksums.sha256", "shard.json"}:
            continue
        lines.append(f"{file_sha256(str(path))}  {path.relative_to(root).as_posix()}\n")
    (root / "checksums.sha256").write_text("".join(lines), encoding="utf-8")


def write_production_layout(
    partial: Path,
    meta: dict[str, Any],
    *,
    items: list[WorkItem],
) -> None:
    """Write the required logical shard layout before the atomic seal rename."""
    pa, pq, zarr, Chem = _imports()
    records = np.load(partial / "attempts.npy", mmap_mode="r", allow_pickle=False)
    if records.dtype != ATTEMPT_DTYPE or len(records) != int(meta["n_attempts"]):
        raise ProductionStorageError("Canonical attempts do not match shard metadata")
    coords = _read_coordinates(partial)
    item_by_ordinal: dict[int, WorkItem] = {}
    allowed: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for item in items:
        existing = item_by_ordinal.setdefault(item.target_ordinal, item)
        if existing.topology_id != item.topology_id:
            raise ProductionStorageError("Target ordinal maps to multiple ligand IDs")
        allowed[item.target_ordinal].append((item.attempt_start, item.attempt_stop))

    ligand_ids: list[str] = []
    generators: list[str] = []
    config_hashes: list[str] = []
    statuses: list[str] = []
    failure_categories: list[str | None] = []
    failure_details: list[str | None] = []
    coordinate_offsets: list[int | None] = []
    coordinate_counts: list[int | None] = []
    expected_counts: list[int] = []
    batch_groups: list[str] = []
    seen: set[tuple[str, str, int, str]] = set()
    for record in records:
        ordinal = int(record["target_ordinal"])
        attempt = int(record["attempt_index"])
        item = item_by_ordinal.get(ordinal)
        if item is None or not any(start <= attempt < stop for start, stop in allowed[ordinal]):
            raise ProductionStorageError(f"Attempt {ordinal}:{attempt} is outside claimed ranges")
        identity = (item.topology_id, item.method, attempt, item.config_hash)
        if identity in seen:
            raise ProductionStorageError(f"Duplicate terminal attempt {identity}")
        seen.add(identity)
        status = AttemptStatus(int(record["status"]))
        detail = AttemptDetail(int(record["detail"]))
        success = status is AttemptStatus.SUCCESS
        n_atoms = int(record["coord_atoms"])
        offset = int(record["coord_offset"])
        expected = _expected_atoms(item)
        if success:
            if n_atoms != expected or offset < 0 or offset + n_atoms > len(coords):
                raise ProductionStorageError(f"Invalid successful coordinate slice {identity}")
            if not np.isfinite(coords[offset : offset + n_atoms]).all():
                raise ProductionStorageError(f"Non-finite successful coordinate slice {identity}")
        elif n_atoms != 0 or offset != int(MISSING_COORD_OFFSET):
            raise ProductionStorageError(f"Failed attempt owns coordinates {identity}")
        ligand_ids.append(item.topology_id)
        generators.append(item.method)
        config_hashes.append(item.config_hash)
        statuses.append("success" if success else "failure")
        failure_categories.append(None if success else status.name)
        failure_details.append(None if success else detail.name)
        coordinate_offsets.append(offset if success else None)
        coordinate_counts.append(n_atoms if success else None)
        expected_counts.append(expected)
        batch_groups.append(item.batch_group)

    table = pa.table(
        {
            "ligand_id": pa.array(ligand_ids, type=pa.string()).dictionary_encode(),
            "generator": pa.array(generators, type=pa.string()).dictionary_encode(),
            "attempt_id": pa.array(records["attempt_index"], type=pa.uint16()),
            "seed": pa.array(records["seed"], type=pa.uint64()),
            "config_hash": pa.array(config_hashes, type=pa.string()).dictionary_encode(),
            "status": pa.array(statuses, type=pa.string()).dictionary_encode(),
            "failure_category": pa.array(failure_categories, type=pa.string()),
            "failure_detail": pa.array(failure_details, type=pa.string()),
            "expected_atom_count": pa.array(expected_counts, type=pa.uint16()),
            "coordinate_offset": pa.array(coordinate_offsets, type=pa.uint64()),
            "coordinate_count": pa.array(coordinate_counts, type=pa.uint16()),
            "target_ordinal": pa.array(records["target_ordinal"], type=pa.uint32()),
            "batch_group": pa.array(batch_groups, type=pa.string()).dictionary_encode(),
            "run_id": pa.array([meta["run_id"]] * len(records), type=pa.string()).dictionary_encode(),
            "shard_id": pa.array([meta["shard_id"]] * len(records), type=pa.string()).dictionary_encode(),
            "worker_id": pa.array(
                [str(meta.get("config", {}).get("worker_id", ""))] * len(records),
                type=pa.string(),
            ).dictionary_encode(),
            "shard_wall_seconds": pa.array(
                [float(meta.get("timings", {}).get("wall_seconds", 0.0))] * len(records),
                type=pa.float64(),
            ),
        }
    )
    pq.write_table(table, partial / "attempts.parquet", compression="zstd")
    failure_mask = pa.compute.equal(table["status"], "failure")
    pq.write_table(table.filter(failure_mask), partial / "failures.parquet", compression="zstd")

    ensembles = []
    for ordinal in sorted(item_by_ordinal):
        item = item_by_ordinal[ordinal]
        positions = np.flatnonzero(records["target_ordinal"] == ordinal)
        subset = records[positions]
        valid = subset["status"] == int(AttemptStatus.SUCCESS)
        offsets = subset["coord_offset"][valid]
        coordinate_start = int(offsets.min()) if len(offsets) else None
        ensembles.append(
            {
                "ligand_id": item.topology_id,
                "generator": item.method,
                "target_ordinal": ordinal,
                "attempt_start": int(subset["attempt_index"].min()),
                "attempt_stop": int(subset["attempt_index"].max()) + 1,
                "scheduled_attempts": len(subset),
                "valid_conformers": int(valid.sum()),
                "invalid_conformers": int(len(subset) - valid.sum()),
                "coordinate_start": coordinate_start,
                "coordinate_atom_rows": int(subset["coord_atoms"][valid].sum()),
                "expected_atom_count": _expected_atoms(item),
                "config_hash": item.config_hash,
                "batch_group": item.batch_group,
            }
        )
    pq.write_table(pa.Table.from_pylist(ensembles), partial / "ensembles.parquet", compression="zstd")

    zarr_path = partial / "coordinates.zarr"
    array = zarr.open_array(
        str(zarr_path),
        mode="w",
        shape=coords.shape,
        chunks=(max(1, min(len(coords), 65_536)), 3),
        dtype="float32",
        zarr_format=2,
    )
    if len(coords):
        array[:] = coords
    _write_topologies(partial / "topologies.sdf", items, meta["method"], Chem)
    (partial / "token_streams").mkdir(exist_ok=True)
    layout = {
        "format_version": PRODUCTION_STORAGE_VERSION,
        "authoritative_attempt_table": "attempts.parquet",
        "coordinate_store": "coordinates.zarr",
        "coordinates_dtype": "float32",
        "post_generation_processing": "none",
        "attempts": len(records),
        "successful_attempts": int(meta["n_success"]),
        "failed_attempts": int(meta["n_failure"]),
        "coordinate_atom_rows": len(coords),
    }
    (partial / "production_layout.json").write_text(
        json.dumps(layout, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _write_checksums(partial)


def validate_production_layout(path: Path) -> dict[str, Any]:
    """Validate a sealed shard's authoritative Parquet and Zarr surfaces."""
    pa, pq, zarr, _Chem = _imports()
    path = Path(path)
    required = (
        "attempts.parquet",
        "failures.parquet",
        "ensembles.parquet",
        "topologies.sdf",
        "coordinates.zarr",
        "production_layout.json",
        "checksums.sha256",
    )
    for name in required:
        if not (path / name).exists():
            raise ProductionStorageError(f"Required production payload is missing: {name}")
    for line in (path / "checksums.sha256").read_text().splitlines():
        digest, relative = line.split("  ", 1)
        payload = path / relative
        if not payload.is_file() or file_sha256(str(payload)) != digest:
            raise ProductionStorageError(f"Production checksum mismatch: {relative}")
    attempts = pq.read_table(path / "attempts.parquet")
    failures = pq.read_table(path / "failures.parquet")
    ensembles = pq.read_table(path / "ensembles.parquet")
    identities = set(
        zip(
            attempts["ligand_id"].to_pylist(),
            attempts["generator"].to_pylist(),
            attempts["attempt_id"].to_pylist(),
            attempts["config_hash"].to_pylist(),
        )
    )
    if len(identities) != attempts.num_rows:
        raise ProductionStorageError("Authoritative attempt table has duplicate identities")
    status = attempts["status"].to_pylist()
    offsets = attempts["coordinate_offset"].to_pylist()
    counts = attempts["coordinate_count"].to_pylist()
    expected = attempts["expected_atom_count"].to_pylist()
    coordinates = zarr.open_array(str(path / "coordinates.zarr"), mode="r")
    successful = 0
    for state, offset, count, atom_count in zip(status, offsets, counts, expected):
        if state == "success":
            successful += 1
            if count != atom_count or offset is None or offset + count > coordinates.shape[0]:
                raise ProductionStorageError("Successful attempt has an invalid coordinate slice")
            if not np.isfinite(coordinates[offset : offset + count]).all():
                raise ProductionStorageError("Successful attempt has non-finite coordinates")
        elif state == "failure":
            if offset is not None or count is not None:
                raise ProductionStorageError("Failed attempt has a coordinate slice")
        else:
            raise ProductionStorageError(f"Unknown terminal status {state!r}")
    if failures.num_rows != attempts.num_rows - successful:
        raise ProductionStorageError("Failure table count mismatch")
    if sum(ensembles["scheduled_attempts"].to_pylist()) != attempts.num_rows:
        raise ProductionStorageError("Ensemble attempt count mismatch")
    layout = json.loads((path / "production_layout.json").read_text())
    if int(layout["attempts"]) != attempts.num_rows:
        raise ProductionStorageError("Production layout attempt count mismatch")
    return {
        "status": "passed",
        "attempts": attempts.num_rows,
        "successes": successful,
        "failures": failures.num_rows,
        "ensembles": ensembles.num_rows,
        "coordinate_atom_rows": int(coordinates.shape[0]),
        "attempts_sha256": file_sha256(str(path / "attempts.parquet")),
    }
