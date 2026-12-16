"""Load one molecule from the combined ChEMBL34 Qwen/LoQI index."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .canonical_generated_dataset import _decompress_zarr_chunk


@dataclass(frozen=True)
class ConformerSet:
    attempts: pa.Table
    coordinates: np.ndarray  # (saved conformers, atoms, 3), in attempts row order
    topology_path: Path
    topology_index: int  # zero-based SDF record, preserve hydrogens


def _read_span(path: Path, start: int, stop: int) -> np.ndarray:
    spec = json.loads((path / ".zarray").read_text())
    rows = spec["chunks"][0]
    if not 0 <= start < stop <= spec["shape"][0]:
        raise ValueError(f"Invalid coordinate range [{start}, {stop}) in {path}")
    result = np.empty((stop - start, 3), dtype="<f4")
    for index in range(start // rows, (stop - 1) // rows + 1):
        chunk = path / f"{index}.0"
        raw = _decompress_zarr_chunk(
            chunk.read_bytes(), spec["compressor"], rows * 3 * 4
        )
        offset = index * rows
        lo, hi = max(start, offset), min(stop, offset + rows)
        result[lo - start : hi - start] = np.frombuffer(raw, dtype="<f4").reshape(
            rows, 3
        )[lo - offset : hi - offset]
    return result


def _ligand_attempts(path: Path, ligand_id: str) -> pa.Table:
    # Qwen shards are unsorted. Scan just IDs before decoding the validation columns.
    with pq.ParquetFile(path) as file:
        groups = []
        for i in range(file.num_row_groups):
            if file.num_row_groups > 1:
                ids = file.read_row_group(i, columns=["ligand_id"])["ligand_id"]
                if pc.index(ids, ligand_id).as_py() == -1:
                    continue
            groups.append(i)
        rows = file.read_row_groups(groups)
    return rows.filter(pc.equal(rows["ligand_id"], ligand_id))


def load_conformers(
    root: Path, ligand_id: str, *, valid_only: bool = False
) -> dict[str, ConformerSet]:
    """Read both ensembles, preserving original attempt IDs even after filtering.

    The returned keys are 'qwen_1p7b_fsq_v22' and 'loqi'. Failed attempts are
    available in attempts/*.parquet but have no coordinates and are excluded here.
    """
    root = Path(root)
    if not (root / "COMPLETE").is_file():
        raise ValueError(f"Incomplete release: {root}")
    where = [("ligand_id", "=", ligand_id)]
    matches = pq.read_table(root / "molecules.parquet", filters=where).to_pylist()
    if not matches:
        raise KeyError(ligand_id)
    (molecule,) = matches
    keys = [molecule[f"{label}_shard_id"] for label in ("qwen", "loqi")]
    shards = pq.read_table(root / "shards.parquet", filters=[("shard_id", "in", keys)])
    sources = {s["shard_id"]: s for s in shards.to_pylist()}
    result = {}
    for label, key in zip(("qwen", "loqi"), keys):
        source = sources[key]
        attempts = _ligand_attempts(root / source["attempts_file"], ligand_id)
        if len(attempts) != molecule[f"{label}_attempts"]:
            raise ValueError(f"Unexpected attempt count for {ligand_id} in {key}")
        saved = attempts.filter(attempts["generation_succeeded"])
        atoms = molecule[f"{label}_coordinate_atoms"]
        if len(saved) != molecule[f"{label}_generated"]:
            raise ValueError(f"Unexpected conformer count for {ligand_id} in {key}")
        if len(saved):
            offsets = saved["coordinate_offset"].to_numpy()
            start = int(offsets[0])
            if not np.array_equal(offsets, start + atoms * np.arange(len(saved))):
                raise ValueError(f"Non-contiguous coordinates for {ligand_id} in {key}")
            coords = _read_span(
                Path(source["coordinates"]), start, start + atoms * len(saved)
            )
            coords = coords.reshape(len(saved), atoms, 3)
        else:
            coords = np.empty((0, atoms, 3), dtype=np.float32)
        if valid_only:
            coords = coords[saved["structural_valid"].to_numpy()]
            saved = saved.filter(saved["structural_valid"])
        result[source["generator"]] = ConformerSet(
            saved,
            coords,
            Path(source["topologies"]),
            molecule[f"{label}_topology_index"],
        )
    return result
