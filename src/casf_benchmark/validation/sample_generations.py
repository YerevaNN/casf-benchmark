"""Export a portable, conformer-uniform sample of the validated Qwen/LoQI index."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import multiprocessing
import os
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .canonical_generated_dataset import _decompress_zarr_chunk
from .combine_generations import CHECKS, PROFILE_HASH, QWEN
from .normalize_generated_dataset import sha256_file

FIELDS = [
    "ligand_id",
    "generator",
    "attempt_id",
    "seed",
    "run_id",
    "shard_id",
    "total_atom_count",
    "coordinate_count",
    "structural_valid",
    *CHECKS,
]


def _allocate(sizes, n, rng):
    """Split a uniform draw without replacement among disjoint source shards."""
    if not 0 <= n <= sum(sizes):
        raise ValueError("Invalid sample size")
    if len(sizes) == 1:
        return [n]
    # Split near half the population. NumPy limits each hypergeometric
    # population parameter to <1 billion, smaller than the full Qwen pool.
    cut = int(np.searchsorted(np.cumsum(sizes), sum(sizes) / 2)) + 1
    cut = min(cut, len(sizes) - 1)
    left, right = sizes[:cut], sizes[cut:]
    k = int(rng.hypergeometric(sum(left), sum(right), n)) if n else 0
    return _allocate(left, k, rng) + _allocate(right, n - k, rng)


def _plan(root: Path, seed: int, parts: int):
    info = json.loads((root / "dataset.json").read_text())
    if (
        not (root / "COMPLETE").is_file()
        or info["state"] != "complete"
        or info["validation_profile_sha256"] != PROFILE_HASH
        or info["checks"] != CHECKS
    ):
        raise ValueError("Expected the complete combined structural validation release")
    hashes = {
        name: digest
        for digest, name in (
            line.split("  ", 1)
            for line in (root / "checksums.sha256").read_text().splitlines()
        )
    }
    for name in ("shards.parquet", "dataset.json"):
        if sha256_file(root / name) != hashes[name]:
            raise ValueError(f"Changed index: {name}")
    rows = pq.read_table(root / "shards.parquet").sort_by("shard_id").to_pylist()
    if len({r["shard_id"] for r in rows}) != len(rows) or len(rows) != info["shards"]:
        raise ValueError("Invalid shard inventory")
    plan = [[] for _ in range(parts)]
    totals = {}
    for method in (QWEN, "loqi"):
        pool = [r for r in rows if r["generator"] == method and r["valid"]]
        sizes = [r["valid"] for r in pool]
        if sum(sizes) != info["by_generator"][method]["valid"] or parts > len(pool):
            raise ValueError(f"Inconsistent population or too many parts for {method}")
        target = (sum(sizes) + 5) // 10
        totals[method] = target
        rng = np.random.default_rng([seed, int(method == "loqi")])
        for row, count in zip(pool, _allocate(sizes, target, rng), strict=True):
            row["take"] = count
            row["draw_seed"] = int(rng.bit_generator.random_raw())
        # Packing affects only the download layout, never which rows are sampled.
        loads = np.zeros(parts, dtype=np.int64)
        for row in sorted(pool, key=lambda r: -r["take"]):
            if row["take"]:
                index = int(loads.argmin())
                plan[index].append(row)
                loads[index] += row["take"]
        if loads.sum() != target or loads.min() == 0:
            raise ValueError(f"Could not distribute sample for {method}")
    return plan, totals


def _checked(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Checksum mismatch in {path}")
    return data


def _read_xyz(source, hashes, starts, counts):
    """Gather selected XYZ triples in source order, decoding one Zarr chunk at a time."""

    def read(name):
        return _checked(source / name, hashes["coordinates.zarr/" + name])

    spec = json.loads(read(".zarray"))
    rows, width = spec["shape"]
    chunk = spec["chunks"][0]
    if (
        spec["dtype"] != "<f4"
        or width != 3
        or spec["zarr_format"] != 2
        or spec["chunks"][1] != 3
        or spec["order"] != "C"
        or spec["filters"]
    ):
        raise ValueError(f"Unsupported coordinate layout in {source}")
    if (
        np.any(counts <= 0)
        or starts[0] < 0
        or starts[-1] + counts[-1] > rows
        or np.any(starts[:-1] + counts[:-1] > starts[1:])
    ):
        raise ValueError(f"Invalid coordinate offsets in {source}")
    offsets = np.r_[0, np.cumsum(counts)]
    indices = np.repeat(starts - offsets[:-1], counts)
    indices += np.arange(len(indices))
    xyz = np.empty((len(indices), 3), dtype="<f4")
    boundaries = np.searchsorted(indices, np.arange(0, rows + chunk, chunk))
    for i, (lo, hi) in enumerate(itertools.pairwise(boundaries)):
        if hi == lo:
            continue
        raw = _decompress_zarr_chunk(read(f"{i}.0"), spec["compressor"], chunk * 12)
        xyz[lo:hi] = np.frombuffer(raw, dtype="<f4").reshape(chunk, 3)[
            indices[lo:hi] - i * chunk
        ]
    if not np.isfinite(xyz).all():
        raise ValueError(f"Non-finite coordinates in {source}")
    triples = pa.FixedSizeListArray.from_arrays(pa.array(xyz.ravel()), 3)
    return pa.ListArray.from_arrays(pa.array(offsets, type=pa.int32()), triples)


def _mol_blocks(sdf: bytes, ligand_ids: pa.ChunkedArray):
    # Reuse the source atom ordering, including LoQI's explicit hydrogens.
    blocks = {}
    for record in sdf.split(b"$$$$\n"):
        if not record.strip():
            continue
        block, sep, tags = record.partition(b"M  END\n")
        match = re.search(rb">\s*<ligand_id>[^\n]*\n([^\r\n]+)", tags, re.IGNORECASE)
        if not sep or not match or match[1] in blocks:
            raise ValueError("Missing or duplicate SDF ligand identifier")
        blocks[match[1]] = block + sep
    ids = pc.dictionary_encode(ligand_ids).combine_chunks()
    dictionary = pa.array(
        [blocks[k.encode()] for k in ids.dictionary.to_pylist()], type=pa.string()
    )
    return pa.DictionaryArray.from_arrays(ids.indices, dictionary)


def _sample_shard(root, row):
    data = _checked(root / row["attempts_file"], row["sha256"])
    file = pq.ParquetFile(pa.BufferReader(data))
    valid = file.read(columns=["structural_valid"], use_threads=False)[
        "structural_valid"
    ]
    candidates = np.flatnonzero(valid.to_numpy())
    if valid.null_count or len(candidates) != row["valid"]:
        raise ValueError("Invalid source denominator")
    rng = np.random.default_rng(row["draw_seed"])
    picks = np.sort(rng.choice(candidates, size=row["take"], replace=False))
    return _export_rows(file, row, picks)


def _export_rows(file, row, picks):
    """Materialize selected source rows with the original validated coordinates."""
    extra = [
        "generation_succeeded",
        "structural_validity_complete",
        "coordinate_offset",
    ]
    table = file.read(columns=FIELDS + extra, use_threads=False).take(picks)
    for key in [
        "structural_valid",
        "generation_succeeded",
        "structural_validity_complete",
        *CHECKS,
    ]:
        if table[key].null_count or not pc.all(table[key]).as_py():
            raise ValueError(f"Sample contains a failed check: {key}")
    for key in ("generator", "run_id", "shard_id"):
        if pc.unique(table[key]).to_pylist() != [row[key]]:
            raise ValueError(f"Provenance mismatch: {key}")
    source = Path(row["coordinates"])
    hashes = {
        name: digest
        for digest, name in (
            line.split("  ", 1)
            for line in (source.parent / "checksums.sha256").read_text().splitlines()
        )
    }
    sdf = _checked(Path(row["topologies"]), hashes["topologies.sdf"])
    mols = _mol_blocks(sdf, table["ligand_id"])
    xyz = _read_xyz(
        source,
        hashes,
        table["coordinate_offset"].to_numpy(),
        table["coordinate_count"].to_numpy(),
    )
    return (
        table.select(FIELDS).append_column("mol_block", mols).append_column("xyz", xyz)
    )


def _xyz_hash(table):
    xyz = table["xyz"].chunk(0)
    if table["xyz"].num_chunks != 1 or not pc.list_value_length(xyz).equals(
        table["coordinate_count"].chunk(0)
    ):
        raise ValueError("Mismatched atom counts")
    return hashlib.sha256(xyz.values.values.to_numpy()).digest()


def _write_part(root, stage, part_id, rows):
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    name = f"part-{part_id:05d}"
    dest = stage / "conformers" / (name + ".parquet")
    receipt = stage / "receipts" / (name + ".json")
    totals = {
        g: sum(r["take"] for r in rows if r["generator"] == g) for g in (QWEN, "loqi")
    }
    if receipt.exists() and dest.exists():
        saved = json.loads(receipt.read_text())
        if saved["counts"] == totals and saved["sha256"] == sha256_file(dest):
            return saved
    tmp = dest.with_suffix(".tmp")
    hashes = []
    first = _sample_shard(root, rows[0])
    with pq.ParquetWriter(
        tmp,
        first.schema,
        compression="zstd",
        compression_level=1,
        use_dictionary=[
            "ligand_id",
            "generator",
            "run_id",
            "shard_id",
            "mol_block",
            "total_atom_count",
            "coordinate_count",
            "attempt_id",
        ],
        use_byte_stream_split=["xyz.list.element.list.element"],
        dictionary_pagesize_limit=96 * 1024**2,
    ) as writer:
        for i, row in enumerate(rows):
            table = first if i == 0 else _sample_shard(root, row)
            hashes.append(_xyz_hash(table))
            writer.write_table(table, row_group_size=len(table))
            del table
            first = None
    with pq.ParquetFile(tmp) as file:
        if file.num_row_groups != len(rows):
            raise ValueError(f"Unexpected row groups in {dest}")
        for i, row in enumerate(rows):
            table = file.read_row_group(i, use_threads=False)
            if (
                len(table) != row["take"]
                or _xyz_hash(table) != hashes[i]
                or pc.unique(table["generator"]).to_pylist() != [row["generator"]]
                or pc.unique(table["shard_id"]).to_pylist() != [row["shard_id"]]
                or any(col.null_count for col in table.columns)
                or not all(
                    pc.all(table[key]).as_py() for key in ["structural_valid", *CHECKS]
                )
            ):
                raise ValueError(f"Failed readback for {row['shard_id']}")
            del table
    result = {
        "file": str(dest.relative_to(stage)),
        "counts": totals,
        "sha256": sha256_file(tmp),
        "bytes": tmp.stat().st_size,
    }
    tmp.replace(dest)
    receipt.write_text(json.dumps(result))
    return result


def build(root, output, parts, seed, workers):
    if output.exists() or parts < 1 or workers < 1:
        raise ValueError("Need a new destination and positive parts and workers")
    plan, totals = _plan(root, seed, parts)
    print("Targets", totals, flush=True)
    stage = output.with_name(output.name + ".partial")
    stage.mkdir(exist_ok=True)
    sampling = {
        "source": root.name,
        "source_sha256": sha256_file(root / "dataset.json"),
        "seed": seed,
        "numpy": np.__version__,
        "pyarrow": pa.__version__,
        "parts": [
            [
                {
                    k: r[k]
                    for k in (
                        "shard_id",
                        "generator",
                        "sha256",
                        "valid",
                        "take",
                        "draw_seed",
                    )
                }
                for r in rows
            ]
            for rows in plan
        ],
    }
    path = stage / "plan.json"
    if path.exists():
        if json.loads(path.read_text()) != sampling:
            raise ValueError("Different sample already staged")
    else:
        path.write_text(json.dumps(sampling))
    (stage / "conformers").mkdir(exist_ok=True)
    (stage / "receipts").mkdir(exist_ok=True)
    done = []
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        futures = [
            pool.submit(_write_part, root, stage, i, rows)
            for i, rows in enumerate(plan)
        ]
        for future in as_completed(futures):
            result = future.result()
            done.append(result)
            print(f"{len(done)}/{parts}", result["file"], result["bytes"], flush=True)
    if any(sum(d["counts"][g] for d in done) != n for g, n in totals.items()):
        raise ValueError("Inconsistent sample size")
    info = {
        "state": "complete",
        "by_generator": totals,
        "conformers": sum(totals.values()),
        "validation_profile_sha256": PROFILE_HASH,
        "checks": CHECKS,
        "seed": seed,
        "files": sorted(done, key=lambda d: d["file"]),
    }
    (stage / "dataset.json").write_text(json.dumps(info, indent=2) + "\n")
    files = {r["file"]: r["sha256"] for r in done}
    for name in ["dataset.json", "plan.json"]:
        files[name] = sha256_file(stage / name)
    (stage / "checksums.sha256").write_text(
        "".join(f"{files[k]}  {k}\n" for k in sorted(files))
    )
    (stage / "COMPLETE").touch()
    os.rename(stage, output)
    print("Complete", output, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parts", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20261215)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    build(args.root, args.output, args.parts, args.seed, args.workers)
