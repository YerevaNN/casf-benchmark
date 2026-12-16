"""Index Qwen v22 and both LoQI releases together without copying coordinates."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .generated_conformers import load_profile, profile_sha256
from .normalize_generated_dataset import sha256_file

QWEN = "qwen_1p7b_fsq_v22"
PROFILE = load_profile()
CHECKS = PROFILE["primary_composite"]
PROFILE_HASH = profile_sha256(PROFILE)
KEYS = ["ligand_id", "generator", "attempt_id", "seed"]
COORDS = ["coordinate_offset", "coordinate_count", "expected_atom_count"]
FLAGS = [
    "generation_succeeded",
    "structural_valid",
    "structural_validity_complete",
    "validator_error",
    *CHECKS,
]


def _inventory(release: Path, method: str):
    info = json.loads((release / "dataset.json").read_text())
    if (
        not (release / "COMPLETE").is_file()
        or info["state"] != "complete"
        or info["storage_format"] != "parquet_zarr_v1"
        or info["validation_profile_sha256"] != PROFILE_HASH
    ):
        raise ValueError(f"Incomplete or incompatible release: {release}")
    key = "source_manifest" if method == QWEN else "transfer_manifest"
    manifest = release / info[key]
    if sha256_file(manifest) != info[key + "_sha256"]:
        raise ValueError(f"Changed manifest: {manifest}")
    rows = pq.read_table(manifest).to_pylist()
    if len(rows) != info["source_shards"] or any(
        sum(row[k] for row in rows) != info[k]
        for k in ("attempts", "successes", "failures")
    ):
        raise ValueError(f"Inconsistent release totals: {release}")
    sidecars = {}
    if method != QWEN:
        for line in (release / "checksums.sha256").read_text().splitlines():
            if line.endswith("/conformers.parquet"):
                digest, name = line.split("  ", 1)
                sidecars[release / name] = digest
    for row in rows:
        if row["method"] != method or not re.fullmatch(
            r"shard_[a-zA-Z0-9_]+", row["shard_id"]
        ):
            raise ValueError(f"Unexpected method or shard in {manifest}")
        if method == QWEN:
            row["validation_path"] = str(release / row["validation_conformers"])
        else:
            row["source_path"] = row["ysu_path"]
            path = (
                Path(row["ysu_path"])
                / "validation"
                / (info["validation_profile"] + "-" + PROFILE_HASH)
                / "conformers.parquet"
            )
            row["validation_path"] = str(path)
            row["validation_conformers_sha256"] = sidecars[path]
    return rows


def _read_checked(path: Path, digest: str, columns: list[str]) -> pa.Table:
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError(f"Checksum mismatch for {path}")
    encoded = [
        c
        for c in (
            "ligand_id",
            "generator",
            "run_id",
            "shard_id",
            "validation_profile_sha256",
        )
        if c in columns
    ]
    return pq.ParquetFile(pa.BufferReader(payload), read_dictionary=encoded).read(
        columns=columns, use_threads=False
    )


def _merge_rows(attempts: pa.Table, validation: pa.Table, row: dict, atom_rows: int):
    """Verify positional alignment before combining two immutable shard tables."""
    for key in KEYS:
        a, b = attempts[key], validation[key]
        if a.null_count or not a.cast(b.type).equals(b):
            raise ValueError(f"Attempt/validation mismatch in {key}")
    for key, expected in [
        ("generator", row["method"]),
        ("run_id", row["run_id"]),
        ("shard_id", row["shard_id"]),
        ("validation_profile_sha256", PROFILE_HASH),
    ]:
        if pc.unique(validation[key]).to_pylist() != [expected]:
            raise ValueError(f"Wrong {key} on validation records")
    if len(attempts) != row["attempts"] or not len(attempts):
        raise ValueError("Attempt count mismatch")

    success = pc.equal(attempts["status"], "success")
    valid = validation["structural_valid"]
    if (
        success.null_count
        or valid.null_count
        or not success.equals(validation["generation_succeeded"])
        or pc.sum(success).as_py() != row["successes"]
        or pc.sum(pc.equal(attempts["status"], "failure")).as_py() != row["failures"]
    ):
        raise ValueError("Generation status mismatch")
    strict = success
    for check in CHECKS:
        strict = pc.and_(strict, pc.fill_null(validation[check], False))
    if not strict.equals(valid):
        raise ValueError("Stored validity disagrees with the 16 checks")

    # Each ligand occupies a contiguous span, with failures retaining their IDs.
    ids = pc.dictionary_encode(validation["ligand_id"]).combine_chunks()
    codes = ids.indices.to_numpy()
    starts = np.r_[0, np.flatnonzero(codes[1:] != codes[:-1]) + 1]
    sizes = np.diff(np.r_[starts, len(ids)])
    expected_ids = np.arange(len(ids)) - np.repeat(starts, sizes)
    if len(np.unique(codes[starts])) != len(starts) or not np.array_equal(
        validation["attempt_id"].to_numpy(), expected_ids
    ):
        raise ValueError("Repeated ligand or nonsequential attempt IDs")
    offsets = attempts["coordinate_offset"].cast(pa.int64())
    counts = attempts["coordinate_count"].cast(pa.int32())
    atoms = attempts["expected_atom_count"].cast(pa.int32())
    if (
        not offsets.is_valid().equals(success)
        or not counts.is_valid().equals(success)
        or atoms.null_count
        or not counts.filter(success).equals(atoms.filter(success))
    ):
        raise ValueError("Invalid coordinate counts or failure offsets")
    ends = np.cumsum(pc.fill_null(counts, 0).to_numpy(), dtype=np.int64)
    if ends[-1] != atom_rows or not np.array_equal(
        offsets.filter(success).to_numpy() + counts.filter(success).to_numpy(),
        ends[success.to_numpy()],
    ):
        raise ValueError("Coordinate spans do not cover the original Zarr array")

    table = validation.select(
        [
            "ligand_id",
            "generator",
            "attempt_id",
            "seed",
            "run_id",
            "shard_id",
            "total_atom_count",
            *FLAGS,
        ]
    )
    for name, column in zip(COORDS, (offsets, counts, atoms)):
        table = table.append_column(name, column)
    table = table.append_column(
        "failure_category", attempts["failure_category"].cast(pa.string())
    )
    summary = pa.table(
        {
            "ligand_id": ids.take(starts).cast(pa.string()),
            "shard_id": validation["shard_id"].take(starts).cast(pa.string()),
            "total_atom_count": validation["total_atom_count"].take(starts),
            "coordinate_atoms": atoms.take(starts),
            "attempts": sizes,
            "generated": np.add.reduceat(success.to_numpy(), starts),
            "valid": np.add.reduceat(valid.to_numpy(), starts),
        }
    )
    return table.replace_schema_metadata(), summary


def _index_shard(row: dict, destination: Path):
    source = Path(row["source_path"])
    sidecar = Path(row["validation_path"])
    checksums = source / "checksums.sha256"
    if (
        row["method"] == QWEN
        and sha256_file(checksums) != row["source_checksums_sha256"]
    ):
        raise ValueError(f"Source checksum inventory changed in {source}")
    hashes = {
        name: digest
        for digest, name in (
            line.split("  ", 1) for line in checksums.read_text().splitlines()
        )
    }
    coords = source / "coordinates.zarr"
    metadata = coords / ".zarray"
    if sha256_file(metadata) != hashes["coordinates.zarr/.zarray"]:
        raise ValueError(f"Zarr metadata mismatch in {source}")
    spec = json.loads(metadata.read_text())
    atom_rows, width = spec["shape"]
    if width != 3 or spec["dtype"] != "<f4" or spec["zarr_format"] != 2:
        raise ValueError(f"Unexpected coordinate layout in {source}")
    chunk = spec["chunks"][0]
    if not all(
        (coords / f"{i}.0").is_file() for i in range((atom_rows + chunk - 1) // chunk)
    ):
        raise ValueError(f"Missing coordinates in {source}")
    attempts = _read_checked(
        source / "attempts.parquet",
        hashes["attempts.parquet"],
        KEYS + COORDS + ["status", "failure_category"],
    )
    validation = _read_checked(
        sidecar,
        row["validation_conformers_sha256"],
        KEYS
        + [
            "run_id",
            "shard_id",
            "validation_profile_sha256",
            "total_atom_count",
            *FLAGS,
        ],
    )
    table, summary = _merge_rows(attempts, validation, row, atom_rows)
    sdf = source / "topologies.sdf"
    payload = sdf.read_bytes()
    if hashlib.sha256(payload).hexdigest() != hashes["topologies.sdf"]:
        raise ValueError(f"Topology checksum mismatch in {source}")
    ligand_ids = re.findall(
        rb">\s*<ligand_id>[^\n]*\n([^\r\n]+)", payload, re.IGNORECASE
    )
    if [value.decode() for value in ligand_ids] != summary["ligand_id"].to_pylist():
        raise ValueError(f"Topology order mismatch in {source}")
    summary = summary.append_column(
        "topology_index", pa.array(np.arange(len(summary), dtype=np.int32))
    )

    path = destination / "attempts" / (row["shard_id"] + ".parquet")
    pq.write_table(
        table,
        path,
        compression="zstd",
        compression_level=1,
        use_dictionary=[
            "ligand_id",
            "generator",
            "run_id",
            "shard_id",
            "attempt_id",
            "total_atom_count",
            "expected_atom_count",
            "coordinate_count",
            "failure_category",
            "validator_error",
        ],
        column_encoding={"coordinate_offset": "DELTA_BINARY_PACKED"},
        store_schema=False,
        row_group_size=131072,
    )
    if pq.ParquetFile(path).metadata.num_rows != row["attempts"]:
        raise ValueError(f"Output row count mismatch in {path}")
    return {
        "shard_id": row["shard_id"],
        "run_id": row["run_id"],
        "generator": row["method"],
        "attempts_file": str(path.relative_to(destination)),
        "sha256": sha256_file(path),
        "coordinates": str(coords),
        "topologies": str(sdf),
        "source_validation": str(sidecar),
        "source_attempts_sha256": hashes["attempts.parquet"],
        "source_validation_sha256": row["validation_conformers_sha256"],
        "molecules": len(summary),
        "attempts": len(table),
        "generated": row["successes"],
        "valid": pc.sum(summary["valid"]).as_py(),
    }, summary


def _check_summary(release: Path, parts: list[pa.Table]) -> pa.Table:
    """Reconcile the actual attempt rows per ligand with the published statistics."""
    path = release / "statistics" / (PROFILE["profile_name"] + "-" + PROFILE_HASH)
    hashes = {
        name: digest
        for digest, name in (
            line.split("  ", 1)
            for line in (path / "checksums.sha256").read_text().splitlines()
        )
    }
    columns = [
        "ligand_id",
        "total_atom_count",
        "attempts",
        "generation_succeeded",
        "structural_valid",
    ]
    reference = path / "molecule_summary.parquet"
    if sha256_file(reference) != hashes[reference.name]:
        raise ValueError(f"Changed molecule summary: {reference}")
    expected = pq.read_table(reference, columns=columns).sort_by("ligand_id")
    actual = pa.concat_tables(parts).sort_by("ligand_id")
    if pc.count_distinct(actual["ligand_id"]).as_py() != len(actual):
        raise ValueError(f"Repeated ligand in {release}")
    for name, field in zip(
        columns, ["ligand_id", "total_atom_count", "attempts", "generated", "valid"]
    ):
        if not actual[field].cast(expected[name].type).equals(expected[name]):
            raise ValueError(f"Source summary mismatch for {name} in {release}")
    return actual


def _pair(qwen: pa.Table, loqi: pa.Table) -> pa.Table:
    loqi = loqi.sort_by("ligand_id")
    if not qwen["ligand_id"].equals(loqi["ligand_id"]) or not qwen[
        "total_atom_count"
    ].equals(loqi["total_atom_count"]):
        raise ValueError("Qwen and LoQI populations differ")
    if not np.array_equal(
        qwen["attempts"].to_numpy(), 10 * loqi["attempts"].to_numpy()
    ):
        raise ValueError("LoQI budgets differ from one tenth of Qwen budgets")
    columns = {
        "ligand_id": qwen["ligand_id"],
        "total_atom_count": qwen["total_atom_count"],
    }
    for label, table in [("qwen", qwen), ("loqi", loqi)]:
        for field in [
            "shard_id",
            "topology_index",
            "coordinate_atoms",
            "attempts",
            "generated",
            "valid",
        ]:
            columns[f"{label}_{field}"] = table[field]
    return pa.table(columns)


def build(releases: list[Path], output: Path, workers: int):
    if output.exists() or any(output.is_relative_to(path) for path in releases):
        raise ValueError(f"Need a new output path outside the releases: {output}")
    stage = output.with_name(output.name + ".partial")
    inventories = [
        _inventory(path, method)
        for path, method in zip(releases, [QWEN, "loqi", "loqi"], strict=True)
    ]
    shard_ids = [row["shard_id"] for rows in inventories for row in rows]
    if len(set(shard_ids)) != len(shard_ids):
        raise ValueError("Overlapping source shard names")
    stage.mkdir()
    (stage / "attempts").mkdir()
    shards = []
    summaries = []
    for release, rows in zip(releases, inventories):
        parts = []
        print(f"Indexing {release.parent.name} ({len(rows)} shards)", flush=True)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for n, (record, summary) in enumerate(
                pool.map(lambda r: _index_shard(r, stage), rows), 1
            ):
                shards.append(record)
                parts.append(summary)
                if n % 100 == 0 or n == len(rows):
                    print(f"{n}/{len(rows)} shards", flush=True)
        summaries.append(_check_summary(release, parts))
        print(f"Reconciled {len(summaries[-1]):,} ligands", flush=True)
    molecules = _pair(summaries[0], pa.concat_tables(summaries[1:]))
    pq.write_table(
        molecules, stage / "molecules.parquet", compression="zstd", row_group_size=8192
    )
    pq.write_table(
        pa.Table.from_pylist(shards), stage / "shards.parquet", compression="zstd"
    )
    _publish(stage, output, releases, molecules, shards)


def _publish(stage, output, releases, molecules, shards):
    totals = {k: sum(s[k] for s in shards) for k in ("attempts", "generated", "valid")}
    covered = pc.or_(
        pc.greater(molecules["qwen_valid"], 0), pc.greater(molecules["loqi_valid"], 0)
    )
    info = {
        "state": "complete",
        "storage_format": "combined_parquet_index_external_zarr_v1",
        "published_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_releases": [str(r) for r in releases],
        "source_metadata_sha256": [sha256_file(r / "dataset.json") for r in releases],
        "key": ["ligand_id", "generator", "attempt_id"],
        "validation_profile_sha256": PROFILE_HASH,
        "checks": CHECKS,
        "molecules": len(molecules),
        "shards": len(shards),
        **totals,
        "failures": totals["attempts"] - totals["generated"],
        "molecules_with_valid_conformer": pc.sum(covered).as_py(),
        "by_generator": {
            method: {
                k: sum(s[k] for s in shards if s["generator"] == method) for k in totals
            }
            for method in [QWEN, "loqi"]
        },
    }
    (stage / "dataset.json").write_text(json.dumps(info, indent=2) + "\n")
    (stage / "README.md").write_text(
        "# ChEMBL34 combined Qwen v22 and LoQI index\n\n"
        "Keep the source releases and their coordinate stores in place. This index uses "
        "the original Zarr arrays and SDF topologies on YSU.\n\n"
        "Look up a ligand_id in molecules.parquet. Its qwen_shard_id and loqi_shard_id "
        "select the two files in attempts/<shard_id>.parquet. Filter both by ligand_id. "
        "The entire attempts directory is also one Parquet dataset. Each row retains its "
        "generator, run_id, zero-based attempt_id, seed and validation results. "
        "Use generation_succeeded for saved conformers or structural_valid for strict passes. "
        "Generation failures have no coordinates. Counts in molecules.parquet are per method.\n\n"
        "Join shard_id to shards.parquet for coordinates and topologies. Slice the indicated "
        "Zarr array from coordinate_offset for coordinate_count rows. Each row is one XYZ "
        "triple in angstroms. Use the generator-specific zero-based topology_index in the "
        "corresponding SDF with hydrogens preserved. The two atom orders can differ.\n"
    )
    hashes = {s["attempts_file"]: s["sha256"] for s in shards}
    for name in ["dataset.json", "README.md", "shards.parquet", "molecules.parquet"]:
        hashes[name] = sha256_file(stage / name)
    (stage / "checksums.sha256").write_text(
        "".join(f"{digest}  {name}\n" for name, digest in sorted(hashes.items()))
    )
    (stage / "COMPLETE").write_text("complete\n")
    if output.exists():
        raise FileExistsError(output)
    stage.rename(output)
    print(json.dumps(info, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen", required=True, type=Path)
    parser.add_argument("--loqi-lt128", required=True, type=Path)
    parser.add_argument("--loqi-ge128", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    releases = [
        args.qwen.resolve(),
        args.loqi_lt128.resolve(),
        args.loqi_ge128.resolve(),
    ]
    build(releases, args.output.resolve(), args.workers)


if __name__ == "__main__":
    main()
