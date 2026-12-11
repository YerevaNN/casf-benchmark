"""Reproducible canonical-zlib versus comparison-NPZ storage benchmark."""

from __future__ import annotations

import hashlib
import statistics
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np

from casf_benchmark.pilot.identity import file_sha256
from casf_benchmark.pilot.schema import ATTEMPT_DTYPE
from casf_benchmark.pilot.storage import (
    FORMAT_BINARY,
    FORMAT_NPZ,
    ShardError,
    read_binary_shard,
    validate_binary_shard,
    write_columnar_npz_arrays,
)

_COLUMNAR_FIELDS = (
    "target_ordinal",
    "attempt_index",
    "seed",
    "status",
    "detail",
    "atom_count",
    "coord_offset",
    "coord_atoms",
)


def _median(values: list[float]) -> float:
    return float(statistics.median(values))


def _hash_files(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as handle:
            while block := handle.read(8 * 1024 * 1024):
                digest.update(block)
    return digest.hexdigest()


def _read_columnar(path: Path) -> tuple[np.ndarray, np.ndarray]:
    try:
        with np.load(path, allow_pickle=False) as archive:
            missing = [name for name in (*_COLUMNAR_FIELDS, "coords") if name not in archive]
            if missing:
                raise ShardError(f"Columnar archive is missing arrays: {missing}")
            size = len(archive["attempt_index"])
            records = np.zeros(size, dtype=ATTEMPT_DTYPE)
            for name in _COLUMNAR_FIELDS:
                values = np.asarray(archive[name])
                if values.shape != (size,):
                    raise ShardError(
                        f"Columnar array {name!r} has invalid shape {values.shape}"
                    )
                records[name] = values
            coords = np.ascontiguousarray(archive["coords"], dtype=np.float32)
    except (OSError, ValueError) as exc:
        raise ShardError(f"Unreadable columnar archive {path}") from exc
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ShardError(f"Columnar coordinates have invalid shape {coords.shape}")
    return records, coords


def benchmark_storage_formats(
    shard: Path,
    alternative_output: Path,
    *,
    repetitions: int = 3,
) -> dict[str, Any]:
    """Benchmark identical arrays without changing the canonical shard.

    The NPZ candidate deliberately remains comparison-only: its writer requires
    all records and coordinates in host memory, unlike the incremental canonical
    writer.
    """
    if repetitions < 1:
        raise ValueError("Storage benchmark repetitions must be positive")
    shard = Path(shard).resolve()
    alternative_output = Path(alternative_output).resolve()
    meta, records_mmap = validate_binary_shard(shard)
    _read_meta, canonical_records, canonical_coords = read_binary_shard(shard)
    if not np.array_equal(canonical_records, np.asarray(records_mmap)):
        raise ShardError("Canonical reader changed the attempt table")

    attempts = len(canonical_records)
    if attempts < 1:
        raise ShardError("Storage benchmark requires at least one attempt")
    canonical_files = sorted(path for path in shard.iterdir() if path.is_file())
    canonical_bytes = sum(path.stat().st_size for path in canonical_files)
    compressed_path = shard / "coords.f32.zlib"
    compressed_bytes = compressed_path.stat().st_size
    raw_coord_bytes = canonical_coords.nbytes
    if raw_coord_bytes != int(meta["uncompressed_coord_bytes"]):
        raise ShardError("Canonical coordinate byte count changed during reading")
    logical_columnar_bytes = canonical_coords.nbytes + sum(
        canonical_records[name].nbytes for name in _COLUMNAR_FIELDS
    )

    canonical_read_seconds: list[float] = []
    canonical_decompression_seconds: list[float] = []
    canonical_checksum_seconds: list[float] = []
    alternative_write_seconds: list[float] = []
    alternative_read_seconds: list[float] = []
    alternative_checksum_seconds: list[float] = []
    compatibility = True
    alternative_output.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(repetitions):
        started = time.perf_counter()
        read_binary_shard(shard)
        canonical_read_seconds.append(time.perf_counter() - started)

        started = time.perf_counter()
        raw = zlib.decompress(compressed_path.read_bytes())
        canonical_decompression_seconds.append(time.perf_counter() - started)
        if raw != canonical_coords.tobytes():
            raise ShardError("Canonical decompression did not reproduce coordinates")

        started = time.perf_counter()
        _hash_files(canonical_files)
        canonical_checksum_seconds.append(time.perf_counter() - started)

        started = time.perf_counter()
        write_columnar_npz_arrays(
            alternative_output, canonical_records, canonical_coords
        )
        alternative_write_seconds.append(time.perf_counter() - started)

        started = time.perf_counter()
        file_sha256(str(alternative_output))
        alternative_checksum_seconds.append(time.perf_counter() - started)

        started = time.perf_counter()
        alternative_records, alternative_coords = _read_columnar(alternative_output)
        alternative_read_seconds.append(time.perf_counter() - started)
        compatibility = compatibility and np.array_equal(
            alternative_records, canonical_records
        ) and np.array_equal(alternative_coords, canonical_coords)
    if not compatibility:
        raise ShardError("Columnar reader did not reproduce canonical arrays exactly")

    canonical_original = meta.get("timings", {})
    canonical_compression_seconds = float(
        canonical_original.get("storage_compression_seconds", 0.0)
    )
    canonical_write_seconds = float(
        canonical_original.get("storage_write_seconds", 0.0)
    )
    canonical_original_checksum_seconds = float(
        canonical_original.get("storage_checksum_seconds", 0.0)
    )
    alternative_bytes = alternative_output.stat().st_size
    alternative_write = _median(alternative_write_seconds)
    canonical_decompression = _median(canonical_decompression_seconds)
    alternative_read = _median(alternative_read_seconds)
    return {
        "format_version": 1,
        "source_shard": str(shard),
        "source_shard_metadata_sha256": file_sha256(str(shard / "shard.json")),
        "attempts": attempts,
        "successes": int(meta["n_success"]),
        "measurement_repetitions": repetitions,
        "formats": {
            FORMAT_BINARY: {
                "canonical": True,
                "bounded_incremental_writer": True,
                "bytes_total": canonical_bytes,
                "bytes_per_attempt": canonical_bytes / attempts,
                "coordinate_compressed_bytes": compressed_bytes,
                "coordinate_uncompressed_bytes": raw_coord_bytes,
                "compression_ratio": raw_coord_bytes / max(compressed_bytes, 1),
                "original_write_seconds": canonical_write_seconds,
                "original_compression_seconds": canonical_compression_seconds,
                "original_checksum_seconds": canonical_original_checksum_seconds,
                "original_compression_bytes_per_second": (
                    raw_coord_bytes / canonical_compression_seconds
                    if canonical_compression_seconds > 0
                    else None
                ),
                "median_reader_seconds": _median(canonical_read_seconds),
                "median_decompression_seconds": canonical_decompression,
                "decompression_bytes_per_second": (
                    raw_coord_bytes / canonical_decompression
                    if canonical_decompression > 0
                    else None
                ),
                "median_rehash_seconds": _median(canonical_checksum_seconds),
                "reader_compatibility_validated": True,
            },
            FORMAT_NPZ: {
                "canonical": False,
                "bounded_incremental_writer": False,
                "path": str(alternative_output),
                "sha256": file_sha256(str(alternative_output)),
                "bytes_total": alternative_bytes,
                "bytes_per_attempt": alternative_bytes / attempts,
                "logical_uncompressed_bytes": logical_columnar_bytes,
                "median_compression_and_write_seconds": alternative_write,
                "compression_and_write_bytes_per_second": (
                    logical_columnar_bytes / alternative_write
                    if alternative_write > 0
                    else None
                ),
                "median_decompression_and_read_seconds": alternative_read,
                "decompression_and_read_bytes_per_second": (
                    logical_columnar_bytes / alternative_read
                    if alternative_read > 0
                    else None
                ),
                "median_checksum_seconds": _median(alternative_checksum_seconds),
                "reader_compatibility_validated": compatibility,
                "attempt_records_bitwise_equal": compatibility,
                "coordinates_bitwise_equal": compatibility,
            },
        },
        "selection": {
            "selected_format": FORMAT_BINARY,
            "reason": (
                "Retain the immutable incremental zlib level-1 format; the NPZ "
                "candidate bulk-materializes all shard arrays and is comparison-only."
            ),
        },
    }
