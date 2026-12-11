"""Bounded, restartable conformer shards.

Two lossless layouts are supported:

- ``binary_v1``: a structured attempt table plus a zlib-compressed float32
  coordinate blob. This is the canonical pilot layout.
- ``columnar_npz_v1``: the same arrays in a compressed NumPy zip. Used for
  the storage comparison, not as a second source of truth.

A disk-backed attempt table and streaming zlib compressor keep production
memory bounded by one generation buffer. A shard is visible only after its
final metadata and checksums are written and the ``.partial`` directory is
atomically renamed. Completed shard directories are immutable.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import zlib
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

from casf_benchmark.pilot.schema import (
    ATTEMPT_DTYPE,
    MISSING_COORD_OFFSET,
    RAW_OUTPUT_STATEMENT,
    SCHEMA_VERSION,
    AttemptResult,
    AttemptStatus,
)

FORMAT_BINARY = "binary_v1"
FORMAT_NPZ = "columnar_npz_v1"
IO_CHUNK_BYTES = 8 * 1024 * 1024
RECORD_HASH_CHUNK = 65_536


class ShardError(RuntimeError):
    """The shard is incomplete, corrupt, or internally inconsistent."""


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_bytes(payload)
    os.replace(temporary, path)


def pack_results(results: list[AttemptResult]) -> tuple[np.ndarray, np.ndarray]:
    """Sort by target and attempt index and pack coordinates in that order."""
    ordered = sorted(results, key=lambda item: (item.spec.target_ordinal, item.spec.attempt_index))
    seen: set[tuple[int, int]] = set()
    records = np.zeros(len(ordered), dtype=ATTEMPT_DTYPE)
    blocks: list[np.ndarray] = []
    cursor = 0
    for index, result in enumerate(ordered):
        key = (result.spec.target_ordinal, result.spec.attempt_index)
        if key in seen:
            raise ShardError(f"Duplicate attempt {key}")
        seen.add(key)
        coords = result.coords
        if coords is None or int(result.status) != int(AttemptStatus.SUCCESS):
            offset = MISSING_COORD_OFFSET
            n_atoms = 0
        else:
            array = np.ascontiguousarray(coords, dtype=np.float32)
            if array.ndim != 2 or array.shape[1] != 3:
                raise ShardError(f"Refusing to store coordinate shape {array.shape}")
            offset = cursor
            n_atoms = int(array.shape[0])
            blocks.append(array)
            cursor += n_atoms
        records[index] = (
            result.spec.target_ordinal,
            result.spec.attempt_index,
            result.spec.seed,
            int(result.status),
            int(result.detail),
            n_atoms,
            offset,
            n_atoms,
        )
    coords_out = (
        np.concatenate(blocks, axis=0)
        if blocks
        else np.zeros((0, 3), dtype=np.float32)
    )
    return records, coords_out


class IncrementalShardWriter:
    """Append ordered, bounded result buffers into one atomic shard."""

    def __init__(
        self,
        destination: Path,
        *,
        expected_attempts: int,
        run_id: str,
        method: str,
        shard_id: str,
        targets: list[dict[str, object]],
        config: dict[str, Any] | None = None,
        compression_level: int = 1,
    ) -> None:
        self.destination = Path(destination)
        self.partial = self.destination.with_name(self.destination.name + ".partial")
        if expected_attempts < 0:
            raise ShardError("expected_attempts must be nonnegative")
        if self.destination.exists():
            raise ShardError(f"Refusing to overwrite completed shard {self.destination}")
        if self.partial.exists():
            raise ShardError(f"Partial shard already exists: {self.partial}")
        self.partial.mkdir(parents=True)
        self.expected_attempts = int(expected_attempts)
        self.run_id = run_id
        self.method = method
        self.shard_id = shard_id
        self.targets = targets
        self.config = config or {}
        self.compression_level = int(compression_level)
        self.records = np.lib.format.open_memmap(
            self.partial / "attempts.npy",
            mode="w+",
            dtype=ATTEMPT_DTYPE,
            shape=(self.expected_attempts,),
        )
        self.coord_handle = (self.partial / "coords.f32.zlib").open("wb")
        self.compressor = zlib.compressobj(level=self.compression_level)
        self.attempts_hash = hashlib.sha256()
        self.coords_hash = hashlib.sha256()
        self.stored_hash = hashlib.sha256()
        self.record_cursor = 0
        self.coord_cursor = 0
        self.n_success = 0
        self.previous_key: tuple[int, int] | None = None
        self.closed = False
        self.storage_write_seconds = 0.0
        self.compression_seconds = 0.0
        self.checksum_seconds = 0.0

    def _write_compressed(self, payload: bytes) -> None:
        if not payload:
            return
        started = time.perf_counter()
        self.stored_hash.update(payload)
        self.checksum_seconds += time.perf_counter() - started
        started = time.perf_counter()
        self.coord_handle.write(payload)
        self.storage_write_seconds += time.perf_counter() - started

    def append(self, results: Iterable[AttemptResult]) -> None:
        bounded = list(results)
        if not bounded:
            return
        if self.record_cursor + len(bounded) > self.expected_attempts:
            raise ShardError("More results were appended than the declared attempt count")
        chunk = np.zeros(len(bounded), dtype=ATTEMPT_DTYPE)
        for index, result in enumerate(bounded):
            key = (int(result.spec.target_ordinal), int(result.spec.attempt_index))
            if self.previous_key is not None and key <= self.previous_key:
                raise ShardError(f"Attempt order is not strictly increasing at {key}")
            self.previous_key = key
            coords = result.coords
            if coords is None or int(result.status) != int(AttemptStatus.SUCCESS):
                offset = MISSING_COORD_OFFSET
                n_atoms = 0
            else:
                array = np.ascontiguousarray(coords, dtype=np.float32)
                if array.ndim != 2 or array.shape[1] != 3:
                    raise ShardError(f"Refusing to store coordinate shape {array.shape}")
                offset = self.coord_cursor
                n_atoms = int(array.shape[0])
                raw = array.tobytes()
                started = time.perf_counter()
                self.coords_hash.update(raw)
                self.checksum_seconds += time.perf_counter() - started
                started = time.perf_counter()
                compressed = self.compressor.compress(raw)
                self.compression_seconds += time.perf_counter() - started
                self._write_compressed(compressed)
                self.coord_cursor += n_atoms
            chunk[index] = (
                key[0],
                key[1],
                result.spec.seed,
                int(result.status),
                int(result.detail),
                n_atoms,
                offset,
                n_atoms,
            )
            if int(result.status) == int(AttemptStatus.SUCCESS):
                self.n_success += 1
        raw_records = chunk.tobytes()
        started = time.perf_counter()
        self.attempts_hash.update(raw_records)
        self.checksum_seconds += time.perf_counter() - started
        started = time.perf_counter()
        stop = self.record_cursor + len(chunk)
        self.records[self.record_cursor : stop] = chunk
        self.record_cursor = stop
        self.storage_write_seconds += time.perf_counter() - started

    def finalize(
        self,
        *,
        timings: dict[str, Any] | None = None,
        sidecar_writer: Callable[[Path, dict[str, Any]], None] | None = None,
    ) -> Path:
        if self.closed:
            raise ShardError("Shard writer is already closed")
        if self.record_cursor != self.expected_attempts:
            raise ShardError(
                f"Shard has {self.record_cursor} results; expected {self.expected_attempts}"
            )
        started = time.perf_counter()
        tail = self.compressor.flush()
        self.compression_seconds += time.perf_counter() - started
        self._write_compressed(tail)
        started = time.perf_counter()
        self.coord_handle.flush()
        os.fsync(self.coord_handle.fileno())
        self.coord_handle.close()
        self.records.flush()
        attempt_fd = os.open(self.partial / "attempts.npy", os.O_RDONLY)
        try:
            os.fsync(attempt_fd)
        finally:
            os.close(attempt_fd)
        self.storage_write_seconds += time.perf_counter() - started
        del self.records
        final_timings = dict(timings or {})
        final_timings.update(
            {
                "storage_write_seconds": self.storage_write_seconds,
                "storage_compression_seconds": self.compression_seconds,
                "storage_checksum_seconds": self.checksum_seconds,
            }
        )
        meta = {
            "schema_version": SCHEMA_VERSION,
            "format": FORMAT_BINARY,
            "complete": True,
            "statement": RAW_OUTPUT_STATEMENT,
            "run_id": self.run_id,
            "method": self.method,
            "shard_id": self.shard_id,
            "n_attempts": self.record_cursor,
            "n_success": self.n_success,
            "n_failure": self.record_cursor - self.n_success,
            "n_coord_atoms": self.coord_cursor,
            "targets": self.targets,
            "attempts_sha256": self.attempts_hash.hexdigest(),
            "coords_uncompressed_sha256": self.coords_hash.hexdigest(),
            "coords_stored_sha256": self.stored_hash.hexdigest(),
            "uncompressed_coord_bytes": self.coord_cursor * 3 * np.dtype(np.float32).itemsize,
            "compression": {"algorithm": "zlib", "level": self.compression_level},
            "config": self.config,
            "timings": final_timings,
        }
        if sidecar_writer is not None:
            sidecar_writer(self.partial, meta)
        _atomic_write(
            self.partial / "shard.json",
            (json.dumps(meta, indent=2, sort_keys=True) + "\n").encode("utf-8"),
        )
        os.replace(self.partial, self.destination)
        self.closed = True
        return self.destination

    def close_incomplete(self) -> None:
        """Close handles after failure while retaining the isolated partial."""
        if self.closed:
            return
        try:
            self.coord_handle.close()
        finally:
            if hasattr(self, "records"):
                self.records.flush()
                del self.records
            self.closed = True


def write_binary_shard(
    destination: Path,
    results: list[AttemptResult],
    *,
    run_id: str,
    method: str,
    shard_id: str,
    targets: list[dict[str, object]],
    config: dict | None = None,
    timings: dict | None = None,
) -> Path:
    """Compatibility wrapper using the bounded production writer."""
    writer = IncrementalShardWriter(
        destination,
        expected_attempts=len(results),
        run_id=run_id,
        method=method,
        shard_id=shard_id,
        targets=targets,
        config=config,
    )
    try:
        writer.append(
            sorted(
                results,
                key=lambda item: (item.spec.target_ordinal, item.spec.attempt_index),
            )
        )
        return writer.finalize(timings=timings)
    except Exception:
        writer.close_incomplete()
        raise


def write_columnar_npz_arrays(
    destination: Path, records: np.ndarray, coords: np.ndarray
) -> Path:
    """Write the comparison-only columnar layout from canonical arrays."""
    destination = Path(destination)
    records = np.asarray(records)
    coords = np.ascontiguousarray(coords, dtype=np.float32)
    if records.dtype != ATTEMPT_DTYPE or records.ndim != 1:
        raise ShardError("Columnar attempt records do not match the canonical dtype")
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ShardError(f"Columnar coordinates have invalid shape {coords.shape}")
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    np.savez_compressed(
        temporary,
        target_ordinal=records["target_ordinal"],
        attempt_index=records["attempt_index"],
        seed=records["seed"],
        status=records["status"],
        detail=records["detail"],
        atom_count=records["atom_count"],
        coord_offset=records["coord_offset"],
        coord_atoms=records["coord_atoms"],
        coords=coords,
    )
    # np.savez_compressed appends .npz if the name does not end with .npz.
    produced = temporary if temporary.is_file() else Path(str(temporary) + ".npz")
    os.replace(produced, destination)
    return destination


def write_columnar_npz(destination: Path, results: list[AttemptResult]) -> Path:
    records, coords = pack_results(results)
    return write_columnar_npz_arrays(destination, records, coords)


def _load_meta(path: Path) -> dict[str, Any]:
    meta_path = path / "shard.json"
    if not meta_path.is_file():
        raise ShardError(f"Incomplete shard (no shard.json): {path}")
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ShardError(f"Unreadable shard metadata in {path}") from exc
    if not meta.get("complete"):
        raise ShardError(f"Incomplete shard: {path}")
    if meta.get("format") != FORMAT_BINARY or meta.get("schema_version") != SCHEMA_VERSION:
        raise ShardError(f"Unsupported shard schema in {path}")
    return meta


def _records_sha256(records: np.ndarray) -> str:
    digest = hashlib.sha256()
    for start in range(0, len(records), RECORD_HASH_CHUNK):
        digest.update(np.asarray(records[start : start + RECORD_HASH_CHUNK]).tobytes())
    return digest.hexdigest()


def _coordinate_checksums(path: Path) -> tuple[str, str, int]:
    stored_digest = hashlib.sha256()
    raw_digest = hashlib.sha256()
    raw_size = 0
    decompressor = zlib.decompressobj()
    try:
        with (path / "coords.f32.zlib").open("rb") as handle:
            while True:
                block = handle.read(IO_CHUNK_BYTES)
                if not block:
                    break
                stored_digest.update(block)
                raw = decompressor.decompress(block)
                raw_digest.update(raw)
                raw_size += len(raw)
        tail = decompressor.flush()
    except (OSError, zlib.error) as exc:
        raise ShardError(f"Coordinate payload checksum/decompression failure in {path}") from exc
    raw_digest.update(tail)
    raw_size += len(tail)
    if not decompressor.eof:
        raise ShardError(f"Truncated coordinate payload in {path}")
    return stored_digest.hexdigest(), raw_digest.hexdigest(), raw_size


def validate_binary_shard(path: Path) -> tuple[dict[str, Any], np.ndarray]:
    """Validate both payloads and all internal counts without loading coordinates."""
    path = Path(path)
    meta = _load_meta(path)
    try:
        records = np.load(path / "attempts.npy", mmap_mode="r", allow_pickle=False)
    except (OSError, ValueError) as exc:
        raise ShardError(f"Unreadable attempt table in {path}") from exc
    if records.dtype != ATTEMPT_DTYPE:
        raise ShardError(f"Attempt dtype mismatch in {path}")
    if records.ndim != 1 or len(records) != int(meta["n_attempts"]):
        raise ShardError(f"Attempt count mismatch in {path}")
    if _records_sha256(records) != meta["attempts_sha256"]:
        raise ShardError(f"Attempt table checksum mismatch in {path}")
    stored_sha, raw_sha, raw_size = _coordinate_checksums(path)
    if stored_sha != meta["coords_stored_sha256"]:
        raise ShardError(f"Compressed coordinate checksum mismatch in {path}")
    if raw_sha != meta["coords_uncompressed_sha256"]:
        raise ShardError(f"Coordinate checksum mismatch in {path}")
    expected_bytes = int(meta["n_coord_atoms"]) * 3 * np.dtype(np.float32).itemsize
    if raw_size != expected_bytes or raw_size != int(meta["uncompressed_coord_bytes"]):
        raise ShardError(f"Coordinate byte count mismatch in {path}")
    cursor = 0
    previous: tuple[int, int] | None = None
    n_success = 0
    for record in records:
        key = (int(record["target_ordinal"]), int(record["attempt_index"]))
        if previous is not None and key <= previous:
            raise ShardError(f"Duplicate or unordered attempt {key} in {path}")
        previous = key
        n_atoms = int(record["coord_atoms"])
        if int(record["atom_count"]) != n_atoms:
            raise ShardError(f"Stored atom count mismatch at {key} in {path}")
        offset = int(record["coord_offset"])
        if n_atoms:
            if offset != cursor:
                raise ShardError(f"Non-contiguous coordinate offset at {key} in {path}")
            cursor += n_atoms
        elif offset != int(MISSING_COORD_OFFSET):
            raise ShardError(f"Missing coordinates have a real offset at {key} in {path}")
        if int(record["status"]) == int(AttemptStatus.SUCCESS):
            if n_atoms <= 0:
                raise ShardError(f"Successful attempt has no coordinate slice at {key}")
            n_success += 1
        elif n_atoms or offset != int(MISSING_COORD_OFFSET):
            raise ShardError(f"Failed attempt owns a coordinate slice at {key}")
    if cursor != int(meta["n_coord_atoms"]):
        raise ShardError(f"Coordinate offsets do not cover the payload in {path}")
    if n_success != int(meta["n_success"]):
        raise ShardError(f"Success count mismatch in {path}")
    if int(meta["n_failure"]) != len(records) - n_success:
        raise ShardError(f"Failure count mismatch in {path}")
    return meta, records


def validate_completed_shard(
    path: Path,
    *,
    rows: list[dict[str, str]],
    method: str,
    ordinal_offset: int,
    method_counts: list[int],
    run_id: str | None = None,
) -> dict[str, Any]:
    """Reject a complete shard produced for a different workload budget."""
    meta, records = validate_binary_shard(path)
    if meta.get("method") != method:
        raise ShardError(f"Method mismatch in {path}: {meta.get('method')} != {method}")
    if run_id is not None and meta.get("run_id") != run_id:
        raise ShardError(f"Run id mismatch in {path}: {meta.get('run_id')} != {run_id}")
    targets = meta.get("targets")
    if not isinstance(targets, list) or len(targets) != len(rows):
        raise ShardError(f"Target count mismatch in {path}")
    expected: dict[int, int] = {}
    for index, (row, count) in enumerate(zip(rows, method_counts)):
        ordinal = ordinal_offset + index
        target = targets[index]
        if target.get("topology_id") != row["topology_id"]:
            raise ShardError(f"Topology mismatch at target {index} in {path}")
        if int(target.get("target_ordinal", ordinal)) != ordinal:
            raise ShardError(f"Target ordinal mismatch for {row['topology_id']} in {path}")
        if int(target.get("method_attempts", -1)) != count:
            raise ShardError(f"Declared method count mismatch for {row['topology_id']} in {path}")
        expected[ordinal] = count
    observed: dict[int, list[int]] = {ordinal: [] for ordinal in expected}
    for record in records:
        ordinal = int(record["target_ordinal"])
        if ordinal not in observed:
            raise ShardError(f"Unexpected target ordinal {ordinal} in {path}")
        observed[ordinal].append(int(record["attempt_index"]))
    for ordinal, count in expected.items():
        if observed[ordinal] != list(range(count)):
            raise ShardError(f"Missing or duplicate attempt indexes for ordinal {ordinal} in {path}")
    return meta


def read_binary_shard(path: Path) -> tuple[dict, np.ndarray, np.ndarray]:
    """Validate independently, then materialize coordinates for analysis."""
    path = Path(path)
    meta, records_mmap = validate_binary_shard(path)
    records = np.asarray(records_mmap).copy()
    try:
        raw = zlib.decompress((path / "coords.f32.zlib").read_bytes())
    except zlib.error as exc:
        raise ShardError(f"Coordinate payload checksum/decompression failure in {path}") from exc
    coords = np.frombuffer(raw, dtype=np.float32).reshape(-1, 3)
    return meta, records, coords


def coordinates_for_attempt(records: np.ndarray, coords: np.ndarray, row: int) -> np.ndarray | None:
    n_atoms = int(records["coord_atoms"][row])
    if n_atoms == 0:
        return None
    offset = int(records["coord_offset"][row])
    return coords[offset : offset + n_atoms]


def discard_partial(path: Path) -> bool:
    """Remove an incomplete ``.partial`` directory. Complete shards are kept."""
    path = Path(path)
    if not (path.name.endswith(".partial") and path.is_dir()):
        return False
    for child in path.iterdir():
        if child.is_file():
            child.unlink()
        elif child.is_dir():
            discard_partial(child)
    path.rmdir()
    return True


def completed_topology_ids(method_root: Path) -> set[str]:
    """Compatibility helper; production resume validates exact method counts."""
    found: set[str] = set()
    root = Path(method_root)
    if not root.is_dir():
        return found
    for shard_path in sorted(root.glob("shard_*")):
        if not (shard_path / "shard.json").is_file():
            continue
        meta, _records = validate_binary_shard(shard_path)
        for target in meta.get("targets", []):
            found.add(str(target["topology_id"]))
    return found


def shard_storage_report(path: Path) -> dict[str, float | int]:
    meta, _records = validate_binary_shard(path)
    n_success = max(int(meta["n_success"]), 1)
    n_attempts = max(int(meta["n_attempts"]), 1)
    path = Path(path)
    stored = sum(child.stat().st_size for child in path.iterdir() if child.is_file())
    compressed_bytes = (path / "coords.f32.zlib").stat().st_size
    return {
        "bytes_total": stored,
        "bytes_per_success": stored / n_success,
        "bytes_per_attempt": stored / n_attempts,
        "uncompressed_coord_bytes": int(meta["uncompressed_coord_bytes"]),
        "compressed_coord_bytes": compressed_bytes,
        "compression_ratio": int(meta["uncompressed_coord_bytes"]) / max(compressed_bytes, 1),
        "n_success": int(meta["n_success"]),
        "n_attempts": int(meta["n_attempts"]),
    }
