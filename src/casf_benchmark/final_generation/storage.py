"""Immutable production shards with dual-spool backpressure and exact recovery."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np


FORMAT_VERSION = 1


class StorageError(RuntimeError):
    """A shard, receipt, or disk-safety invariant was violated."""


class StorageBackpressure(StorageError):
    """No configured spool currently has enough safe writable space."""


def topology_molecule(ligand_id: str, smiles: str, expected_atoms: int):
    """Make a topology-only drawing and require an exact stereo/atom-order round trip."""
    from rdkit import Chem, rdBase
    from rdkit.Chem import rdCoordGen, rdDepictor

    Chem.SetUseLegacyStereoPerception(False)
    params = Chem.SmilesParserParams()
    params.removeHs = False
    original = Chem.MolFromSmiles(smiles, params)
    if original is None or original.GetNumAtoms() != expected_atoms:
        raise StorageError(f"Cannot preserve topology atom order for {ligand_id}")
    identity = Chem.MolToSmiles(original, canonical=False, isomericSmiles=True)
    # Unassigned stereo must stay unassigned: a 2D drawing must not introduce E/Z.
    for bond in original.GetBonds():
        if bond.GetBondType() == Chem.BondType.DOUBLE and bond.GetStereo() == Chem.BondStereo.STEREONONE:
            bond.SetStereo(Chem.BondStereo.STEREOANY)

    def matches(molecule):
        with rdBase.BlockLogs():
            recovered = Chem.MolFromMolBlock(Chem.MolToMolBlock(molecule), removeHs=False)
        return recovered is not None and Chem.MolToSmiles(recovered, canonical=False, isomericSmiles=True) == identity

    drawings = []
    for method in ("coordgen", "rdkit"):
        molecule = Chem.Mol(original)
        if method == "coordgen":
            rdCoordGen.AddCoords(molecule)
        else:
            rdDepictor.Compute2DCoords(molecule, useRingTemplates=True)
        if matches(molecule):
            return molecule
        drawings.append(molecule)
    # Rare macrocycles are drawn with one reversed double bond. Reflect a
    # reference neighbor in the topology-only drawing, accepting only an exact
    # round trip of ALL stereo. This never touches generated 3D coordinates.
    for molecule in drawings:
        for bond in molecule.GetBonds():
            if len(bond.GetStereoAtoms()) != 2 or bond.GetStereo() == Chem.BondStereo.STEREOANY:
                continue
            for neighbor in bond.GetStereoAtoms():
                candidate = Chem.Mol(molecule)
                conformer = candidate.GetConformer()
                begin = np.asarray(conformer.GetAtomPosition(bond.GetBeginAtomIdx()))
                end = np.asarray(conformer.GetAtomPosition(bond.GetEndAtomIdx()))
                point = np.asarray(conformer.GetAtomPosition(neighbor))
                axis = end - begin
                if np.dot(axis, axis) == 0:
                    continue
                projection = begin + np.dot(point - begin, axis) / np.dot(axis, axis) * axis
                conformer.SetAtomPosition(neighbor, tuple(2 * projection - point))
                if matches(candidate):
                    return candidate
    # Degenerate overlapping neighbors in dense cages can still defeat both
    # drawing engines. Tiny, deterministic 2D jitter removes those degeneracies;
    # the exact stereo round-trip remains the only acceptance criterion.
    seed = int.from_bytes(hashlib.sha256(ligand_id.encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    for molecule in drawings:
        positions = molecule.GetConformer().GetPositions()
        for _ in range(32):
            candidate = Chem.Mol(molecule)
            conformer = candidate.GetConformer()
            shift = rng.normal(0.0, 0.01, (len(positions), 2))
            for index, (x, y, _) in enumerate(positions):
                conformer.SetAtomPosition(index, (x + shift[index, 0], y + shift[index, 1], 0.0))
            if matches(candidate):
                return candidate
    raise StorageError(f"Topology SDF drawing loses input stereo for {ligand_id}")


def _topology_record(ligand_id: str, smiles: str, expected_atoms: int) -> str:
    from rdkit import Chem

    molecule = topology_molecule(ligand_id, smiles, expected_atoms)
    molecule.SetProp("LIGAND_ID", ligand_id)
    molecule.SetProp("CANONICAL_ISOMERIC_SMILES", smiles)
    molecule.SetProp("GENERATOR", "qwen_1p7b_fsq_v22")
    molecule.SetProp("ATOM_ORDER", "MolFromSmiles input atom order; removeHs=False")
    molecule.SetProp("COORDINATE_ROLE", "topology-only 2D depiction; generated 3D coordinates are in coordinates.zarr")
    return Chem.SDWriter.GetText(molecule)


@dataclass(frozen=True)
class SpoolPolicy:
    name: str
    path: Path
    minimum_free_bytes: int
    mount_point: Path | None = None

    def validate(self) -> None:
        if not self.name or self.minimum_free_bytes < 0:
            raise StorageError("Spool name and minimum free bytes must be valid")
        if not self.path.is_absolute():
            raise StorageError(f"Spool path must be absolute: {self.path}")
        if self.mount_point is not None:
            if not self.mount_point.is_absolute() or not os.path.ismount(self.mount_point):
                raise StorageError(f"Required spool mount is unavailable: {self.mount_point}")
            try:
                self.path.relative_to(self.mount_point)
            except ValueError as exc:
                raise StorageError(
                    f"Spool path {self.path} is outside required mount {self.mount_point}"
                ) from exc


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def tree_bytes(path: Path) -> int:
    return sum(child.stat().st_size for child in path.rglob("*") if child.is_file())


def select_spool(
    policies: Sequence[SpoolPolicy],
    *,
    reserve_bytes: int,
    free_bytes: dict[str, int] | None = None,
) -> SpoolPolicy:
    """Choose the first safe spool; policy order expresses preference."""
    if reserve_bytes < 0:
        raise StorageError("Reserved bytes cannot be negative")
    observations = []
    for policy in policies:
        policy.validate()
        policy.path.mkdir(parents=True, exist_ok=True)
        free = (
            int(free_bytes[policy.name])
            if free_bytes is not None and policy.name in free_bytes
            else int(shutil.disk_usage(policy.path).free)
        )
        observations.append((policy.name, free, policy.minimum_free_bytes + reserve_bytes))
        if free >= policy.minimum_free_bytes + reserve_bytes:
            return policy
    detail = ", ".join(f"{name}: free={free}, required={required}" for name, free, required in observations)
    raise StorageBackpressure(f"No safe output spool is available ({detail})")


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.name}.", suffix=".partial", delete=False
    ) as handle:
        handle.write((json.dumps(payload, indent=2, sort_keys=True) + "\n").encode())
        handle.flush()
        os.fsync(handle.fileno())
        temporary = Path(handle.name)
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_checksums(root: Path) -> None:
    lines = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name not in {"checksums.sha256", "shard.json"}:
            lines.append(f"{file_sha256(path)}  {path.relative_to(root).as_posix()}\n")
    payload = "".join(lines).encode()
    with (root / "checksums.sha256").open("wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def validate_checksums(root: Path) -> None:
    manifest = root / "checksums.sha256"
    if not manifest.is_file():
        raise StorageError(f"Missing checksum manifest in {root}")
    for line in manifest.read_text(encoding="utf-8").splitlines():
        try:
            expected, relative = line.split("  ", 1)
        except ValueError as exc:
            raise StorageError(f"Malformed checksum line in {manifest}") from exc
        path = root / relative
        if not path.is_file() or file_sha256(path) != expected:
            raise StorageError(f"Checksum mismatch for {path}")


def _write_zarr_v2(path: Path, coordinates: np.ndarray, chunk_rows: int = 65_536) -> None:
    """Write a dependency-free, uncompressed Zarr v2 float32 array."""
    values = np.ascontiguousarray(coordinates, dtype="<f4")
    if values.ndim != 2 or values.shape[1] != 3:
        raise StorageError(f"Coordinate array must have shape (atom_rows, 3), got {values.shape}")
    chunk_rows = max(1, min(chunk_rows, len(values)))
    path.mkdir()
    metadata = {
        "zarr_format": 2,
        "shape": list(values.shape),
        "chunks": [chunk_rows, 3],
        "dtype": "<f4",
        "compressor": None,
        "fill_value": None,
        "order": "C",
        "filters": None,
    }
    (path / ".zarray").write_text(json.dumps(metadata, separators=(",", ":")), encoding="utf-8")
    (path / ".zattrs").write_text(
        json.dumps({"coordinate_units": "angstrom", "offset_units": "atom_rows"}),
        encoding="utf-8",
    )
    for index, begin in enumerate(range(0, len(values), chunk_rows)):
        # Zarr v2 encodes the full chunk shape, including the out-of-array edge.
        block = np.zeros((chunk_rows, 3), dtype="<f4")
        rows = min(chunk_rows, len(values) - begin)
        block[:rows] = values[begin : begin + rows]
        (path / f"{index}.0").write_bytes(block.tobytes(order="C"))


def read_zarr_v2(path: Path) -> np.ndarray:
    metadata = json.loads((path / ".zarray").read_text(encoding="utf-8"))
    if metadata.get("zarr_format") != 2 or metadata.get("dtype") != "<f4":
        raise StorageError(f"Unsupported coordinate store metadata in {path}")
    shape = tuple(int(value) for value in metadata["shape"])
    chunks = tuple(int(value) for value in metadata["chunks"])
    if len(shape) != 2 or shape[1] != 3 or chunks[1] != 3 or metadata.get("compressor") is not None:
        raise StorageError(f"Unexpected coordinate store layout in {path}")
    result = np.empty(shape, dtype=np.float32)
    for index, begin in enumerate(range(0, shape[0], chunks[0])):
        raw = (path / f"{index}.0").read_bytes()
        rows = min(chunks[0], shape[0] - begin)
        expected = chunks[0] * 3 * np.dtype("<f4").itemsize
        if len(raw) != expected:
            raise StorageError(f"Truncated coordinate chunk {index} in {path}")
        result[begin : begin + rows] = np.frombuffer(raw, dtype="<f4").reshape(chunks[0], 3)[:rows]
    return result


def validate_zarr_v2(path: Path) -> int:
    """Validate coordinate chunks without allocating the complete shard."""
    metadata = json.loads((path / ".zarray").read_text(encoding="utf-8"))
    shape = tuple(int(value) for value in metadata.get("shape", ()))
    chunks = tuple(int(value) for value in metadata.get("chunks", ()))
    if (
        metadata.get("zarr_format") != 2
        or metadata.get("dtype") != "<f4"
        or metadata.get("compressor") is not None
        or len(shape) != 2
        or shape[1] != 3
        or len(chunks) != 2
        or chunks[1] != 3
    ):
        raise StorageError(f"Unexpected coordinate store layout in {path}")
    expected_chunks = math.ceil(shape[0] / chunks[0]) if shape[0] else 0
    observed = {child.name for child in path.glob("*.0")}
    if observed != {f"{index}.0" for index in range(expected_chunks)}:
        raise StorageError(f"Coordinate chunk inventory mismatch in {path}")
    for index, begin in enumerate(range(0, shape[0], chunks[0])):
        raw = (path / f"{index}.0").read_bytes()
        if len(raw) != chunks[0] * 3 * np.dtype("<f4").itemsize:
            raise StorageError(f"Truncated coordinate chunk {index} in {path}")
        if not np.isfinite(np.frombuffer(raw, dtype="<f4")).all():
            raise StorageError(f"Non-finite coordinate chunk {index} in {path}")
    return shape[0]


def _token_audit_selected(ligand_id: str, attempt_id: int, modulus: int) -> bool:
    if modulus < 1:
        return False
    digest = hashlib.sha256(f"{ligand_id}:{attempt_id}".encode()).digest()
    return int.from_bytes(digest[:8], "little") % modulus == 0


class ShardWriter:
    """Accumulate complete ligands and atomically seal compact hybrid shards."""

    def __init__(
        self,
        *,
        run_id: str,
        job_id: int,
        worker_rank: int,
        spool_policies: Sequence[SpoolPolicy],
        target_shard_bytes: int,
        maximum_shard_bytes: int,
        concurrent_writer_reserve: int,
        seed_base: int,
        token_audit_modulus: int = 10_000,
    ) -> None:
        if not run_id or job_id < 0 or worker_rank < 0:
            raise StorageError("Run, job, and worker identities must be valid")
        if not 0 < target_shard_bytes <= maximum_shard_bytes:
            raise StorageError("Shard bounds must satisfy 0 < target <= maximum")
        if concurrent_writer_reserve < maximum_shard_bytes:
            raise StorageError("Concurrent reserve must cover at least one maximum shard")
        self.run_id = run_id
        self.job_id = job_id
        self.worker_rank = worker_rank
        self.policies = tuple(spool_policies)
        self.target = target_shard_bytes
        self.maximum = maximum_shard_bytes
        self.reserve = concurrent_writer_reserve
        self.seed_base = seed_base
        self.token_audit_modulus = token_audit_modulus
        self.sequence = self._next_sequence()
        self._reset()

    def _run_root(self, policy: SpoolPolicy) -> Path:
        return policy.path / self.run_id / "generated_dataset"

    def _next_sequence(self) -> int:
        prefix = f"shard_j{self.job_id:04d}_r{self.worker_rank:02d}_"
        pattern = re.compile(rf"^\.?{re.escape(prefix)}(\d+)(?:\.partial)?(?:\.reclaiming)?$")
        values = []
        for policy in self.policies:
            dataset = self._run_root(policy)
            shards = dataset / "shards"
            if shards.is_dir():
                for path in shards.iterdir():
                    match = pattern.match(path.name)
                    if match:
                        values.append(int(match.group(1)))
            for evidence_root in (dataset / "offload_receipts", dataset / "reclaimed"):
                if not evidence_root.is_dir():
                    continue
                for path in evidence_root.glob(prefix + "*.json"):
                    match = re.match(rf"^{re.escape(prefix)}(\d+)\.json$", path.name)
                    if match:
                        values.append(int(match.group(1)))
        return max(values, default=-1) + 1

    def _reset(self) -> None:
        self.attempt_rows: list[dict[str, Any]] = []
        self.ensemble_rows: list[dict[str, Any]] = []
        self.topologies: list[str] = []
        self.coordinate_blocks: list[np.ndarray] = []
        self.coordinate_rows = 0
        self.token_rows: list[dict[str, Any]] = []
        self.token_values: list[int] = []
        self.token_offsets = [0]
        self.estimated_bytes = 0

    @property
    def empty(self) -> bool:
        return not self.ensemble_rows

    def add_ligand(
        self,
        *,
        ligand_id: str,
        smiles: str,
        strict_rotatable_bonds: int,
        token_ids: Sequence[Sequence[int]],
        statuses: Sequence[str],
        coordinates: np.ndarray,
        metrics: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        attempts = len(token_ids)
        xyz = np.asarray(coordinates, dtype=np.float32)
        if attempts < 1 or len(statuses) != attempts or xyz.ndim != 3 or xyz.shape[0] != attempts or xyz.shape[2] != 3:
            raise StorageError(f"Incomplete outputs for {ligand_id}")
        atom_count = int(xyz.shape[1])
        topology_record = _topology_record(ligand_id, smiles, atom_count)
        captured_token_bytes = sum(
            len(ids) * 4
            for attempt_id, (ids, status) in enumerate(zip(token_ids, statuses))
            if status != "ok"
            or not np.isfinite(xyz[attempt_id]).all()
            or _token_audit_selected(ligand_id, attempt_id, self.token_audit_modulus)
        )
        successful_coordinates = sum(
            int(status == "ok" and np.isfinite(xyz[attempt_id]).all())
            for attempt_id, status in enumerate(statuses)
        )
        estimated = int(
            attempts * 96 + captured_token_bytes + successful_coordinates * atom_count * 12
            + len(topology_record.encode("utf-8"))
        )
        sealed = []
        if not self.empty and self.estimated_bytes + estimated > self.target:
            sealed.append(self.seal())
        if estimated > self.maximum:
            raise StorageError(f"One ligand exceeds maximum shard size: {ligand_id}")

        coordinate_start = self.coordinate_rows
        successes = 0
        failures = 0
        for attempt_id, (ids, status) in enumerate(zip(token_ids, statuses)):
            success = status == "ok" and np.isfinite(xyz[attempt_id]).all()
            if success:
                offset = self.coordinate_rows
                self.coordinate_blocks.append(np.ascontiguousarray(xyz[attempt_id]))
                self.coordinate_rows += atom_count
                successes += 1
                state = "success"
                failure_category = None
            else:
                offset = None
                failures += 1
                state = "failure"
                failure_category = status if status != "ok" else "nonfinite"
            self.attempt_rows.append(
                {
                    "ligand_id": ligand_id,
                    "generator": "qwen_1p7b_fsq_v22",
                    "attempt_id": attempt_id,
                    "seed": _attempt_seed(self.seed_base, ligand_id, attempt_id),
                    "status": state,
                    "failure_category": failure_category,
                    "expected_atom_count": atom_count,
                    "coordinate_offset": offset,
                    "coordinate_count": atom_count if success else None,
                    "strict_rotatable_bonds": strict_rotatable_bonds,
                    "generation_budget": attempts,
                    "job_id": self.job_id,
                    "worker_rank": self.worker_rank,
                }
            )
            if not success or _token_audit_selected(ligand_id, attempt_id, self.token_audit_modulus):
                self.token_values.extend(int(value) for value in ids)
                self.token_offsets.append(len(self.token_values))
                self.token_rows.append(
                    {
                        "ligand_id": ligand_id,
                        "attempt_id": attempt_id,
                        "reason": "failure" if not success else "deterministic_audit",
                    }
                )
        self.ensemble_rows.append(
            {
                "ligand_id": ligand_id,
                "generator": "qwen_1p7b_fsq_v22",
                "scheduled_attempts": attempts,
                "valid_conformers": successes,
                "invalid_conformers": failures,
                "coordinate_start": coordinate_start if successes else None,
                "coordinate_atom_rows": successes * atom_count,
                "expected_atom_count": atom_count,
                "strict_rotatable_bonds": strict_rotatable_bonds,
                "generation_budget": attempts,
                "job_id": self.job_id,
                "worker_rank": self.worker_rank,
                "generation_group_seconds": float((metrics or {}).get("generation_group_seconds", 0.0)),
                "decode_seconds": float((metrics or {}).get("decode_seconds", 0.0)),
            }
        )
        self.topologies.append(topology_record)
        self.estimated_bytes += estimated
        return sealed

    def seal(self) -> dict[str, Any]:
        if self.empty:
            raise StorageError("Cannot seal an empty shard")
        policy = select_spool(self.policies, reserve_bytes=self.reserve)
        shard_id = f"shard_j{self.job_id:04d}_r{self.worker_rank:02d}_{self.sequence:05d}"
        shards = self._run_root(policy) / "shards"
        shards.mkdir(parents=True, exist_ok=True)
        final = shards / shard_id
        partial = shards / f".{shard_id}.partial"
        if final.exists() or partial.exists():
            raise StorageError(f"Refusing to overwrite shard path {final}")
        partial.mkdir()
        began = time.time()
        try:
            self._write_payload(partial)
            _write_checksums(partial)
            metadata = {
                "format_version": FORMAT_VERSION,
                "state": "sealed",
                "run_id": self.run_id,
                "shard_id": shard_id,
                "job_id": self.job_id,
                "worker_rank": self.worker_rank,
                "spool": policy.name,
                "ligand_ids": [row["ligand_id"] for row in self.ensemble_rows],
                "ligands": len(self.ensemble_rows),
                "attempts": len(self.attempt_rows),
                "successes": sum(row["status"] == "success" for row in self.attempt_rows),
                "failures": sum(row["status"] == "failure" for row in self.attempt_rows),
                "coordinate_atom_rows": self.coordinate_rows,
                "selective_token_streams": len(self.token_rows),
                "estimated_unsealed_bytes": self.estimated_bytes,
                "sealed_at_unix": time.time(),
                "seal_seconds": time.time() - began,
            }
            _atomic_json(partial / "shard.json", metadata)
            actual_bytes = tree_bytes(partial)
            if actual_bytes > self.maximum:
                raise StorageError(f"Shard exceeds actual on-disk maximum: {actual_bytes} > {self.maximum}")
            validate_shard(partial)
            os.replace(partial, final)
            receipt = dict(metadata)
            receipt.update(
                {
                    "path": str(final),
                    "tree_bytes": actual_bytes,
                    "shard_json_sha256": file_sha256(final / "shard.json"),
                    "checksums_sha256": file_sha256(final / "checksums.sha256"),
                }
            )
        except BaseException:
            # Keep the partial intact for postmortem; it is never counted complete.
            raise
        self.sequence += 1
        self._reset()
        return receipt

    def close(self) -> list[dict[str, Any]]:
        return [] if self.empty else [self.seal()]

    def _write_payload(self, root: Path) -> None:
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise StorageError("Production storage requires pyarrow and rdkit") from exc
        # Inference makes all-success failure categories (and all-failure offsets)
        # Arrow null columns, which cannot be combined with other shards later.
        attempt_schema = pa.schema([
            ("ligand_id", pa.string()), ("generator", pa.string()),
            ("attempt_id", pa.uint16()), ("seed", pa.int64()),
            ("status", pa.string()), ("failure_category", pa.string()),
            ("expected_atom_count", pa.int32()), ("coordinate_offset", pa.int64()),
            ("coordinate_count", pa.int32()), ("strict_rotatable_bonds", pa.int32()),
            ("generation_budget", pa.int32()), ("job_id", pa.int32()), ("worker_rank", pa.int16()),
        ])
        ensemble_schema = pa.schema([
            ("ligand_id", pa.string()), ("generator", pa.string()),
            ("scheduled_attempts", pa.int32()), ("valid_conformers", pa.int32()),
            ("invalid_conformers", pa.int32()), ("coordinate_start", pa.int64()),
            ("coordinate_atom_rows", pa.int64()), ("expected_atom_count", pa.int32()),
            ("strict_rotatable_bonds", pa.int32()), ("generation_budget", pa.int32()),
            ("job_id", pa.int32()), ("worker_rank", pa.int16()),
            ("generation_group_seconds", pa.float64()), ("decode_seconds", pa.float64()),
        ])
        attempts = pa.Table.from_pylist(self.attempt_rows, schema=attempt_schema)
        pq.write_table(attempts, root / "attempts.parquet", compression="zstd")
        failures = [row for row in self.attempt_rows if row["status"] == "failure"]
        pq.write_table(pa.Table.from_pylist(failures, schema=attempts.schema), root / "failures.parquet", compression="zstd")
        pq.write_table(pa.Table.from_pylist(self.ensemble_rows, schema=ensemble_schema), root / "ensembles.parquet", compression="zstd")
        coordinates = (
            np.concatenate(self.coordinate_blocks, axis=0)
            if self.coordinate_blocks
            else np.empty((0, 3), dtype=np.float32)
        )
        _write_zarr_v2(root / "coordinates.zarr", coordinates)
        with (root / "topologies.sdf").open("w", encoding="utf-8") as handle:
            handle.writelines(self.topologies)
        tokens = root / "token_streams"
        tokens.mkdir()
        np.savez(
            tokens / "token_ids.npz",
            ids=np.asarray(self.token_values, dtype=np.int32),
            offsets=np.asarray(self.token_offsets, dtype=np.int64),
        )
        token_schema = pa.schema(
            [
                ("ligand_id", pa.string()),
                ("attempt_id", pa.uint16()),
                ("reason", pa.string()),
            ]
        )
        pq.write_table(
            pa.Table.from_pylist(self.token_rows, schema=token_schema),
            tokens / "index.parquet",
            compression="zstd",
        )
        _atomic_json(
            root / "production_layout.json",
            {
                "format_version": FORMAT_VERSION,
                "authoritative_attempt_table": "attempts.parquet",
                "coordinate_store": "coordinates.zarr",
                "coordinates_dtype": "float32",
                "coordinate_units": "angstrom",
                "post_generation_processing": "none",
                "successful_tokens": (
                    "all" if self.token_audit_modulus == 1
                    else f"deterministic 1-in-{self.token_audit_modulus} audit sample"
                    if self.token_audit_modulus > 1 else "none"
                ),
                "token_audit_modulus": self.token_audit_modulus,
                "failed_tokens": "all",
            },
        )


def _attempt_seed(base: int, topology_id: str, index: int) -> int:
    key = f"{base}:{topology_id}:{index}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "little") & 0x7FFFFFFF


def validate_shard(path: Path) -> dict[str, Any]:
    path = Path(path)
    required = (
        "attempts.parquet",
        "failures.parquet",
        "ensembles.parquet",
        "topologies.sdf",
        "coordinates.zarr",
        "token_streams",
        "production_layout.json",
        "checksums.sha256",
        "shard.json",
    )
    for name in required:
        if not (path / name).exists():
            raise StorageError(f"Shard payload is missing {name}: {path}")
    validate_checksums(path)
    metadata = json.loads((path / "shard.json").read_text(encoding="utf-8"))
    if metadata.get("state") != "sealed" or int(metadata.get("format_version", 0)) != FORMAT_VERSION:
        raise StorageError(f"Invalid shard state in {path}")
    coordinate_rows = validate_zarr_v2(path / "coordinates.zarr")
    if coordinate_rows != int(metadata["coordinate_atom_rows"]):
        raise StorageError(f"Invalid coordinate payload in {path}")
    if int(metadata["successes"]) + int(metadata["failures"]) != int(metadata["attempts"]):
        raise StorageError(f"Attempt totals disagree in {path}")
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise StorageError("Shard validation requires pyarrow") from exc
    attempt_rows = pq.ParquetFile(path / "attempts.parquet").metadata.num_rows
    failure_rows = pq.ParquetFile(path / "failures.parquet").metadata.num_rows
    ensemble_rows = pq.ParquetFile(path / "ensembles.parquet").metadata.num_rows
    token_rows = pq.ParquetFile(path / "token_streams" / "index.parquet").metadata.num_rows
    if (
        attempt_rows != int(metadata["attempts"])
        or failure_rows != int(metadata["failures"])
        or ensemble_rows != int(metadata["ligands"])
        or token_rows != int(metadata["selective_token_streams"])
    ):
        raise StorageError(f"Parquet row counts disagree in {path}")
    with np.load(path / "token_streams" / "token_ids.npz", allow_pickle=False) as tokens:
        offsets = tokens["offsets"]
        values = tokens["ids"]
        if len(offsets) != token_rows + 1 or offsets[0] != 0 or offsets[-1] != len(values):
            raise StorageError(f"Selective token offsets disagree in {path}")
    return metadata


def completed_ligands(
    policies: Sequence[SpoolPolicy], *, run_id: str, job_id: int, worker_rank: int
) -> set[str]:
    """Recover completed identities from local shards and verified offload receipts."""
    completed: dict[str, str] = {}
    prefix = f"shard_j{job_id:04d}_r{worker_rank:02d}_"
    for policy in policies:
        root = policy.path / run_id / "generated_dataset"
        for shard in sorted((root / "shards").glob(prefix + "*")) if (root / "shards").is_dir() else ():
            if shard.name.startswith(".") or not shard.is_dir():
                continue
            metadata = validate_shard(shard)
            for ligand_id in metadata["ligand_ids"]:
                previous = completed.setdefault(ligand_id, metadata["shard_id"])
                if previous != metadata["shard_id"]:
                    raise StorageError(f"Ligand {ligand_id} appears in multiple shards")
        receipts = root / "offload_receipts"
        for path in sorted(receipts.glob(prefix + "*.json")) if receipts.is_dir() else ():
            receipt = json.loads(path.read_text(encoding="utf-8"))
            if receipt.get("state") != "verified_at_destination":
                raise StorageError(f"Unverified offload receipt {path}")
            for ligand_id in receipt["ligand_ids"]:
                previous = completed.setdefault(ligand_id, receipt["shard_id"])
                if previous != receipt["shard_id"]:
                    raise StorageError(f"Ligand {ligand_id} has conflicting completion receipts")
    return set(completed)
