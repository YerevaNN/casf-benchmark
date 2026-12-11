"""Attempt identity, status codes, and the batched generation plan.

Coordinates stored by this schema are raw generator output without
post-generation physical-energy minimization. A failed attempt keeps its
index. Later attempts are not renumbered and failures are not refilled.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import numpy as np

from casf_benchmark.pilot.identity import attempt_seed, batch_seed
from casf_benchmark.pilot.workload import method_attempts

SCHEMA_VERSION = 1
RAW_OUTPUT_STATEMENT = (
    "raw generator output without post-generation physical-energy minimization"
)


class AttemptStatus(IntEnum):
    SUCCESS = 0
    GENERATOR_EXCEPTION = 1
    INVALID_COORDINATE_SHAPE = 2
    NON_FINITE_COORDINATES = 3
    ATOM_COUNT_MISMATCH = 4
    BOND_TOPOLOGY_MISMATCH = 5
    TIMEOUT_OR_RESOURCE = 6
    OTHER = 7


class AttemptDetail(IntEnum):
    NONE = 0
    EXCEPTION = 1
    BAD_SHAPE = 2
    NON_FINITE = 3
    ATOM_COUNT = 4
    GRAPH_MISMATCH = 5
    TIMEOUT = 6
    NO_CONFORMER_SPAN = 7
    SMILES_MISMATCH = 8
    DECODE_EXCEPTION = 9
    RESOURCE = 10
    EMPTY_OUTPUT = 11


ATTEMPT_DTYPE = np.dtype(
    [
        ("target_ordinal", "<u4"),
        ("attempt_index", "<u2"),
        ("seed", "<u8"),
        ("status", "<u1"),
        ("detail", "<u2"),
        ("atom_count", "<u2"),
        ("coord_offset", "<u8"),
        ("coord_atoms", "<u2"),
    ]
)
MISSING_COORD_OFFSET = np.uint64(2**64 - 1)


@dataclass(frozen=True)
class AttemptSpec:
    target_ordinal: int
    topology_id: str
    smiles: str
    attempt_index: int
    seed: int
    heavy_atom_count: int
    total_atom_count: int
    prompt_atom_count: int = 0
    torsion_atoms: str = ""


@dataclass
class AttemptResult:
    spec: AttemptSpec
    status: AttemptStatus
    detail: AttemptDetail
    coords: np.ndarray | None
    error: str = ""

    def stored_atom_count(self) -> int:
        if self.coords is None:
            return 0
        return int(self.coords.shape[0])


def classify_coordinates(
    coords: np.ndarray | None,
    *,
    expected_atoms: int,
    graph_ok: bool = True,
) -> tuple[AttemptStatus, AttemptDetail, np.ndarray | None]:
    """Classify one decoded array without changing its values."""
    if coords is None:
        return AttemptStatus.OTHER, AttemptDetail.EMPTY_OUTPUT, None
    array = np.asarray(coords)
    if array.ndim != 2 or array.shape[1] != 3 or array.shape[0] == 0:
        return AttemptStatus.INVALID_COORDINATE_SHAPE, AttemptDetail.BAD_SHAPE, None
    stored = np.ascontiguousarray(array, dtype=np.float32)
    if not graph_ok:
        return AttemptStatus.BOND_TOPOLOGY_MISMATCH, AttemptDetail.GRAPH_MISMATCH, stored
    if stored.shape[0] != int(expected_atoms):
        return AttemptStatus.ATOM_COUNT_MISMATCH, AttemptDetail.ATOM_COUNT, stored
    if not np.isfinite(stored).all():
        return AttemptStatus.NON_FINITE_COORDINATES, AttemptDetail.NON_FINITE, stored
    return AttemptStatus.SUCCESS, AttemptDetail.NONE, stored


def plan_attempts(
    rows: list[dict[str, str]],
    *,
    method: str,
    n_attempts: int | None = None,
    ordinal_offset: int = 0,
    seed_namespace: str | None = None,
) -> list[AttemptSpec]:
    """Plan method-local attempt indexes from each materialized row.

    ``n_attempts`` is retained only as an explicit fixed-count override for
    smoke and compatibility runs.  A failure never shifts or refills an index.
    """
    if n_attempts is not None and n_attempts < 0:
        raise ValueError("n_attempts must be nonnegative")
    specs: list[AttemptSpec] = []
    for offset, row in enumerate(rows):
        identity = row["topology_id"]
        ordinal = ordinal_offset + offset
        count = method_attempts(row, method, fixed_override=n_attempts)
        for attempt_index in range(count):
            specs.append(
                AttemptSpec(
                    target_ordinal=ordinal,
                    topology_id=identity,
                    smiles=row["generator_prompt_smiles"],
                    attempt_index=attempt_index,
                    seed=attempt_seed(
                        method,
                        identity,
                        attempt_index,
                        global_seed=seed_namespace or None,
                    )
                    if seed_namespace
                    else attempt_seed(method, identity, attempt_index),
                    heavy_atom_count=int(row["heavy_atom_count"]),
                    total_atom_count=int(row["total_atom_count"]),
                    prompt_atom_count=int(row.get("prompt_atom_count") or row["heavy_atom_count"]),
                    torsion_atoms=row.get("torsion_atoms", ""),
                )
            )
    return specs


def iter_batches(specs: list[AttemptSpec], batch_size: int) -> list[tuple[int, list[AttemptSpec]]]:
    """Contiguous batches. The returned seed is the batch generator seed."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    batches = []
    for start in range(0, len(specs), batch_size):
        chunk = specs[start : start + batch_size]
        batches.append((batch_seed([spec.seed for spec in chunk], len(chunk)), chunk))
    return batches


def expected_atoms(spec: AttemptSpec, method: str) -> int:
    if method == "loqi":
        return spec.total_atom_count
    if spec.prompt_atom_count:
        return spec.prompt_atom_count
    return spec.heavy_atom_count
