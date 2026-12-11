"""Stable topology ids, selection scores, and attempt seeds.

All digests are SHA-256 over explicit UTF-8 text. Python's built-in hash()
is not used.
"""

from __future__ import annotations

import hashlib
import re

SELECTION_VERSION = "chembl34-pilot-v1"
GLOBAL_SEED = SELECTION_VERSION
ID_SEPARATOR = "|"
CHEMBL_ID_RE = re.compile(r"(CHEMBL\d+)")


class IdentifierError(ValueError):
    """A row cannot form a stable, unambiguous topology id."""


def _reject_delimiter(label: str, value: str) -> None:
    if value is None or str(value).strip() == "":
        raise IdentifierError(f"missing {label}")
    text = str(value)
    if ID_SEPARATOR in text or "\n" in text or "\r" in text:
        raise IdentifierError(f"{label} contains the id delimiter or a newline")


def topology_id(group: str, mol_id: str, original_topology_smiles: str) -> str:
    """Return ``group|mol_id|original_topology_smiles`` after delimiter checks.

    The original topology SMILES is the enumerated ChEMBL3D state. The index
    isomeric canonical SMILES is not an identifier: Flipper nitrogen
    stereoisomers can share one canonical SMILES while their original SMILES
    differ.
    """
    group_text = str(group).strip()
    mol_text = str(mol_id).strip()
    smiles_text = str(original_topology_smiles).strip()
    _reject_delimiter("group", group_text)
    _reject_delimiter("mol_id", mol_text)
    _reject_delimiter("original_topology_smiles", smiles_text)
    return f"{group_text}{ID_SEPARATOR}{mol_text}{ID_SEPARATOR}{smiles_text}"


def split_topology_id(value: str) -> tuple[str, str, str]:
    parts = value.split(ID_SEPARATOR)
    if len(parts) != 3 or any(part == "" for part in parts):
        raise IdentifierError(f"topology id is not group|mol_id|smiles: {value!r}")
    return parts[0], parts[1], parts[2]


def selection_score(stable_topology_id: str, version: str = SELECTION_VERSION) -> str:
    """Hex SHA-256 of ``version|topology_id`` (UTF-8, no extra whitespace)."""
    payload = f"{version}{ID_SEPARATOR}{stable_topology_id}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def attempt_seed(
    method: str,
    stable_topology_id: str,
    attempt_index: int,
    global_seed: str = GLOBAL_SEED,
) -> int:
    """uint64 seed for one attempt. Independent of process randomization."""
    if int(attempt_index) < 0:
        raise ValueError("attempt_index must be non-negative")
    payload = (
        f"{global_seed}{ID_SEPARATOR}{method}{ID_SEPARATOR}"
        f"{stable_topology_id}{ID_SEPARATOR}{int(attempt_index)}"
    ).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


def batch_seed(attempt_seeds: list[int], batch_size: int) -> int:
    """Seed for one batched sample.

    The canonical coordinates of a batched run depend on this seed, the order
    of ``attempt_seeds``, and ``batch_size``. A batch-size-1 rerun is a
    different sample.
    """
    joined = ",".join(str(int(seed)) for seed in attempt_seeds)
    payload = f"batch|{batch_size}|{joined}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big", signed=False)


def chembl_parent_and_state(mol_id: str) -> tuple[str, str, str]:
    """Return ``(chembl_id, parent_id, state_id)``.

    ``parent_id`` is the index ``mol_id`` with a trailing ``_N`` state suffix
    removed when that suffix is all digits. ``state_id`` is that suffix, or
    empty when the mol id has no state suffix. ``chembl_id`` is the first
    ``CHEMBL<digits>`` token, or empty.
    """
    text = str(mol_id).strip()
    match = CHEMBL_ID_RE.search(text)
    chembl_id = match.group(1) if match else ""
    if "_" in text:
        parent, state = text.rsplit("_", 1)
        if state.isdigit() and parent:
            return chembl_id, parent, state
    return chembl_id, text, ""


def file_sha256(path: str, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()
