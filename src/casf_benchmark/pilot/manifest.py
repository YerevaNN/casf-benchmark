"""Deterministic eligible-population scan and pilot manifest selection."""

from __future__ import annotations

import csv
import hashlib
import heapq
import json
import os
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from rdkit import RDLogger, rdBase

RDLogger.DisableLog("rdApp.*")

from casf_benchmark.pilot.descriptors import (
    MACROCYCLE_DEFINITION,
    ROTATABLE_BOND_DEFINITION,
    SOURCE_RELEASE,
    TargetRecord,
    describe_index_row,
)
from casf_benchmark.pilot.identity import (
    SELECTION_VERSION,
    IdentifierError,
    file_sha256,
    selection_score,
    topology_id,
)

MANIFEST_COLUMNS = (
    "cohort",
    "selection_version",
    "selection_rank",
    "hash_score",
    "topology_id",
    "group",
    "mol_id",
    "chembl_id",
    "parent_id",
    "state_id",
    "isomeric_smiles",
    "original_topology_smiles",
    "formal_charge",
    "heavy_atom_count",
    "total_atom_count",
    "rotatable_bond_count",
    "rotatable_bond_definition",
    "index_rotatable_bond_count",
    "ring_count",
    "max_ring_size",
    "macrocycle",
    "macrocycle_definition",
    "stereocenter_count",
    "index_conformer_count",
    "prompt_atom_count",
    "smiles_char_length",
    "torsion_atoms",
    "source_release",
    "index_sha256",
    "generator_prompt_smiles",
    "qwen_atom_order",
    "loqi_atom_order",
)


class ManifestBuildError(RuntimeError):
    """The index cannot be sampled without hiding or colliding identities."""


def _record_row(
    record: TargetRecord,
    *,
    cohort: str,
    rank: int,
    score: str,
    index_sha256: str,
) -> dict[str, object]:
    return {
        "cohort": cohort,
        "selection_version": SELECTION_VERSION,
        "selection_rank": rank,
        "hash_score": score,
        "topology_id": record.topology_id,
        "group": record.group,
        "mol_id": record.mol_id,
        "chembl_id": record.chembl_id,
        "parent_id": record.parent_id,
        "state_id": record.state_id,
        "isomeric_smiles": record.isomeric_smiles,
        "original_topology_smiles": record.original_topology_smiles,
        "formal_charge": record.formal_charge,
        "heavy_atom_count": record.heavy_atom_count,
        "total_atom_count": record.total_atom_count,
        "rotatable_bond_count": record.rotatable_bond_count,
        "rotatable_bond_definition": ROTATABLE_BOND_DEFINITION,
        "index_rotatable_bond_count": record.index_rotatable_bond_count,
        "ring_count": record.ring_count,
        "max_ring_size": record.max_ring_size,
        "macrocycle": record.macrocycle,
        "macrocycle_definition": MACROCYCLE_DEFINITION,
        "stereocenter_count": record.stereocenter_count,
        "index_conformer_count": record.index_conformer_count,
        "prompt_atom_count": record.prompt_atom_count,
        "smiles_char_length": record.smiles_char_length,
        "torsion_atoms": record.torsion_atoms,
        "source_release": SOURCE_RELEASE,
        "index_sha256": index_sha256,
        "generator_prompt_smiles": record.original_topology_smiles,
        "qwen_atom_order": "atoms of MolFromSmiles(generator_prompt_smiles), including explicit H",
        "loqi_atom_order": "AddHs(MolFromSmiles(generator_prompt_smiles)): heavy atoms then hydrogens",
    }


def _keep_extremes(
    buckets: dict[str, list[tuple]],
    record: TargetRecord,
    score: str,
    limit: int,
) -> None:
    candidates = {
        "heavy": (record.heavy_atom_count, score, record),
        "rotors": (record.rotatable_bond_count, score, record),
        "rings": (record.ring_count, score, record),
        "charge": (abs(record.formal_charge), score, record),
        "smiles_len": (record.smiles_char_length, score, record),
        "macrocycle": (record.max_ring_size if record.macrocycle else -1, score, record),
    }
    for name, item in candidates.items():
        if name == "charge" and record.formal_charge == 0:
            continue
        if name == "macrocycle" and not record.macrocycle:
            continue
        bucket = buckets.setdefault(name, [])
        bucket.append(item)
        bucket.sort(key=lambda value: (value[0], value[1]), reverse=True)
        del bucket[limit:]


_SEVEN_COLUMNS = (
    "group",
    "mol_id",
    "original_topology_smiles",
    "isomeric_canonical_smiles",
    "heavy_atom_count",
    "rotatable_bond_count",
    "conformer_count",
)


def _row_from_seven(fields: list[str]) -> dict[str, str]:
    return {name: fields[index] for index, name in enumerate(_SEVEN_COLUMNS)}


def _row_from_eighteen(fields: list[str]) -> dict[str, str]:
    """Map the wide index export onto the 7-column candidate fields.

    Wide columns are ``group, group_number, mol_id, record_id, original
    SMILES, isomeric canonical SMILES, nonisomeric canonical SMILES, heavy
    atom count, rotatable-bond count, conformer count``, followed by source
    paths and status flags.
    """
    return {
        "group": fields[0],
        "mol_id": fields[2],
        "original_topology_smiles": fields[4],
        "isomeric_canonical_smiles": fields[5],
        "heavy_atom_count": fields[7],
        "rotatable_bond_count": fields[8],
        "conformer_count": fields[9],
    }


def scan_index(
    index_csv: Path,
    *,
    n_primary: int = 1000,
    stress_per_bucket: int = 5,
    extreme_pool: int = 40,
    progress_every: int = 250_000,
) -> dict[str, object]:
    """Scan the topology index and select primary plus stress targets.

    Eligible records are not all retained. The primary set is the ``n_primary``
    smallest SHA-256 scores. Stress buckets keep a bounded extreme pool.
    """
    index_csv = Path(index_csv)
    index_digest = file_sha256(index_csv)
    exclusions: Counter[str] = Counter()
    schema_counts: Counter[str] = Counter()
    seen: set[bytes] = set()
    duplicate_examples: list[str] = []
    duplicate_count = 0
    missing_rows: list[int] = []
    malformed_rows: list[int] = []
    n_rows = 0
    n_eligible = 0
    # Max-heap of the current smallest scores. The heap key is the bitwise
    # inversion of the hex score so the largest score is popped first.
    primary_heap: list[tuple[str, str, TargetRecord]] = []
    extremes: dict[str, list[tuple]] = {}

    with index_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if header is None or tuple(item.strip() for item in header) != _SEVEN_COLUMNS:
            raise ManifestBuildError(f"Unexpected index columns: {header}")
        for row_number, fields in enumerate(reader, start=2):
            n_rows += 1
            if progress_every and n_rows % progress_every == 0:
                print(
                    f"scanned {n_rows} rows, eligible {n_eligible}, "
                    f"excluded {sum(exclusions.values())}",
                    flush=True,
                )
            if len(fields) == 18:
                schema_counts["eighteen_column"] += 1
                try:
                    wide = _row_from_eighteen(fields)
                    wide_id = topology_id(
                        wide["group"], wide["mol_id"], wide["original_topology_smiles"]
                    )
                except IdentifierError:
                    missing_rows.append(row_number)
                    if len(missing_rows) > 20:
                        break
                    continue
                wide_digest = hashlib.sha256(wide_id.encode("utf-8")).digest()
                if wide_digest in seen:
                    exclusions["alternate_schema_duplicate"] += 1
                    continue
                row = wide
            elif len(fields) == 7:
                schema_counts["seven_column"] += 1
                row = _row_from_seven(fields)
            else:
                schema_counts["malformed"] += 1
                exclusions["malformed_index_row"] += 1
                if len(malformed_rows) < 5:
                    malformed_rows.append(row_number)
                continue
            try:
                record = describe_index_row(row)
            except IdentifierError:
                missing_rows.append(row_number)
                if len(missing_rows) > 20:
                    break
                continue
            digest = hashlib.sha256(record.topology_id.encode("utf-8")).digest()
            if digest in seen:
                duplicate_count += 1
                if len(duplicate_examples) < 5:
                    duplicate_examples.append(record.topology_id)
                continue
            seen.add(digest)
            if not record.eligible:
                exclusions[record.exclusion_reason] += 1
                continue
            n_eligible += 1
            score = selection_score(record.topology_id)
            inverted = "".join(f"{15 - int(char, 16):x}" for char in score)
            heapq.heappush(primary_heap, (inverted, record.topology_id, record))
            if len(primary_heap) > n_primary:
                heapq.heappop(primary_heap)
            _keep_extremes(extremes, record, score, extreme_pool)

    if missing_rows:
        preview = ", ".join(str(number) for number in missing_rows[:10])
        raise ManifestBuildError(
            f"{len(missing_rows)} row(s) are missing a stable topology id "
            f"(first line numbers: {preview}). Selection was not written."
        )
    if duplicate_count:
        raise ManifestBuildError(
            f"{duplicate_count} duplicate topology id(s). Examples: {duplicate_examples}. "
            "Selection was not written."
        )
    if n_eligible < n_primary:
        raise ManifestBuildError(
            f"Only {n_eligible} eligible rows; need {n_primary}."
        )

    primary = sorted(
        ((selection_score(record.topology_id), record) for _inverted, _identity, record in primary_heap),
        key=lambda item: (item[0], item[1].topology_id),
    )
    primary_ids = {record.topology_id for _, record in primary}
    stress_rows: list[tuple[str, str, TargetRecord]] = []
    used_stress: set[str] = set()
    for bucket_name, items in sorted(extremes.items()):
        taken = 0
        for _value, score, record in items:
            if record.topology_id in primary_ids or record.topology_id in used_stress:
                continue
            stress_rows.append((bucket_name, score, record))
            used_stress.add(record.topology_id)
            taken += 1
            if taken >= stress_per_bucket:
                break

    return {
        "index_sha256": index_digest,
        "n_rows": n_rows,
        "n_eligible": n_eligible,
        "n_excluded": int(sum(exclusions.values())),
        "exclusion_counts": dict(sorted(exclusions.items())),
        "schema_counts": dict(sorted(schema_counts.items())),
        "malformed_line_numbers": list(malformed_rows),
        "primary": primary,
        "stress": stress_rows,
        "rdkit_version": rdBase.rdkitVersion,
    }


def _write_csv(path: Path, rows: list[dict[str, object]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    digest = file_sha256(temporary)
    os.replace(temporary, path)
    return digest


def write_manifests(
    scan: dict[str, object],
    output_dir: Path,
    *,
    topology_root: Path | None = None,
    hash_topology_contents: bool = False,
) -> dict[str, object]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    index_sha256 = str(scan["index_sha256"])
    primary_rows = []
    for rank, (score, record) in enumerate(scan["primary"], start=1):  # type: ignore[arg-type]
        primary_rows.append(
            _record_row(
                record,
                cohort="primary",
                rank=rank,
                score=score,
                index_sha256=index_sha256,
            )
        )
    stress_rows = []
    for rank, (bucket, score, record) in enumerate(scan["stress"], start=1):  # type: ignore[arg-type]
        row = _record_row(
            record,
            cohort=f"stress:{bucket}",
            rank=rank,
            score=score,
            index_sha256=index_sha256,
        )
        stress_rows.append(row)
    primary_path = output_dir / "manifest_primary.csv"
    stress_path = output_dir / "manifest_stress.csv"
    primary_sha = _write_csv(primary_path, primary_rows)
    stress_sha = _write_csv(stress_path, stress_rows)
    smoke_rows = select_smoke_rows(primary_rows, n_smoke=min(10, len(primary_rows)))
    smoke_path = output_dir / "manifest_smoke.csv"
    smoke_sha = _write_csv(smoke_path, smoke_rows)

    topology_size_rows = []
    if topology_root is not None and Path(topology_root).is_dir():
        for sdf in sorted(Path(topology_root).glob("*.sdf")):
            topology_size_rows.append(f"{sdf.name}\t{sdf.stat().st_size}")
    topology_size_sha = hashlib.sha256(
        ("\n".join(topology_size_rows) + ("\n" if topology_size_rows else "")).encode("utf-8")
    ).hexdigest()
    topology_checksums = {}
    if hash_topology_contents and topology_root is not None:
        groups = sorted({str(row["group"]) for row in primary_rows})
        for group in groups:
            sdf = Path(topology_root) / f"{int(group):03d}.sdf"
            if sdf.is_file():
                topology_checksums[sdf.name] = {
                    "sha256": file_sha256(sdf),
                    "bytes": sdf.stat().st_size,
                }

    summary = {
        "selection_version": SELECTION_VERSION,
        "score_encoding": 'hex(SHA256(UTF-8("chembl34-pilot-v1|" + topology_id)))',
        "topology_id_encoding": "UTF-8 group|mol_id|original_topology_smiles",
        "generator_prompt": "original_topology_smiles",
        "schema_counts": scan["schema_counts"],
        "malformed_line_numbers": scan["malformed_line_numbers"],
        "index_schema_note": (
            "The index file concatenates a 7-column enumerated-state table and "
            "an 18-column export of the same states for groups 050-157. "
            "Eighteen-column rows whose group|mol_id|original_topology_smiles "
            "was already seen are alternate_schema_duplicate exclusions, not "
            "extra targets. A row with any other field count is "
            "malformed_index_row. One such row is a SMILES split by a raw "
            "newline; the intact record follows it. Candidate rows with a "
            "blank or delimiter-bearing id still fail the build."
        ),
        "source_release": SOURCE_RELEASE,
        "rdkit_version": scan["rdkit_version"],
        "n_index_rows": scan["n_rows"],
        "n_eligible": scan["n_eligible"],
        "n_excluded": scan["n_excluded"],
        "exclusion_counts": scan["exclusion_counts"],
        "n_primary": len(primary_rows),
        "n_stress": len(stress_rows),
        "n_smoke": len(smoke_rows),
        "index_sha256": index_sha256,
        "topology_size_manifest_sha256": topology_size_sha,
        "manifest_primary_sha256": primary_sha,
        "manifest_stress_sha256": stress_sha,
        "manifest_smoke_sha256": smoke_sha,
        "rotatable_bond_definition": ROTATABLE_BOND_DEFINITION,
        "macrocycle_definition": MACROCYCLE_DEFINITION,
        "upper_bound_chembl_v34_structured_compounds": 2_409_270,
        "upper_bound_note": (
            "About 2.409 million structured ChEMBL v34 compounds is a labeled "
            "compound-count comparison, not the sampling population. The "
            "eligible enumerated-state count is larger, so that comparison is "
            "not an upper bound on topology-level compute. Scaling uses "
            "n_eligible from this scan."
        ),
        "topology_sdf_sha256": topology_checksums,
        "smoke_note": (
            "Smoke targets are a labeled subset of the primary manifest. "
            "They are not additional sampled molecules."
        ),
        "stress_note": (
            "Stress targets are eligible molecules outside the primary 1,000. "
            "Primary metrics must not include them."
        ),
    }
    summary_path = output_dir / "population_summary.json"
    temporary = summary_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, summary_path)
    return summary


def select_smoke_rows(primary_rows: list[dict[str, object]], n_smoke: int = 10) -> list[dict[str, object]]:
    """Pick a reproducible smoke subset from the primary manifest."""
    if n_smoke < 1:
        raise ManifestBuildError("n_smoke must be positive")
    if len(primary_rows) < n_smoke:
        raise ManifestBuildError(f"Need at least {n_smoke} primary rows for the smoke subset")

    def as_int(row: dict[str, object], key: str) -> int:
        return int(row[key])

    picks: list[dict[str, object]] = []
    used: set[str] = set()

    def take(row: dict[str, object], label: str) -> None:
        identity = str(row["topology_id"])
        if identity in used:
            return
        copied = dict(row)
        copied["cohort"] = f"smoke:{label}"
        picks.append(copied)
        used.add(identity)

    take(min(primary_rows, key=lambda row: (as_int(row, "rotatable_bond_count"), str(row["hash_score"]))), "rigid")
    take(max(primary_rows, key=lambda row: (as_int(row, "rotatable_bond_count"), str(row["hash_score"]))), "flexible")
    charged = [row for row in primary_rows if as_int(row, "formal_charge") != 0]
    if charged:
        take(max(charged, key=lambda row: (abs(as_int(row, "formal_charge")), str(row["hash_score"]))), "charged")
    take(max(primary_rows, key=lambda row: (as_int(row, "heavy_atom_count"), str(row["hash_score"]))), "large")
    take(max(primary_rows, key=lambda row: (as_int(row, "ring_count"), str(row["hash_score"]))), "ring_rich")
    for row in primary_rows:
        if len(picks) >= n_smoke:
            break
        take(row, "fill")
    if len(picks) < n_smoke:
        raise ManifestBuildError("Could not fill the smoke subset")
    for rank, row in enumerate(picks, start=1):
        row["selection_rank"] = rank
    return picks


def load_manifest(path: Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != MANIFEST_COLUMNS:
            raise ManifestBuildError(f"Unexpected manifest columns in {path}")
        return list(reader)


def validate_manifest(path: Path, *, expect_n: int | None = None, cohort_prefix: str = "primary") -> dict[str, object]:
    """Fail if ids, scores, ranks, or sort order are not the frozen contract."""
    rows = load_manifest(path)
    if expect_n is not None and len(rows) != expect_n:
        raise ManifestBuildError(f"{path} has {len(rows)} rows, expected {expect_n}")
    seen: set[str] = set()
    previous: tuple[str, str] | None = None
    for index, row in enumerate(rows):
        if not str(row["cohort"]).startswith(cohort_prefix):
            raise ManifestBuildError(f"Row {index} cohort {row['cohort']!r} is not {cohort_prefix}")
        identity = row["topology_id"]
        if identity in seen:
            raise ManifestBuildError(f"Duplicate topology id {identity}")
        seen.add(identity)
        expected_score = selection_score(identity)
        if row["hash_score"] != expected_score:
            raise ManifestBuildError(f"Hash score mismatch for {identity}")
        if int(row["selection_rank"]) != index + 1:
            raise ManifestBuildError(f"Rank is not contiguous at row {index}")
        key = (row["hash_score"], identity)
        if previous is not None and key < previous:
            raise ManifestBuildError("Manifest is not sorted by hash_score, topology_id")
        previous = key
        if row["selection_version"] != SELECTION_VERSION:
            raise ManifestBuildError("Unexpected selection version")
    payload = Path(path).read_bytes()
    return {
        "n_rows": len(rows),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "unique_topology_ids": len(seen),
    }


def record_to_public_dict(record: TargetRecord) -> dict[str, object]:
    return asdict(record)
