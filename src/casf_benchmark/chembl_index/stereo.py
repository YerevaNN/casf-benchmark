"""Create a deterministic one-stereoisomer view of a frozen ligand index.

This module does not claim to recover experimentally correct stereochemistry.
It preserves every assignment in the source SMILES and selects one reproducible
representative for each unassigned, SMILES-encodable tetrahedral or double-bond
stereocenter.  The source index remains untouched and a complete mapping is
written for every source ligand that required stereo processing.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import itertools
import json
import multiprocessing as mp
import os
import shutil
import sqlite3
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import yaml
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem.EnumerateStereoisomers import (
    EnumerateStereoisomers,
    StereoEnumerationOptions,
)

from casf_benchmark.chembl_index.builder import (
    BuildError,
    _create_output_schema,
    _distribution,
    _export_outputs,
    _json_hash,
    _qwen_tokens,
    _sha256,
    _stereo_counts,
    _write_csv_gz,
)

INDEX_VERSION = "chembl34-parent-isomeric-explicit-stereo-v2"
DEFAULT_SEED_NAMESPACE = "chembl34-explicit-stereo-v2"


@dataclass(frozen=True)
class StereoResolution:
    source_ligand_id: str
    source_smiles: str
    resolved_smiles: str
    resolved_ligand_id: str
    resolved_smiles_sha256: str
    assignment_method: str
    enumeration_rounds: int
    source_stereo: tuple[int, int, int, int, str]
    resolved_stereo: tuple[int, int, int, int, str]

    @property
    def changed(self) -> bool:
        return self.source_smiles != self.resolved_smiles

    @property
    def residual_unencodable_atom_stereo(self) -> int:
        return self.resolved_stereo[1]

    @property
    def residual_unencodable_double_bond_stereo(self) -> int:
        return self.resolved_stereo[3]


_WORKER_SEED_NAMESPACE = DEFAULT_SEED_NAMESPACE
_WORKER_MAX_ROUNDS = 32


def _init_stereo_worker(seed_namespace: str, max_rounds: int) -> None:
    global _WORKER_SEED_NAMESPACE, _WORKER_MAX_ROUNDS
    _WORKER_SEED_NAMESPACE = seed_namespace
    _WORKER_MAX_ROUNDS = max_rounds
    RDLogger.DisableLog("rdApp.*")


def _resolution_seed(smiles: str, round_index: int, namespace: str) -> int:
    payload = f"{namespace}:{round_index}\0{smiles}".encode("utf-8")
    return int(hashlib.sha256(payload).hexdigest()[:16], 16)


def resolve_one_stereoisomer(
    source_ligand_id: str,
    source_smiles: str,
    *,
    seed_namespace: str = DEFAULT_SEED_NAMESPACE,
    max_rounds: int = 32,
) -> StereoResolution:
    """Select one reproducible representative while preserving assigned stereo.

    RDKit can reveal dependent stereocenters only after another center is
    assigned.  The bounded fixed-point loop therefore reparses each candidate
    and keeps the candidate with the fewest remaining potential centers.  A
    remaining center is recorded as non-encodable when canonical isomeric
    SMILES cannot retain an independent assignment for it (common for some
    imines and symmetry-dependent cage centers).
    """
    if max_rounds < 1:
        raise ValueError("max_rounds must be positive")
    source_mol = Chem.MolFromSmiles(source_smiles)
    if source_mol is None:
        raise BuildError(f"Could not parse source ligand {source_ligand_id}")
    canonical_source = Chem.MolToSmiles(
        source_mol, canonical=True, isomericSmiles=True
    )
    source_mol = Chem.MolFromSmiles(canonical_source)
    if source_mol is None:
        raise BuildError(f"Could not round-trip source ligand {source_ligand_id}")
    source_stereo = _stereo_counts(source_mol)
    if source_stereo[1] + source_stereo[3] == 0:
        digest = hashlib.sha256(canonical_source.encode("utf-8")).hexdigest()
        return StereoResolution(
            source_ligand_id=source_ligand_id,
            source_smiles=canonical_source,
            resolved_smiles=canonical_source,
            resolved_ligand_id=f"ch34_{digest[:24]}",
            resolved_smiles_sha256=digest,
            assignment_method="source",
            enumeration_rounds=0,
            source_stereo=source_stereo,
            resolved_stereo=source_stereo,
        )

    current_smiles = canonical_source
    seen = {current_smiles}
    best_smiles = current_smiles
    best_stereo = source_stereo
    rounds = 0
    for round_index in range(max_rounds):
        current_mol = Chem.MolFromSmiles(current_smiles)
        if current_mol is None:
            raise BuildError(
                f"Could not parse intermediate stereo state for {source_ligand_id}"
            )
        options = StereoEnumerationOptions(
            tryEmbedding=False,
            onlyUnassigned=True,
            maxIsomers=1,
            rand=_resolution_seed(current_smiles, round_index, seed_namespace),
            unique=True,
        )
        candidate = next(EnumerateStereoisomers(current_mol, options=options), None)
        if candidate is None:
            break
        candidate_smiles = Chem.MolToSmiles(
            candidate, canonical=True, isomericSmiles=True
        )
        candidate_mol = Chem.MolFromSmiles(candidate_smiles)
        if candidate_mol is None:
            raise BuildError(
                f"Could not round-trip resolved stereo for {source_ligand_id}"
            )
        candidate_stereo = _stereo_counts(candidate_mol)
        rounds = round_index + 1
        candidate_key = (
            candidate_stereo[1] + candidate_stereo[3],
            candidate_smiles,
        )
        best_key = (best_stereo[1] + best_stereo[3], best_smiles)
        if candidate_key < best_key:
            best_smiles = candidate_smiles
            best_stereo = candidate_stereo
        if candidate_stereo[1] + candidate_stereo[3] == 0:
            break
        if candidate_smiles in seen:
            break
        seen.add(candidate_smiles)
        current_smiles = candidate_smiles

    digest = hashlib.sha256(best_smiles.encode("utf-8")).hexdigest()
    residual = best_stereo[1] + best_stereo[3]
    if best_smiles == canonical_source:
        method = "no_smiles_encodable_assignment"
    elif residual:
        method = "rdkit_deterministic_with_unencodable_residual"
    else:
        method = "rdkit_deterministic"
    return StereoResolution(
        source_ligand_id=source_ligand_id,
        source_smiles=canonical_source,
        resolved_smiles=best_smiles,
        resolved_ligand_id=f"ch34_{digest[:24]}",
        resolved_smiles_sha256=digest,
        assignment_method=method,
        enumeration_rounds=rounds,
        source_stereo=source_stereo,
        resolved_stereo=best_stereo,
    )


def _resolve_row(row: Sequence[object]) -> tuple[tuple[object, ...], StereoResolution]:
    values = tuple(row)
    resolution = resolve_one_stereoisomer(
        str(values[0]),
        str(values[2]),
        seed_namespace=_WORKER_SEED_NAMESPACE,
        max_rounds=_WORKER_MAX_ROUNDS,
    )
    return values, resolution


def _make_qwen_compatible(
    resolution: StereoResolution,
    vocab: frozenset[str],
) -> StereoResolution:
    """Drop only newly invented atom stereo that the frozen codec cannot encode."""

    def missing_tokens(smiles: str) -> tuple[str, ...]:
        # Keep occurrences, not just unique token values: a molecule can have
        # multiple unsupported invented nitrogen assignments, and clearing one
        # must count as progress even while another [N@] remains.
        return tuple(sorted(token for token in _qwen_tokens(smiles) if token not in vocab))

    if not missing_tokens(resolution.resolved_smiles):
        return resolution
    resolved_mol = Chem.MolFromSmiles(resolution.resolved_smiles)
    source_mol = Chem.MolFromSmiles(resolution.source_smiles)
    if resolved_mol is None or source_mol is None:
        raise BuildError(
            f"Could not parse Qwen compatibility structures for "
            f"{resolution.source_ligand_id}"
        )
    source_to_resolved = resolved_mol.GetSubstructMatch(
        source_mol, useChirality=True
    )
    if len(source_to_resolved) != source_mol.GetNumAtoms():
        raise BuildError(
            f"Could not map source stereo onto resolved ligand "
            f"{resolution.source_ligand_id}"
        )
    protected = {
        source_to_resolved[stereo.centeredOn]
        for stereo in Chem.FindPotentialStereo(source_mol)
        if stereo.type == Chem.StereoType.Atom_Tetrahedral
        and stereo.specified == Chem.StereoSpecified.Specified
    }
    removable = [
        atom.GetIdx()
        for atom in resolved_mol.GetAtoms()
        if atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED
        and atom.GetIdx() not in protected
    ]
    compatible_candidates: list[str] = []
    candidates_tested = 0
    max_candidates = 256
    # Unsupported atom tags are rare. Search small withdrawals first so that
    # supported assignments on the same molecule are retained. If coupled
    # stereochemistry requires a larger withdrawal, the source SMILES below is
    # a guaranteed compatible fallback.
    for removal_count in range(1, min(len(removable), 4) + 1):
        for atom_indices in itertools.combinations(removable, removal_count):
            if candidates_tested >= max_candidates:
                break
            candidates_tested += 1
            candidate = Chem.Mol(resolved_mol)
            for atom_index in atom_indices:
                atom = candidate.GetAtomWithIdx(atom_index)
                atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
                if atom.HasProp("_CIPCode"):
                    atom.ClearProp("_CIPCode")
            candidate_smiles = Chem.MolToSmiles(
                candidate, canonical=True, isomericSmiles=True
            )
            if not missing_tokens(candidate_smiles):
                compatible_candidates.append(candidate_smiles)
        if compatible_candidates:
            break
        if candidates_tested >= max_candidates:
            break
    if compatible_candidates:
        current_smiles = min(compatible_candidates)
    else:
        current_smiles = resolution.source_smiles
        if missing_tokens(current_smiles):
            raise BuildError(
                f"Source ligand is unexpectedly incompatible with its frozen "
                f"Qwen vocabulary: {resolution.source_ligand_id}"
            )
    resolved_mol = Chem.MolFromSmiles(current_smiles)
    if resolved_mol is None:
        raise BuildError(
            f"Could not round-trip Qwen-compatible stereo for "
            f"{resolution.source_ligand_id}"
        )
    stereo = _stereo_counts(resolved_mol)
    digest = hashlib.sha256(current_smiles.encode("utf-8")).hexdigest()
    if current_smiles == resolution.source_smiles:
        method = "no_model_encodable_assignment"
    else:
        method = "rdkit_deterministic_with_model_residual"
    return StereoResolution(
        source_ligand_id=resolution.source_ligand_id,
        source_smiles=resolution.source_smiles,
        resolved_smiles=current_smiles,
        resolved_ligand_id=f"ch34_{digest[:24]}",
        resolved_smiles_sha256=digest,
        assignment_method=method,
        enumeration_rounds=resolution.enumeration_rounds,
        source_stereo=resolution.source_stereo,
        resolved_stereo=stereo,
    )


def _iter_resolved_rows(
    rows: Iterator[Sequence[object]],
    *,
    workers: int,
    seed_namespace: str,
    max_rounds: int,
) -> Iterator[tuple[tuple[object, ...], StereoResolution]]:
    if workers == 1:
        _init_stereo_worker(seed_namespace, max_rounds)
        yield from map(_resolve_row, rows)
        return
    context = mp.get_context("fork")
    with context.Pool(
        workers,
        initializer=_init_stereo_worker,
        initargs=(seed_namespace, max_rounds),
    ) as pool:
        yield from pool.imap(_resolve_row, rows, chunksize=256)


def _create_stereo_schema(connection: sqlite3.Connection) -> None:
    _create_output_schema(connection)
    connection.executescript(
        """
        ALTER TABLE ligands ADD COLUMN source_ligand_id TEXT NOT NULL DEFAULT '';
        ALTER TABLE ligands ADD COLUMN stereo_assignment_method TEXT NOT NULL DEFAULT 'source';
        ALTER TABLE ligands ADD COLUMN generation_stereo_status TEXT NOT NULL DEFAULT 'fully_specified';
        ALTER TABLE ligands ADD COLUMN residual_unencodable_atom_stereo INTEGER NOT NULL DEFAULT 0;
        ALTER TABLE ligands ADD COLUMN residual_unencodable_double_bond_stereo INTEGER NOT NULL DEFAULT 0;

        CREATE TABLE stereo_resolution (
            source_ligand_id TEXT PRIMARY KEY,
            resolved_ligand_id TEXT NOT NULL,
            source_canonical_isomeric_smiles TEXT NOT NULL,
            resolved_canonical_isomeric_smiles TEXT NOT NULL,
            assignment_method TEXT NOT NULL,
            enumeration_rounds INTEGER NOT NULL,
            source_specified_atom_stereo INTEGER NOT NULL,
            source_unspecified_atom_stereo INTEGER NOT NULL,
            source_specified_double_bond_stereo INTEGER NOT NULL,
            source_unspecified_double_bond_stereo INTEGER NOT NULL,
            resolved_specified_atom_stereo INTEGER NOT NULL,
            residual_unencodable_atom_stereo INTEGER NOT NULL,
            resolved_specified_double_bond_stereo INTEGER NOT NULL,
            residual_unencodable_double_bond_stereo INTEGER NOT NULL
        );
        CREATE INDEX stereo_resolution_resolved_idx
            ON stereo_resolution(resolved_ligand_id);
        """
    )


def _copy_source_rows(
    output: sqlite3.Connection,
    source_db: Path,
) -> int:
    output.execute("ATTACH DATABASE ? AS source_index", (f"file:{source_db}?mode=ro",))
    output.executescript(
        """
        INSERT INTO ligands (
            ligand_id, smiles_sha256, canonical_isomeric_smiles,
            canonical_nonisomeric_smiles, representative_parent_molregno,
            representative_chembl_id, standard_inchi_key, element_set,
            formal_charge, heavy_atom_count, total_atom_count_with_hydrogen,
            rotatable_bond_count, ring_count, max_ring_size, molecular_weight,
            qwen_fsq_token_count, specified_atom_stereo,
            unspecified_atom_stereo, specified_double_bond_stereo,
            unspecified_double_bond_stereo, stereo_status, source_ligand_id,
            stereo_assignment_method, generation_stereo_status,
            residual_unencodable_atom_stereo,
            residual_unencodable_double_bond_stereo
        )
        SELECT ligand_id, smiles_sha256, canonical_isomeric_smiles,
               canonical_nonisomeric_smiles, representative_parent_molregno,
               representative_chembl_id, standard_inchi_key, element_set,
               formal_charge, heavy_atom_count, total_atom_count_with_hydrogen,
               rotatable_bond_count, ring_count, max_ring_size, molecular_weight,
               qwen_fsq_token_count, specified_atom_stereo,
               unspecified_atom_stereo, specified_double_bond_stereo,
               unspecified_double_bond_stereo, stereo_status, ligand_id,
               'source', stereo_status, 0, 0
        FROM source_index.ligands
        WHERE unspecified_atom_stereo=0 AND unspecified_double_bond_stereo=0;
        """
    )
    count = int(output.execute("SELECT count(*) FROM ligands").fetchone()[0])
    output.commit()
    return count


def _insert_resolved_ligand(
    output: sqlite3.Connection,
    source_columns: Sequence[str],
    source_row: Sequence[object],
    resolution: StereoResolution,
    *,
    vocab: frozenset[str],
    qwen_max_tokens: int,
    ligand_columns: Sequence[str],
    ligand_insert_sql: str,
) -> None:
    source = dict(zip(source_columns, source_row, strict=True))
    resolved_mol = Chem.MolFromSmiles(resolution.resolved_smiles)
    if resolved_mol is None:
        raise BuildError(f"Could not parse {resolution.resolved_ligand_id}")
    qwen_tokens = _qwen_tokens(resolution.resolved_smiles)
    missing = sorted(set(qwen_tokens) - vocab)
    if missing:
        raise BuildError(
            f"Stereo resolution created unsupported Qwen tokens for "
            f"{resolution.source_ligand_id}: {missing}"
        )
    if len(qwen_tokens) > qwen_max_tokens:
        raise BuildError(
            f"Stereo resolution exceeds the Qwen token limit for "
            f"{resolution.source_ligand_id}: {len(qwen_tokens)}>{qwen_max_tokens}"
        )
    try:
        resolved_inchi_key = Chem.MolToInchiKey(resolved_mol)
    except Exception:
        resolved_inchi_key = None
    stereo = resolution.resolved_stereo
    values = {
        **source,
        "ligand_id": resolution.resolved_ligand_id,
        "smiles_sha256": resolution.resolved_smiles_sha256,
        "canonical_isomeric_smiles": resolution.resolved_smiles,
        "canonical_nonisomeric_smiles": Chem.MolToSmiles(
            resolved_mol, canonical=True, isomericSmiles=False
        ),
        "standard_inchi_key": resolved_inchi_key,
        "qwen_fsq_token_count": len(qwen_tokens),
        "specified_atom_stereo": stereo[0],
        "unspecified_atom_stereo": stereo[1],
        "specified_double_bond_stereo": stereo[2],
        "unspecified_double_bond_stereo": stereo[3],
        "stereo_status": stereo[4],
        "source_ligand_id": resolution.source_ligand_id,
        "stereo_assignment_method": resolution.assignment_method,
        "generation_stereo_status": "fully_specified",
        "residual_unencodable_atom_stereo": stereo[1],
        "residual_unencodable_double_bond_stereo": stereo[3],
    }
    cursor = output.execute(
        ligand_insert_sql,
        tuple(values[column] for column in ligand_columns),
    )
    if cursor.rowcount == 0:
        existing = output.execute(
            "SELECT smiles_sha256, canonical_isomeric_smiles FROM ligands WHERE ligand_id=?",
            (resolution.resolved_ligand_id,),
        ).fetchone()
        if existing != (
            resolution.resolved_smiles_sha256,
            resolution.resolved_smiles,
        ):
            raise BuildError(f"Ligand hash collision for {resolution.resolved_ligand_id}")


def _insert_resolution(
    output: sqlite3.Connection,
    resolution: StereoResolution,
) -> None:
    output.execute(
        "INSERT INTO stereo_resolution VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            resolution.source_ligand_id,
            resolution.resolved_ligand_id,
            resolution.source_smiles,
            resolution.resolved_smiles,
            resolution.assignment_method,
            resolution.enumeration_rounds,
            *resolution.source_stereo[:4],
            resolution.resolved_stereo[0],
            resolution.resolved_stereo[1],
            resolution.resolved_stereo[2],
            resolution.resolved_stereo[3],
        ),
    )


def _finish_relational_copy(output: sqlite3.Connection) -> None:
    output.executescript(
        """
        INSERT INTO parent_aliases
        SELECT a.parent_molregno,
               a.parent_chembl_id,
               coalesce(r.resolved_ligand_id, a.ligand_id),
               a.source_canonical_smiles,
               a.standard_inchi_key,
               a.pref_name,
               a.max_phase,
               a.therapeutic_flag,
               a.dosed_ingredient,
               a.first_approval,
               a.natural_product,
               a.source_form_count,
               a.compound_record_count,
               a.activity_count,
               a.chembl_mw_freebase,
               a.chembl_alogp,
               a.chembl_hba,
               a.chembl_hbd,
               a.chembl_psa,
               a.chembl_rtb,
               a.chembl_num_ro5_violations,
               a.chembl_qed_weighted,
               a.chembl_molecular_species
        FROM source_index.parent_aliases a
        LEFT JOIN stereo_resolution r ON r.source_ligand_id=a.ligand_id;

        INSERT INTO exclusions SELECT * FROM source_index.exclusions;
        """
    )
    output.commit()


def _copy_metadata(
    output: sqlite3.Connection,
    source: sqlite3.Connection,
    *,
    source_dir: Path,
    seed_namespace: str,
    max_rounds: int,
    provenance: dict[str, object] | None,
) -> dict[str, object]:
    source_metadata = {
        key: json.loads(value) for key, value in source.execute("SELECT key,value FROM metadata")
    }
    source_metadata.pop("build_summary", None)
    stereo_policy = {
        "method": "rdkit_deterministic_one",
        "only_unassigned": True,
        "seed_namespace": seed_namespace,
        "max_fixed_point_rounds": max_rounds,
        "preserve_source_assignments": True,
        "claim_experimental_correctness": False,
    }
    policy = dict(source_metadata["policy"])
    policy["index_version"] = INDEX_VERSION
    policy["stereo_resolution"] = stereo_policy
    metadata = {
        **source_metadata,
        "index_version": INDEX_VERSION,
        "policy": policy,
        "policy_sha256": _json_hash(policy),
        "source_index_dir": str(source_dir),
        "source_index_version": source_metadata.get("index_version"),
        "stereo_resolution": {
            "tool": "RDKit EnumerateStereoisomers",
            "only_unassigned": True,
            "representatives_per_source_ligand": 1,
            "try_embedding": False,
            "seed_namespace": seed_namespace,
            "max_fixed_point_rounds": max_rounds,
            "claim": "deterministic representative, not experimentally correct isomer",
        },
        "rdkit_version": rdBase.rdkitVersion,
        "python_version": sys.version.split()[0],
        **(provenance or {}),
    }
    output.executemany(
        "INSERT INTO metadata(key,value) VALUES (?,?)",
        ((key, json.dumps(value, sort_keys=True)) for key, value in metadata.items()),
    )
    output.commit()
    return metadata


def build_explicit_stereo_index(
    source_index_dir: Path,
    output_dir: Path,
    *,
    workers: int = 1,
    seed_namespace: str = DEFAULT_SEED_NAMESPACE,
    max_rounds: int = 32,
    progress_every: int = 50_000,
    scratch_dir: Path | None = None,
    provenance: dict[str, object] | None = None,
) -> dict[str, object]:
    """Build a versioned explicit-stereo index without modifying its source."""
    source_index_dir = Path(source_index_dir).resolve()
    output_dir = Path(output_dir).resolve()
    source_db = source_index_dir / "chembl34_generation_index.sqlite"
    vocab_path = source_index_dir / "qwen_fsq_vocab.json"
    policy_path = source_index_dir / "selection_policy.yaml"
    summary_path = source_index_dir / "build_summary.json"
    for required in (source_db, vocab_path, policy_path, summary_path):
        if not required.is_file():
            raise BuildError(f"Missing source-index file: {required}")
    if output_dir.exists():
        raise BuildError(f"Refusing to replace existing output directory: {output_dir}")
    if workers < 1:
        raise BuildError("workers must be at least 1")
    if max_rounds < 1:
        raise BuildError("max_rounds must be at least 1")

    source_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    qwen_max_tokens = int(source_summary["policy"]["qwen_fsq_max_tokens"])
    vocab_list = json.loads(vocab_path.read_text(encoding="utf-8"))
    vocab = frozenset(str(token) for token in vocab_list)
    started = time.time()
    if scratch_dir is None:
        work_dir = output_dir.with_name(f".{output_dir.name}.building-{os.getpid()}")
    else:
        scratch_root = Path(scratch_dir).resolve()
        scratch_root.mkdir(parents=True, exist_ok=True)
        work_dir = scratch_root / f".{output_dir.name}.building-{os.getpid()}"
    if work_dir.exists():
        raise BuildError(f"Temporary build directory already exists: {work_dir}")
    work_dir.mkdir(parents=True)

    output_db = work_dir / "chembl34_generation_index.sqlite"
    output = sqlite3.connect(output_db)
    _create_stereo_schema(output)
    # The build is disposable until the final validated directory is
    # published. Avoid network-filesystem durability costs for scratch writes.
    output.execute("PRAGMA synchronous=OFF")
    output.execute("PRAGMA journal_mode=MEMORY")
    unchanged_count = _copy_source_rows(output, source_db)

    source = sqlite3.connect(
        f"file:{source_db}?mode=ro", uri=True, check_same_thread=False
    )
    source.execute("PRAGMA query_only=ON")
    source_columns = [row[1] for row in source.execute("PRAGMA table_info(ligands)")]
    rows = source.execute(
        """
        SELECT * FROM ligands
        WHERE unspecified_atom_stereo>0 OR unspecified_double_bond_stereo>0
        ORDER BY representative_parent_molregno, ligand_id
        """
    )
    ligand_columns = [row[1] for row in output.execute("PRAGMA table_info(ligands)")]
    ligand_marks = ",".join("?" for _ in ligand_columns)
    ligand_insert_sql = (
        f"INSERT OR IGNORE INTO ligands ({','.join(ligand_columns)}) "
        f"VALUES ({ligand_marks})"
    )
    counts: Counter[str] = Counter()
    for source_row, resolution in _iter_resolved_rows(
        rows,
        workers=workers,
        seed_namespace=seed_namespace,
        max_rounds=max_rounds,
    ):
        resolution = _make_qwen_compatible(resolution, vocab)
        _insert_resolved_ligand(
            output,
            source_columns,
            source_row,
            resolution,
            vocab=vocab,
            qwen_max_tokens=qwen_max_tokens,
            ligand_columns=ligand_columns,
            ligand_insert_sql=ligand_insert_sql,
        )
        _insert_resolution(output, resolution)
        counts["processed"] += 1
        counts[resolution.assignment_method] += 1
        counts["changed"] += int(resolution.changed)
        counts["residual_atom_rows"] += int(
            resolution.residual_unencodable_atom_stereo > 0
        )
        counts["residual_double_bond_rows"] += int(
            resolution.residual_unencodable_double_bond_stereo > 0
        )
        if counts["processed"] % 50_000 == 0:
            output.commit()
        if progress_every and counts["processed"] % progress_every == 0:
            elapsed = max(time.time() - started, 1e-9)
            print(
                f"stereo_processed={counts['processed']:,} "
                f"changed={counts['changed']:,} "
                f"rate={counts['processed']/elapsed:,.0f}/s",
                flush=True,
            )
    output.commit()
    _finish_relational_copy(output)

    source_ligands = int(source.execute("SELECT count(*) FROM ligands").fetchone()[0])
    source_ambiguous = int(
        source.execute(
            "SELECT count(*) FROM ligands WHERE unspecified_atom_stereo>0 "
            "OR unspecified_double_bond_stereo>0"
        ).fetchone()[0]
    )
    if unchanged_count + source_ambiguous != source_ligands:
        raise BuildError("Source stereo accounting mismatch")
    if counts["processed"] != source_ambiguous:
        raise BuildError("Not every ambiguous source ligand was processed")
    missing_aliases = int(
        output.execute(
            """
            SELECT count(*) FROM parent_aliases a
            LEFT JOIN ligands l ON l.ligand_id=a.ligand_id
            WHERE l.ligand_id IS NULL
            """
        ).fetchone()[0]
    )
    if missing_aliases:
        raise BuildError(f"{missing_aliases} aliases reference missing resolved ligands")

    metadata = _copy_metadata(
        output,
        source,
        source_dir=source_index_dir,
        seed_namespace=seed_namespace,
        max_rounds=max_rounds,
        provenance=provenance,
    )
    export_counts = _export_outputs(output, work_dir)
    resolution_columns = [
        row[1] for row in output.execute("PRAGMA table_info(stereo_resolution)")
    ]
    resolution_count = _write_csv_gz(
        work_dir / "stereo_resolution_map.csv.gz",
        resolution_columns,
        output.execute("SELECT * FROM stereo_resolution ORDER BY source_ligand_id"),
    )
    export_counts["stereo_resolution_rows"] = resolution_count

    unique_ligands = int(output.execute("SELECT count(*) FROM ligands").fetchone()[0])
    eligible_parents = int(
        output.execute("SELECT count(*) FROM parent_aliases").fetchone()[0]
    )
    excluded_parents = int(output.execute("SELECT count(*) FROM exclusions").fetchone()[0])
    raw_status_distribution = _distribution(output, "stereo_status")
    generation_status_distribution = _distribution(output, "generation_stereo_status")
    if set(generation_status_distribution) - {"none", "fully_specified"}:
        raise BuildError("Generation index still contains assignable ambiguous stereo")

    summary: dict[str, object] = {
        **metadata,
        "source_unique_ligand_count": source_ligands,
        "source_ambiguous_ligand_count": source_ambiguous,
        "stereo_resolution_counts": dict(sorted(counts.items())),
        "unique_ligand_count": unique_ligands,
        "stereo_resolution_collision_count": source_ligands - unique_ligands,
        "eligible_parent_count": eligible_parents,
        "deduplicated_parent_count": eligible_parents - unique_ligands,
        "excluded_parent_count": excluded_parents,
        "heavy_atom_distribution": _distribution(output, "heavy_atom_count"),
        "rotatable_bond_distribution": _distribution(output, "rotatable_bond_count"),
        "stereo_status_distribution": raw_status_distribution,
        "generation_stereo_status_distribution": generation_status_distribution,
        "export_counts": export_counts,
        "elapsed_seconds": time.time() - started,
    }
    output.execute(
        "INSERT INTO metadata(key,value) VALUES (?,?)",
        ("build_summary", json.dumps(summary, sort_keys=True)),
    )
    output.commit()
    output.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    output.close()
    source.close()

    policy = yaml.safe_load(policy_path.read_text(encoding="utf-8"))
    policy = metadata["policy"]
    (work_dir / "selection_policy.yaml").write_text(
        yaml.safe_dump(policy, sort_keys=False), encoding="utf-8"
    )
    shutil.copyfile(vocab_path, work_dir / "qwen_fsq_vocab.json")
    summary["files"] = {}
    for path in sorted(work_dir.iterdir()):
        if path.name == "build_summary.json" or not path.is_file():
            continue
        summary["files"][path.name] = {
            "bytes": path.stat().st_size,
            "sha256": _sha256(path),
        }
    (work_dir / "build_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if export_counts["generation_index_rows"] != unique_ligands:
        raise BuildError("Generator CSV row count does not match resolved ligand count")
    if export_counts["generation_smiles_rows"] != unique_ligands:
        raise BuildError("Generator SMILES row count does not match resolved ligand count")
    if work_dir.parent == output_dir.parent:
        work_dir.rename(output_dir)
    else:
        publish_dir = output_dir.with_name(f".{output_dir.name}.publishing-{os.getpid()}")
        if publish_dir.exists():
            raise BuildError(f"Temporary publish directory already exists: {publish_dir}")
        shutil.copytree(work_dir, publish_dir)
        for source_file in sorted(work_dir.iterdir()):
            if not source_file.is_file():
                continue
            copied_file = publish_dir / source_file.name
            if _sha256(source_file) != _sha256(copied_file):
                raise BuildError(f"Scratch publication checksum mismatch: {source_file.name}")
        publish_dir.rename(output_dir)
        shutil.rmtree(work_dir)
    return summary

