"""Reproducible ChEMBL parent-molecule index construction.

The source release is treated as a relational database, not a flat list of
SMILES. Submitted salts and other alternative forms are first mapped to their
ChEMBL parent. The resulting parent structures are validated against the
actual Qwen-FSQ vocabulary and the LoQI graph contract, then deduplicated by
RDKit canonical isomeric SMILES.
"""

from __future__ import annotations

import ast
import csv
import gzip
import hashlib
import json
import multiprocessing as mp
import os
import shutil
import sqlite3
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import yaml
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import Descriptors, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config" / "chembl34_generation_index.yaml"
ARCHIVE_SHA256 = "7d40409e4f31440674a79e26db628015e82b85b056a7d8234efe9c95b6cbd8e7"
SOURCE_COLUMNS = (
    "parent_molregno",
    "parent_chembl_id",
    "source_canonical_smiles",
    "standard_inchi_key",
    "pref_name",
    "max_phase",
    "therapeutic_flag",
    "dosed_ingredient",
    "first_approval",
    "natural_product",
    "molecule_type",
    "structure_type",
    "source_form_count",
    "compound_record_count",
    "activity_count",
    "chembl_mw_freebase",
    "chembl_alogp",
    "chembl_hba",
    "chembl_hbd",
    "chembl_psa",
    "chembl_rtb",
    "chembl_num_ro5_violations",
    "chembl_qed_weighted",
    "chembl_molecular_species",
)


class BuildError(RuntimeError):
    """The index cannot be built without violating its data contract."""


@dataclass(frozen=True)
class IndexPolicy:
    index_version: str
    source_release: str
    molecule_types: tuple[str, ...]
    structure_types: tuple[str, ...]
    allowed_elements: frozenset[str]
    min_heavy_atoms: int
    max_heavy_atoms: int
    max_rotatable_bonds: int
    max_molecular_weight: float
    max_total_atoms_with_hydrogen: int
    loqi_allowed_atom_formal_charges: frozenset[int]
    qwen_fsq_max_tokens: int
    reject_disconnected: bool
    reject_radicals: bool

    def serializable(self) -> dict[str, object]:
        payload = asdict(self)
        payload["molecule_types"] = list(self.molecule_types)
        payload["structure_types"] = list(self.structure_types)
        payload["allowed_elements"] = sorted(self.allowed_elements)
        payload["loqi_allowed_atom_formal_charges"] = sorted(
            self.loqi_allowed_atom_formal_charges
        )
        return payload


def load_index_policy(path: Path = DEFAULT_CONFIG) -> IndexPolicy:
    """Load and type-check the frozen selection policy."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise BuildError(f"Index policy must be a mapping: {path}")
    try:
        return IndexPolicy(
            index_version=str(raw["index_version"]),
            source_release=str(raw["source_release"]),
            molecule_types=tuple(str(value) for value in raw["molecule_types"]),
            structure_types=tuple(str(value) for value in raw["structure_types"]),
            allowed_elements=frozenset(str(value) for value in raw["allowed_elements"]),
            min_heavy_atoms=int(raw["min_heavy_atoms"]),
            max_heavy_atoms=int(raw["max_heavy_atoms"]),
            max_rotatable_bonds=int(raw["max_rotatable_bonds"]),
            max_molecular_weight=float(raw["max_molecular_weight"]),
            max_total_atoms_with_hydrogen=int(raw["max_total_atoms_with_hydrogen"]),
            loqi_allowed_atom_formal_charges=frozenset(
                int(value) for value in raw["loqi_allowed_atom_formal_charges"]
            ),
            qwen_fsq_max_tokens=int(raw["qwen_fsq_max_tokens"]),
            reject_disconnected=bool(raw["reject_disconnected"]),
            reject_radicals=bool(raw["reject_radicals"]),
        )
    except KeyError as exc:
        raise BuildError(f"Missing policy key {exc.args[0]!r} in {path}") from exc


def load_python_list_constant(path: Path, name: str = "VOCAB") -> tuple[str, ...]:
    """Read a literal list from Python source without importing model code."""
    source = Path(path).read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(target, ast.Name) and target.id == name for target in targets):
                value_node = node.value
                value = ast.literal_eval(value_node)
                if not isinstance(value, (list, tuple)) or not all(
                    isinstance(token, str) for token in value
                ):
                    break
                if len(value) != len(set(value)):
                    raise BuildError(f"{name} contains duplicate tokens in {path}")
                return tuple(value)
    raise BuildError(f"Could not find a literal string list named {name!r} in {path}")


def _sha256(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _json_hash(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _source_query(policy: IndexPolicy, include_activity_counts: bool) -> tuple[str, list[str]]:
    molecule_marks = ",".join("?" for _ in policy.molecule_types)
    structure_marks = ",".join("?" for _ in policy.structure_types)
    query = f"""
        SELECT p.molregno,
               p.chembl_id,
               cs.canonical_smiles,
               cs.standard_inchi_key,
               p.pref_name,
               p.max_phase,
               p.therapeutic_flag,
               p.dosed_ingredient,
               p.first_approval,
               p.natural_product,
               p.molecule_type,
               p.structure_type,
               -1,
               -1,
               -1,
               cp.mw_freebase,
               cp.alogp,
               cp.hba,
               cp.hbd,
               cp.psa,
               cp.rtb,
               cp.num_ro5_violations,
               cp.qed_weighted,
               cp.molecular_species
        FROM molecule_dictionary p
        LEFT JOIN molecule_hierarchy own_hierarchy ON own_hierarchy.molregno = p.molregno
        JOIN compound_structures cs ON cs.molregno = p.molregno
        LEFT JOIN compound_properties cp ON cp.molregno = p.molregno
        WHERE coalesce(own_hierarchy.parent_molregno, p.molregno) = p.molregno
          AND p.molecule_type IN ({molecule_marks})
          AND p.structure_type IN ({structure_marks})
          AND cs.canonical_smiles IS NOT NULL
          AND trim(cs.canonical_smiles) != ''
        ORDER BY p.molregno
    """
    return query, [*policy.molecule_types, *policy.structure_types]


def _enrich_alias_stats(
    output: sqlite3.Connection,
    source_db: Path,
    *,
    include_activity_counts: bool,
) -> None:
    """Add family, record, and optional activity counts after chemistry."""
    print("enrichment: mapping accepted parents to ChEMBL family forms", flush=True)
    output.execute("PRAGMA temp_store=MEMORY")
    output.execute("ATTACH DATABASE ? AS chembl", (f"file:{source_db}?mode=ro",))
    output.executescript(
        """
        CREATE TEMP TABLE selected_forms (
            molregno INTEGER PRIMARY KEY,
            parent_molregno INTEGER NOT NULL
        );
        INSERT INTO selected_forms(molregno,parent_molregno)
        SELECT h.molregno, h.parent_molregno
        FROM chembl.molecule_hierarchy h
        JOIN main.parent_aliases p ON p.parent_molregno=h.parent_molregno;
        INSERT OR IGNORE INTO selected_forms(molregno,parent_molregno)
        SELECT parent_molregno, parent_molregno FROM main.parent_aliases;
        CREATE INDEX selected_forms_parent_idx ON selected_forms(parent_molregno);

        CREATE TEMP TABLE family_stats AS
        SELECT parent_molregno, count(*) AS source_form_count
        FROM selected_forms GROUP BY parent_molregno;
        CREATE UNIQUE INDEX family_stats_parent_idx ON family_stats(parent_molregno);

        CREATE TEMP TABLE record_stats AS
        SELECT forms.parent_molregno, count(records.record_id) AS record_count
        FROM selected_forms forms
        JOIN chembl.compound_records records ON records.molregno=forms.molregno
        GROUP BY forms.parent_molregno;
        CREATE UNIQUE INDEX record_stats_parent_idx ON record_stats(parent_molregno);

        UPDATE main.parent_aliases
        SET source_form_count=coalesce(
                (SELECT source_form_count FROM family_stats s
                 WHERE s.parent_molregno=parent_aliases.parent_molregno), 1
            ),
            compound_record_count=coalesce(
                (SELECT record_count FROM record_stats s
                 WHERE s.parent_molregno=parent_aliases.parent_molregno), 0
            );
        """
    )
    if include_activity_counts:
        print("enrichment: counting activities across accepted parent families", flush=True)
        output.executescript(
            """
            CREATE TEMP TABLE activity_stats AS
            SELECT forms.parent_molregno, count(activities.activity_id) AS activity_count
            FROM selected_forms forms
            JOIN chembl.activities activities ON activities.molregno=forms.molregno
            GROUP BY forms.parent_molregno;
            CREATE UNIQUE INDEX activity_stats_parent_idx ON activity_stats(parent_molregno);
            UPDATE main.parent_aliases
            SET activity_count=coalesce(
                (SELECT activity_count FROM activity_stats s
                 WHERE s.parent_molregno=parent_aliases.parent_molregno), 0
            );
            """
        )
    output.commit()
    output.execute("DETACH DATABASE chembl")
    print("enrichment: complete", flush=True)


def _tokenize_canonical_smiles(smiles: str) -> list[tuple[bool, str]]:
    """Tokenize the subset emitted by RDKit's canonical SMILES writer."""
    tokens: list[tuple[bool, str]] = []
    index = 0
    while index < len(smiles):
        char = smiles[index]
        if char == "[":
            end = smiles.find("]", index + 1)
            if end < 0:
                raise ValueError("unmatched '['")
            tokens.append((True, smiles[index : end + 1]))
            index = end + 1
        elif char == "%":
            end = index + 1
            while end < len(smiles) and smiles[end].isdigit():
                end += 1
            if end - index < 3:
                raise ValueError("invalid percent ring token")
            tokens.append((False, smiles[index:end]))
            index = end
        elif char in "=#:/\\-()." or char.isdigit():
            tokens.append((False, char))
            index += 1
        elif smiles.startswith("Cl", index) or smiles.startswith("Br", index):
            tokens.append((True, smiles[index : index + 2]))
            index += 2
        elif char in "BCNOPSFIbcnops":
            tokens.append((True, char))
            index += 1
        else:
            raise ValueError(f"unrecognized SMILES character {char!r} at {index}")
    return tokens


def _qwen_tokens(canonical_smiles: str) -> list[str]:
    return [
        token if token.startswith("[") or not is_atom else f"[{token}]"
        for is_atom, token in _tokenize_canonical_smiles(canonical_smiles)
    ]


_WORKER_POLICY: IndexPolicy | None = None
_WORKER_VOCAB: frozenset[str] = frozenset()


def _init_worker(policy: IndexPolicy, vocab: frozenset[str]) -> None:
    global _WORKER_POLICY, _WORKER_VOCAB
    _WORKER_POLICY = policy
    _WORKER_VOCAB = vocab
    RDLogger.DisableLog("rdApp.*")


def _stereo_counts(mol: Chem.Mol) -> tuple[int, int, int, int, str]:
    atom_specified = atom_unspecified = bond_specified = bond_unspecified = 0
    for stereo in Chem.FindPotentialStereo(mol):
        specified = str(stereo.specified) == "Specified"
        if str(stereo.type) == "Atom_Tetrahedral":
            atom_specified += int(specified)
            atom_unspecified += int(not specified)
        elif str(stereo.type) == "Bond_Double":
            bond_specified += int(specified)
            bond_unspecified += int(not specified)
    specified = atom_specified + bond_specified
    unspecified = atom_unspecified + bond_unspecified
    if specified + unspecified == 0:
        status = "none"
    elif unspecified == 0:
        status = "fully_specified"
    elif specified == 0:
        status = "unspecified"
    else:
        status = "partially_specified"
    return atom_specified, atom_unspecified, bond_specified, bond_unspecified, status


def _excluded(source: Sequence[object], reason: str, detail: str, **values: object) -> dict[str, object]:
    result = {name: source[index] for index, name in enumerate(SOURCE_COLUMNS)}
    result.update(
        status="excluded",
        exclusion_reason=reason,
        exclusion_detail=detail,
        canonical_isomeric_smiles=values.pop("canonical_isomeric_smiles", None),
        **values,
    )
    return result


def _process_candidate(source: Sequence[object]) -> dict[str, object]:
    if _WORKER_POLICY is None:
        raise RuntimeError("Index worker was not initialized")
    policy = _WORKER_POLICY
    raw_smiles = str(source[2]).strip()
    mol = Chem.MolFromSmiles(raw_smiles)
    if mol is None:
        return _excluded(source, "unparseable_smiles", "RDKit MolFromSmiles returned None")
    try:
        Chem.SanitizeMol(mol)
    except Exception as exc:
        return _excluded(source, "unsanitizable_smiles", str(exc))

    fragments = len(Chem.GetMolFrags(mol))
    if policy.reject_disconnected and fragments != 1:
        return _excluded(source, "disconnected_parent", f"{fragments} fragments")

    elements = sorted({atom.GetSymbol() for atom in mol.GetAtoms()})
    unsupported = sorted(set(elements) - policy.allowed_elements)
    if unsupported:
        return _excluded(source, "unsupported_element", ",".join(unsupported))
    if policy.reject_radicals and any(atom.GetNumRadicalElectrons() for atom in mol.GetAtoms()):
        return _excluded(source, "radical", "one or more atoms have radical electrons")

    unsupported_charges = sorted(
        {
            atom.GetFormalCharge()
            for atom in mol.GetAtoms()
            if atom.GetFormalCharge() not in policy.loqi_allowed_atom_formal_charges
        }
    )
    if unsupported_charges:
        return _excluded(
            source,
            "loqi_unsupported_atom_charge",
            ",".join(str(value) for value in unsupported_charges),
        )

    canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    roundtrip = Chem.MolFromSmiles(canonical)
    if roundtrip is None:
        return _excluded(
            source,
            "canonical_roundtrip_failed",
            canonical,
            canonical_isomeric_smiles=canonical,
        )
    mol = roundtrip
    heavy_atoms = sum(atom.GetAtomicNum() > 1 for atom in mol.GetAtoms())
    total_atoms = Chem.AddHs(mol).GetNumAtoms()
    rotatable_bonds = int(
        rdMolDescriptors.CalcNumRotatableBonds(
            mol, rdMolDescriptors.NumRotatableBondsOptions.Strict
        )
    )
    molecular_weight = float(Descriptors.MolWt(mol))
    common = {
        "canonical_isomeric_smiles": canonical,
        "heavy_atom_count": heavy_atoms,
        "total_atom_count_with_hydrogen": total_atoms,
        "rotatable_bond_count": rotatable_bonds,
        "molecular_weight": molecular_weight,
    }
    if heavy_atoms < policy.min_heavy_atoms:
        return _excluded(source, "below_min_heavy_atoms", str(heavy_atoms), **common)
    if heavy_atoms > policy.max_heavy_atoms:
        return _excluded(source, "above_max_heavy_atoms", str(heavy_atoms), **common)
    if rotatable_bonds > policy.max_rotatable_bonds:
        return _excluded(source, "above_max_rotatable_bonds", str(rotatable_bonds), **common)
    if molecular_weight > policy.max_molecular_weight:
        return _excluded(source, "above_max_molecular_weight", f"{molecular_weight:.6f}", **common)
    if total_atoms > policy.max_total_atoms_with_hydrogen:
        return _excluded(source, "above_loqi_atom_limit", str(total_atoms), **common)

    try:
        qwen_tokens = _qwen_tokens(canonical)
    except ValueError as exc:
        return _excluded(source, "qwen_fsq_tokenization_failed", str(exc), **common)
    missing_tokens = sorted(set(qwen_tokens) - _WORKER_VOCAB)
    if missing_tokens:
        return _excluded(
            source,
            "qwen_fsq_unsupported_token",
            ",".join(missing_tokens),
            qwen_fsq_token_count=len(qwen_tokens),
            **common,
        )
    if len(qwen_tokens) > policy.qwen_fsq_max_tokens:
        return _excluded(
            source,
            "above_qwen_fsq_token_limit",
            str(len(qwen_tokens)),
            qwen_fsq_token_count=len(qwen_tokens),
            **common,
        )

    rings = [tuple(ring) for ring in Chem.GetSymmSSSR(mol)]
    stereo = _stereo_counts(mol)
    smiles_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    result = {name: source[index] for index, name in enumerate(SOURCE_COLUMNS)}
    result.update(
        status="eligible",
        exclusion_reason="",
        exclusion_detail="",
        ligand_id=f"ch34_{smiles_hash[:24]}",
        smiles_sha256=smiles_hash,
        representative_parent_molregno=source[0],
        representative_chembl_id=source[1],
        canonical_isomeric_smiles=canonical,
        canonical_nonisomeric_smiles=Chem.MolToSmiles(
            mol, canonical=True, isomericSmiles=False
        ),
        element_set=",".join(elements),
        formal_charge=int(Chem.GetFormalCharge(mol)),
        heavy_atom_count=heavy_atoms,
        total_atom_count_with_hydrogen=total_atoms,
        rotatable_bond_count=rotatable_bonds,
        ring_count=len(rings),
        max_ring_size=max((len(ring) for ring in rings), default=0),
        molecular_weight=molecular_weight,
        qwen_fsq_token_count=len(qwen_tokens),
        specified_atom_stereo=stereo[0],
        unspecified_atom_stereo=stereo[1],
        specified_double_bond_stereo=stereo[2],
        unspecified_double_bond_stereo=stereo[3],
        stereo_status=stereo[4],
    )
    return result


def _create_output_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        PRAGMA journal_mode=WAL;
        PRAGMA synchronous=NORMAL;
        CREATE TABLE metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        CREATE TABLE ligands (
            ligand_id TEXT PRIMARY KEY,
            smiles_sha256 TEXT NOT NULL UNIQUE,
            canonical_isomeric_smiles TEXT NOT NULL UNIQUE,
            canonical_nonisomeric_smiles TEXT NOT NULL,
            representative_parent_molregno INTEGER NOT NULL,
            representative_chembl_id TEXT NOT NULL,
            standard_inchi_key TEXT,
            element_set TEXT NOT NULL,
            formal_charge INTEGER NOT NULL,
            heavy_atom_count INTEGER NOT NULL,
            total_atom_count_with_hydrogen INTEGER NOT NULL,
            rotatable_bond_count INTEGER NOT NULL,
            ring_count INTEGER NOT NULL,
            max_ring_size INTEGER NOT NULL,
            molecular_weight REAL NOT NULL,
            qwen_fsq_token_count INTEGER NOT NULL,
            specified_atom_stereo INTEGER NOT NULL,
            unspecified_atom_stereo INTEGER NOT NULL,
            specified_double_bond_stereo INTEGER NOT NULL,
            unspecified_double_bond_stereo INTEGER NOT NULL,
            stereo_status TEXT NOT NULL
        );
        CREATE TABLE parent_aliases (
            parent_molregno INTEGER PRIMARY KEY,
            parent_chembl_id TEXT NOT NULL UNIQUE,
            ligand_id TEXT NOT NULL REFERENCES ligands(ligand_id),
            source_canonical_smiles TEXT NOT NULL,
            standard_inchi_key TEXT,
            pref_name TEXT,
            max_phase REAL,
            therapeutic_flag INTEGER NOT NULL,
            dosed_ingredient INTEGER NOT NULL,
            first_approval INTEGER,
            natural_product INTEGER NOT NULL,
            source_form_count INTEGER NOT NULL,
            compound_record_count INTEGER NOT NULL,
            activity_count INTEGER NOT NULL,
            chembl_mw_freebase REAL,
            chembl_alogp REAL,
            chembl_hba INTEGER,
            chembl_hbd INTEGER,
            chembl_psa REAL,
            chembl_rtb INTEGER,
            chembl_num_ro5_violations INTEGER,
            chembl_qed_weighted REAL,
            chembl_molecular_species TEXT
        );
        CREATE INDEX parent_aliases_ligand_idx ON parent_aliases(ligand_id);
        CREATE TABLE exclusions (
            parent_molregno INTEGER PRIMARY KEY,
            parent_chembl_id TEXT NOT NULL,
            source_canonical_smiles TEXT,
            canonical_isomeric_smiles TEXT,
            exclusion_reason TEXT NOT NULL,
            exclusion_detail TEXT,
            heavy_atom_count INTEGER,
            total_atom_count_with_hydrogen INTEGER,
            rotatable_bond_count INTEGER,
            molecular_weight REAL,
            qwen_fsq_token_count INTEGER
        );
        CREATE INDEX exclusions_reason_idx ON exclusions(exclusion_reason);
        """
    )


_LIGAND_INSERT = """
    INSERT OR IGNORE INTO ligands VALUES (
        :ligand_id, :smiles_sha256, :canonical_isomeric_smiles,
        :canonical_nonisomeric_smiles, :representative_parent_molregno,
        :representative_chembl_id,
        :standard_inchi_key, :element_set, :formal_charge, :heavy_atom_count,
        :total_atom_count_with_hydrogen, :rotatable_bond_count, :ring_count,
        :max_ring_size, :molecular_weight, :qwen_fsq_token_count,
        :specified_atom_stereo, :unspecified_atom_stereo,
        :specified_double_bond_stereo, :unspecified_double_bond_stereo,
        :stereo_status
    )
"""

_ALIAS_INSERT = """
    INSERT INTO parent_aliases VALUES (
        :parent_molregno, :parent_chembl_id, :ligand_id,
        :source_canonical_smiles, :standard_inchi_key, :pref_name, :max_phase,
        :therapeutic_flag, :dosed_ingredient, :first_approval, :natural_product,
        :source_form_count, :compound_record_count, :activity_count,
        :chembl_mw_freebase, :chembl_alogp, :chembl_hba, :chembl_hbd,
        :chembl_psa, :chembl_rtb, :chembl_num_ro5_violations,
        :chembl_qed_weighted, :chembl_molecular_species
    )
"""

_EXCLUSION_INSERT = """
    INSERT INTO exclusions VALUES (
        :parent_molregno, :parent_chembl_id, :source_canonical_smiles,
        :canonical_isomeric_smiles, :exclusion_reason, :exclusion_detail,
        :heavy_atom_count, :total_atom_count_with_hydrogen,
        :rotatable_bond_count, :molecular_weight, :qwen_fsq_token_count
    )
"""


def _with_defaults(result: dict[str, object], columns: Sequence[str]) -> dict[str, object]:
    return {column: result.get(column) for column in columns}


def _iter_processed(
    rows: Iterable[Sequence[object]],
    policy: IndexPolicy,
    vocab: frozenset[str],
    workers: int,
) -> Iterator[dict[str, object]]:
    if workers == 1:
        _init_worker(policy, vocab)
        yield from map(_process_candidate, rows)
        return
    context = mp.get_context("fork")
    with context.Pool(
        processes=workers,
        initializer=_init_worker,
        initargs=(policy, vocab),
    ) as pool:
        yield from pool.imap(_process_candidate, rows, chunksize=256)


def _write_csv_gz(path: Path, columns: Sequence[str], rows: Iterable[Sequence[object]]) -> int:
    count = 0
    with gzip.open(path, "wt", encoding="utf-8", newline="", compresslevel=6) as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for row in rows:
            writer.writerow(row)
            count += 1
    return count


def _export_outputs(connection: sqlite3.Connection, output_dir: Path) -> dict[str, int]:
    export_columns = (
        "generation_index",
        "ligand_id",
        "representative_chembl_id",
        "canonical_isomeric_smiles",
        "canonical_nonisomeric_smiles",
        "smiles_sha256",
        "heavy_atom_count",
        "total_atom_count_with_hydrogen",
        "rotatable_bond_count",
        "ring_count",
        "max_ring_size",
        "molecular_weight",
        "formal_charge",
        "element_set",
        "qwen_fsq_token_count",
        "stereo_status",
        "specified_atom_stereo",
        "unspecified_atom_stereo",
        "specified_double_bond_stereo",
        "unspecified_double_bond_stereo",
        "chembl_parent_count",
        "chembl_source_form_count",
        "chembl_compound_record_count",
        "chembl_activity_count",
        "max_phase",
        "therapeutic_flag",
        "dosed_ingredient",
        "first_approval",
        "natural_product",
        "chembl_alogp",
        "chembl_hba",
        "chembl_hbd",
        "chembl_psa",
        "chembl_num_ro5_violations",
        "chembl_qed_weighted",
        "chembl_molecular_species",
    )
    query = """
        SELECT row_number() OVER (
                   ORDER BY l.heavy_atom_count, l.qwen_fsq_token_count, l.ligand_id
               ) - 1 AS generation_index,
               l.ligand_id,
               l.representative_chembl_id,
               l.canonical_isomeric_smiles,
               l.canonical_nonisomeric_smiles,
               l.smiles_sha256,
               l.heavy_atom_count,
               l.total_atom_count_with_hydrogen,
               l.rotatable_bond_count,
               l.ring_count,
               l.max_ring_size,
               l.molecular_weight,
               l.formal_charge,
               l.element_set,
               l.qwen_fsq_token_count,
               l.stereo_status,
               l.specified_atom_stereo,
               l.unspecified_atom_stereo,
               l.specified_double_bond_stereo,
               l.unspecified_double_bond_stereo,
               count(a.parent_molregno),
               sum(a.source_form_count),
               sum(a.compound_record_count),
               CASE WHEN min(a.activity_count) < 0 THEN -1 ELSE sum(a.activity_count) END,
               max(a.max_phase),
               max(a.therapeutic_flag),
               max(a.dosed_ingredient),
               min(a.first_approval),
               max(a.natural_product),
               max(CASE WHEN a.parent_chembl_id=l.representative_chembl_id THEN a.chembl_alogp END),
               max(CASE WHEN a.parent_chembl_id=l.representative_chembl_id THEN a.chembl_hba END),
               max(CASE WHEN a.parent_chembl_id=l.representative_chembl_id THEN a.chembl_hbd END),
               max(CASE WHEN a.parent_chembl_id=l.representative_chembl_id THEN a.chembl_psa END),
               max(CASE WHEN a.parent_chembl_id=l.representative_chembl_id THEN a.chembl_num_ro5_violations END),
               max(CASE WHEN a.parent_chembl_id=l.representative_chembl_id THEN a.chembl_qed_weighted END),
               max(CASE WHEN a.parent_chembl_id=l.representative_chembl_id THEN a.chembl_molecular_species END)
        FROM ligands l
        JOIN parent_aliases a ON a.ligand_id=l.ligand_id
        GROUP BY l.ligand_id
        ORDER BY l.heavy_atom_count, l.qwen_fsq_token_count, l.ligand_id
    """
    csv_count = _write_csv_gz(
        output_dir / "generation_index.csv.gz",
        export_columns,
        connection.execute(query),
    )
    smiles_count = 0
    with (output_dir / "generation_smiles.smi").open("w", encoding="utf-8", newline="") as handle:
        for ligand_id, smiles in connection.execute(
            """
            SELECT ligand_id, canonical_isomeric_smiles
            FROM ligands
            ORDER BY heavy_atom_count, qwen_fsq_token_count, ligand_id
            """
        ):
            handle.write(f"{smiles}\t{ligand_id}\n")
            smiles_count += 1
    alias_columns = [row[1] for row in connection.execute("PRAGMA table_info(parent_aliases)")]
    alias_count = _write_csv_gz(
        output_dir / "parent_aliases.csv.gz",
        alias_columns,
        connection.execute("SELECT * FROM parent_aliases ORDER BY parent_molregno"),
    )
    exclusion_columns = [row[1] for row in connection.execute("PRAGMA table_info(exclusions)")]
    exclusion_count = _write_csv_gz(
        output_dir / "exclusions.csv.gz",
        exclusion_columns,
        connection.execute("SELECT * FROM exclusions ORDER BY parent_molregno"),
    )
    return {
        "generation_index_rows": csv_count,
        "generation_smiles_rows": smiles_count,
        "parent_alias_rows": alias_count,
        "exclusion_rows": exclusion_count,
    }


def _distribution(connection: sqlite3.Connection, column: str) -> dict[str, int]:
    return {
        str(value): int(count)
        for value, count in connection.execute(
            f"SELECT {column}, count(*) FROM ligands GROUP BY {column} ORDER BY {column}"
        )
    }


def _source_release_counts(source: sqlite3.Connection, policy: IndexPolicy) -> dict[str, int]:
    molecule_marks = ",".join("?" for _ in policy.molecule_types)
    return {
        "molecule_dictionary_rows": int(
            source.execute("SELECT count(*) FROM molecule_dictionary").fetchone()[0]
        ),
        "compound_structure_rows": int(
            source.execute("SELECT count(*) FROM compound_structures").fetchone()[0]
        ),
        "selected_molecule_type_rows": int(
            source.execute(
                f"SELECT count(*) FROM molecule_dictionary WHERE molecule_type IN ({molecule_marks})",
                policy.molecule_types,
            ).fetchone()[0]
        ),
        "non_self_hierarchy_rows": int(
            source.execute(
                "SELECT count(*) FROM molecule_hierarchy WHERE parent_molregno != molregno"
            ).fetchone()[0]
        ),
    }


def build_chembl34_index(
    source_db: Path,
    output_dir: Path,
    *,
    policy: IndexPolicy,
    qwen_vocab: Sequence[str],
    workers: int = 1,
    include_activity_counts: bool = True,
    limit: int | None = None,
    progress_every: int = 50_000,
    provenance: dict[str, object] | None = None,
) -> dict[str, object]:
    """Build the master SQLite index and generator-ready exports.

    ``output_dir`` must not already exist. Work happens in a sibling temporary
    directory and is renamed only after validation and export complete.
    """
    source_db = Path(source_db).resolve()
    output_dir = Path(output_dir).resolve()
    if not source_db.is_file():
        raise BuildError(f"ChEMBL SQLite database does not exist: {source_db}")
    if output_dir.exists():
        raise BuildError(f"Refusing to replace existing output directory: {output_dir}")
    if workers < 1:
        raise BuildError("workers must be at least 1")
    vocab = frozenset(str(token) for token in qwen_vocab)
    if not vocab:
        raise BuildError("Qwen FSQ vocabulary is empty")

    started = time.time()
    work_dir = output_dir.with_name(f".{output_dir.name}.building-{os.getpid()}")
    if work_dir.exists():
        raise BuildError(f"Temporary build directory already exists: {work_dir}")
    work_dir.mkdir(parents=True)
    output_db = work_dir / "chembl34_generation_index.sqlite"
    # multiprocessing.Pool consumes its input iterator in a feeder thread.
    # Only that thread reads this connection after the cursor is created.
    source = sqlite3.connect(
        f"file:{source_db}?mode=ro", uri=True, check_same_thread=False
    )
    source.execute("PRAGMA query_only=ON")
    # Enable URI handling explicitly for the read-only source ATTACH below.
    output = sqlite3.connect(output_db.as_uri(), uri=True)
    _create_output_schema(output)
    release_counts = _source_release_counts(source, policy)
    query, parameters = _source_query(policy, include_activity_counts)
    if limit is not None:
        if limit < 1:
            raise BuildError("limit must be positive")
        query += " LIMIT ?"
        parameters.append(limit)
    cursor = source.execute(query, parameters)

    ligand_columns = tuple(row[1] for row in output.execute("PRAGMA table_info(ligands)"))
    alias_columns = tuple(row[1] for row in output.execute("PRAGMA table_info(parent_aliases)"))
    exclusion_columns = tuple(row[1] for row in output.execute("PRAGMA table_info(exclusions)"))
    counts: Counter[str] = Counter()
    exclusions: Counter[str] = Counter()
    rows = (tuple(row) for row in cursor)
    for result in _iter_processed(rows, policy, vocab, workers):
        counts["candidate_parents"] += 1
        if result["status"] == "eligible":
            output.execute(_LIGAND_INSERT, _with_defaults(result, ligand_columns))
            existing = output.execute(
                "SELECT smiles_sha256 FROM ligands WHERE ligand_id=?",
                (result["ligand_id"],),
            ).fetchone()
            if existing is None or existing[0] != result["smiles_sha256"]:
                raise BuildError(f"Ligand hash collision for {result['ligand_id']}")
            output.execute(_ALIAS_INSERT, _with_defaults(result, alias_columns))
            counts["eligible_parent_rows"] += 1
        else:
            output.execute(_EXCLUSION_INSERT, _with_defaults(result, exclusion_columns))
            exclusions[str(result["exclusion_reason"])] += 1
        if counts["candidate_parents"] % 5_000 == 0:
            output.commit()
        if progress_every and counts["candidate_parents"] % progress_every == 0:
            ligand_count = output.execute("SELECT count(*) FROM ligands").fetchone()[0]
            elapsed = max(time.time() - started, 1e-6)
            print(
                f"processed={counts['candidate_parents']:,} "
                f"eligible_parents={counts['eligible_parent_rows']:,} "
                f"unique_ligands={ligand_count:,} "
                f"excluded={sum(exclusions.values()):,} "
                f"rate={counts['candidate_parents']/elapsed:,.0f}/s",
                flush=True,
            )
    output.commit()
    unique_ligands = int(output.execute("SELECT count(*) FROM ligands").fetchone()[0])
    eligible_parents = int(output.execute("SELECT count(*) FROM parent_aliases").fetchone()[0])
    excluded_parents = int(output.execute("SELECT count(*) FROM exclusions").fetchone()[0])
    if counts["candidate_parents"] != eligible_parents + excluded_parents:
        raise BuildError("Candidate accounting mismatch")
    if not limit and counts["candidate_parents"] == 0:
        raise BuildError("The source query returned no candidate parents")

    _enrich_alias_stats(
        output,
        source_db,
        include_activity_counts=include_activity_counts,
    )

    metadata = {
        "index_version": policy.index_version,
        "source_release": policy.source_release,
        "source_db": str(source_db),
        "source_db_size": source_db.stat().st_size,
        "official_source_archive_sha256": ARCHIVE_SHA256,
        "rdkit_version": rdBase.rdkitVersion,
        "python_version": sys.version.split()[0],
        "policy": policy.serializable(),
        "policy_sha256": _json_hash(policy.serializable()),
        "qwen_vocab_size": len(vocab),
        "qwen_vocab_sha256": _json_hash(list(qwen_vocab)),
        "include_activity_counts": include_activity_counts,
        "limit": limit,
        **(provenance or {}),
    }
    output.executemany(
        "INSERT INTO metadata(key,value) VALUES (?,?)",
        ((key, json.dumps(value, sort_keys=True)) for key, value in metadata.items()),
    )
    output.commit()
    export_counts = _export_outputs(output, work_dir)
    summary: dict[str, object] = {
        **metadata,
        "release_counts": release_counts,
        "candidate_parent_count": int(counts["candidate_parents"]),
        "eligible_parent_count": eligible_parents,
        "unique_ligand_count": unique_ligands,
        "deduplicated_parent_count": eligible_parents - unique_ligands,
        "excluded_parent_count": excluded_parents,
        "exclusion_counts": dict(sorted(exclusions.items())),
        "heavy_atom_distribution": _distribution(output, "heavy_atom_count"),
        "rotatable_bond_distribution": _distribution(output, "rotatable_bond_count"),
        "stereo_status_distribution": _distribution(output, "stereo_status"),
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

    (work_dir / "selection_policy.yaml").write_text(
        yaml.safe_dump(policy.serializable(), sort_keys=False), encoding="utf-8"
    )
    (work_dir / "qwen_fsq_vocab.json").write_text(
        json.dumps(list(qwen_vocab), indent=2) + "\n", encoding="utf-8"
    )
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
        raise BuildError("Generator CSV row count does not match unique ligand count")
    if export_counts["generation_smiles_rows"] != unique_ligands:
        raise BuildError("Generator SMILES row count does not match unique ligand count")
    work_dir.rename(output_dir)
    return summary


def copy_policy(path: Path, destination: Path) -> None:
    """Copy a policy byte-for-byte when a caller needs the original YAML."""
    shutil.copyfile(path, destination)
