"""Strict, auditable stereo completion without deleting stereo for model codecs.

Uses new RDKit stereo perception and retains stereo-defining explicit hydrogens.
Selected configurations are reproducible representatives, not experimental facts.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import sqlite3
import sys
import time

from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions

from .builder import (
    BuildError, _create_output_schema, _distribution, _export_outputs,
    _qwen_tokens, _sha256, _stereo_counts, _write_csv_gz,
)


@dataclass(frozen=True)
class StrictStereoPolicy:
    index_version: str = "chembl34-parent-isomeric-explicit-encodable-stereo-v4"
    seed_namespace: str = "chembl34-explicit-encodable-stereo-v4"
    candidate_cap: int = 64
    max_rounds: int = 8
    rdkit_version: str = "2026.09.2"


def unspecified(mol: Chem.Mol) -> int:
    return sum(info.specified != Chem.StereoSpecified.Specified for info in Chem.FindPotentialStereo(mol))


def _unassigned_details(mol: Chem.Mol) -> list[dict]:
    details = []
    for info in Chem.FindPotentialStereo(mol):
        if info.specified == Chem.StereoSpecified.Specified:
            continue
        if info.type.name.startswith("Atom_"):
            atom = mol.GetAtomWithIdx(info.centeredOn)
            center = f"atom:{info.centeredOn}:{atom.GetSymbol()}"
        else:
            bond = mol.GetBondWithIdx(info.centeredOn)
            center = (
                f"bond:{info.centeredOn}:"
                f"{bond.GetBeginAtom().GetSymbol()}-{bond.GetEndAtom().GetSymbol()}"
            )
        details.append({"type": info.type.name, "center": center})
    return details


def connectivity_key(mol: Chem.Mol) -> str:
    copy = Chem.Mol(mol)
    Chem.RemoveStereochemistry(copy)
    copy = Chem.RemoveHs(copy)
    # isomericSmiles=True preserves isotope placement after stereo is removed.
    return Chem.MolToSmiles(copy, canonical=True, isomericSmiles=True)


def _complete_nontetrahedral(mol, seed):
    # These SMILES permutation classes are not handled by EnumerateStereoisomers.
    classes = {
        Chem.StereoType.Atom_SquarePlanar: (Chem.ChiralType.CHI_SQUAREPLANAR, 3),
        Chem.StereoType.Atom_TrigonalBipyramidal: (Chem.ChiralType.CHI_TRIGONALBIPYRAMIDAL, 20),
        Chem.StereoType.Atom_Octahedral: (Chem.ChiralType.CHI_OCTAHEDRAL, 30),
    }
    for info in Chem.FindPotentialStereo(mol):
        if info.specified == Chem.StereoSpecified.Specified or info.type not in classes:
            continue
        tag, permutations = classes[info.type]
        digest = hashlib.sha256(f"{seed}\0{info.centeredOn}\0{info.type}".encode()).digest()
        atom = mol.GetAtomWithIdx(info.centeredOn)
        atom.SetChiralTag(tag)
        atom.SetIntProp("_chiralPermutation", 1 + int.from_bytes(digest[:8], "big") % permutations)


def _pool_batches(pool, function, cursor):
    # Fetch on the main thread; bounded batches avoid SQLite feeder-thread locks
    # when a chemistry exception requires shutting down the multiprocessing pool.
    while batch := cursor.fetchmany(4096):
        yield from pool.map(function, batch, chunksize=128)


def resolve_strict(source_id: str, smiles: str, policy: StrictStereoPolicy) -> dict:
    """Complete every distinct, round-trippable isomeric-SMILES stereo choice.

    ``FindPotentialStereo`` also reports a small number of centres for which
    RDKit cannot produce a distinct stereoisomer (for example symmetric
    guanidines and unsupported low-coordinate P/As/Si cases). Those are
    returned as non-representable residuals instead of being decorated with an
    ``@`` marker that RDKit discards on read-back.
    """
    if policy.candidate_cap < 1 or policy.max_rounds < 1:
        raise ValueError("candidate_cap and max_rounds must be positive")
    previous = Chem.GetUseLegacyStereoPerception()
    previous_nontetrahedral = Chem.GetAllowNontetrahedralChirality()
    Chem.SetUseLegacyStereoPerception(False)
    Chem.SetAllowNontetrahedralChirality(True)
    try:
        original = Chem.MolFromSmiles(smiles)
        if original is None:
            raise BuildError(f"Cannot parse {source_id}")
        remaining = unspecified(original)
        current = smiles
        rounds = candidate_count = 0
        seed = ""
        fixed_point = False
        seen = {current}
        for round_index in range(policy.max_rounds if remaining else 0):
            seed = hashlib.sha256(f"{policy.seed_namespace}\0{source_id}\0{round_index}".encode()).hexdigest()[:16]
            options = StereoEnumerationOptions(onlyUnassigned=True, unique=True, tryEmbedding=False,
                                               maxIsomers=policy.candidate_cap, rand=int(seed, 16))
            candidates = []
            # Full H expansion hides some symmetry-dependent spiro stereo from
            # RDKit perception. Try implicit H first; expand only if unresolved
            # (e.g. primary-imine E/Z requires a stereo-defining explicit H).
            for expand_hydrogens in (False, True):
                expanded = Chem.MolFromSmiles(current)
                if expand_hydrogens:
                    expanded = Chem.AddHs(expanded)
                _complete_nontetrahedral(expanded, seed)
                for candidate in EnumerateStereoisomers(expanded, options=options):
                    text = Chem.MolToSmiles(Chem.RemoveHs(candidate), canonical=True, isomericSmiles=True)
                    parsed = Chem.MolFromSmiles(text)
                    if parsed is None:
                        raise BuildError(f"Candidate failed round trip: {source_id}")
                    count = unspecified(parsed)
                    rank = hashlib.sha256(f"{policy.seed_namespace}\0{source_id}\0{text}".encode()).digest()
                    candidates.append((count, rank, text))
                    candidate_count += 1
                if candidates and min(item[0] for item in candidates) == 0:
                    break
            if not candidates:
                raise BuildError(f"Enumeration returned no candidate: {source_id}")
            best_remaining = min(item[0] for item in candidates)
            unseen = [item for item in candidates if item[0] == best_remaining and item[2] not in seen]
            rounds = round_index + 1
            if best_remaining > remaining or not unseen:
                fixed_point = True
                break
            _, _, best_text = min(unseen, key=lambda item: item[1])
            remaining, current = best_remaining, best_text
            seen.add(current)
            if not remaining:
                break
        final = Chem.MolFromSmiles(current)
        residual_details = _unassigned_details(final)
        if len(residual_details) != remaining:
            raise BuildError(f"Residual stereo accounting changed: {source_id}")
        if remaining and not fixed_point:
            raise BuildError(
                f"{source_id}: {remaining} potential stereoelements remain "
                f"without reaching an enumeration fixed point after {rounds} rounds"
            )
        # RDKit substructure matching does not validate non-tetrahedral chirality.
        # Do not claim to preserve an existing such constraint after reassignment.
        if current != smiles and any(
            info.specified == Chem.StereoSpecified.Specified and
            info.type not in (Chem.StereoType.Atom_Tetrahedral, Chem.StereoType.Bond_Double)
            for info in Chem.FindPotentialStereo(original)
        ):
            raise BuildError(f"Cannot independently audit pre-existing non-tetrahedral stereo: {source_id}")
        if connectivity_key(original) != connectivity_key(final):
            raise BuildError(f"Connectivity/charge/isotope change: {source_id}")
        if not final.HasSubstructMatch(original, useChirality=True):
            raise BuildError(f"Specified source stereo was not preserved: {source_id}")
        return dict(
            smiles=current,
            rounds=rounds,
            candidate_count=candidate_count,
            seed=seed,
            method="source" if current == smiles else "rdkit_seeded_explicit_h_new_perception",
            residual_nonrepresentable_stereo=remaining,
            residual_nonrepresentable_details=residual_details,
            encodable_stereo_complete=True,
        )
    finally:
        Chem.SetUseLegacyStereoPerception(previous)
        Chem.SetAllowNontetrahedralChirality(previous_nontetrahedral)


_POLICY = StrictStereoPolicy()
_VOCAB: frozenset[str] = frozenset()
_COLUMNS: tuple[str, ...] = ()
_TOKEN_LIMIT = 218


def _initialize(policy, vocab, columns, token_limit):
    global _POLICY, _VOCAB, _COLUMNS, _TOKEN_LIMIT
    _POLICY, _VOCAB, _COLUMNS, _TOKEN_LIMIT = policy, vocab, columns, token_limit
    Chem.SetUseLegacyStereoPerception(False)
    Chem.SetAllowNontetrahedralChirality(True)
    RDLogger.DisableLog("rdApp.*")


def _process(row):
    source = dict(zip(_COLUMNS, row, strict=True))
    result = resolve_strict(source["ligand_id"], source["canonical_isomeric_smiles"], _POLICY)
    text = result["smiles"]
    mol = Chem.MolFromSmiles(text)
    stereo = _stereo_counts(mol)
    other = [info for info in Chem.FindPotentialStereo(mol)
             if info.type not in (Chem.StereoType.Atom_Tetrahedral, Chem.StereoType.Bond_Double)]
    specified_other = sum(info.specified == Chem.StereoSpecified.Specified for info in other)
    unspecified_other = len(other) - specified_other
    tokens = _qwen_tokens(text)
    missing = sorted(set(tokens) - _VOCAB)
    digest = hashlib.sha256(text.encode()).hexdigest()
    explicit_h = sum(atom.GetAtomicNum() == 1 for atom in mol.GetAtoms())
    values = dict(source, ligand_id=f"ch34_{digest[:24]}", smiles_sha256=digest,
                  canonical_isomeric_smiles=text,
                  qwen_fsq_token_count=len(tokens), specified_atom_stereo=stereo[0],
                  unspecified_atom_stereo=stereo[1], specified_double_bond_stereo=stereo[2],
                  unspecified_double_bond_stereo=stereo[3], stereo_status=stereo[4])
    if result["method"] != "source":
        values["standard_inchi_key"] = Chem.MolToInchiKey(mol) or None
    if Chem.GetFormalCharge(mol) != source["formal_charge"] or mol.GetNumHeavyAtoms() != source["heavy_atom_count"]:
        raise BuildError(f"Source descriptors changed: {source['ligand_id']}")
    values.update(qwen_fsq_eligible=int(not missing and len(tokens) <= _TOKEN_LIMIT),
                  qwen_unsupported_tokens=json.dumps(missing), explicit_hydrogen_atoms=explicit_h,
                  specified_other_stereo=specified_other,
                  unspecified_other_stereo=unspecified_other,
                  encodable_stereo_complete=1,
                  residual_nonrepresentable_stereo=result["residual_nonrepresentable_stereo"],
                  residual_nonrepresentable_details=json.dumps(
                      result["residual_nonrepresentable_details"], sort_keys=True
                  ))
    if specified_other and not unspecified_other and not stereo[1] and not stereo[3]:
        values["stereo_status"] = "fully_specified"
    mapping = (source["ligand_id"], source["canonical_isomeric_smiles"], values["ligand_id"],
               source["stereo_status"], result["method"], result["seed"], result["rounds"], result["candidate_count"])
    return values, mapping


def _audit_row(row):
    source_id, original_text, resolved_text, stored_residual = row
    original, resolved = Chem.MolFromSmiles(original_text), Chem.MolFromSmiles(resolved_text)
    recomputed = resolve_strict(source_id, original_text, _POLICY)
    if (
        original is None
        or resolved is None
        or recomputed["smiles"] != resolved_text
        or recomputed["residual_nonrepresentable_stereo"] != stored_residual
    ):
        raise BuildError(f"Read-back stereo audit failed: {source_id}")
    if connectivity_key(original) != connectivity_key(resolved) or not resolved.HasSubstructMatch(original, useChirality=True):
        raise BuildError(f"Read-back source-identity/stereo audit failed: {source_id}")
    return 1


def _preflight_row(row):
    try:
        result = resolve_strict(*row, _POLICY)
        return result["residual_nonrepresentable_stereo"], tuple(
            item["type"] for item in result["residual_nonrepresentable_details"]
        ), None
    except Exception as error:
        return 0, (), dict(source_ligand_id=row[0], source_smiles=row[1], error=str(error))


def preflight_strict_index(source_dir: Path, report: Path, *, workers=32, policy=StrictStereoPolicy()):
    """Scan every source record and collect all chemistry errors before writing an index."""
    if report.exists():
        raise BuildError(f"Refusing to overwrite report: {report}")
    if workers < 1 or rdBase.rdkitVersion != policy.rdkit_version:
        raise BuildError(f"Need positive workers and RDKit {policy.rdkit_version}")
    source_db = source_dir.resolve() / "chembl34_generation_index.sqlite"
    source = sqlite3.connect(f"file:{source_db}?mode=ro", uri=True)
    source.execute("PRAGMA query_only=ON")
    source.execute("PRAGMA temp_store=MEMORY")
    expected = source.execute("SELECT count(*) FROM ligands").fetchone()[0]
    rows = source.execute("SELECT ligand_id,canonical_isomeric_smiles FROM ligands ORDER BY representative_parent_molregno,ligand_id")
    started = time.monotonic()
    checked, errors = 0, []
    residual_records = residual_elements = 0
    residual_types = Counter()
    with mp.get_context("fork").Pool(workers, initializer=_initialize,
                                     initargs=(policy, frozenset(), (), 218)) as pool:
        for residual_count, types, error in _pool_batches(pool, _preflight_row, rows):
            checked += 1
            if error is not None:
                errors.append(error)
            if residual_count:
                residual_records += 1
                residual_elements += residual_count
                residual_types.update(types)
            if checked % 50000 == 0:
                print(
                    f"preflight_checked={checked}/{expected} failures={len(errors)} "
                    f"nonrepresentable_records={residual_records} "
                    f"elapsed={time.monotonic()-started:.1f}s",
                    flush=True,
                )
    source.close()
    payload = dict(status="passed" if checked == expected and not errors else "failed",
                   checked=checked, expected=expected, errors=errors,
                   residual_nonrepresentable_records=residual_records,
                   residual_nonrepresentable_stereoelements=residual_elements,
                   residual_nonrepresentable_types=dict(residual_types),
                   policy=asdict(policy), source_db_sha256=_sha256(source_db),
                   implementation_sha256=_sha256(Path(__file__)), elapsed_seconds=time.monotonic()-started)
    report.parent.mkdir(parents=True, exist_ok=True)
    temporary = report.with_suffix(report.suffix + ".partial")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True)+"\n")
    temporary.replace(report)
    print(json.dumps(payload, sort_keys=True), flush=True)
    return payload


def build_strict_index(source_dir: Path, output_dir: Path, *, workers=32,
                       policy=StrictStereoPolicy(), progress_every=50000):
    source_dir, output_dir = source_dir.resolve(), output_dir.resolve()
    if output_dir.exists() or source_dir == output_dir:
        raise BuildError(f"Refusing to overwrite index: {output_dir}")
    if workers < 1 or rdBase.rdkitVersion != policy.rdkit_version:
        raise BuildError(f"Need positive workers and RDKit {policy.rdkit_version}; got {rdBase.rdkitVersion}")
    if shutil.disk_usage(source_dir).free < 20 * 2**30:
        raise BuildError("Less than 20 GiB free on the source/output data filesystem")
    source_db = source_dir / "chembl34_generation_index.sqlite"
    input_hash = _sha256(source_db)
    source = sqlite3.connect(f"file:{source_db}?mode=ro", uri=True, check_same_thread=False)
    source.execute("PRAGMA query_only=ON")
    source.execute("PRAGMA temp_store=MEMORY")
    metadata = {k:json.loads(v) for k,v in source.execute("SELECT key,value FROM metadata")}
    metadata.pop("build_summary", None)
    vocab_list = json.loads((source_dir / "qwen_fsq_vocab.json").read_text())
    columns = tuple(row[1] for row in source.execute("PRAGMA table_info(ligands)"))
    expected = source.execute("SELECT count(*) FROM ligands").fetchone()[0]
    work = output_dir.with_name(f".{output_dir.name}.building-{os.getpid()}")
    work.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    # Pool's feeder thread owns cursor iteration during the read-back audit.
    # Explicit URI support also applies to subsequent read-only ATTACH statements.
    output = sqlite3.connect((work / "chembl34_generation_index.sqlite").as_uri(),
                             uri=True, check_same_thread=False)
    _create_output_schema(output)
    output.executescript("""
        PRAGMA temp_store=MEMORY;
        PRAGMA cache_size=-262144;
        ALTER TABLE ligands ADD COLUMN qwen_fsq_eligible INTEGER NOT NULL;
        ALTER TABLE ligands ADD COLUMN qwen_unsupported_tokens TEXT NOT NULL;
        ALTER TABLE ligands ADD COLUMN explicit_hydrogen_atoms INTEGER NOT NULL;
        ALTER TABLE ligands ADD COLUMN specified_other_stereo INTEGER NOT NULL;
        ALTER TABLE ligands ADD COLUMN unspecified_other_stereo INTEGER NOT NULL;
        ALTER TABLE ligands ADD COLUMN encodable_stereo_complete INTEGER NOT NULL;
        ALTER TABLE ligands ADD COLUMN residual_nonrepresentable_stereo INTEGER NOT NULL;
        ALTER TABLE ligands ADD COLUMN residual_nonrepresentable_details TEXT NOT NULL;
        CREATE TABLE record_assignments (
          source_ligand_id TEXT PRIMARY KEY, source_smiles TEXT NOT NULL,
          resolved_ligand_id TEXT NOT NULL, source_stereo_status TEXT NOT NULL,
          assignment_method TEXT NOT NULL, selection_seed_hex TEXT NOT NULL,
          enumeration_rounds INTEGER NOT NULL, candidates_examined INTEGER NOT NULL);
        CREATE INDEX assignments_resolved_idx ON record_assignments(resolved_ligand_id);
    """)
    output_columns = tuple(row[1] for row in output.execute("PRAGMA table_info(ligands)"))
    insert = f"INSERT OR IGNORE INTO ligands VALUES ({','.join('?' for _ in output_columns)})"
    counts = Counter()
    pending_values, pending_maps = [], []
    args = (policy, frozenset(vocab_list), columns, int(metadata["policy"]["qwen_fsq_max_tokens"]))
    rows = source.execute("SELECT * FROM ligands ORDER BY (stereo_status NOT IN ('none','fully_specified')), representative_parent_molregno, ligand_id")
    context = mp.get_context("fork")
    with context.Pool(workers, initializer=_initialize, initargs=args) as pool:
        for values, mapping in _pool_batches(pool, _process, rows):
            pending_values.append(tuple(values[name] for name in output_columns))
            pending_maps.append(mapping)
            counts["source_records"] += 1
            counts[mapping[4]] += 1
            counts["source_records_qwen_incompatible"] += int(not values["qwen_fsq_eligible"])
            counts["source_records_with_nonrepresentable_potential_stereo"] += int(
                bool(values["residual_nonrepresentable_stereo"])
            )
            counts["nonrepresentable_potential_stereoelements"] += values[
                "residual_nonrepresentable_stereo"
            ]
            if len(pending_maps) >= 5000:
                output.executemany(insert, pending_values)
                output.executemany("INSERT INTO record_assignments VALUES (?,?,?,?,?,?,?,?)", pending_maps)
                output.commit()
                pending_values.clear(); pending_maps.clear()
            if progress_every and counts["source_records"] % progress_every == 0:
                print(f"completed={counts['source_records']}/{expected} assigned={counts['rdkit_seeded_explicit_h_new_perception']} elapsed={time.monotonic()-started:.1f}s", flush=True)
        output.executemany(insert, pending_values)
        output.executemany("INSERT INTO record_assignments VALUES (?,?,?,?,?,?,?,?)", pending_maps)
        output.commit()
        if counts["source_records"] != expected:
            raise BuildError("Source record count mismatch")
        print("stage=relational_copy", flush=True)
        output.execute("ATTACH DATABASE ? AS source_index", (f"file:{source_db}?mode=ro",))
        alias_columns = [row[1] for row in source.execute("PRAGMA table_info(parent_aliases)")]
        expressions = ["r.resolved_ligand_id" if name == "ligand_id" else f"a.{name}" for name in alias_columns]
        output.execute("INSERT INTO parent_aliases SELECT " + ",".join(expressions) + " FROM source_index.parent_aliases a JOIN record_assignments r ON r.source_ligand_id=a.ligand_id")
        output.execute("INSERT INTO exclusions SELECT * FROM source_index.exclusions")
        output.commit()
        unique = output.execute("SELECT count(*) FROM ligands").fetchone()[0]
        missing = output.execute("SELECT count(*) FROM record_assignments r LEFT JOIN ligands l ON l.ligand_id=r.resolved_ligand_id WHERE l.ligand_id IS NULL").fetchone()[0]
        incomplete = output.execute(
            "SELECT count(*) FROM ligands WHERE encodable_stereo_complete != 1"
        ).fetchone()[0]
        if missing or incomplete:
            raise BuildError("Missing resolved identity or incomplete encodable stereo")
        print("stage=independent_readback_audit", flush=True)
        audit_rows = output.execute(
            "SELECT source_ligand_id,source_smiles,canonical_isomeric_smiles,"
            "residual_nonrepresentable_stereo FROM record_assignments r "
            "JOIN ligands l ON l.ligand_id=r.resolved_ligand_id ORDER BY source_ligand_id"
        )
        audited = sum(_pool_batches(pool, _audit_row, audit_rows))
        if audited != expected:
            raise BuildError("Read-back audit count mismatch")
    aliases = output.execute("SELECT count(*) FROM parent_aliases").fetchone()[0]
    if aliases != source.execute("SELECT count(*) FROM parent_aliases").fetchone()[0]:
        raise BuildError("Parent alias count changed")
    print("stage=exports", flush=True)
    provenance = dict(source_commit=os.environ.get("CASF_STEREO_SOURCE_COMMIT"),
                      strict_stereo_source_sha256=_sha256(Path(__file__)),
                      builder_source_sha256=_sha256(Path(__file__).with_name("builder.py")),
                      python_version=sys.version, python_executable=sys.executable,
                      sqlite_version=sqlite3.sqlite_version,
                      slurm_job_id=os.environ.get("SLURM_JOB_ID"))
    metadata.update(index_version=policy.index_version, rdkit_version=rdBase.rdkitVersion,
                    source_index_dir=str(source_dir), source_index_db_sha256=input_hash,
                    strict_stereo_policy=asdict(policy), legacy_stereo_perception=False,
                    claim_experimental_correctness=False,
                    stereo_completion_scope="all distinct round-trippable isomeric-SMILES choices",
                    hydrogen_policy="retain stereo-defining explicit H",
                    generation_smiles_requires_compatibility_check=True,
                    nontetrahedral_policy="hash-selected valid SP/TB/OH SMILES permutation; not a 3D geometry claim",
                    provenance=provenance)
    metadata["policy"] = dict(metadata["policy"], index_version=policy.index_version, strict_stereo_completion=asdict(policy))
    output.executemany("INSERT INTO metadata VALUES (?,?)", ((k,json.dumps(v,sort_keys=True)) for k,v in metadata.items()))
    output.commit()
    exports = _export_outputs(output, work)
    exports["source_record_mapping_rows"] = _write_csv_gz(work / "source_record_mapping.csv.gz",
        ("source_ligand_id","source_smiles","resolved_ligand_id","resolved_smiles","source_stereo_status","assignment_method","selection_seed_hex","enumeration_rounds","candidates_examined"),
        output.execute("SELECT r.source_ligand_id,r.source_smiles,r.resolved_ligand_id,l.canonical_isomeric_smiles,r.source_stereo_status,r.assignment_method,r.selection_seed_hex,r.enumeration_rounds,r.candidates_examined FROM record_assignments r JOIN ligands l ON l.ligand_id=r.resolved_ligand_id ORDER BY r.source_ligand_id"))
    exports["compatibility_rows"] = _write_csv_gz(work / "generation_compatibility.csv.gz",
        ("ligand_id","qwen_fsq_eligible","qwen_unsupported_tokens","qwen_fsq_token_count","explicit_hydrogen_atoms","specified_other_stereo","residual_nonrepresentable_stereo","residual_nonrepresentable_details"),
        output.execute("SELECT ligand_id,qwen_fsq_eligible,qwen_unsupported_tokens,qwen_fsq_token_count,explicit_hydrogen_atoms,specified_other_stereo,residual_nonrepresentable_stereo,residual_nonrepresentable_details FROM ligands ORDER BY ligand_id"))
    compatible = 0
    with (work / "generation_smiles_qwen_compatible.smi").open("w") as handle:
        for ligand_id,text in output.execute("SELECT ligand_id,canonical_isomeric_smiles FROM ligands WHERE qwen_fsq_eligible=1 ORDER BY heavy_atom_count,qwen_fsq_token_count,ligand_id"):
            handle.write(f"{text}\t{ligand_id}\n"); compatible += 1
    integrity = output.execute("PRAGMA integrity_check").fetchone()[0]
    if integrity != "ok" or _sha256(source_db) != input_hash:
        raise BuildError("Database integrity failed or original source changed")
    summary = dict(index_version=policy.index_version, source_records=expected, unique_ligands=unique,
                   collapsed_duplicates=expected-unique, parent_aliases=aliases,
                   assignment_counts=dict(counts), stereo_status_distribution=_distribution(output,"stereo_status"),
                   unique_qwen_compatible=compatible, unique_qwen_incompatible=unique-compatible,
                   records_independently_audited=audited,
                   encodable_unresolved_stereo=0,
                   residual_nonrepresentable_records=counts[
                       "source_records_with_nonrepresentable_potential_stereo"
                   ],
                   residual_nonrepresentable_stereoelements=counts[
                       "nonrepresentable_potential_stereoelements"
                   ],
                   unique_residual_nonrepresentable_records=output.execute(
                       "SELECT count(*) FROM ligands WHERE residual_nonrepresentable_stereo > 0"
                   ).fetchone()[0],
                   unique_residual_nonrepresentable_stereoelements=output.execute(
                       "SELECT coalesce(sum(residual_nonrepresentable_stereo),0) FROM ligands"
                   ).fetchone()[0],
                   source_unchanged=True, integrity_check=integrity, exports=exports,
                   rdkit_version=rdBase.rdkitVersion, policy=asdict(policy), provenance=provenance,
                   elapsed_seconds=time.monotonic()-started)
    output.execute("INSERT INTO metadata VALUES (?,?)", ("build_summary",json.dumps(summary,sort_keys=True)))
    output.commit(); output.execute("PRAGMA wal_checkpoint(TRUNCATE)"); output.close(); source.close()
    shutil.copyfile(source_dir / "qwen_fsq_vocab.json", work / "qwen_fsq_vocab.json")
    import yaml
    (work / "selection_policy.yaml").write_text(yaml.safe_dump(metadata["policy"],sort_keys=False))
    (work / "build_summary.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n")
    (work / "COMPLETION_AUDIT.json").write_text(json.dumps(dict(status="passed",**summary),indent=2,sort_keys=True)+"\n")
    (work / "README.txt").write_text(
        "Explicit encodable-stereo ChEMBL 34 generation index\n"
        "===================================================\n\n"
        "One deterministic representative is selected per source record. Assigned\n"
        "stereo is a reproducible modeling choice, NOT recovered experimental truth.\n"
        "Known source stereo, connectivity, formal charge and isotopes are preserved.\n"
        "Achiral molecules remain achiral. Equivalent resolved structures are deduplicated;\n"
        "source_record_mapping.csv.gz retains every original ligand record and assignment.\n\n"
        "READ WITH RDKit 2026.09.2 AND Chem.SetUseLegacyStereoPerception(False).\n"
        "Legacy stereo perception may erase symmetry-dependent stereochemistry.\n"
        "Stereo-defining explicit hydrogens are retained; do not strip these blindly.\n\n"
        "Every distinct, round-trippable isomeric-SMILES stereochemical choice is\n"
        "assigned. RDKit reports a very small set of additional potential centres\n"
        "for which it cannot generate a distinct, round-trippable isomer (for\n"
        "example symmetric guanidines and unsupported low-coordinate P/As/Si).\n"
        "These are not given fake @ markers: residual_nonrepresentable_stereo and\n"
        "residual_nonrepresentable_details record them explicitly.\n\n"
        "Non-tetrahedral SP/TB/OH centres receive a deterministic SMILES permutation.\n"
        "This is not experimental or 3D-geometry validation; RDKit's non-tetrahedral\n"
        "support is partial. Such records are flagged in generation_compatibility.csv.gz.\n\n"
        "generation_smiles.smi contains ALL unique resolved structures, not just those\n"
        "encodable by the current Qwen codec. generation_compatibility.csv.gz records\n"
        "codec/token-limit eligibility and explicit-H counts. The separate\n"
        "generation_smiles_qwen_compatible.smi contains only codec-compatible records.\n"
        "No stereo is deleted to force compatibility. LoQI/model preprocessing must\n"
        "separately verify that required stereo and atom ordering survive conversion.\n\n"
        "COMPLETION_AUDIT.json records the independent round-trip audit of every\n"
        "source-to-resolved mapping. checksums.sha256 seals all published files.\n"
    )
    with (work / "checksums.sha256").open("w") as handle:
        for path in sorted(work.iterdir()):
            if path.is_file() and path.name != "checksums.sha256":
                handle.write(f"{_sha256(path)}  {path.name}\n")
    work.rename(output_dir)
    print(json.dumps(summary,sort_keys=True),flush=True)
    return summary
