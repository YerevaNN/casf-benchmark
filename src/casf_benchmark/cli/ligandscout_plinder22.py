"""Prepare the independent, strictly PLINDER22 LigandScout experiment.

Invoke with ``python -m casf_benchmark.cli.ligandscout_plinder22 --help``.
This first implementation does not claim to run unavailable licensed software.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from casf_benchmark.analysis.pharmacophore import (
    atomic_json_dump,
    canonical_isomeric_smiles,
    load_pickle,
    molecule_coordinate_hash,
    reconstruct_native_receptor,
    sha256,
)
from casf_benchmark.analysis.plinder22_ligandscout import (
    METHODS,
    REVIEW_COLUMNS,
    build_folds,
    coordinate_isomeric_smiles,
    reference_catalog,
    sampled_libraries,
    target_audit,
    validate_config,
    validated_pb_mask,
)


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config" / "ligandscout_plinder22.yaml"


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def load_config(path: Path) -> dict:
    config = yaml.safe_load(path.read_text())
    validate_config(config)
    config["_sha256"] = sha256(path)
    config["_path"] = str(path.resolve())
    out = Path(config["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "study.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text())["config_sha256"] != config["_sha256"]:
            raise ValueError("Configuration changed: use a new study ID/output directory, not stale artifacts")
    else:
        atomic_json_dump(manifest_path, {"study_id": config["study_id"], "panel": "plinder22",
                                      "config_path": config["_path"], "config_sha256": config["_sha256"],
                                      "previous_queries_or_hits_reused": False,
                                      "new_generation": False, "stage": "input_preparation"})
        atomic_json_dump(out / "protocol.json", {k: v for k, v in config.items() if not k.startswith("_")})
    return config


def catalog(config: dict) -> pd.DataFrame:
    audit = pd.read_csv(config["reference_audit"], keep_default_na=False)
    if len(audit) != int(config["expected_references"]):
        raise ValueError("Native reference count differs from the configured frozen audit")
    membership = pd.read_csv(config["site_membership"], keep_default_na=False)
    return reference_catalog(audit, membership)


def doctor(config: dict, *, probe_help: bool = False) -> dict:
    """Discover binaries; never activate a license or download a different engine."""
    out = Path(config["output_dir"])
    settings = config["ligandscout"]
    tools = []
    for name in settings["tools"]:
        found = (str(Path(settings["bin_dir"]) / name) if settings["bin_dir"] else shutil.which(name))
        executable = Path(found) if found else None
        installed = bool(executable and executable.is_file() and os.access(executable, os.X_OK))
        row = {"tool": name, "found": installed, "executable": str(executable) if installed else None}
        if installed:
            row["sha256"] = sha256(executable)
            if probe_help:
                # Official CLI reference documents '-h all'; no scientific defaults assumed.
                try:
                    result = subprocess.run([str(executable), "-h", "all"], text=True, capture_output=True,
                                            timeout=int(settings["help_timeout_seconds"]), check=False)
                    log = out / "backend_help" / f"{name}.txt"
                    log.parent.mkdir(parents=True, exist_ok=True)
                    log.write_text(result.stdout + "\n" + result.stderr)
                    row.update(help_exit_code=result.returncode, help_log=str(log), help_sha256=sha256(log))
                except subprocess.TimeoutExpired:
                    row["help_error"] = "timeout"
        tools.append(row)
    report = {"tools": tools, "all_tools_found": all(row["found"] for row in tools),
              "license_verified": False, "scientific_preflight_passed": False,
              "screening_implemented": False,
              "status": "requires_license_and_scientific_preflight" if all(row["found"] for row in tools)
                        else "ligandscout_not_installed"}
    atomic_json_dump(out / "backend_status.json", report)
    print(json.dumps(report, indent=2), flush=True)
    return report


def audit(config: dict, *, review_path: Path | None = None) -> dict:
    out = Path(config["output_dir"])
    references = catalog(config)
    targets = target_audit(references)
    candidates = references[
        references.eligible_reference & references.uniprot.isin(
            targets.loc[targets.enough_identities_for_heldout, "uniprot"])
    ].copy()
    template = candidates[["reference_id", "name", "ccd", "uniprot", "protein", "site_id", "pdb_id",
                           "resolution", "raw_sdf_paths"]].copy()
    template["site_group"] = ""
    template["approved"] = False
    template["review_note"] = ""
    chosen = review_path or (Path(config["site_review"]) if config["site_review"] else None)
    review = pd.read_csv(chosen, keep_default_na=False)[list(REVIEW_COLUMNS)] if chosen else pd.DataFrame(columns=REVIEW_COLUMNS)
    folds = build_folds(references, review)
    panel = references[["name", "ccd", "expected_smiles", "smiles_id"]].drop_duplicates().sort_values("name")
    write_csv(references, out / "reference_catalog.csv")
    write_csv(panel, out / "panel.csv")
    write_csv(targets, out / "target_audit.csv")
    # Never overwrite a human-reviewed copy (or the template supplied as input).
    if not (chosen and chosen.resolve() == (out / "site_review_template.csv").resolve()):
        write_csv(template, out / "site_review_template.csv")
    atomic_json_dump(out / "folds.json", folds)
    report = {"panel": "plinder22", "molecules": len(panel), "references": len(references),
              "eligible_references": int(references.eligible_reference.sum()),
              "candidate_targets": targets.loc[targets.enough_identities_for_heldout, "uniprot"].tolist(),
              "candidate_molecules": int(candidates.smiles_id.nunique()), "candidate_references": len(candidates),
              "approved_folds": len(folds), "review_path": str(chosen) if chosen else None,
              "review_sha256": sha256(chosen) if chosen else None,
              "inputs": {config[key]: sha256(Path(config[key])) for key in ("reference_audit", "site_membership")},
              "status": "reviewed_folds_ready_for_native_hypothesis_construction" if folds else "requires_same_site_review",
              "not_a_generator_result": True}
    atomic_json_dump(out / "cohort_status.json", report)
    print(json.dumps(report, indent=2), flush=True)
    return report


def export_library(molecules: list, smiles: str, method: str, sid: str, path: Path, tolerance: float) -> list[dict]:
    """One named record per stored conformer, without optimization or filtering.

    SDF export is rounded serialization, not bitwise coordinate equivalence. The
    exact pickle coordinate hash and a direct round-trip positional bound are
    both retained. Native LigandScout import still needs its own round-trip QA.
    """
    from rdkit import Chem

    path.parent.mkdir(parents=True, exist_ok=True)
    before = [molecule_coordinate_hash(mol) for mol in molecules]
    rows = []
    with Chem.SDWriter(str(path)) as writer:
        writer.SetForceV3000(True)
        for index, mol in enumerate(molecules):
            candidate = Chem.Mol(mol)
            if candidate.GetNumConformers() != 1 or not np.isfinite(candidate.GetConformer().GetPositions()).all():
                raise ValueError(f"Missing, multiple or non-finite coordinates: {method} {sid} {index}")
            cid = f"{method}__{sid}__{index:04d}"
            candidate.SetProp("_Name", cid)
            candidate.SetProp("candidate_id", cid)
            writer.write(candidate)
            rows.append({"candidate_id": cid, "candidate_index": index, "method": method,
                         "smiles_id": sid, "smiles": smiles, "coordinate_sha256": before[index]})
    readback = list(Chem.SDMolSupplier(str(path), removeHs=False, sanitize=False))
    if len(readback) != len(molecules) or any(m is None for m in readback):
        raise ValueError("Candidate SDF lost or merged records")
    for mol, exported, row in zip(molecules, readback, rows, strict=True):
        if exported.GetProp("_Name") != row["candidate_id"] or exported.GetNumAtoms() != mol.GetNumAtoms():
            raise ValueError("Candidate SDF changed IDs or atom counts")
        if [a.GetAtomicNum() for a in exported.GetAtoms()] != [a.GetAtomicNum() for a in mol.GetAtoms()]:
            raise ValueError("Candidate SDF changed atom ordering")
        error = np.max(np.linalg.norm(mol.GetConformer().GetPositions() - exported.GetConformer().GetPositions(), axis=1))
        if error > tolerance:
            raise ValueError(f"SDF round-trip coordinate error {error:g} exceeds {tolerance:g}")
        row["sdf_max_atom_displacement"] = float(error)
        row["source_isomeric_smiles"] = canonical_isomeric_smiles(mol)
        row["source_identity_matches"] = row["source_isomeric_smiles"] == smiles
        row["coordinate_isomeric_smiles"] = coordinate_isomeric_smiles(mol)
        row["coordinate_identity_matches"] = row["coordinate_isomeric_smiles"] == smiles
    if before != [molecule_coordinate_hash(mol) for mol in molecules]:
        raise ValueError("Export mutated stored source coordinates")
    return rows


def libraries(config: dict, *, methods: list[str] | None = None) -> None:
    out = Path(config["output_dir"])
    panel = catalog(config)[["name", "expected_smiles", "smiles_id"]].drop_duplicates().sort_values("name")
    names = methods or list(METHODS)
    for method in names:
        settings = config["methods"][method]
        started = time.monotonic()
        pool_path = Path(settings["path"])
        pool_hash = sha256(pool_path)
        pool = load_pickle(pool_path)
        summary = []
        for ligand in panel.itertuples(index=False):
            mols = pool[ligand.expected_smiles]
            if len(mols) != int(config["sampling"]["source_pool_size"]):
                raise ValueError(f"{method} {ligand.name}: expected exactly 1000 supplied entries, no refill")
            mask, provenance = validated_pb_mask(mols, ligand.expected_smiles, settings)
            base = out / "libraries" / method / ligand.smiles_id
            rows = export_library(mols, ligand.expected_smiles, method, ligand.smiles_id,
                                  base.with_suffix(".sdf"), float(config["sampling"]["sdf_coordinate_tolerance"]))
            for row, passed in zip(rows, mask, strict=True):
                row["pb_pass"] = bool(passed)
                # An incorrect stereoisomer cannot be a valid same-ligand hit,
                # even if a saved PB flag passes. Retain the original quota slot.
                row["identity_pass"] = row["source_identity_matches"] and row["coordinate_identity_matches"]
                row["valid_for_coverage"] = bool(passed) and row["identity_pass"]
            write_csv(pd.DataFrame(rows), base.with_suffix(".records.csv"))
            atomic_json_dump(base.with_suffix(".provenance.json"), {
                "pool_path": str(pool_path), "pool_sha256": pool_hash,
                "pb_inputs_verified": provenance, "failed_candidates_consume_budget": True,
                "sdf_sha256": sha256(base.with_suffix(".sdf")),
                "records_sha256": sha256(base.with_suffix(".records.csv")),
                "ligandscout_import_verified": False})
            summary.append({"method": method, "name": ligand.name, "smiles_id": ligand.smiles_id,
                            "stored_entries": len(mols), "pb_passes": int(mask.sum()),
                            "stored_identity_failures": sum(not r["source_identity_matches"] for r in rows),
                            "coordinate_identity_failures": sum(not r["coordinate_identity_matches"] for r in rows),
                            "pb_pass_identity_failures": sum(r["pb_pass"] and not r["identity_pass"] for r in rows),
                            "valid_for_coverage": sum(r["valid_for_coverage"] for r in rows),
                            "sdf": str(base.with_suffix(".sdf"))})
        if sha256(pool_path) != pool_hash:
            raise ValueError("Source pool changed while exporting; discard this export and rerun")
        write_csv(pd.DataFrame(summary), out / "libraries" / f"{method}.inventory.csv")
        atomic_json_dump(out / "libraries" / f"{method}.status.json", {
            "status": "exported_not_yet_imported_into_ligandscout", "pool_sha256": pool_hash,
            "stored_entries": sum(row["stored_entries"] for row in summary),
            "pb_passes": sum(row["pb_passes"] for row in summary),
            "pb_pass_identity_failures": sum(row["pb_pass_identity_failures"] for row in summary),
            "valid_for_coverage": sum(row["valid_for_coverage"] for row in summary),
            "extra_pool_identities_not_used": len(set(pool) - set(panel.expected_smiles)),
            "elapsed_seconds": time.monotonic() - started})
        print(f"{method}: exported {len(summary)} PLINDER22 libraries; PB failures retained", flush=True)


def references(config: dict) -> None:
    """Export candidate-site native inputs for expert review, not hypotheses."""
    from rdkit import Chem

    out = Path(config["output_dir"])
    frame = catalog(config)
    targets = target_audit(frame)
    frame = frame[frame.eligible_reference & frame.uniprot.isin(
        targets.loc[targets.enough_identities_for_heldout, "uniprot"])]
    rows = []
    for row in frame.itertuples(index=False):
        raw_path = Path(row.raw_sdf_paths)
        mols = list(Chem.SDMolSupplier(str(raw_path), removeHs=False))
        if len(mols) != 1 or mols[0] is None:
            raise ValueError(f"Native source must contain one readable ligand: {raw_path}")
        native = mols[0]
        if canonical_isomeric_smiles(native) != row.expected_smiles:
            raise ValueError(f"Native identity changed: {row.reference_id}")
        if native.GetNumConformers() != 1 or not np.isfinite(native.GetConformer().GetPositions()).all():
            raise ValueError(f"Native coordinates are missing or non-finite: {row.reference_id}")
        cif_path = Path(config["pdb_cache"]) / f"{row.pdb_id}.cif.gz"
        if sha256(cif_path) != row.sha256:
            raise ValueError(f"Cached protein differs from the source audit: {row.pdb_id}")
        base = out / "native_inputs" / row.reference_id
        base.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(raw_path, base / "ligand.sdf")
        mapping = reconstruct_native_receptor(
            mmcif_path=cif_path, assembly_name=str(row.assembly), ligand_asym=row.ligand_asym,
            native_mol=native, receptor_path=base / "protein.pdb",
            contact_cutoff=float(config["query"]["protein_contact_cutoff"]))
        if mapping["rmsd_without_superposition"] > float(config["query"]["native_copy_max_rmsd"]):
            raise ValueError(f"Native assembly copy mismatch: {row.reference_id}")
        record = {"reference_id": row.reference_id, "name": row.name, "site_id": row.site_id,
                  "uniprot": row.uniprot, "source_sdf": str(raw_path), "source_sha256": sha256(raw_path),
                  "coordinate_sha256": molecule_coordinate_hash(native),
                  "pdb_cache_sha256": sha256(cif_path), "assembly_copy": mapping,
                  "ligand_sdf": str(base / "ligand.sdf"), "protein_pdb": str(base / "protein.pdb"),
                  "protein_aligned": False, "hypothesis_constructed": False,
                  "context_policy": "contacting_protein_only; waters/metals/cofactors excluded"}
        atomic_json_dump(base / "provenance.json", record)
        rows.append(record)
    atomic_json_dump(out / "native_inputs" / "manifest.json", rows)
    print(f"Prepared {len(rows)} native ligand/protein pairs for site review; no pharmacophores built", flush=True)


def samples(config: dict) -> None:
    out = Path(config["output_dir"])
    frame = catalog(config)[["smiles_id", "expected_smiles"]].drop_duplicates()
    inventories = {method: pd.read_csv(out / "libraries" / f"{method}.inventory.csv").set_index("smiles_id")
                   for method in METHODS}
    directory = out / "samples"
    directory.mkdir(parents=True, exist_ok=True)
    for row in frame.itertuples(index=False):
        populations = {method: int(inventories[method].loc[row.smiles_id, "stored_entries"]) for method in METHODS}
        draws = sampled_libraries(row.smiles_id, populations, config["sampling"])
        np.savez_compressed(directory / f"{row.smiles_id}.npz", **draws)
    atomic_json_dump(directory / "manifest.json", {
        "molecules": len(frame), "sampling": config["sampling"],
        "recipes": draws["recipes"].tolist(), "methods": list(METHODS),
        "encoding": "Concatenate source pools in methods order; offsets are stored in each NPZ. -1 is padding.",
        "query_independent": True, "without_replacement": True, "pb_failures_retained": True,
        "diversity_calculated": False,
        "library_inventory_hashes": {
            method: sha256(out / "libraries" / f"{method}.inventory.csv") for method in METHODS},
        "files": {p.name: sha256(p) for p in sorted(directory.glob("*.npz"))}})
    print(f"Saved reproducible fixed-budget selections for all {len(frame)} PLINDER22 molecules", flush=True)


def prepare(config: dict) -> None:
    started = time.monotonic()
    out = Path(config["output_dir"])
    # A failed rerun must not retain an earlier successful preparation marker.
    atomic_json_dump(out / "preparation_status.json", {"status": "running", "screening_run": False})
    backend = doctor(config)
    cohort = audit(config)
    references(config)
    libraries(config)
    samples(config)
    source_counts = {method: json.loads((out / "libraries" / f"{method}.status.json").read_text())
                     for method in METHODS}
    report = {"status": "input_preparation_complete_screening_not_run", "panel": "plinder22",
              "molecules": cohort["molecules"], "native_references_audited": cohort["references"],
              "native_pairs_prepared_for_review": cohort["candidate_references"],
              "approved_folds": cohort["approved_folds"], "sources": source_counts,
              "sampling": json.loads((out / "samples" / "manifest.json").read_text()),
              "elapsed_seconds": time.monotonic() - started,
              "implementation_sha256": {
                  "cli": sha256(Path(__file__)),
                  "analysis": sha256(Path(__file__).parents[1] / "analysis" / "plinder22_ligandscout.py")},
              "identity_policy": "stored graph and coordinate-inferred isomeric SMILES must both match; no repair/refill",
              "screening_run": False, "hypotheses_constructed": False, "diversity_calculated": False,
              "next_requirements": [backend["status"], cohort["status"],
                                    "implement_and_validate_native_ligandscout_construction_and_screening"]}
    atomic_json_dump(out / "preparation_status.json", report)
    print(f"Preparation complete in {report['elapsed_seconds']:.1f}s; no LigandScout screening run", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    stages = parser.add_subparsers(dest="stage", required=True)
    check = stages.add_parser("doctor")
    check.add_argument("--probe-help", action="store_true")
    check = stages.add_parser("audit")
    check.add_argument("--site-review", type=Path)
    check = stages.add_parser("libraries")
    check.add_argument("--method", choices=METHODS, action="append", dest="methods")
    stages.add_parser("references")
    stages.add_parser("samples")
    stages.add_parser("prepare", help="Run backend-independent input preparation; never run a replacement matcher")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.stage == "doctor":
        doctor(config, probe_help=args.probe_help)
    elif args.stage == "audit":
        audit(config, review_path=args.site_review)
    elif args.stage == "libraries":
        libraries(config, methods=args.methods)
    elif args.stage == "references":
        references(config)
    elif args.stage == "samples":
        samples(config)
    elif args.stage == "prepare":
        prepare(config)


if __name__ == "__main__":
    main()
