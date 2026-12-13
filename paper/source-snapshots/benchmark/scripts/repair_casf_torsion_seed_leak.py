#!/usr/bin/env python3
"""Replace crystal-seeded CASF torsion pools with an independent conformer.

``load_torsion_ref`` keeps a stereo-matched CASF mol2 as the validation
topology when no ChEMBL3D topology conformer exists. Those experimental
coordinates must not start torsion perturbation. This script regenerates only
the raw and minimized torsion pools that were seeded that way, for the core and
ref intersection runs. The PLINDER / druglike torsion baseline is untouched: it
seeds from its reference conformer on purpose.
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import traceback
from dataclasses import asdict
from pathlib import Path

from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolAlign

from casf_benchmark.chembl3d.loader import resolve_torsion_generation
from casf_benchmark.generation.conformer_sets import (
    DEFAULT_TOPOLOGY_ROOT,
    DEFAULT_ZARR_ROOT,
    InputMolecule,
    build_arg_parser,
    chembl_count_target,
    dynamic_candidate_count,
    get_rotatable_torsions,
    indices_sidecar_path,
    process_torsion_minimized,
    process_torsion_raw,
    stable_seed,
)
from casf_benchmark.paths import (
    DEFAULT_CHEMBL_MAP_CSV,
    DEFAULT_CHEMBL_REF_MAP_CSV,
    DEFAULT_CORE_LIGAND_DIR,
    DEFAULT_CORE_PHARMA_ROOT,
    DEFAULT_REF_INTERSECTION_LIGAND_DIR,
    DEFAULT_REF_PHARMA_ROOT,
    GEOMETRIC_LIGAND_PARTS_DIRNAME,
)

TORSION_METHODS = (
    "torsion_raw_fixed",
    "torsion_raw_dynamic",
    "torsion_raw_chembl_count",
    "torsion_minimized_fixed",
    "torsion_minimized_dynamic",
    "torsion_minimized_chembl_count",
)
MANIFEST_FIELDS = (
    "ligand_set",
    "mol_id",
    "chembl3d_group",
    "chembl3d_mol_id",
    "validation_source",
    "seed_source",
    "historical_seed_source",
    "regenerated",
    "rotatable_torsions",
    "seed_vs_crystal_rmsd",
    "status",
)

COHORTS = {
    "core": {
        "root": DEFAULT_CORE_PHARMA_ROOT,
        "chembl_map": DEFAULT_CHEMBL_MAP_CSV,
        "ligand_dir": DEFAULT_CORE_LIGAND_DIR,
    },
    "ref": {
        "root": DEFAULT_REF_PHARMA_ROOT,
        "chembl_map": DEFAULT_CHEMBL_REF_MAP_CSV,
        "ligand_dir": DEFAULT_REF_INTERSECTION_LIGAND_DIR,
    },
}


def _generation_args(generation_dir: Path) -> argparse.Namespace:
    args = build_arg_parser().parse_args([])
    args.output_dir = generation_dir
    args.chembl3d_topology_root = DEFAULT_TOPOLOGY_ROOT
    args.chembl3d_zarr_root = DEFAULT_ZARR_ROOT
    args.seed = 42
    args.num_threads = 1
    args.minimize_workers = 1
    args.fixed_set_size = 1000
    return args


def _backup_paths(generation_dir: Path, mol_id: str) -> list[tuple[Path, Path]]:
    pairs = []
    for method in TORSION_METHODS:
        sdf = generation_dir / method / f"{mol_id}.sdf"
        pairs.append((sdf, generation_dir / "torsion_seed_leak_backup" / method / sdf.name))
        sidecar = indices_sidecar_path(sdf)
        pairs.append((sidecar, generation_dir / "torsion_seed_leak_backup" / method / sidecar.name))
    return pairs


def _copy_backup(generation_dir: Path, mol_id: str) -> None:
    for source, dest in _backup_paths(generation_dir, mol_id):
        if not source.is_file():
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)


def _restore_backup(generation_dir: Path, mol_id: str) -> None:
    for source, dest in _backup_paths(generation_dir, mol_id):
        if dest.is_file():
            source.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dest, source)


def _seed_crystal_rmsd(seed: Chem.Mol, crystal: Chem.Mol) -> float | None:
    try:
        return float(rdMolAlign.GetBestRMS(Chem.RemoveHs(seed), Chem.RemoveHs(crystal)))
    except Exception:
        return None


def regenerate_ligand(payload: dict[str, str]) -> dict[str, object]:
    """Regenerate one ligand's torsion pools. Safe to run in a process pool."""
    RDLogger.DisableLog("rdApp.*")
    mol_id = payload["mol_id"]
    generation_dir = Path(payload["generation_dir"])
    mol2_path = Path(payload["mol2_path"])
    record_index = payload["sdf_record_index"]
    try:
        resolved = resolve_torsion_generation(
            payload["chembl3d_group"],
            payload["chembl3d_mol_id"],
            DEFAULT_TOPOLOGY_ROOT,
            mol2_path,
            expected_smiles=payload["smiles"],
            sdf_record_index=int(record_index) if record_index else None,
            embed_seed=stable_seed(42, f"{mol_id}:torsion_seed"),
            zarr_root=DEFAULT_ZARR_ROOT,
        )
        if resolved is None or resolved.seed_source == "casf_mol2_fallback":
            return {
                "mol_id": mol_id,
                "regenerated": False,
                "status": "independent_seed_unavailable",
                "validation_source": "",
                "seed_source": "",
                "seed_vs_crystal_rmsd": "",
                "rows": [],
            }
        if resolved.validation_source == "casf_mol2_topology" and resolved.seed_source not in {
            "chembl3d_conformer",
            "rdkit_etkdg",
        }:
            return {
                "mol_id": mol_id,
                "regenerated": False,
                "status": f"unexpected_seed:{resolved.seed_source}",
                "validation_source": resolved.validation_source,
                "seed_source": resolved.seed_source,
                "seed_vs_crystal_rmsd": "",
                "rows": [],
            }
        crystal = Chem.MolFromMol2File(str(mol2_path), sanitize=True, removeHs=False)
        rmsd = None if crystal is None else _seed_crystal_rmsd(resolved.seed_mol, crystal)
        if not get_rotatable_torsions(resolved.seed_mol):
            return {
                "mol_id": mol_id,
                "regenerated": False,
                "status": "no_rotatable_bonds",
                "validation_source": resolved.validation_source,
                "seed_source": resolved.seed_source,
                "seed_vs_crystal_rmsd": "" if rmsd is None else f"{rmsd:.4f}",
                "rows": [],
            }

        input_mol = InputMolecule(
            mol_id=mol_id,
            smiles=payload["smiles"],
            source_input=str(mol2_path),
            chembl3d_group=payload["chembl3d_group"],
            chembl3d_mol_id=payload["chembl3d_mol_id"],
            chembl3d_conformer_count=int(payload["conformer_count"] or 0),
            chembl3d_sdf_record_index=int(record_index) if record_index else None,
        )
        args = _generation_args(generation_dir)
        from rdkit.Chem import Descriptors

        base = Chem.Mol(resolved.validation_mol)
        base.RemoveAllConformers()
        rotatable_bonds = int(Descriptors.NumRotatableBonds(base))
        dynamic_target = dynamic_candidate_count(rotatable_bonds)
        chembl_target = chembl_count_target(input_mol)
        paths = {method: generation_dir / method / f"{mol_id}.sdf" for method in TORSION_METHODS}
        _copy_backup(generation_dir, mol_id)
        results = [
            *process_torsion_raw(
                input_mol,
                resolved.seed_mol,
                paths,
                rotatable_bonds,
                dynamic_target,
                chembl_target,
                args,
                validation_mol=resolved.validation_mol,
            ),
            *process_torsion_minimized(
                input_mol,
                resolved.seed_mol,
                paths,
                rotatable_bonds,
                dynamic_target,
                chembl_target,
                args,
                validation_mol=resolved.validation_mol,
            ),
        ]
        fixed = [row for row in results if row.generation_method.endswith("_fixed")]
        if any(row.status != "ok" or row.kept_confs <= 0 for row in fixed):
            _restore_backup(generation_dir, mol_id)
            status = ",".join(f"{row.generation_method}:{row.status}" for row in fixed)
            return {
                "mol_id": mol_id,
                "regenerated": False,
                "status": f"restored_after_failure:{status}",
                "validation_source": resolved.validation_source,
                "seed_source": resolved.seed_source,
                "seed_vs_crystal_rmsd": "" if rmsd is None else f"{rmsd:.4f}",
                "rows": [],
            }
        return {
            "mol_id": mol_id,
            "regenerated": True,
            "status": "regenerated",
            "validation_source": resolved.validation_source,
            "seed_source": resolved.seed_source,
            "seed_vs_crystal_rmsd": "" if rmsd is None else f"{rmsd:.4f}",
            "rows": [asdict(row) for row in results],
        }
    except Exception as exc:  # noqa: BLE001 - one ligand must not abort the cohort.
        _restore_backup(generation_dir, mol_id)
        return {
            "mol_id": mol_id,
            "regenerated": False,
            "status": f"error:{type(exc).__name__}:{exc}",
            "validation_source": "",
            "seed_source": "",
            "seed_vs_crystal_rmsd": "",
            "rows": [],
            "traceback": traceback.format_exc(),
        }


def _splice_manifest(path: Path, replacements: dict[tuple[str, str], dict[str, object]]) -> None:
    if not path.is_file() or not replacements:
        return
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    for row in rows:
        key = (row.get("mol_id", ""), row.get("generation_method", ""))
        replacement = replacements.get(key)
        if replacement is None:
            continue
        for field in fieldnames:
            if field in replacement:
                row[field] = replacement[field]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def _load_map(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="") as handle:
        return {row["ligand_id"]: row for row in csv.DictReader(handle)}


def _load_audit(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _manifest_row(audit: dict[str, str], outcome: dict[str, object] | None) -> dict[str, object]:
    historical = audit["historical_seed_source"]
    if historical == "chembl3d_topology_sdf":
        validation_source = "chembl3d_topology_sdf"
        seed_source = "chembl3d_topology_sdf"
        status = "unchanged"
        regenerated = False
        rmsd = audit.get("seed_vs_crystal_rmsd", "")
    elif outcome is not None:
        validation_source = str(outcome.get("validation_source") or "casf_mol2_topology")
        seed_source = str(outcome.get("seed_source") or "")
        status = str(outcome.get("status") or "")
        regenerated = bool(outcome.get("regenerated"))
        rmsd = str(outcome.get("seed_vs_crystal_rmsd") or "")
    else:
        validation_source = "casf_mol2_topology" if historical == "casf_mol2_fallback" else ""
        seed_source = historical
        status = "not_regenerated"
        regenerated = False
        rmsd = audit.get("seed_vs_crystal_rmsd", "")
    return {
        "ligand_set": audit["ligand_set"],
        "mol_id": audit["mol_id"],
        "chembl3d_group": audit["chembl3d_group"],
        "chembl3d_mol_id": audit["chembl3d_mol_id"],
        "validation_source": validation_source,
        "seed_source": seed_source,
        "historical_seed_source": historical,
        "regenerated": regenerated,
        "rotatable_torsions": audit["rotatable_torsions"],
        "seed_vs_crystal_rmsd": rmsd,
        "status": status,
    }


def _payload(cohort: str, audit: dict[str, str], mapped: dict[str, str]) -> dict[str, str]:
    generation_dir = COHORTS[cohort]["root"] / "generation"
    mol2 = Path(COHORTS[cohort]["ligand_dir"]) / mapped["source_file"]
    return {
        "mol_id": audit["mol_id"],
        "smiles": mapped["chembl3d_isomeric_smiles"],
        "mol2_path": str(mol2),
        "chembl3d_group": mapped["chembl3d_group"],
        "chembl3d_mol_id": mapped["chembl3d_mol_id"],
        "sdf_record_index": mapped.get("chembl3d_sdf_record_index", ""),
        "conformer_count": mapped.get("conformer_count", "0"),
        "generation_dir": str(generation_dir),
    }


def repair_cohort(
    cohort: str,
    audit_rows: list[dict[str, str]],
    workers: int,
) -> list[dict[str, object]]:
    mapped = _load_map(Path(COHORTS[cohort]["chembl_map"]))
    generation_dir = Path(COHORTS[cohort]["root"]) / "generation"
    affected = [
        row
        for row in audit_rows
        if row["ligand_set"] == cohort and str(row["affected"]).lower() == "true"
    ]
    print(f"{cohort}: {len(affected)} crystal-seeded torsion pool(s) to regenerate", flush=True)
    outcomes: dict[str, dict[str, object]] = {}
    if affected:
        from concurrent.futures import ProcessPoolExecutor, as_completed

        payloads = [_payload(cohort, row, mapped[row["mol_id"]]) for row in affected]
        with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
            futures = {pool.submit(regenerate_ligand, payload): payload["mol_id"] for payload in payloads}
            done = 0
            for future in as_completed(futures):
                outcome = future.result()
                outcomes[str(outcome["mol_id"])] = outcome
                done += 1
                print(
                    f"{cohort}: {done}/{len(affected)} {outcome['mol_id']} {outcome['status']}",
                    flush=True,
                )
                if outcome.get("traceback"):
                    print(outcome["traceback"], flush=True)

    replacements: dict[tuple[str, str], dict[str, object]] = {}
    regenerated_ids: list[str] = []
    manifest_rows: list[dict[str, object]] = []
    for audit in audit_rows:
        if audit["ligand_set"] != cohort:
            continue
        outcome = outcomes.get(audit["mol_id"])
        manifest_rows.append(_manifest_row(audit, outcome))
        if not outcome or not outcome.get("regenerated"):
            continue
        regenerated_ids.append(audit["mol_id"])
        for row in outcome["rows"]:
            assert isinstance(row, dict)
            replacements[(str(row["mol_id"]), str(row["generation_method"]))] = row
    _splice_manifest(generation_dir / "manifest.tsv", replacements)
    for mol_id in regenerated_ids:
        _splice_manifest(generation_dir / "manifest_parts" / f"{mol_id}.tsv", replacements)
        part = (
            Path(COHORTS[cohort]["root"])
            / "analysis"
            / "cache"
            / GEOMETRIC_LIGAND_PARTS_DIRNAME
            / f"{mol_id}.pkl"
        )
        if part.is_file():
            part.unlink()
    print(f"{cohort}: regenerated {len(regenerated_ids)} ligand(s)", flush=True)
    return manifest_rows


def write_seed_manifest(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(MANIFEST_FIELDS))
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in MANIFEST_FIELDS})


def rerun_metrics(cohort: str, workers: int) -> None:
    from casf_benchmark.cli.analyze_conformer_sets import main as analyze_main
    import sys

    root = COHORTS[cohort]["root"]
    argv = [
        "casf-analyze-conformer-sets",
        "--output-dir",
        str(root),
        "--ligand-set",
        cohort,
        "--chembl-map-csv",
        str(COHORTS[cohort]["chembl_map"]),
        "--casf-ligand-dir",
        str(COHORTS[cohort]["ligand_dir"]),
        "--generation-only",
        "--resume-parts",
        "--quiet-rdkit-warnings",
        "--workers",
        str(workers),
    ]
    previous = sys.argv
    sys.argv = argv
    try:
        analyze_main()
    finally:
        sys.argv = previous


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-csv", type=Path, required=True)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "mapping" / "casf_torsion_seed_manifest.csv",
    )
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--skip-regenerate", action="store_true")
    parser.add_argument("--skip-metrics", action="store_true")
    args = parser.parse_args()
    audit = _load_audit(args.audit_csv)
    rows: list[dict[str, object]] = []
    regenerated_cohorts = []
    for cohort in ("core", "ref"):
        if args.skip_regenerate:
            rows.extend(
                _manifest_row(row, None)
                for row in audit
                if row["ligand_set"] == cohort
            )
            continue
        cohort_rows = repair_cohort(cohort, audit, args.workers)
        rows.extend(cohort_rows)
        if any(row["regenerated"] for row in cohort_rows):
            regenerated_cohorts.append(cohort)
    write_seed_manifest(args.manifest, rows)
    print(f"Wrote {args.manifest} ({len(rows)} entries)", flush=True)
    if args.skip_metrics:
        return
    for cohort in regenerated_cohorts:
        print(f"{cohort}: rerunning geometric metrics", flush=True)
        rerun_metrics(cohort, args.workers)


if __name__ == "__main__":
    main()
