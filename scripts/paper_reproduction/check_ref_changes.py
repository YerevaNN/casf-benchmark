"""Recheck reordered candidates, retaining the original decisions for unchanged records."""

import argparse
import csv
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from audit_raw_pools import ROOT, checked, coordinates
from rdkit import Chem, RDLogger

from casf_benchmark.analysis.metrics import best_aligned_rmsd
from casf_benchmark.chembl3d.loader import load_torsion_ref
from casf_benchmark.cli.analyze_conformer_sets import load_ligand_mol_strict
from casf_benchmark.generation.conformer_sets import (
    posebusters_geometry_passes,
    single_conf_mol,
)
from casf_benchmark.generation.normalizer import load_multi_record_sdf

DATA = ROOT / "paper/reproduction"


def recheck(args):
    row, mapping, files, topologies = args
    RDLogger.DisableLog("rdApp.*")
    path = Path(row["raw_source"])
    candidates = list(
        coordinates(checked({"source": str(path), "sha256": row["sha256"]}))
    )
    result = {
        "panel": row["panel"],
        "method": row["method"],
        "molecule": row["molecule"],
    }
    corrected = load_multi_record_sdf(path)
    if corrected.GetNumConformers() != len(candidates):
        raise ValueError(f"Count changed for {path}")
    changed = []
    for i, (xyz, graph) in enumerate(candidates):
        if graph == candidates[0][1]:
            continue
        m = single_conf_mol(corrected, i)
        new_xyz, _ = next(coordinates(Chem.MolToMolBlock(m).encode()))
        if new_xyz != xyz:
            changed.append(i)
    if not changed:
        return dict(result, changed=0)
    crystal = Path(files["reference"]["source"])
    reference = load_ligand_mol_strict(crystal)
    pb_ref, _ = load_torsion_ref(
        mapping["chembl3d_group"],
        mapping["chembl3d_mol_id"],
        topologies,
        crystal,
        expected_smiles=mapping["chembl3d_isomeric_smiles"],
        sdf_record_index=int(mapping["chembl3d_sdf_record_index"]),
    )
    if pb_ref is None:
        raise ValueError(f"Missing reference for {path}")
    records = [single_conf_mol(corrected, i) for i in changed]
    passes = posebusters_geometry_passes(
        records, pb_ref, max_workers=1, energy_num_threads=1
    ).passes
    new_passes = {i for i, passed in zip(changed, passes, strict=True) if passed}
    result.update(
        changed=len(changed),
        changed_indices=changed,
        new_passing_indices=sorted(new_passes),
    )
    for tier in ("fixed", "chembl_count"):
        if (tier, "evaluated_pool") not in files:
            continue
        selected = set(
            map(int, checked(files[tier, "attempt_indices"]).splitlines()[4:])
        )
        data = checked(files[tier, "evaluated_pool"])
        cursor = iter(sorted(selected))
        saved = [
            next(i for i in cursor if candidates[i][0] == xyz)
            for xyz, _ in coordinates(data)
        ]
        # Identical printed positions cannot be assigned to a particular
        # candidate unambiguously if some of the duplicates were rejected.
        if any(
            sum(candidates[i][0] == candidates[j][0] for j in selected) > 1
            for i in set(changed) & selected
        ):
            raise ValueError(f"Ambiguous duplicated changed record for {path}")
        retained = sorted((set(saved) - set(changed)) | (new_passes & selected))

        def best(pool, ids):
            return min(
                (best_aligned_rmsd(single_conf_mol(pool, i), reference) for i in ids),
                default=None,
            )

        old = load_multi_record_sdf(path, legacy_order=True)
        result[tier] = {
            "before": len(saved),
            "after": len(retained),
            "before_best": best(old, saved),
            "after_best": best(corrected, retained),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topologies", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    with gzip.open(DATA / "provenance/raw-pools.csv.gz", "rt") as f:
        flagged = [r for r in csv.DictReader(f) if int(r["raw_graph_changes"])]
    with gzip.open(DATA / "coordinate-inputs.json.gz") as f:
        files = {
            (r["panel"], r["molecule"], r["method"], r["role"]): r for r in json.load(f)
        }
    with gzip.open(DATA / "chembl3d-export-jobs.json.gz") as f:
        mapping = {(r["panel"], r["mol_id"]): r["mapping"] for r in json.load(f)}
    tasks = []
    for row in flagged:
        key = row["panel"], row["molecule"]
        inputs = {"reference": files[key + ("casf_crystal", "reference")]}
        for tier in ("fixed", "chembl_count"):
            for role in ("evaluated_pool", "attempt_indices"):
                item = files.get(key + (row["method"] + "_" + tier, role))
                if item:
                    inputs[tier, role] = item
        tasks.append((row, mapping[key], inputs, args.topologies))
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(recheck, tasks))
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
