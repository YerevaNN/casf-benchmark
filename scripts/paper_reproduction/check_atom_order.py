"""Paired replay of the 3AI8 ref anomaly. Does not change any benchmark pool."""

import argparse
import gzip
import importlib.metadata
import json
from pathlib import Path

from audit_raw_pools import checked
from rdkit import Chem, RDLogger

from casf_benchmark.analysis.metrics import best_aligned_rmsd, greedy_cluster_metrics
from casf_benchmark.chembl3d.loader import load_torsion_ref
from casf_benchmark.cli.analyze_conformer_sets import load_ligand_mol_strict
from casf_benchmark.generation.conformer_sets import (
    posebusters_geometry_passes,
    single_conf_mol,
)
from casf_benchmark.generation.normalizer import load_multi_record_sdf

ROOT = Path(__file__).resolve().parents[2] / "paper/reproduction"
MODEL = "qwen_1p7b_v2_coordtoken_step41054"
LIGAND = "3ai8_3ai8_conf0"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--topologies", type=Path, required=True)
    args = parser.parse_args()
    RDLogger.DisableLog("rdApp.*")
    with gzip.open(ROOT / "coordinate-inputs.json.gz") as f:
        files = {
            (r["method"], r["role"]): r
            for r in json.load(f)
            if r["panel"] == "ref" and r["molecule"] == LIGAND
        }
    with gzip.open(ROOT / "chembl3d-export-jobs.json.gz") as f:
        mapping = next(r["mapping"] for r in json.load(f) if r["mol_id"] == LIGAND)
    crystal = Path(files["casf_crystal", "reference"]["source"])
    ref = load_ligand_mol_strict(crystal)
    pb_ref, _ = load_torsion_ref(
        mapping["chembl3d_group"],
        mapping["chembl3d_mol_id"],
        args.topologies,
        crystal,
        expected_smiles=mapping["chembl3d_isomeric_smiles"],
        sdf_record_index=int(mapping["chembl3d_sdf_record_index"]),
    )
    fixed = Path(files[MODEL + "_fixed", "evaluated_pool"]["source"])
    raw = fixed.parents[1] / MODEL / fixed.name
    original = load_multi_record_sdf(raw, legacy_order=True)
    corrected = load_multi_record_sdf(raw)
    baseline = [
        single_conf_mol(original, i) for i in range(original.GetNumConformers())
    ]
    mapped = [
        single_conf_mol(corrected, i) for i in range(corrected.GetNumConformers())
    ]
    report = {
        "ligand": LIGAND,
        "method": MODEL,
        "environment": {
            k: importlib.metadata.version(k) for k in ("rdkit", "posebusters")
        },
    }
    for label, pool in (("original", baseline), ("mapped", mapped)):
        passes = posebusters_geometry_passes(
            pool, pb_ref, max_workers=2, energy_num_threads=1
        ).passes
        report[label] = {}
        for tier in ("fixed", "chembl_count"):
            file = files[MODEL + "_" + tier, "attempt_indices"]
            indices = list(map(int, checked(file).splitlines()[4:]))
            # The benchmark reads saved SDF records back before computing metrics.
            kept = [
                Chem.MolFromMolBlock(Chem.MolToMolBlock(pool[i]), removeHs=False)
                for i in indices
                if passes[i]
            ]
            clusters = greedy_cluster_metrics(kept, thresholds=(0.5, 1.0))
            report[label][tier] = {
                "attempts": len(indices),
                "passed": len(kept),
                "best_rmsd": min(
                    (best_aligned_rmsd(Chem.Mol(m), ref) for m in kept), default=None
                ),
                "clusters_05": clusters["greedy_clusters_0p5"] if kept else None,
            }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
