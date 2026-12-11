#!/usr/bin/env python3
"""Check all topology/attempt/coordinate/token joins in a saved qualification run."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import gzip
import json
from pathlib import Path
import time

import numpy as np
import pyarrow.parquet as pq
from rdkit import Chem
import zarr

from casf_benchmark.final_generation.audit import audit_completion
from casf_benchmark.final_generation.storage import _attempt_seed, tree_bytes, validate_shard


def audit(campaign_root: Path, destination_root: Path, run_id: str, output: Path) -> dict:
    Chem.SetUseLegacyStereoPerception(False)
    params = Chem.SmilesParserParams()
    params.removeHs = False
    campaign = json.loads((campaign_root / "campaign.json").read_text())
    expected = {}
    for job in campaign["jobs"]:
        with gzip.open(campaign_root / job["path"], "rt") as handle:
            expected.update({row["topology_id"]: row for row in csv.DictReader(handle)})
    coverage = audit_completion(campaign_root=campaign_root, destination_root=destination_root,
                                run_id=run_id, output=output.with_name("completion_audit.json"))
    dataset = destination_root / run_id / "generated_dataset"
    run_manifest = json.loads((dataset / "run_manifest.json").read_text())
    totals = Counter()
    by_budget = {}
    for shard in sorted((dataset / "shards").glob("shard_*")):
        metadata = validate_shard(shard)
        coordinates = zarr.open_array(str(shard / "coordinates.zarr"), mode="r")[:]
        assert coordinates.dtype == np.float32 and coordinates.shape[1] == 3
        assert np.isfinite(coordinates).all()
        attempts = pq.read_table(shard / "attempts.parquet").to_pylist()
        failures = pq.read_table(shard / "failures.parquet").to_pylist()
        ensembles = pq.read_table(shard / "ensembles.parquet").to_pylist()
        token_rows = pq.read_table(shard / "token_streams/index.parquet").to_pylist()
        assert failures == [row for row in attempts if row["status"] == "failure"]
        assert len(token_rows) == len(attempts), "qualification requires all-token capture"
        assert [(r["ligand_id"], r["attempt_id"]) for r in token_rows] == [(r["ligand_id"], r["attempt_id"]) for r in attempts]
        with np.load(shard / "token_streams/token_ids.npz", allow_pickle=False) as streams:
            assert np.all(np.diff(streams["offsets"]) > 0)
            assert streams["offsets"][-1] == len(streams["ids"])
        topologies = list(Chem.SDMolSupplier(str(shard / "topologies.sdf"), removeHs=False))
        assert len(topologies) == len(ensembles)
        cursor = 0
        attempt_cursor = 0
        for ensemble, molecule in zip(ensembles, topologies):
            ligand_id = ensemble["ligand_id"]
            row = expected[ligand_id]
            smiles = row["generator_prompt_smiles"]
            original = Chem.MolFromSmiles(smiles, params)
            assert molecule is not None and original is not None
            assert molecule.GetProp("LIGAND_ID") == ligand_id
            assert molecule.GetProp("CANONICAL_ISOMERIC_SMILES") == smiles
            assert molecule.GetProp("COORDINATE_ROLE").startswith("topology-only")
            assert Chem.MolToSmiles(molecule, canonical=False, isomericSmiles=True) == Chem.MolToSmiles(original, canonical=False, isomericSmiles=True), ligand_id
            assert [(a.GetAtomicNum(), a.GetIsotope(), a.GetFormalCharge()) for a in molecule.GetAtoms()] == [(a.GetAtomicNum(), a.GetIsotope(), a.GetFormalCharge()) for a in original.GetAtoms()]
            # SDF may reverse a bond's endpoint order to encode a stereo wedge.
            def edges(mol):
                return sorted((min(b.GetBeginAtomIdx(), b.GetEndAtomIdx()),
                               max(b.GetBeginAtomIdx(), b.GetEndAtomIdx()), str(b.GetBondType()))
                              for b in mol.GetBonds())
            assert edges(molecule) == edges(original)
            budget = int(row["generation_budget"])
            ligand_attempts = attempts[attempt_cursor:attempt_cursor + budget]
            assert len(ligand_attempts) == budget
            for index, attempt in enumerate(ligand_attempts):
                assert attempt["ligand_id"] == ligand_id and attempt["attempt_id"] == index
                assert attempt["seed"] == _attempt_seed(run_manifest["seed_base"], ligand_id, index)
                assert attempt["expected_atom_count"] == original.GetNumAtoms()
                assert attempt["generation_budget"] == budget
                assert attempt["strict_rotatable_bonds"] == int(row["strict_rotatable_bonds"])
                if attempt["status"] == "success":
                    assert attempt["failure_category"] is None
                    assert attempt["coordinate_offset"] == cursor
                    assert attempt["coordinate_count"] == original.GetNumAtoms()
                    conformer_coordinates = coordinates[cursor:cursor + original.GetNumAtoms()]
                    assert conformer_coordinates.shape == (original.GetNumAtoms(), 3)
                    cursor += original.GetNumAtoms()
                else:
                    assert attempt["status"] == "failure" and attempt["failure_category"]
                    assert attempt["coordinate_offset"] is None and attempt["coordinate_count"] is None
            attempt_cursor += budget
        assert cursor == len(coordinates) and attempt_cursor == len(attempts)
        totals.update({"bytes": tree_bytes(shard), "attempts": metadata["attempts"], "successes": metadata["successes"],
                       "failures": metadata["failures"], "shards": 1, "topologies": len(topologies)})
        budget = str(ensembles[0]["generation_budget"])
        entry = by_budget.setdefault(budget, Counter())
        entry.update({"attempts": metadata["attempts"], "successes": metadata["successes"], "failures": metadata["failures"],
                      "bytes": tree_bytes(shard), "ligands": len(topologies)})
    report = {"state": "passed", "run_id": run_id, "coverage": coverage, **totals,
              "bytes_per_attempt_all_token_capture": totals["bytes"] / totals["attempts"],
              "by_budget": by_budget, "standard_zarr_version": zarr.__version__,
              "audited_at_unix": time.time()}
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-root", type=Path, required=True)
    parser.add_argument("--destination-root", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.campaign_root, args.destination_root, args.run_id, args.output), indent=2))


if __name__ == "__main__":
    main()
