#!/usr/bin/env python3
"""Check SDF stereo preservation for the supplied index without generating conformers."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import itertools
import json
from pathlib import Path
import subprocess
import time

from prepare import INDEX_CONTRACT, _repo_root, atomic_json, sha256
from casf_benchmark.final_generation.storage import topology_molecule


def check_batch(rows):
    from rdkit import Chem
    params = Chem.SmilesParserParams()
    params.removeHs = False
    failures = []
    for smiles, ligand_id in rows:
        try:
            molecule = Chem.MolFromSmiles(smiles, params)
            if molecule is None:
                raise ValueError("Invalid index SMILES")
            topology_molecule(ligand_id, smiles, molecule.GetNumAtoms())
        except Exception as exc:
            failures.append({"ligand_id": ligand_id, "smiles": smiles, "error": repr(exc)})
    return len(rows), failures


def main():
    from rdkit import Chem
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=Path(INDEX_CONTRACT["qwen_input"]))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if sha256(args.index) != INDEX_CONTRACT["sha256"]:
        raise ValueError("Wrong frozen Qwen index")
    if Chem.rdBase.rdkitVersion != INDEX_CONTRACT["rdkit_version"]:
        raise ValueError("Wrong RDKit version")
    began = time.perf_counter()
    checked = 0
    failures = []
    report = {"state": "running", "index_sha256": INDEX_CONTRACT["sha256"],
              "rdkit_version": Chem.rdBase.rdkitVersion, "workers": args.workers,
              "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=_repo_root(), text=True).strip(),
              "new_qwen_attempts": 0}
    with args.index.open() as handle:
        rows = (tuple(line.split()) for line in handle)
        batches = iter(lambda: list(itertools.islice(rows, 4000)), [])
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for count, errors in pool.map(check_batch, batches):
                checked += count
                failures.extend(errors)
                report.update({"checked": checked, "failures": failures, "failure_count": len(failures),
                               "wall_seconds": time.perf_counter() - began})
                atomic_json(args.output, report)
                print(json.dumps({k: report[k] for k in ("checked", "failure_count", "wall_seconds")}), flush=True)
    if checked != INDEX_CONTRACT["molecules"]:
        raise ValueError("Index molecule count changed")
    report["state"] = "passed" if not failures else "failed"
    atomic_json(args.output, report)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
