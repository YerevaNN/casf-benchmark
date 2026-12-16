#!/usr/bin/env python3
"""Run learned-model inference for one CASF ligand and write an untiered raw SDF pool."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
from pathlib import Path

from rdkit import Chem

REPO_ROOT = Path(__file__).resolve().parents[2]

MODEL_METHOD_PREFIX = {
    "loqi": "loqi_raw",
    "nextmol_dmt_l": "nextmol_dmt_l_raw",
    "torsional_diffusion": "torsional_diffusion_raw",
    "mcf_drugs_l": "mcf_drugs_l_raw",
}


def _load_off_the_shelf():
    path = REPO_ROOT / "scripts" / "run_off_the_shelf_druglike.py"
    spec = importlib.util.spec_from_file_location("_off_the_shelf_druglike", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load helper module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def row_smiles(row: dict[str, str]) -> str:
    for key in ("chembl3d_isomeric_smiles", "casf_heavy_isomeric_smiles"):
        value = (row.get(key) or "").strip()
        if value:
            return value
    raise ValueError(f"ligand {row.get('ligand_id')} has no usable SMILES in mapping CSV")


def lookup_row(map_csv: Path, mol_id: str) -> tuple[int, dict[str, str]]:
    with map_csv.open(newline="", encoding="utf-8") as handle:
        for offset, row in enumerate(csv.DictReader(handle)):
            if row["ligand_id"] == mol_id:
                return offset, row
    raise SystemExit(f"{mol_id} not found in {map_csv}")


def write_raw_pool_sdf(mols: list[Chem.Mol], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    writer = Chem.SDWriter(str(destination))
    try:
        for mol in mols:
            if mol is None or mol.GetNumConformers() == 0:
                continue
            writer.write(mol)
    finally:
        writer.close()
    if destination.stat().st_size == 0:
        raise RuntimeError(f"Wrote empty raw pool SDF: {destination}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=tuple(MODEL_METHOD_PREFIX), required=True)
    parser.add_argument("--map-csv", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--mol-id", required=True)
    parser.add_argument("--num-conformers", type=int, default=1000)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--inference-steps", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--force", action="store_true", help="Overwrite an existing raw SDF.")
    args = parser.parse_args()

    method_prefix = MODEL_METHOD_PREFIX[args.model]
    generation_dir = (args.run_root / "generation").resolve()
    destination = generation_dir / method_prefix / f"{args.mol_id}.sdf"
    if destination.is_file() and not args.force:
        print(f"keep existing raw pool {destination}")
        return

    offset, row = lookup_row(args.map_csv.resolve(), args.mol_id)
    smiles = row_smiles(row)
    ots = _load_off_the_shelf()
    batch_size = args.batch_size or ots.default_batch_size(args.model)
    inference_steps = args.inference_steps or ots.default_inference_steps(args.model)
    sampler_args = argparse.Namespace(
        batch_size=batch_size,
        inference_steps=inference_steps,
        seed=args.seed,
        device=args.device,
    )
    sampler = ots.build_sampler(args.model, sampler_args)
    mols, batches, errors = ots.generate_one(
        args.model, sampler, smiles, args.num_conformers, offset
    )
    usable = ots.normalize_conformers(mols)
    if errors:
        print(f"warnings={errors}", flush=True)
    if not usable:
        raise RuntimeError(f"{args.model} generated no usable conformers for {args.mol_id}")
    write_raw_pool_sdf(usable, destination)
    print(
        f"model={args.model} mol_id={args.mol_id} offset={offset} "
        f"conformers={len(usable)}/{args.num_conformers} batches={batches} -> {destination}",
        flush=True,
    )


if __name__ == "__main__":
    main()
