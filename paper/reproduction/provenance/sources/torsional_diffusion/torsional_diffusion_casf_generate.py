#!/usr/bin/env python3
"""Generate CASF16 conformer sets with gcorso/torsional-diffusion.

This adapter preserves the 3DMolGen CASF manifest/SDF semantics and uses the
upstream torsional-diffusion sampling path for model-specific inference.
"""

from __future__ import annotations

import argparse
import csv
import gc
import os
import random
import sys
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import yaml
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors

RDLogger.DisableLog("rdApp.*")

PROJECT_ROOT = Path("/mnt/weka/mbedrosian/codex_dir/torsional_diffusion")
REPO_ROOT = PROJECT_ROOT / "repo"
MOLGEN_ROOT = Path("/home/mbedrosian/code/3DMolGen")
DEFAULT_MODEL_DIR = PROJECT_ROOT / "checkpoints" / "workdir" / "drugs_default"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "generations" / "casf16_core_torsional_diffusion_1k"

sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(MOLGEN_ROOT / "src"))

from diffusion.sampling import embed_seeds, get_seed, perturb_seeds, pyg_to_mol, sample  # noqa: E402
from utils.utils import get_model  # noqa: E402
from molgen3D.pharmacophore.chembl3d_conformer_loader import load_torsion_ref  # noqa: E402
from molgen3D.pharmacophore.conformer_sets_layout import (  # noqa: E402
    DEFAULT_CHEMBL_DATASET_ROOT,
    DEFAULT_CHEMBL_MAP_CSV,
    DEFAULT_CORE_LIGAND_DIR,
    resolve_generation_dir,
)
from molgen3D.pharmacophore.generate_casf_smiles_conformer_sets import (  # noqa: E402
    FilterStats,
    InputMolecule,
    MethodResult,
    chembl_count_target,
    dynamic_candidate_count,
    empty_result,
    finalize_pipeline_pair,
    load_intersection_molecules,
    parse_limit_molecules,
    positive_int,
    report_chembl_count_target_cap,
    report_dynamic_target_cap,
    safe_mol_id,
    select_dynamic_indices,
    write_manifest,
)

DEFAULT_TOPOLOGY_ROOT = DEFAULT_CHEMBL_DATASET_ROOT / "topologies"
METHOD_FAMILY = "torsional_diffusion_raw"
METHODS = (
    f"{METHOD_FAMILY}_fixed",
    f"{METHOD_FAMILY}_dynamic",
    f"{METHOD_FAMILY}_chembl_count",
)


def embed_func(mol: Chem.Mol, num_confs: int) -> Chem.Mol:
    AllChem.EmbedMultipleConfs(mol, numConfs=int(num_confs), numThreads=5)
    return mol


def embed_partial_seeds(
    mol: Chem.Mol,
    data,
    requested_confs: int,
    mmff: bool,
) -> list:
    """Embed RDKit seeds, accepting a smaller non-empty conformer pool."""
    mol = embed_func(mol, requested_confs)
    embedded_confs = mol.GetNumConformers()
    if embedded_confs == 0:
        return []
    if embedded_confs != requested_confs:
        print(f"{embedded_confs} != {requested_confs}; using partial RDKit seed pool", flush=True)
    if mmff:
        AllChem.MMFFOptimizeMoleculeConfs(mol)

    conformers = []
    for i in range(embedded_confs):
        data_conf = deepcopy(data)
        seed_mol = deepcopy(mol)
        for conf_id in reversed(range(embedded_confs)):
            if conf_id != i:
                seed_mol.RemoveConformer(conf_id)
        data_conf.pos = torch.from_numpy(seed_mol.GetConformer().GetPositions()).float()
        data_conf.seed_mol = deepcopy(seed_mol)
        conformers.append(data_conf)
    if mol.GetNumConformers() > 1:
        for conf_id in reversed(range(1, mol.GetNumConformers())):
            mol.RemoveConformer(conf_id)
    return conformers


class TorsionalDiffusionGenerator:
    def __init__(
        self,
        model_dir: Path,
        ckpt: str,
        batch_size: int,
        inference_steps: int,
        seed: int,
        device: str,
        ode: bool,
        no_random: bool,
        pre_mmff: bool,
        post_mmff: bool,
    ) -> None:
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")
        self.model_dir = Path(model_dir)
        self.batch_size = int(batch_size)
        self.inference_steps = int(inference_steps)
        self.seed = int(seed)
        self.device = torch.device(device)
        self.ode = bool(ode)
        self.no_random = bool(no_random)
        self.pre_mmff = bool(pre_mmff)
        self.post_mmff = bool(post_mmff)

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if torch.cuda.is_available():
            torch.set_float32_matmul_precision("high")

        with (self.model_dir / "model_parameters.yml").open("r", encoding="utf-8") as handle:
            params = yaml.full_load(handle)
        self.args = argparse.Namespace(**params)
        self.args.batch_size = self.batch_size

        model = get_model(self.args)
        state_dict = torch.load(str(self.model_dir / ckpt), map_location="cpu")
        model.load_state_dict(state_dict, strict=True)
        self.model = model.to(self.device).eval()

    def generate(self, smiles: str, num_samples: int, mol_id: str) -> tuple[list[Chem.Mol], int]:
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

        mol, data = get_seed(smiles, dataset=self.args.dataset)
        if mol is None or data is None:
            raise ValueError(f"torsional-diffusion featurization failed for SMILES: {smiles}")

        n_rotatable = int(data.edge_mask.sum())
        conformers, _pdb = embed_seeds(
            mol,
            data,
            int(num_samples),
            single_conf=False,
            embed_func=embed_func,
            mmff=self.pre_mmff,
        )
        if not conformers:
            conformers = embed_partial_seeds(mol, data, int(num_samples), self.pre_mmff)
        if not conformers:
            raise ValueError(f"torsional-diffusion embedding failed for {mol_id}")

        if not self.no_random and n_rotatable > 0:
            conformers = perturb_seeds(conformers)
        if n_rotatable > 0:
            conformers = sample(
                conformers,
                self.model,
                self.args.sigma_max,
                self.args.sigma_min,
                self.inference_steps,
                self.batch_size,
                self.ode,
                None,
                None,
                mol=mol,
            )

        mols = [pyg_to_mol(mol, conf, self.post_mmff, rmsd=False) for conf in conformers]
        batches = (len(conformers) + self.batch_size - 1) // self.batch_size
        return mols[:num_samples], batches


def multi_conf_mol(mols: list[Chem.Mol]) -> Chem.Mol:
    if not mols:
        raise ValueError("Cannot build a conformer pool from no molecules.")
    template = Chem.Mol(mols[0])
    template.RemoveAllConformers()
    out = Chem.Mol(template)
    for conf_id, mol in enumerate(mols):
        if mol.GetNumConformers() == 0:
            continue
        conf = Chem.Conformer(mol.GetConformer(0))
        conf.SetId(conf_id)
        out.AddConformer(conf, assignId=True)
    return out


def process_molecule(
    input_mol: InputMolecule,
    args: argparse.Namespace,
    generator: TorsionalDiffusionGenerator,
) -> list[MethodResult]:
    output_dir = Path(args.output_dir)
    paths = {method: output_dir / method / f"{input_mol.mol_id}.sdf" for method in METHODS}
    start_time = time.perf_counter()

    if not input_mol.smiles:
        return [empty_result(input_mol, method, "missing_input_smiles", paths[method]) for method in METHODS]

    reference_mol, _reference_source = load_torsion_ref(
        input_mol.chembl3d_group,
        input_mol.chembl3d_mol_id,
        Path(args.chembl3d_topology_root),
        Path(input_mol.source_input),
    )
    if reference_mol is None:
        return [empty_result(input_mol, method, "reference_load_failed", paths[method]) for method in METHODS]

    base_mol = Chem.Mol(reference_mol)
    base_mol.RemoveAllConformers()
    rotatable_bonds = int(Descriptors.NumRotatableBonds(base_mol))
    dynamic_target = dynamic_candidate_count(rotatable_bonds)
    chembl_target = chembl_count_target(input_mol)
    report_dynamic_target_cap(input_mol, rotatable_bonds, dynamic_target, args.fixed_set_size)
    report_chembl_count_target_cap(input_mol, chembl_target, args.fixed_set_size)

    try:
        generated, batches = generator.generate(input_mol.smiles, args.fixed_set_size, input_mol.mol_id)
        fixed_pre_pb = multi_conf_mol(generated)
    except Exception as exc:
        walltime = time.perf_counter() - start_time
        status = f"torsional_diffusion_generation_failed:{type(exc).__name__}"
        print(f"[{input_mol.mol_id}] {status}: {exc}", flush=True)
        return [empty_result(input_mol, method, status, paths[method], walltime) for method in METHODS]

    if fixed_pre_pb.GetNumConformers() == 0:
        walltime = time.perf_counter() - start_time
        return [empty_result(input_mol, method, "no_generated_conformers", paths[method], walltime) for method in METHODS]

    stats = FilterStats(
        generated_candidates=len(generated),
        pre_clash_passed=fixed_pre_pb.GetNumConformers(),
        generation_batches=batches,
    )
    dynamic_indices = select_dynamic_indices(
        fixed_pre_pb.GetNumConformers(),
        dynamic_target,
        args.seed,
        f"{input_mol.mol_id}:{METHOD_FAMILY}:dynamic_indices",
    )
    chembl_indices = select_dynamic_indices(
        fixed_pre_pb.GetNumConformers(),
        chembl_target,
        args.seed,
        f"{input_mol.mol_id}:{METHOD_FAMILY}:chembl_count_indices",
    )
    template = Chem.Mol(fixed_pre_pb)
    template.RemoveAllConformers()
    pool_status = "ok" if fixed_pre_pb.GetNumConformers() == args.fixed_set_size else "failed_to_fill_pool"
    return finalize_pipeline_pair(
        input_mol=input_mol,
        fixed_method=METHODS[0],
        dynamic_method=METHODS[1],
        chembl_count_method=METHODS[2],
        family=METHOD_FAMILY,
        fixed_pre_pb=fixed_pre_pb,
        dynamic_indices=dynamic_indices,
        chembl_count_indices=chembl_indices,
        template=template,
        reference_mol=reference_mol,
        paths=paths,
        rotatable_bonds=rotatable_bonds,
        fixed_target=args.fixed_set_size,
        dynamic_target=dynamic_target,
        chembl_count_target=chembl_target,
        stats=stats,
        pool_status_value=pool_status,
        minimization_applied=False,
        posebusters_workers=args.posebusters_workers,
        posebusters_energy_threads=args.posebusters_energy_threads,
        pipeline_start_time=start_time,
    )


def expected_manifest_mol_ids(chembl_map_csv: Path) -> list[str]:
    with chembl_map_csv.open("r", encoding="utf-8", newline="") as handle:
        return [safe_mol_id(row["ligand_id"].strip()) for row in csv.DictReader(handle)]


def merge_manifest_parts(output_dir: Path, chembl_map_csv: Path) -> Path:
    parts_dir = output_dir / "manifest_parts"
    part_paths = sorted(parts_dir.glob("*.tsv")) if parts_dir.is_dir() else []
    if not part_paths:
        raise FileNotFoundError(f"No manifest parts found under {parts_dir}")
    expected_ids = expected_manifest_mol_ids(chembl_map_csv)
    expected_set = set(expected_ids)
    found_stems = {path.stem for path in part_paths}
    missing = sorted(expected_set - found_stems)
    unexpected = sorted(found_stems - expected_set)
    if missing or unexpected:
        details = []
        if missing:
            details.append(f"missing {len(missing)} part(s): {', '.join(missing[:10])}")
        if unexpected:
            details.append(f"unexpected {len(unexpected)} part(s): {', '.join(unexpected[:10])}")
        raise ValueError("Manifest parts do not match input CSV: " + "; ".join(details))

    fields: list[str] | None = None
    rows_by_mol: dict[str, list[dict[str, object]]] = {}
    for part_path in part_paths:
        with part_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            if fields is None:
                fields = list(reader.fieldnames or [])
            elif reader.fieldnames != fields:
                raise ValueError(f"Manifest part {part_path} has inconsistent columns")
            part_rows = list(reader)
        mol_ids = {str(row.get("mol_id", "")) for row in part_rows}
        methods = {str(row.get("generation_method", "")) for row in part_rows}
        if mol_ids != {part_path.stem}:
            raise ValueError(f"Manifest part {part_path} has mol_id values {sorted(mol_ids)}")
        if methods != set(METHODS):
            raise ValueError(f"Manifest part {part_path} has methods {sorted(methods)}, expected {list(METHODS)}")
        rows_by_mol[part_path.stem] = part_rows

    if not fields:
        raise ValueError("Manifest parts contain no header row")
    manifest_path = output_dir / "manifest.tsv"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        for mol_id in expected_ids:
            writer.writerows(rows_by_mol[mol_id])
    return manifest_path


def run(args: argparse.Namespace) -> list[MethodResult]:
    args.output_dir = resolve_generation_dir(Path(args.output_dir))
    if args.merge_manifest:
        manifest_path = merge_manifest_parts(args.output_dir, Path(args.chembl_map_csv))
        print(f"Merged manifest: {manifest_path} ({manifest_path.stat().st_size} bytes)")
        return []

    molecules = load_intersection_molecules(
        Path(args.chembl_map_csv),
        Path(args.ligand_dir),
        limit=parse_limit_molecules(args.limit_molecules),
        offset=args.molecule_offset,
    )
    if not molecules:
        raise ValueError("No molecules selected from the CASF/ChEMBL intersection CSV.")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    generator = TorsionalDiffusionGenerator(
        model_dir=Path(args.model_dir),
        ckpt=args.ckpt,
        batch_size=args.batch_size,
        inference_steps=args.inference_steps,
        seed=args.seed,
        device=args.device,
        ode=args.ode,
        no_random=args.no_random,
        pre_mmff=args.pre_mmff,
        post_mmff=args.post_mmff,
    )

    rows: list[MethodResult] = []
    for input_mol in molecules:
        rows.extend(process_molecule(input_mol, args, generator))
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if len(molecules) == 1:
        write_manifest(args.output_dir / "manifest_parts" / f"{molecules[0].mol_id}.tsv", rows)
    else:
        write_manifest(args.output_dir / "manifest.tsv", rows)
    return rows


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chembl-map-csv", "--chembl_map_csv", dest="chembl_map_csv", type=Path, default=DEFAULT_CHEMBL_MAP_CSV)
    parser.add_argument("--ligand-dir", "--ligand_dir", dest="ligand_dir", type=Path, default=DEFAULT_CORE_LIGAND_DIR)
    parser.add_argument("--chembl3d-topology-root", "--chembl3d_topology_root", dest="chembl3d_topology_root", type=Path, default=DEFAULT_TOPOLOGY_ROOT)
    parser.add_argument("--output-dir", "--output_dir", dest="output_dir", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--model-dir", "--model_dir", dest="model_dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--ckpt", type=str, default="best_model.pt")
    parser.add_argument("--limit-molecules", "--limit_molecules", dest="limit_molecules", type=str, default="all")
    parser.add_argument("--molecule-offset", "--molecule_offset", dest="molecule_offset", type=int, default=0)
    parser.add_argument("--merge-manifest", "--merge_manifest", dest="merge_manifest", action="store_true")
    parser.add_argument("--fixed-set-size", "--fixed_set_size", dest="fixed_set_size", type=positive_int, default=1000)
    parser.add_argument("--batch-size", "--batch_size", dest="batch_size", type=positive_int, default=128)
    parser.add_argument("--inference-steps", "--inference_steps", dest="inference_steps", type=positive_int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--posebusters-workers", "--posebusters_workers", dest="posebusters_workers", type=positive_int, default=int(os.environ.get("PB_WORKERS", "8")))
    parser.add_argument("--posebusters-energy-threads", "--posebusters_energy_threads", dest="posebusters_energy_threads", type=positive_int, default=int(os.environ.get("PB_ENERGY_THREADS", "1")))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--ode", action="store_true", default=False)
    parser.add_argument("--no-random", "--no_random", dest="no_random", action="store_true", default=False)
    parser.add_argument("--pre-mmff", "--pre_mmff", dest="pre_mmff", action="store_true", default=False)
    parser.add_argument("--post-mmff", "--post_mmff", dest="post_mmff", action="store_true", default=False)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    rows = run(args)
    if args.merge_manifest:
        return
    processed = len({row.mol_id for row in rows})
    print(f"Processed molecules: {processed}")
    for method in METHODS:
        method_rows = [row for row in rows if row.generation_method == method]
        kept = sum(row.kept_confs for row in method_rows)
        pb_pass = sum(row.pb_pass_confs for row in method_rows)
        pb_input = sum(row.pb_input_confs for row in method_rows)
        print(f"{method}: {kept} kept after PB ({pb_pass}/{pb_input} PB pass)")
    if rows:
        output_dir = resolve_generation_dir(Path(args.output_dir))
        mol_id = rows[0].mol_id
        if processed == 1:
            print(f"Manifest part: {output_dir / 'manifest_parts' / f'{mol_id}.tsv'}")
        else:
            print(f"Manifest: {output_dir / 'manifest.tsv'}")


if __name__ == "__main__":
    main()
