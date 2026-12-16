#!/usr/bin/env python3
"""Generate CASF conformer-set outputs with the LoQI checkpoint.

This is an adapter around LoQI's author-provided sampling path. It writes the
same manifest/SDF layout used by 3DMolGen's CASF conformer-set generator, but
with LoQI-specific method names.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
from pathlib import Path

import torch
from omegaconf import OmegaConf
from rdkit import Chem
from rdkit.Chem import Descriptors
from torch_geometric.loader import DataLoader
from tqdm import tqdm

LOQI_ROOT = Path("/mnt/weka/mbedrosian/codex_dir/loqi")
MOLGEN_ROOT = Path("/home/mbedrosian/code/3DMolGen")

sys.path.insert(0, str(LOQI_ROOT / "scripts"))
sys.path.insert(0, str(LOQI_ROOT / "src"))
sys.path.insert(0, str(MOLGEN_ROOT / "src"))

from sample_conformers import (  # noqa: E402
    build_sampling_loader,
    convert_coords_to_np,
    load_rdkit_molecules,
    mols_to_data_list,
    write_coords_to_mol,
)
from megalodon.data.batch_preprocessor import BatchPreProcessor  # noqa: E402
from megalodon.models.module import Graph3DInterpolantModel  # noqa: E402
from molgen3D.pharmacophore.chembl3d_conformer_loader import load_torsion_ref  # noqa: E402
from molgen3D.pharmacophore.conformer_sets_layout import resolve_generation_dir  # noqa: E402
from molgen3D.pharmacophore.generate_casf_smiles_conformer_sets import (  # noqa: E402
    FilterStats,
    InputMolecule,
    MethodResult,
    chembl_count_target,
    dynamic_candidate_count,
    filter_mol_by_passes,
    indices_sidecar_path,
    make_method_result,
    parse_limit_molecules,
    posebusters_geometry_passes,
    safe_mol_id,
    select_dynamic_indices,
    single_conf_mol,
    summarize_posebusters_checks,
    subset_mol_by_indices,
    write_indices_sidecar,
    write_manifest,
    write_molecule_sdf,
)

LOQI_METHODS = (
    "loqi_raw_fixed",
    "loqi_raw_dynamic",
    "loqi_raw_chembl_count",
)


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be non-negative")
    return parsed


def load_intersection_molecules(
    chembl_map_csv: Path,
    ligand_dir: Path,
    limit: int | None,
    offset: int,
) -> list[InputMolecule]:
    molecules: list[InputMolecule] = []
    with chembl_map_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            ligand_id = row["ligand_id"].strip()
            smiles = row.get("chembl3d_isomeric_smiles") or row.get("casf_heavy_isomeric_smiles") or ""
            source_file = row.get("source_file", f"{ligand_id}.mol2").strip()
            raw_conformer_count = str(row.get("conformer_count", "0")).strip()
            molecules.append(
                InputMolecule(
                    mol_id=safe_mol_id(ligand_id),
                    smiles=smiles.strip(),
                    source_input=str(ligand_dir / source_file),
                    chembl3d_group=str(row["chembl3d_group"]).strip(),
                    chembl3d_mol_id=str(row["chembl3d_mol_id"]).strip(),
                    chembl3d_conformer_count=(
                        int(raw_conformer_count) if raw_conformer_count.isdigit() else 0
                    ),
                )
            )

    if offset:
        molecules = molecules[offset:]
    if limit is not None:
        molecules = molecules[:limit]
    return molecules


def expected_manifest_mol_ids(chembl_map_csv: Path) -> list[str]:
    mol_ids: list[str] = []
    with chembl_map_csv.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            mol_ids.append(safe_mol_id(row["ligand_id"].strip()))
    return mol_ids


def merge_manifest_parts(output_dir: Path, chembl_map_csv: Path) -> Path:
    parts_dir = output_dir / "manifest_parts"
    manifest_path = output_dir / "manifest.tsv"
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

    fields = None
    rows_by_mol: dict[str, list[dict[str, object]]] = {}
    for part_path in part_paths:
        with part_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            if fields is None:
                fields = reader.fieldnames
            elif reader.fieldnames != fields:
                raise ValueError(f"Manifest part {part_path} has inconsistent columns")
            part_rows = list(reader)
        mol_ids = {str(row.get("mol_id", "")) for row in part_rows}
        if mol_ids != {part_path.stem}:
            raise ValueError(f"Manifest part {part_path} has mol_id values {sorted(mol_ids)}")
        methods = {str(row.get("generation_method", "")) for row in part_rows}
        if methods != set(LOQI_METHODS):
            raise ValueError(f"Manifest part {part_path} has methods {sorted(methods)}")
        rows_by_mol[part_path.stem] = part_rows

    if not fields:
        raise ValueError("Manifest parts contain no header row")

    rows: list[dict[str, object]] = []
    for mol_id in expected_ids:
        rows.extend(rows_by_mol[mol_id])

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    return manifest_path


class LoqiSampler:
    def __init__(
        self,
        config_path: Path,
        ckpt_path: Path,
        batch_size: int,
        n_steps: int,
        atom_aware_batching: bool,
        target_molecule_size: int,
        add_hs: bool,
        use_stereo_bonds: bool,
    ) -> None:
        self.cfg = OmegaConf.load(config_path)
        self.batch_size = int(batch_size)
        self.n_steps = int(n_steps)
        self.atom_aware_batching = bool(atom_aware_batching)
        self.target_molecule_size = int(target_molecule_size)
        self.add_hs = bool(add_hs)
        self.use_stereo_bonds = bool(use_stereo_bonds)

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if torch.cuda.is_available():
            torch.set_float32_matmul_precision("high")

        batch_preprocessor = BatchPreProcessor(
            self.cfg.data.aug_rotations,
            self.cfg.data.scale_coords,
        )
        self.model = Graph3DInterpolantModel.load_from_checkpoint(
            str(ckpt_path),
            loss_params=self.cfg.loss,
            interpolant_params=self.cfg.interpolant,
            sampling_params=self.cfg.sample,
            batch_preprocessor=batch_preprocessor,
            weights_only=False,
        )
        self.model.batch_preprocessor = batch_preprocessor
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = self.model.to(self.device).eval()

    def generate(self, smiles: str, n_confs: int) -> tuple[list[Chem.Mol], list[str], int]:
        mols, validation_errors = load_rdkit_molecules(smiles, add_hs=self.add_hs)
        if not mols:
            return [], validation_errors or ["no valid molecules after LoQI validation"], 0

        data_list = mols_to_data_list(
            mols,
            n_confs=n_confs,
            use_3d_input=False,
            use_stereo_bonds=self.use_stereo_bonds,
        )
        loader = build_sampling_loader(
            data_list=data_list,
            sample_batch_size=self.batch_size,
            atom_aware_batching=self.atom_aware_batching,
            shuffle=False,
            target_molecule_size=self.target_molecule_size,
        )

        generated: list[Chem.Mol] = []
        batches = 0
        with torch.inference_mode():
            for batch in tqdm(loader, desc="LoQI sampling", leave=False):
                batches += 1
                batch = batch.to(self.model.device)
                sample = self.model.sample(batch=batch, timesteps=self.n_steps, pre_format=True)
                coords_list = convert_coords_to_np(sample)
                generated.extend(
                    write_coords_to_mol(mol, coords)
                    for mol, coords in zip(batch["mol"], coords_list)
                )
        return generated, validation_errors, batches


def mol_from_generated(generated: list[Chem.Mol]) -> Chem.Mol:
    template = Chem.Mol(generated[0])
    template.RemoveAllConformers()
    out = Chem.Mol(template)
    out.RemoveAllConformers()
    for idx, mol in enumerate(generated):
        conf = Chem.Conformer(mol.GetConformer(0))
        conf.SetId(idx)
        out.AddConformer(conf, assignId=True)
    return out


def empty_rows(input_mol: InputMolecule, output_dir: Path, status: str) -> list[MethodResult]:
    rows: list[MethodResult] = []
    for method in LOQI_METHODS:
        path = output_dir / method / f"{input_mol.mol_id}.sdf"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")
        rows.append(
            MethodResult(
                mol_id=input_mol.mol_id,
                input_smiles=input_mol.smiles,
                source_input=input_mol.source_input,
                generation_method=method,
                set_tier=method.rsplit("_", 1)[-1] if not method.endswith("chembl_count") else "chembl_count",
                num_target_confs=0,
                rotatable_bonds=0,
                generated_candidates=0,
                kept_confs=0,
                finite_rejected=0,
                clash_rejected=0,
                bond_rejected=0,
                stereo_rejected=0,
                rmsd_rejected=0,
                pre_clash_passed=0,
                generation_batches=0,
                minimization_applied=False,
                minimization_input_confs=0,
                minimization_failed=0,
                minimization_invalid=0,
                minimization_error=0,
                post_min_clash_rejected=0,
                selected_confs=0,
                waste_ratio=math.nan,
                minimization_failed_rate=math.nan,
                minimization_error_rate=math.nan,
                post_min_clash_rejected_rate=math.nan,
                pb_input_confs=0,
                pb_pass_confs=0,
                pb_fail_confs=0,
                pb_pass_rate=math.nan,
                pb_check_fail_counts_json="{}",
                pb_check_fail_rates_json="{}",
                walltime_seconds=0.0,
                status=status,
                sdf_path=str(path),
            )
        )
    return rows


def process_molecule(
    input_mol: InputMolecule,
    sampler: LoqiSampler,
    output_dir: Path,
    topology_root: Path,
    fixed_set_size: int,
    seed: int,
    posebusters_workers: int,
    posebusters_energy_threads: int,
) -> list[MethodResult]:
    start = time.perf_counter()
    paths = {method: output_dir / method / f"{input_mol.mol_id}.sdf" for method in LOQI_METHODS}

    if not input_mol.chembl3d_group or not input_mol.chembl3d_mol_id:
        return empty_rows(input_mol, output_dir, "missing_chembl3d_mapping")

    reference_mol, _source = load_torsion_ref(
        input_mol.chembl3d_group,
        input_mol.chembl3d_mol_id,
        topology_root,
        Path(input_mol.source_input),
    )
    if reference_mol is None:
        return empty_rows(input_mol, output_dir, "chembl3d_ref_load_failed")

    base_mol = Chem.Mol(reference_mol)
    base_mol.RemoveAllConformers()
    rotatable_bonds = int(Descriptors.NumRotatableBonds(base_mol))
    dynamic_target = dynamic_candidate_count(rotatable_bonds)
    chembl_target = chembl_count_target(input_mol)

    generated, validation_errors, batches = sampler.generate(input_mol.smiles, fixed_set_size)
    if validation_errors:
        for error in validation_errors:
            print(f"[validation] {input_mol.mol_id}: {error}", flush=True)
    if len(generated) < fixed_set_size:
        return empty_rows(input_mol, output_dir, "loqi_failed_to_fill_pool")

    fixed_pre_pb = mol_from_generated(generated[:fixed_set_size])
    dynamic_indices = select_dynamic_indices(
        fixed_pre_pb.GetNumConformers(),
        dynamic_target,
        seed,
        f"{input_mol.mol_id}:loqi_raw:dynamic_indices",
    )
    chembl_count_indices = select_dynamic_indices(
        fixed_pre_pb.GetNumConformers(),
        chembl_target,
        seed,
        f"{input_mol.mol_id}:loqi_raw:chembl_count_indices",
    )

    dynamic_pre_pb = subset_mol_by_indices(fixed_pre_pb, dynamic_indices, fixed_pre_pb)
    chembl_count_pre_pb = subset_mol_by_indices(fixed_pre_pb, chembl_count_indices, fixed_pre_pb)

    fixed_records = [single_conf_mol(fixed_pre_pb, conf.GetId()) for conf in fixed_pre_pb.GetConformers()]
    fixed_pb = posebusters_geometry_passes(
        fixed_records,
        reference_mol,
        max_workers=posebusters_workers,
        energy_num_threads=posebusters_energy_threads,
    )
    fixed_passes = fixed_pb.passes
    if len(fixed_passes) != fixed_pre_pb.GetNumConformers():
        raise RuntimeError(
            f"PoseBusters returned {len(fixed_passes)} result(s) for "
            f"{fixed_pre_pb.GetNumConformers()} conformer(s)."
        )

    dynamic_passes = [fixed_passes[source_idx] for source_idx in dynamic_indices]
    chembl_count_passes = [fixed_passes[source_idx] for source_idx in chembl_count_indices]
    dynamic_check_rows = [fixed_pb.check_rows[source_idx] for source_idx in dynamic_indices]
    chembl_count_check_rows = [fixed_pb.check_rows[source_idx] for source_idx in chembl_count_indices]

    fixed_out = filter_mol_by_passes(fixed_pre_pb, fixed_passes)
    dynamic_out = filter_mol_by_passes(dynamic_pre_pb, dynamic_passes)
    chembl_count_out = filter_mol_by_passes(chembl_count_pre_pb, chembl_count_passes)

    write_molecule_sdf(
        fixed_out,
        input_mol,
        paths["loqi_raw_fixed"],
        "loqi_raw_fixed",
        "fixed",
        rotatable_bonds,
        fixed_set_size,
        minimization_applied=False,
    )
    write_indices_sidecar(
        indices_sidecar_path(paths["loqi_raw_fixed"]),
        input_mol.mol_id,
        "loqi",
        "fixed",
        list(range(fixed_pre_pb.GetNumConformers())),
    )
    write_molecule_sdf(
        dynamic_out,
        input_mol,
        paths["loqi_raw_dynamic"],
        "loqi_raw_dynamic",
        "dynamic",
        rotatable_bonds,
        dynamic_target,
        minimization_applied=False,
    )
    write_indices_sidecar(
        indices_sidecar_path(paths["loqi_raw_dynamic"]),
        input_mol.mol_id,
        "loqi",
        "dynamic",
        dynamic_indices,
    )
    write_molecule_sdf(
        chembl_count_out,
        input_mol,
        paths["loqi_raw_chembl_count"],
        "loqi_raw_chembl_count",
        "chembl_count",
        rotatable_bonds,
        chembl_target,
        minimization_applied=False,
    )
    write_indices_sidecar(
        indices_sidecar_path(paths["loqi_raw_chembl_count"]),
        input_mol.mol_id,
        "loqi",
        "chembl_count",
        chembl_count_indices,
    )

    stats = FilterStats(
        generated_candidates=len(generated),
        pre_clash_passed=fixed_pre_pb.GetNumConformers(),
        generation_batches=batches,
    )
    walltime = time.perf_counter() - start
    fixed_pass = sum(fixed_passes)
    dynamic_pass = sum(dynamic_passes)
    chembl_pass = sum(chembl_count_passes)
    fixed_fail_counts_json, fixed_fail_rates_json = summarize_posebusters_checks(fixed_pb.check_rows)
    dynamic_fail_counts_json, dynamic_fail_rates_json = summarize_posebusters_checks(dynamic_check_rows)
    chembl_fail_counts_json, chembl_fail_rates_json = summarize_posebusters_checks(chembl_count_check_rows)

    return [
        make_method_result(
            input_mol,
            "loqi_raw_fixed",
            "fixed",
            fixed_set_size,
            rotatable_bonds,
            stats,
            pre_pb_confs=fixed_pre_pb.GetNumConformers(),
            pb_input=len(fixed_passes),
            pb_pass=fixed_pass,
            pb_fail=len(fixed_passes) - fixed_pass,
            kept_confs=fixed_out.GetNumConformers(),
            status="ok",
            sdf_path=paths["loqi_raw_fixed"],
            minimization_applied=False,
            pb_check_fail_counts_json=fixed_fail_counts_json,
            pb_check_fail_rates_json=fixed_fail_rates_json,
            walltime_seconds=walltime,
        ),
        make_method_result(
            input_mol,
            "loqi_raw_dynamic",
            "dynamic",
            dynamic_target,
            rotatable_bonds,
            stats,
            pre_pb_confs=dynamic_pre_pb.GetNumConformers(),
            pb_input=len(dynamic_passes),
            pb_pass=dynamic_pass,
            pb_fail=len(dynamic_passes) - dynamic_pass,
            kept_confs=dynamic_out.GetNumConformers(),
            status="empty_dynamic_subset"
            if dynamic_out.GetNumConformers() == 0
            else ("dynamic_target_capped" if dynamic_target > fixed_pre_pb.GetNumConformers() else "ok"),
            sdf_path=paths["loqi_raw_dynamic"],
            minimization_applied=False,
            pb_check_fail_counts_json=dynamic_fail_counts_json,
            pb_check_fail_rates_json=dynamic_fail_rates_json,
            walltime_seconds=walltime,
        ),
        make_method_result(
            input_mol,
            "loqi_raw_chembl_count",
            "chembl_count",
            chembl_target,
            rotatable_bonds,
            stats,
            pre_pb_confs=chembl_count_pre_pb.GetNumConformers(),
            pb_input=len(chembl_count_passes),
            pb_pass=chembl_pass,
            pb_fail=len(chembl_count_passes) - chembl_pass,
            kept_confs=chembl_count_out.GetNumConformers(),
            status="empty_chembl_count_subset"
            if chembl_count_out.GetNumConformers() == 0
            else ("chembl_count_target_capped" if chembl_target > fixed_pre_pb.GetNumConformers() else "ok"),
            sdf_path=paths["loqi_raw_chembl_count"],
            minimization_applied=False,
            pb_check_fail_counts_json=chembl_fail_counts_json,
            pb_check_fail_rates_json=chembl_fail_rates_json,
            walltime_seconds=walltime,
        ),
    ]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chembl-map-csv", type=Path, required=True)
    parser.add_argument("--ligand-dir", type=Path, required=True)
    parser.add_argument("--chembl3d-topology-root", type=Path, default=Path("/mnt/weka/mbedrosian/data/chembl3d/topologies"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=LOQI_ROOT / "scripts/conf/loqi/loqi.yaml")
    parser.add_argument("--ckpt", type=Path, default=LOQI_ROOT / "data/loqi.ckpt")
    parser.add_argument("--fixed-set-size", type=positive_int, default=1000)
    parser.add_argument("--batch-size", type=positive_int, default=512)
    parser.add_argument("--n-steps", type=positive_int, default=25)
    parser.add_argument("--target-molecule-size", type=positive_int, default=50)
    parser.add_argument("--limit-molecules", type=str, default="all")
    parser.add_argument("--molecule-offset", type=nonnegative_int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--posebusters-workers", type=positive_int, default=8)
    parser.add_argument("--posebusters-energy-threads", type=positive_int, default=1)
    parser.add_argument("--no-atom-aware-batching", action="store_true")
    parser.add_argument("--no-add-hs", action="store_true")
    parser.add_argument("--no-use-stereo-bonds", action="store_true")
    parser.add_argument("--merge-manifest", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    output_dir = resolve_generation_dir(args.output_dir)
    if args.merge_manifest:
        manifest = merge_manifest_parts(output_dir, args.chembl_map_csv)
        print(f"Merged manifest: {manifest}")
        return

    molecules = load_intersection_molecules(
        args.chembl_map_csv,
        args.ligand_dir,
        limit=parse_limit_molecules(args.limit_molecules),
        offset=args.molecule_offset,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    for method in LOQI_METHODS:
        (output_dir / method).mkdir(parents=True, exist_ok=True)

    sampler = LoqiSampler(
        config_path=args.config,
        ckpt_path=args.ckpt,
        batch_size=args.batch_size,
        n_steps=args.n_steps,
        atom_aware_batching=not args.no_atom_aware_batching,
        target_molecule_size=args.target_molecule_size,
        add_hs=not args.no_add_hs,
        use_stereo_bonds=not args.no_use_stereo_bonds,
    )
    print(
        f"LoQI device={sampler.device} batch_size={args.batch_size} "
        f"fixed_set_size={args.fixed_set_size} molecules={len(molecules)}",
        flush=True,
    )

    all_rows: list[MethodResult] = []
    for input_mol in molecules:
        print(f"[molecule] {input_mol.mol_id}", flush=True)
        rows = process_molecule(
            input_mol=input_mol,
            sampler=sampler,
            output_dir=output_dir,
            topology_root=args.chembl3d_topology_root,
            fixed_set_size=args.fixed_set_size,
            seed=args.seed,
            posebusters_workers=args.posebusters_workers,
            posebusters_energy_threads=args.posebusters_energy_threads,
        )
        all_rows.extend(rows)
        if len(molecules) == 1:
            write_manifest(output_dir / "manifest_parts" / f"{input_mol.mol_id}.tsv", rows)

    if len(molecules) != 1:
        write_manifest(output_dir / "manifest.tsv", all_rows)

    kept = {method: 0 for method in LOQI_METHODS}
    pb_pass = {method: 0 for method in LOQI_METHODS}
    pb_input = {method: 0 for method in LOQI_METHODS}
    for row in all_rows:
        kept[row.generation_method] += row.kept_confs
        pb_pass[row.generation_method] += row.pb_pass_confs
        pb_input[row.generation_method] += row.pb_input_confs
    for method in LOQI_METHODS:
        print(f"{method}: kept={kept[method]} PB={pb_pass[method]}/{pb_input[method]}", flush=True)


if __name__ == "__main__":
    main()

