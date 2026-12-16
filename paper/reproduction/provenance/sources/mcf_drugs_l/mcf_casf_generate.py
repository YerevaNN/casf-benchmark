#!/usr/bin/env python3
"""Generate CASF conformer-set outputs with apple/ml-mcf's large DRUGS checkpoint."""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import scipy.linalg
import torch
import torch.nn.functional as F
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors
from rdkit.Chem.rdchem import BondType as BT
from rdkit.Chem.rdchem import ChiralType

MCF_ROOT = Path("/mnt/weka/mbedrosian/codex_dir/mcf_drugs_l")
MCF_REPO = MCF_ROOT / "repo"
MOLGEN_ROOT = Path("/home/mbedrosian/code/3DMolGen")

sys.path.insert(0, str(MCF_REPO))
sys.path.insert(0, str(MOLGEN_ROOT / "src"))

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
from utils.metrics import set_rdmol_positions  # noqa: E402
from utils.modelrunner import modelrunner  # noqa: E402

MCF_METHODS = (
    "mcf_drugs_l_raw_fixed",
    "mcf_drugs_l_raw_dynamic",
    "mcf_drugs_l_raw_chembl_count",
)

DRUG_TYPES = {
    "H": 0,
    "Li": 1,
    "B": 2,
    "C": 3,
    "N": 4,
    "O": 5,
    "F": 6,
    "Na": 7,
    "Mg": 8,
    "Al": 9,
    "Si": 10,
    "P": 11,
    "S": 12,
    "Cl": 13,
    "K": 14,
    "Ca": 15,
    "V": 16,
    "Cr": 17,
    "Mn": 18,
    "Cu": 19,
    "Zn": 20,
    "Ga": 21,
    "Ge": 22,
    "As": 23,
    "Se": 24,
    "Br": 25,
    "Ag": 26,
    "In": 27,
    "Sb": 28,
    "I": 29,
    "Gd": 30,
    "Pt": 31,
    "Au": 32,
    "Hg": 33,
    "Bi": 34,
}
CHIRALITY = {
    ChiralType.CHI_TETRAHEDRAL_CW: -1.0,
    ChiralType.CHI_TETRAHEDRAL_CCW: 1.0,
    ChiralType.CHI_UNSPECIFIED: 0.0,
    ChiralType.CHI_OTHER: 0.0,
}
BONDS = {BT.SINGLE: 0, BT.DOUBLE: 1, BT.TRIPLE: 2, BT.AROMATIC: 3}
NORMALIZER = torch.tensor([-16.8567, 16.6408, -10.4640, 10.6586, -7.1461, 7.4427])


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


def one_k_encoding(value: object, choices: list[object]) -> list[int]:
    encoding = [0] * (len(choices) + 1)
    encoding[choices.index(value) if value in choices else -1] = 1
    return encoding


def load_intersection_molecules(
    chembl_map_csv: Path,
    ligand_dir: Path,
    limit: int | None,
    offset: int,
) -> list[InputMolecule]:
    molecules: list[InputMolecule] = []
    with chembl_map_csv.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            ligand_id = row["ligand_id"].strip()
            smiles = row.get("chembl3d_isomeric_smiles") or row.get("casf_heavy_isomeric_smiles") or ""
            raw_conformer_count = str(row.get("conformer_count", "0")).strip()
            source_file = row.get("source_file", f"{ligand_id}.mol2").strip()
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
    with chembl_map_csv.open("r", encoding="utf-8", newline="") as handle:
        return [safe_mol_id(row["ligand_id"].strip()) for row in csv.DictReader(handle)]


def merge_manifest_parts(output_dir: Path, chembl_map_csv: Path) -> Path:
    parts_dir = output_dir / "manifest_parts"
    part_paths = sorted(parts_dir.glob("*.tsv")) if parts_dir.is_dir() else []
    if not part_paths:
        raise FileNotFoundError(f"No manifest parts found under {parts_dir}")

    expected_ids = expected_manifest_mol_ids(chembl_map_csv)
    found_stems = {path.stem for path in part_paths}
    missing = sorted(set(expected_ids) - found_stems)
    unexpected = sorted(found_stems - set(expected_ids))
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
        methods = {str(row.get("generation_method", "")) for row in part_rows}
        if mol_ids != {part_path.stem}:
            raise ValueError(f"Manifest part {part_path} has mol_id values {sorted(mol_ids)}")
        if methods != set(MCF_METHODS):
            raise ValueError(f"Manifest part {part_path} has methods {sorted(methods)}")
        rows_by_mol[part_path.stem] = part_rows

    if not fields:
        raise ValueError("Manifest parts contain no header row")

    manifest_path = output_dir / "manifest.tsv"
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        for mol_id in expected_ids:
            writer.writerows(rows_by_mol[mol_id])
    return manifest_path


def molecule_from_smiles(smiles: str, seed: int) -> tuple[Chem.Mol | None, str]:
    if "." in smiles:
        return None, "fragmented_smiles"
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, "smiles_parse_failed"
    unsupported = sorted({atom.GetSymbol() for atom in mol.GetAtoms()} - set(DRUG_TYPES))
    if unsupported:
        return None, f"unsupported_elements:{','.join(unsupported)}"
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    params.numThreads = 1
    params.enforceChirality = True
    status = AllChem.EmbedMolecule(mol, params)
    if status != 0:
        return None, "rdkit_embedding_failed"
    return mol, ""


def calculate_eigenfuncs(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor | None:
    adj = torch.zeros((num_nodes, num_nodes), dtype=torch.float32)
    if edge_index.numel():
        adj[edge_index[0], edge_index[1]] = 1.0
    deg = adj.sum(dim=1)
    lap = torch.diag(deg) - adj
    try:
        eigenvalues, eigenvectors = scipy.linalg.eigh(
            lap.numpy(),
            torch.diag(deg).numpy(),
        )
    except Exception:
        return None
    eigenvectors = eigenvectors[:, eigenvalues.argsort()]
    eig_vec = torch.from_numpy(np.real(eigenvectors[:, 1:])).float()
    eig_vec = eig_vec * math.sqrt(num_nodes)
    return eig_vec if eig_vec.shape[0] == num_nodes else None


def featurize_mol(mol: Chem.Mol, n_eigenfuncs: int) -> torch.Tensor | None:
    num_atoms = mol.GetNumAtoms()
    type_idx: list[int] = []
    atom_features: list[int] = []
    ring = mol.GetRingInfo()
    for i, atom in enumerate(mol.GetAtoms()):
        symbol = atom.GetSymbol()
        if symbol not in DRUG_TYPES:
            return None
        type_idx.append(DRUG_TYPES[symbol])
        atom_features.append(1 if atom.GetIsAromatic() else 0)
        atom_features.extend(one_k_encoding(atom.GetDegree(), [0, 1, 2, 3, 4, 5, 6]))
        atom_features.extend(
            one_k_encoding(
                atom.GetHybridization(),
                [
                    Chem.rdchem.HybridizationType.SP,
                    Chem.rdchem.HybridizationType.SP2,
                    Chem.rdchem.HybridizationType.SP3,
                    Chem.rdchem.HybridizationType.SP3D,
                    Chem.rdchem.HybridizationType.SP3D2,
                ],
            )
        )
        atom_features.extend(one_k_encoding(atom.GetImplicitValence(), [0, 1, 2, 3, 4, 5, 6]))
        atom_features.extend(one_k_encoding(atom.GetFormalCharge(), [-1, 0, 1]))
        atom_features.extend(
            [
                int(ring.IsAtomInRingOfSize(i, 3)),
                int(ring.IsAtomInRingOfSize(i, 4)),
                int(ring.IsAtomInRingOfSize(i, 5)),
                int(ring.IsAtomInRingOfSize(i, 6)),
                int(ring.IsAtomInRingOfSize(i, 7)),
                int(ring.IsAtomInRingOfSize(i, 8)),
            ]
        )
        atom_features.extend(one_k_encoding(int(ring.NumAtomRings(i)), [0, 1, 2, 3]))

    row: list[int] = []
    col: list[int] = []
    for bond in mol.GetBonds():
        if bond.GetBondType() not in BONDS:
            return None
        start = bond.GetBeginAtomIdx()
        end = bond.GetEndAtomIdx()
        row.extend([start, end])
        col.extend([end, start])
    edge_index = torch.tensor([row, col], dtype=torch.long)
    if edge_index.numel():
        perm = (edge_index[0] * num_atoms + edge_index[1]).argsort()
        edge_index = edge_index[:, perm]

    eig_vecs = calculate_eigenfuncs(edge_index, num_atoms)
    if eig_vecs is None:
        return None
    eig_vecs = eig_vecs[:, :n_eigenfuncs]
    if num_atoms <= n_eigenfuncs:
        zero_vec = torch.zeros(num_atoms, n_eigenfuncs - num_atoms + 1)
        zero_vec = torch.clamp(zero_vec, min=1e-8)
        eig_vecs = torch.cat((eig_vecs, zero_vec), dim=1)

    pos = torch.tensor(mol.GetConformer(0).GetPositions(), dtype=torch.float32)
    min_x, max_x, min_y, max_y, min_z, max_z = NORMALIZER
    pos[:, 0] = (pos[:, 0] - min_x) / (max_x - min_x)
    pos[:, 1] = (pos[:, 1] - min_y) / (max_y - min_y)
    pos[:, 2] = (pos[:, 2] - min_z) / (max_z - min_z)
    pos = (pos * 2.0) - 1.0
    pos = pos - pos.mean(dim=0, keepdim=True)

    x1 = F.one_hot(torch.tensor(type_idx), num_classes=len(DRUG_TYPES)).float()
    x2 = torch.tensor(atom_features, dtype=torch.float32).view(num_atoms, -1)
    return torch.cat([eig_vecs, x1, x2, pos], dim=1)


class McfSampler:
    def __init__(self, ckpt_path: Path, batch_size: int, n_eigenfuncs: int, seed: int, sampling_fn: str) -> None:
        self.batch_size = int(batch_size)
        self.n_eigenfuncs = int(n_eigenfuncs)
        self.seed = int(seed)
        self.sampling_fn = str(sampling_fn)

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if torch.cuda.is_available():
            torch.set_float32_matmul_precision("high")

        import pyvista as pv

        if not hasattr(pv, "start_xvfb"):
            pv.start_xvfb = lambda *args, **kwargs: None

        cwd = Path.cwd()
        os.chdir(MCF_REPO)
        try:
            self.model, _checkpoint_config = modelrunner(str(ckpt_path))
        finally:
            os.chdir(cwd)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.sampling_fn = self.sampling_fn
        self.model = self.model.to(self.device).eval()

    def generate(self, smiles: str, n_confs: int) -> tuple[list[Chem.Mol], list[str], int]:
        mol, error = molecule_from_smiles(smiles, self.seed)
        if mol is None:
            return [], [error], 0
        coord = featurize_mol(mol, self.n_eigenfuncs)
        if coord is None:
            return [], ["mcf_featurization_failed"], 0

        generated: list[Chem.Mol] = []
        batches = 0
        with torch.inference_mode():
            for start in range(0, n_confs, self.batch_size):
                current = min(self.batch_size, n_confs - start)
                batches += 1
                batch = coord.unsqueeze(0).repeat(current, 1, 1).to(self.device)
                attention_mask = torch.ones(
                    (current, coord.shape[0]),
                    dtype=torch.float32,
                    device=self.device,
                )
                x = batch[:, :, : -self.model.input_signal_num_channels]
                shape = [current, batch.shape[1], 3]
                generator = torch.Generator(device=self.device).manual_seed(self.seed + start)
                noise = torch.randn(shape, device=self.device, generator=generator)
                sampled = self.model.sampling(shape, x, noise, attention_mask=attention_mask)
                sampled = (sampled + 1.0) * 0.5
                min_x, max_x, min_y, max_y, min_z, max_z = NORMALIZER.to(self.device)
                sampled[..., 0] = sampled[..., 0] * (max_x - min_x) + min_x
                sampled[..., 1] = sampled[..., 1] * (max_y - min_y) + min_y
                sampled[..., 2] = sampled[..., 2] * (max_z - min_z) + min_z
                for pos in sampled.detach().cpu():
                    generated.append(set_rdmol_positions(mol, pos[: mol.GetNumAtoms()]))
        return generated, [], batches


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
    for method in MCF_METHODS:
        path = output_dir / method / f"{input_mol.mol_id}.sdf"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")
        tier = "chembl_count" if method.endswith("chembl_count") else method.rsplit("_", 1)[-1]
        rows.append(
            MethodResult(
                mol_id=input_mol.mol_id,
                input_smiles=input_mol.smiles,
                source_input=input_mol.source_input,
                generation_method=method,
                set_tier=tier,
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
    sampler: McfSampler,
    output_dir: Path,
    topology_root: Path,
    fixed_set_size: int,
    seed: int,
    posebusters_workers: int,
    posebusters_energy_threads: int,
) -> list[MethodResult]:
    start = time.perf_counter()
    paths = {method: output_dir / method / f"{input_mol.mol_id}.sdf" for method in MCF_METHODS}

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
    for error in validation_errors:
        print(f"[validation] {input_mol.mol_id}: {error}", flush=True)
    if len(generated) < fixed_set_size:
        return empty_rows(input_mol, output_dir, "mcf_failed_to_fill_pool")

    fixed_pre_pb = mol_from_generated(generated[:fixed_set_size])
    dynamic_indices = select_dynamic_indices(
        fixed_pre_pb.GetNumConformers(),
        dynamic_target,
        seed,
        f"{input_mol.mol_id}:mcf_drugs_l_raw:dynamic_indices",
    )
    chembl_count_indices = select_dynamic_indices(
        fixed_pre_pb.GetNumConformers(),
        chembl_target,
        seed,
        f"{input_mol.mol_id}:mcf_drugs_l_raw:chembl_count_indices",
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
    if len(fixed_pb.passes) != fixed_pre_pb.GetNumConformers():
        raise RuntimeError(
            f"PoseBusters returned {len(fixed_pb.passes)} result(s) for "
            f"{fixed_pre_pb.GetNumConformers()} conformer(s)."
        )

    fixed_passes = fixed_pb.passes
    dynamic_passes = [fixed_passes[source_idx] for source_idx in dynamic_indices]
    chembl_count_passes = [fixed_passes[source_idx] for source_idx in chembl_count_indices]
    dynamic_check_rows = [fixed_pb.check_rows[source_idx] for source_idx in dynamic_indices]
    chembl_count_check_rows = [fixed_pb.check_rows[source_idx] for source_idx in chembl_count_indices]

    fixed_out = filter_mol_by_passes(fixed_pre_pb, fixed_passes)
    dynamic_out = filter_mol_by_passes(dynamic_pre_pb, dynamic_passes)
    chembl_count_out = filter_mol_by_passes(chembl_count_pre_pb, chembl_count_passes)

    outputs = [
        ("mcf_drugs_l_raw_fixed", "fixed", fixed_out, list(range(fixed_pre_pb.GetNumConformers())), fixed_set_size),
        ("mcf_drugs_l_raw_dynamic", "dynamic", dynamic_out, dynamic_indices, dynamic_target),
        (
            "mcf_drugs_l_raw_chembl_count",
            "chembl_count",
            chembl_count_out,
            chembl_count_indices,
            chembl_target,
        ),
    ]
    for method, tier, mol, indices, target in outputs:
        write_molecule_sdf(
            mol,
            input_mol,
            paths[method],
            method,
            tier,
            rotatable_bonds,
            target,
            minimization_applied=False,
        )
        write_indices_sidecar(indices_sidecar_path(paths[method]), input_mol.mol_id, "mcf_drugs_l", tier, indices)

    stats = FilterStats(
        generated_candidates=len(generated),
        pre_clash_passed=fixed_pre_pb.GetNumConformers(),
        generation_batches=batches,
    )
    walltime = time.perf_counter() - start
    fixed_fail_counts_json, fixed_fail_rates_json = summarize_posebusters_checks(fixed_pb.check_rows)
    dynamic_fail_counts_json, dynamic_fail_rates_json = summarize_posebusters_checks(dynamic_check_rows)
    chembl_fail_counts_json, chembl_fail_rates_json = summarize_posebusters_checks(chembl_count_check_rows)

    return [
        make_method_result(
            input_mol,
            "mcf_drugs_l_raw_fixed",
            "fixed",
            fixed_set_size,
            rotatable_bonds,
            stats,
            pre_pb_confs=fixed_pre_pb.GetNumConformers(),
            pb_input=len(fixed_passes),
            pb_pass=sum(fixed_passes),
            pb_fail=len(fixed_passes) - sum(fixed_passes),
            kept_confs=fixed_out.GetNumConformers(),
            status="ok",
            sdf_path=paths["mcf_drugs_l_raw_fixed"],
            minimization_applied=False,
            pb_check_fail_counts_json=fixed_fail_counts_json,
            pb_check_fail_rates_json=fixed_fail_rates_json,
            walltime_seconds=walltime,
        ),
        make_method_result(
            input_mol,
            "mcf_drugs_l_raw_dynamic",
            "dynamic",
            dynamic_target,
            rotatable_bonds,
            stats,
            pre_pb_confs=dynamic_pre_pb.GetNumConformers(),
            pb_input=len(dynamic_passes),
            pb_pass=sum(dynamic_passes),
            pb_fail=len(dynamic_passes) - sum(dynamic_passes),
            kept_confs=dynamic_out.GetNumConformers(),
            status="empty_dynamic_subset"
            if dynamic_out.GetNumConformers() == 0
            else ("dynamic_target_capped" if dynamic_target > fixed_pre_pb.GetNumConformers() else "ok"),
            sdf_path=paths["mcf_drugs_l_raw_dynamic"],
            minimization_applied=False,
            pb_check_fail_counts_json=dynamic_fail_counts_json,
            pb_check_fail_rates_json=dynamic_fail_rates_json,
            walltime_seconds=walltime,
        ),
        make_method_result(
            input_mol,
            "mcf_drugs_l_raw_chembl_count",
            "chembl_count",
            chembl_target,
            rotatable_bonds,
            stats,
            pre_pb_confs=chembl_count_pre_pb.GetNumConformers(),
            pb_input=len(chembl_count_passes),
            pb_pass=sum(chembl_count_passes),
            pb_fail=len(chembl_count_passes) - sum(chembl_count_passes),
            kept_confs=chembl_count_out.GetNumConformers(),
            status="empty_chembl_count_subset"
            if chembl_count_out.GetNumConformers() == 0
            else ("chembl_count_target_capped" if chembl_target > fixed_pre_pb.GetNumConformers() else "ok"),
            sdf_path=paths["mcf_drugs_l_raw_chembl_count"],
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
    parser.add_argument("--ckpt", type=Path, default=MCF_REPO / "ckpts" / "mcf_drugs_l.ckpt")
    parser.add_argument("--fixed-set-size", type=positive_int, default=1000)
    parser.add_argument("--batch-size", type=positive_int, default=1000)
    parser.add_argument("--n-eigenfuncs", type=positive_int, default=32)
    parser.add_argument("--limit-molecules", type=str, default="all")
    parser.add_argument("--molecule-offset", type=nonnegative_int, default=0)
    parser.add_argument("--sampling-fn", choices=("standard", "ddim"), default="standard")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--posebusters-workers", type=positive_int, default=8)
    parser.add_argument("--posebusters-energy-threads", type=positive_int, default=1)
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
    for method in MCF_METHODS:
        (output_dir / method).mkdir(parents=True, exist_ok=True)

    sampler = McfSampler(
        ckpt_path=args.ckpt,
        batch_size=args.batch_size,
        n_eigenfuncs=args.n_eigenfuncs,
        seed=args.seed,
        sampling_fn=args.sampling_fn,
    )
    print(
        f"MCF device={sampler.device} batch_size={args.batch_size} "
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

    kept = {method: 0 for method in MCF_METHODS}
    pb_pass = {method: 0 for method in MCF_METHODS}
    pb_input = {method: 0 for method in MCF_METHODS}
    for row in all_rows:
        kept[row.generation_method] += row.kept_confs
        pb_pass[row.generation_method] += row.pb_pass_confs
        pb_input[row.generation_method] += row.pb_input_confs
    for method in MCF_METHODS:
        print(f"{method}: kept={kept[method]} PB={pb_pass[method]}/{pb_input[method]}", flush=True)


if __name__ == "__main__":
    main()
