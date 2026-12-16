#!/usr/bin/env python3
"""Generate CASF16 conformer sets with NExT-Mol DMT-L.

This adapter intentionally keeps the CASF manifest/SDF semantics in the
3DMolGen pipeline and uses NExT-Mol only for the model-specific conformer
sampling path.
"""

from __future__ import annotations

import argparse
import csv
import gc
import math
import os
import sys
import time
from copy import deepcopy
from pathlib import Path
from typing import Sequence

import torch
from rdkit import Chem
from rdkit.Chem import Descriptors
from torch.utils.data import DataLoader, Dataset

from molgen3D.pharmacophore.chembl3d_conformer_loader import load_torsion_ref
from molgen3D.pharmacophore.conformer_sets_layout import (
    DEFAULT_CHEMBL_DATASET_ROOT,
    DEFAULT_CHEMBL_MAP_CSV,
    DEFAULT_CORE_LIGAND_DIR,
    DEFAULT_CORE_INTERSECTION_ROOT,
    resolve_generation_dir,
)
from molgen3D.pharmacophore.generate_casf_smiles_conformer_sets import (
    FilterStats,
    InputMolecule,
    MethodResult,
    chembl_count_target,
    dynamic_candidate_count,
    empty_result,
    finalize_pipeline_pair,
    load_intersection_molecules,
    positive_int,
    report_chembl_count_target_cap,
    report_dynamic_target_cap,
    safe_mol_id,
    select_dynamic_indices,
    write_manifest,
)

PROJECT_ROOT = Path("/mnt/weka/mbedrosian/codex_dir/nextmol_dmt_l")
REPO_ROOT = PROJECT_ROOT / "repo"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "generations" / "casf16_core_nextmol_dmt_l_1k"
DEFAULT_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "drugs_dmt_l_e2999.ckpt"
DEFAULT_TOPOLOGY_ROOT = DEFAULT_CHEMBL_DATASET_ROOT / "topologies"
METHOD_FAMILY = "nextmol_dmt_l_raw"
METHODS = (
    f"{METHOD_FAMILY}_fixed",
    f"{METHOD_FAMILY}_dynamic",
    f"{METHOD_FAMILY}_chembl_count",
)


def install_legacy_dependency_shims() -> None:
    import pandas as pd

    if not hasattr(pd.DataFrame, "append"):
        def _append(self, other, ignore_index=False, verify_integrity=False, sort=False):
            return pd.concat(
                [self, other],
                ignore_index=ignore_index,
                verify_integrity=verify_integrity,
                sort=sort,
            )

        pd.DataFrame.append = _append


def _ensure_nextmol_imports(repo_root: Path) -> None:
    repo = str(repo_root.resolve())
    if repo not in sys.path:
        sys.path.insert(0, repo)


def _build_nextmol_args(
    repo_root: Path,
    checkpoint: Path,
    llm_model: str,
    infer_batch_size: int,
    sampling_steps: int,
    seed: int,
    precision: str,
) -> argparse.Namespace:
    _ensure_nextmol_imports(repo_root)
    install_legacy_dependency_shims()
    from data_provider.diffusion_data_module import GeomDrugsTorDFDataModule
    from model.diffusion_pl import DiffussionPL

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--filename", type=str, default="casf_nextmol_dmt_l")
    parser.add_argument("--seed", type=int, default=seed)
    parser.add_argument("--mode", type=str, default="eval_test_conform")
    parser.add_argument("--strategy_name", type=str, default="auto")
    parser.add_argument("--accelerator", type=str, default="gpu")
    parser.add_argument("--devices", type=str, default="1")
    parser.add_argument("--precision", type=str, default=precision)
    parser.add_argument("--delta_max_epochs", type=int, default=10)
    parser.add_argument("--max_epochs", type=int, default=1)
    parser.add_argument("--check_val_every_n_epoch", type=int, default=1)
    parser.add_argument("--save_every_n_epochs", type=int, default=10)
    parser.add_argument("--accumulate_grad_batches", type=int, default=1)
    parser.add_argument("--delta_train", action="store_true", default=False)
    parser.add_argument("--detect_anomaly", action="store_true", default=False)
    parser = DiffussionPL.add_model_specific_args(parser)
    parser.add_argument("--dataset", type=str, default="Geom-drugs-df")
    parser.add_argument("--num_nodes", type=int, default=1)
    parser.add_argument("--world_size", type=int, default=1)
    parser.add_argument("--cache_epoch", type=int, default=5)
    parser.add_argument("--load_test_only", action="store_true", default=True)
    parser.add_argument("--use_ema", action="store_true", default=False)
    parser.add_argument("--use_flash_attention", action="store_true", default=False)
    parser = GeomDrugsTorDFDataModule.add_model_specific_args(parser)
    parser.add_argument("--condition_property", type=str, default=None)

    args = parser.parse_args([])
    args.root = str(repo_root / "data" / "GEOM-DRUGS")
    args.llm_model = llm_model
    args.init_checkpoint = str(checkpoint)
    args.infer_batch_size = int(infer_batch_size)
    args.batch_size = int(infer_batch_size)
    args.sampling_steps = int(sampling_steps)
    args.in_node_features = 74
    args.hidden_size = 768
    args.n_blocks = 12
    args.dropout = 0.05
    args.save_eval_only = True
    args.load_test_only = True
    args.rand_smiles = "canonical"
    args.addHs = False
    args.use_llm = False
    args.disable_com = False
    args.not_aug_rotation = True
    return args


class RepeatedSmilesDataset(Dataset):
    """NExT-Mol inference dataset that repeats one SMILES for N samples."""

    def __init__(self, smiles: str, num_samples: int, tokenizer, rand_smiles: str):
        _ensure_nextmol_imports(REPO_ROOT)
        import selfies as sf
        from data_provider.mol_mapping_utils import (
            build_rdkit2rand_smiles_withoutH_mapping,
            get_smiles2selfies_mapping,
        )
        from mol_utils.featurization import featurize_mol_from_smiles_v2

        mol, data = featurize_mol_from_smiles_v2(smiles, dataset="drugs")
        if mol is None or data is None:
            raise ValueError(f"NExT-Mol featurization failed for SMILES: {smiles}")

        self.num_samples = int(num_samples)
        self.data = data
        self.data["corrected_smiles"] = smiles
        self.data["corrected_selfies"] = sf.encoder(smiles)
        self.data["rdmol"] = mol
        self.rand_smiles = rand_smiles
        self.tokenizer = tokenizer
        self._mapping_fns = (
            build_rdkit2rand_smiles_withoutH_mapping,
            get_smiles2selfies_mapping,
        )

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int):
        data = deepcopy(self.data)
        data["seed_pos_idx"] = int(idx)
        data["mol_idx"] = 0
        data["rdmol"].RemoveAllConformers()

        build_mapping, selfies_mapping = self._mapping_fns
        rdmol2smiles, output_smiles = build_mapping(data.rdmol, self.rand_smiles)
        rdmol2smiles = rdmol2smiles.tolist()
        smiles2selfies, selfies_tokens, selfies = selfies_mapping(output_smiles)
        data["smiles"] = output_smiles
        data["selfies"] = selfies
        data["rdmol2smiles"] = rdmol2smiles

        rdmol2selfies = torch.zeros(
            (data.rdmol.GetNumAtoms(), len(selfies_tokens)),
            dtype=torch.float,
        )
        rdmol2selfies_mask = torch.zeros((data.rdmol.GetNumAtoms(),), dtype=torch.bool)
        for atom_idx, smiles_idx in enumerate(rdmol2smiles):
            if smiles_idx not in smiles2selfies:
                continue
            for selfies_idx in smiles2selfies[smiles_idx]:
                rdmol2selfies[atom_idx, selfies_idx] = 1
            rdmol2selfies_mask[atom_idx] = True
        data["rdmol2selfies"] = rdmol2selfies
        data["rdmol2selfies_mask"] = rdmol2selfies_mask
        return data


class NextMolDmtLGenerator:
    def __init__(
        self,
        repo_root: Path,
        checkpoint: Path,
        llm_model: str,
        infer_batch_size: int,
        sampling_steps: int,
        seed: int,
        precision: str,
        device: str,
    ):
        _ensure_nextmol_imports(repo_root)
        install_legacy_dependency_shims()
        from data_provider.diffusion_data_module import QM9InferCollater
        from data_provider.diffusion_scheduler import NoiseScheduleVPV2
        from data_provider.conf_gen_cal_metrics import set_rdmol_positions
        from model.diffusion_pl import DiffussionPL

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")
        self.device = torch.device(device)
        self.args = _build_nextmol_args(
            repo_root=repo_root,
            checkpoint=checkpoint,
            llm_model=llm_model,
            infer_batch_size=infer_batch_size,
            sampling_steps=sampling_steps,
            seed=seed,
            precision=precision,
        )
        self.infer_batch_size = int(infer_batch_size)
        self.seed = int(seed)
        self.set_rdmol_positions = set_rdmol_positions

        tokenizer = DiffussionPL.init_tokenizer(self.args)
        self._add_unseen_selfies_tokens(tokenizer, Path(self.args.root))
        noise_scheduler = NoiseScheduleVPV2(
            self.args.noise_scheduler,
            continuous_beta_0=self.args.continuous_beta_0,
            continuous_beta_1=self.args.continuous_beta_1,
            discrete_mode=self.args.discrete_schedule,
        )
        model = DiffussionPL(
            self.args,
            tokenizer=tokenizer,
            max_sf_tokens=190,
            noise_scheduler=noise_scheduler,
            pos_std=2.4777,
            property_normalizations=None,
            property_distribution=None,
        )
        ckpt = torch.load(str(checkpoint), map_location="cpu")
        state_dict = ckpt["ema_state_dict"] if self.args.use_ema and "ema_state_dict" in ckpt else ckpt["state_dict"]
        incompatible = model.load_state_dict(state_dict, strict=False)
        allowed_missing = {
            "diffusion_model.cond_mlp.0.weight",
            "diffusion_model.cond_mlp.0.bias",
            "diffusion_model.cond_mlp.2.weight",
            "diffusion_model.cond_mlp.2.bias",
            "diffusion_model.cond_lin.weight",
            "diffusion_model.cond_lin.bias",
        }
        missing = set(incompatible.missing_keys)
        unexpected = set(incompatible.unexpected_keys)
        if unexpected or missing - allowed_missing:
            raise RuntimeError(
                f"Unexpected checkpoint mismatch: missing={sorted(missing)}, "
                f"unexpected={sorted(unexpected)}"
            )
        model.eval().to(self.device)
        self.model = model
        self.tokenizer = tokenizer
        self.collater = QM9InferCollater(
            max_atoms=178,
            max_sf_tokens=190,
            selfies_tokenizer=tokenizer,
            noise_scheduler=noise_scheduler,
            use_eigvec=False,
            disable_com=False,
        )

    @staticmethod
    def _add_unseen_selfies_tokens(tokenizer, root: Path) -> None:
        token_path = root / "unseen_selfies_tokens.txt"
        if not token_path.is_file():
            token_path = root / "unseen_sf_tokens.txt"
        if not token_path.is_file():
            raise FileNotFoundError(
                f"NExT-Mol GEOM-DRUGS data root is missing unseen token file under {root}. "
                "Download/extract GEOM-DRUGS before running inference."
            )
        vocab = tokenizer.get_vocab()
        for token in token_path.read_text(encoding="utf-8").splitlines():
            if token and token not in vocab:
                tokenizer.add_tokens(token)

    def generate(self, smiles: str, num_samples: int) -> tuple[list[Chem.Mol], int]:
        dataset = RepeatedSmilesDataset(
            smiles=smiles,
            num_samples=num_samples,
            tokenizer=self.tokenizer,
            rand_smiles=self.args.rand_smiles,
        )
        loader = DataLoader(
            dataset,
            batch_size=self.infer_batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=False,
            drop_last=False,
            collate_fn=self.collater,
        )
        dtype = torch.bfloat16 if self.args.precision.startswith("bf16") else torch.float16
        out: list[Chem.Mol] = []
        for batch_idx, (data_batch, selfies_batch) in enumerate(loader):
            torch.manual_seed(self.seed + batch_idx)
            if self.device.type == "cuda":
                torch.cuda.manual_seed_all(self.seed + batch_idx)
            data_batch = data_batch.to(self.device)
            selfies_batch = selfies_batch.to(self.device)
            with torch.inference_mode(), torch.cuda.amp.autocast(
                enabled=self.device.type == "cuda",
                dtype=dtype,
            ):
                data_batch, sampled_positions, _mae_loss = self.model.sample(
                    data_batch,
                    selfies_batch,
                )
            sampled_positions = sampled_positions.float().cpu().numpy()
            node_index = 0
            for row_idx in range(len(data_batch.rdmol)):
                mol = deepcopy(data_batch.rdmol[row_idx])
                mol.RemoveAllConformers()
                num_nodes = mol.GetNumAtoms()
                positions = sampled_positions[node_index : node_index + num_nodes]
                node_index += num_nodes
                mol = self.set_rdmol_positions(
                    mol,
                    positions,
                    removeHs=False,
                    add_conformer=True,
                )
                out.append(mol)
        return out[:num_samples], len(loader)


def multi_conf_mol(mols: Sequence[Chem.Mol]) -> Chem.Mol:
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
    generator: NextMolDmtLGenerator,
) -> list[MethodResult]:
    output_dir = Path(args.output_dir)
    paths = {method: output_dir / method / f"{input_mol.mol_id}.sdf" for method in METHODS}
    pipeline_start_time = time.perf_counter()

    if not input_mol.smiles:
        return [
            empty_result(input_mol, method, "missing_input_smiles", paths[method])
            for method in METHODS
        ]

    reference_mol, _reference_source = load_torsion_ref(
        input_mol.chembl3d_group,
        input_mol.chembl3d_mol_id,
        Path(args.chembl3d_topology_root),
        Path(input_mol.source_input),
    )
    if reference_mol is None:
        return [
            empty_result(input_mol, method, "reference_load_failed", paths[method])
            for method in METHODS
        ]

    base_mol = Chem.Mol(reference_mol)
    base_mol.RemoveAllConformers()
    rotatable_bonds = int(Descriptors.NumRotatableBonds(base_mol))
    dynamic_target = dynamic_candidate_count(rotatable_bonds)
    chembl_target = chembl_count_target(input_mol)
    report_dynamic_target_cap(input_mol, rotatable_bonds, dynamic_target, args.fixed_set_size)
    report_chembl_count_target_cap(input_mol, chembl_target, args.fixed_set_size)

    try:
        generated, batches = generator.generate(input_mol.smiles, args.fixed_set_size)
        fixed_pre_pb = multi_conf_mol(generated)
    except Exception as exc:
        walltime = time.perf_counter() - pipeline_start_time
        status = f"nextmol_generation_failed:{type(exc).__name__}"
        print(f"[{input_mol.mol_id}] {status}: {exc}", flush=True)
        return [empty_result(input_mol, method, status, paths[method], walltime) for method in METHODS]

    if fixed_pre_pb.GetNumConformers() == 0:
        walltime = time.perf_counter() - pipeline_start_time
        return [
            empty_result(input_mol, method, "no_generated_conformers", paths[method], walltime)
            for method in METHODS
        ]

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
    chembl_count_indices = select_dynamic_indices(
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
        chembl_count_indices=chembl_count_indices,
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
        pipeline_start_time=pipeline_start_time,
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
            raise ValueError(
                f"Manifest part {part_path} has methods {sorted(methods)}, "
                f"expected {list(METHODS)}"
            )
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


def parse_limit_molecules(value: str) -> int | None:
    if value.lower() == "all":
        return None
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("--limit_molecules must be non-negative or all")
    return parsed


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

    generator = NextMolDmtLGenerator(
        repo_root=Path(args.repo_root),
        checkpoint=Path(args.checkpoint),
        llm_model=args.llm_model,
        infer_batch_size=args.infer_batch_size,
        sampling_steps=args.sampling_steps,
        seed=args.seed,
        precision=args.precision,
        device=args.device,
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
    parser.add_argument("--chembl_map_csv", type=Path, default=DEFAULT_CHEMBL_MAP_CSV)
    parser.add_argument("--ligand_dir", type=Path, default=DEFAULT_CORE_LIGAND_DIR)
    parser.add_argument("--chembl3d_topology_root", type=Path, default=DEFAULT_TOPOLOGY_ROOT)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--repo_root", type=Path, default=REPO_ROOT)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--llm_model", type=str, default="acharkq/MoLlama")
    parser.add_argument("--limit_molecules", type=str, default="all")
    parser.add_argument("--molecule_offset", type=int, default=0)
    parser.add_argument("--merge_manifest", action="store_true")
    parser.add_argument("--fixed_set_size", type=positive_int, default=1000)
    parser.add_argument("--infer_batch_size", type=positive_int, default=1000)
    parser.add_argument("--sampling_steps", type=positive_int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--posebusters_workers", type=positive_int, default=int(os.environ.get("PB_WORKERS", "8")))
    parser.add_argument(
        "--posebusters_energy_threads",
        type=positive_int,
        default=int(os.environ.get("PB_ENERGY_THREADS", "1")),
    )
    parser.add_argument("--precision", choices=("bf16-mixed", "16-mixed", "32"), default="bf16-mixed")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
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
