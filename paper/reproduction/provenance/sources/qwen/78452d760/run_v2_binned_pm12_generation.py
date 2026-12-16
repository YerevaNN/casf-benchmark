#!/usr/bin/env python3
"""Generate CASF core, deduplicated CASF ref, and PLINDER-22 with V2 PM12.

The CASF-ref input is materialized from the frozen selection manifest before any
GPU work.  Both generation and downstream CASF analysis consume that same
1,044-row mapping, so duplicate crystal entries cannot re-enter the results.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from collections import Counter
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_EXPORT = Path(
    "/mnt/weka/mbedrosian/pretraining-runs/20261028-qwen17b-pair-v2/"
    "binned/training/hf_exports/step-66057"
)
DEFAULT_BIN_CONFIG = Path(
    "/mnt/weka/vtarasov/code/3DMolGen/src/molgen3D/config/"
    "bin_configs/uniform_bins_pm12.json"
)
DEFAULT_SELECTION_MANIFEST = (
    REPO_ROOT / "data/mapping/casf16_ref_dedup_selection_v1.csv"
)
DEFAULT_WORK_ROOT = Path(
    "/mnt/weka/mbedrosian/pharma_generation_analysis/"
    "v2_1p7b_binned_pm12_step66057"
)
DEFAULT_RUN_ID = "qwen_1p7b_v2_binned_pm12_step66057"
DEFAULT_INPUTS = {
    "core": Path(
        "/mnt/weka/mbedrosian/data/casf16/"
        "casf16_core_chembl3d_exact_intersection.csv"
    ),
    "ref": DEFAULT_WORK_ROOT / "inputs/casf16_ref_dedup_selected_v1.csv",
    "plinder": Path("/mnt/weka/vtarasov/druglike_smi.pickle"),
}
EXPECTED_MOLECULES = {"core": 94, "ref": 1044, "plinder": 22}
PLINDER22_EXCLUDED_SMILES = {
    "CC(C)C[C@H](NC(=O)[C@H](Cc1ccccc1)NC(=O)c1cnccn1)B(O)O"
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def atomic_json_dump(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def atomic_pickle_dump(path: Path, payload: object) -> None:
    import cloudpickle

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("wb") as handle:
        cloudpickle.dump(payload, handle, protocol=4)
    os.replace(temporary, path)


def is_selected(value: object) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def prepare_ref_input(selection_manifest: Path, output_path: Path) -> dict:
    """Write the selected 1,044 CASF-ref rows as the sole ref mapping."""
    with selection_manifest.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"Missing header: {selection_manifest}")
        rows = list(reader)
        fieldnames = list(reader.fieldnames)

    required = {"ligand_id", "chembl3d_isomeric_smiles", "selected"}
    missing = required - set(fieldnames)
    if missing:
        raise ValueError(f"Selection manifest lacks columns: {sorted(missing)}")
    selected = [row for row in rows if is_selected(row["selected"])]
    ligand_ids = [row["ligand_id"].strip() for row in selected]
    smiles = [row["chembl3d_isomeric_smiles"].strip() for row in selected]
    if len(rows) != 1236 or len(selected) != EXPECTED_MOLECULES["ref"]:
        raise ValueError(
            f"Unexpected CASF-ref selection counts: total={len(rows)} "
            f"selected={len(selected)}"
        )
    if len(set(ligand_ids)) != len(selected) or len(set(smiles)) != len(selected):
        raise ValueError("Selected CASF-ref mapping is not one ligand per SMILES")
    if any(not value for value in (*ligand_ids, *smiles)):
        raise ValueError("Selected CASF-ref mapping contains blank identities")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f".{output_path.name}.{os.getpid()}.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(selected)
    os.replace(temporary, output_path)

    payload = {
        "selection_manifest": str(selection_manifest.resolve()),
        "selection_manifest_sha256": sha256(selection_manifest),
        "selected_mapping": str(output_path.resolve()),
        "selected_mapping_sha256": sha256(output_path),
        "selection_version": "casf-ref-dedup-v1",
        "source_entries": len(rows),
        "selected_entries": len(selected),
        "unique_selected_ligand_ids": len(set(ligand_ids)),
        "unique_selected_smiles": len(set(smiles)),
    }
    atomic_json_dump(output_path.with_suffix(".json"), payload)
    return payload


def validate_model_export(model_export: Path) -> dict:
    model_export = model_export.resolve()
    required = (
        "config.json",
        "model-00001-of-00001.safetensors",
        "model.safetensors.index.json",
        "tokenizer.json",
        "molgen3d_export_manifest.json",
        "molgen3d_tokenizer_manifest.json",
    )
    missing = [name for name in required if not (model_export / name).is_file()]
    if missing:
        raise ValueError(f"Incomplete model export: missing {missing}")

    config = read_json(model_export / "config.json")
    architecture = {
        "hidden_size": config.get("hidden_size"),
        "num_hidden_layers": config.get("num_hidden_layers"),
        "num_attention_heads": config.get("num_attention_heads"),
        "vocab_size": config.get("vocab_size"),
    }
    expected = {
        "hidden_size": 2048,
        "num_hidden_layers": 28,
        "num_attention_heads": 16,
        "vocab_size": 151936,
    }
    if architecture != expected:
        raise ValueError(f"Export is not the expected Qwen3-1.7B model: {architecture}")

    export_manifest = read_json(model_export / "molgen3d_export_manifest.json")
    if export_manifest.get("final") is not True:
        raise ValueError("Model export is not marked final")
    representation = export_manifest.get("metadata", {}).get("representation", {})
    if representation.get("format_version") != "legacy-binned-pm12-v1":
        raise ValueError(f"Unexpected representation: {representation}")
    if representation.get("coordinate_interval") != [-12.0, 12.0]:
        raise ValueError(f"Unexpected coordinate interval: {representation}")

    tokenizer_manifest = read_json(model_export / "molgen3d_tokenizer_manifest.json")
    if tokenizer_manifest.get("representation", {}).get("format_version") != (
        "legacy-binned-pm12-v1"
    ):
        raise ValueError("Tokenizer is not the legacy PM12 tokenizer")
    return {
        "path": str(model_export),
        "architecture": architecture,
        "config_sha256": sha256(model_export / "config.json"),
        "export_manifest_digest": export_manifest.get("digest"),
        "tokenizer_sha256": sha256(model_export / "tokenizer.json"),
    }


def load_smiles(cohort: str, input_path: Path) -> list[str]:
    if cohort in {"core", "ref"}:
        with input_path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        if cohort == "ref" and any(not is_selected(row.get("selected")) for row in rows):
            raise ValueError("CASF-ref input contains an unselected crystal")
        smiles = [row["chembl3d_isomeric_smiles"].strip() for row in rows]
    elif cohort == "plinder":
        import cloudpickle

        with input_path.open("rb") as handle:
            smiles = list(cloudpickle.load(handle))
        smiles = [smi for smi in smiles if smi not in PLINDER22_EXCLUDED_SMILES]
    else:
        raise ValueError(f"Unsupported cohort: {cohort}")

    if any(not smi for smi in smiles):
        raise ValueError(f"Empty SMILES in {input_path}")
    unique = list(dict.fromkeys(smiles))
    expected = EXPECTED_MOLECULES[cohort]
    if len(smiles) != expected or len(unique) != expected:
        raise ValueError(
            f"Unexpected {cohort} population: rows={len(smiles)} unique={len(unique)} "
            f"expected={expected}"
        )
    return sorted(unique, key=len)


def select_shard(smiles: list[str], shard_index: int, num_shards: int) -> list[str]:
    if num_shards < 1 or not 0 <= shard_index < num_shards:
        raise ValueError(f"Invalid shard {shard_index}/{num_shards}")
    return smiles[shard_index::num_shards]


def complete_generation_population(
    generations: dict[str, list], expected_smiles: list[str]
) -> dict[str, list]:
    """Retain molecules with zero valid decodes as explicit empty results."""
    expected = set(expected_smiles)
    unexpected = set(generations) - expected
    if unexpected:
        raise ValueError(f"Generation output contains unknown keys: {sorted(unexpected)[:3]}")
    return {smi: list(generations.get(smi, [])) for smi in expected_smiles}


def output_dir(
    work_root: Path, run_id: str, cohort: str, shard_index: int, num_shards: int
) -> Path:
    generation_root = work_root / "gen_results"
    if cohort == "ref" and num_shards > 1:
        return generation_root / "_ref_shards" / f"shard_{shard_index}"
    return generation_root / f"{run_id}_{cohort}"


def run_generation(args: argparse.Namespace) -> None:
    from loguru import logger
    from molgen3D.config.sampling_config import sampling_configs
    from molgen3D.evaluation.inference import generate_conformers, set_seed

    model_identity = validate_model_export(args.model_export)
    if sha256(args.bin_config) != (
        "e6a7eda090bbabe3ee7316607509569e09a26a343dff983833098e10d8a3c246"
    ):
        raise ValueError("Uniform PM12 bin configuration hash changed")

    all_smiles = load_smiles(args.cohort, args.input)
    shard_smiles = select_shard(all_smiles, args.shard_index, args.num_shards)
    if args.limit_molecules is not None:
        shard_smiles = shard_smiles[: args.limit_molecules]
    prompts = [
        (smi, f"[SMILES]{smi}[/SMILES]")
        for smi in shard_smiles
        for _ in range(args.samples_per_molecule)
    ]
    destination = output_dir(
        args.work_root, args.run_id, args.cohort, args.shard_index, args.num_shards
    )
    metadata_path = destination / "generation_metadata.json"
    results_path = destination / "generation_results.pickle"
    input_hash = sha256(args.input)
    if results_path.is_file() and metadata_path.is_file():
        metadata = read_json(metadata_path)
        expected_existing = {
            "batch_size": args.batch_size,
            "input_sha256": input_hash,
            "model_path": model_identity["path"],
            "num_molecules": len(shard_smiles),
            "samples_per_molecule": args.samples_per_molecule,
            "run_id": args.run_id,
            "shard_index": args.shard_index,
        }
        if all(metadata.get(key) == value for key, value in expected_existing.items()):
            logger.info("Complete output already exists; skipping {}", destination)
            return
        raise ValueError(f"Existing output metadata differs: {destination}")

    destination.mkdir(parents=True, exist_ok=True)
    logger.add(destination / "logs.txt", rotation="50 MB")
    logger.info(
        "Generating cohort={} shard={}/{} molecules={} prompts={} output={}",
        args.cohort,
        args.shard_index,
        args.num_shards,
        len(shard_smiles),
        len(prompts),
        destination,
    )
    set_seed(args.seed + args.shard_index)
    inference_config = {
        "model_path": model_identity["path"],
        "tokenizer_path": model_identity["path"],
        "torch_dtype": "bfloat16",
        "attention_imp": "sdpa",
        "device": "cuda",
        "binned": True,
        "serialization_tag": "uniform",
        "uniform_bin_config_path": str(args.bin_config.resolve()),
        "batch_size": args.batch_size,
        "gen_config": sampling_configs["top_p_sampling1"],
    }
    generations, stats = generate_conformers(inference_config, prompts)
    generations = complete_generation_population(generations, shard_smiles)
    atomic_pickle_dump(results_path, generations)
    with (destination / "generation_results.txt").open("w", encoding="utf-8") as handle:
        handle.write(f"stats={stats}")

    metadata = {
        "batch_size": args.batch_size,
        "cohort": args.cohort,
        "input_path": str(args.input.resolve()),
        "input_sha256": input_hash,
        "model_architecture": model_identity["architecture"],
        "model_config_sha256": model_identity["config_sha256"],
        "model_export_manifest_digest": model_identity["export_manifest_digest"],
        "model_path": model_identity["path"],
        "model_tokenizer_sha256": model_identity["tokenizer_sha256"],
        "molgen_source": str(Path(__import__("molgen3D").__file__).resolve().parent.parent),
        "num_molecules": len(shard_smiles),
        "num_shards": args.num_shards,
        "run_id": args.run_id,
        "samples_per_molecule": args.samples_per_molecule,
        "seed": args.seed + args.shard_index,
        "serialization": "uniform",
        "shard_index": args.shard_index,
        "stats": dict(stats),
        "temperature": 1.0,
        "top_p": 1.0,
        "uniform_bin_config": str(args.bin_config.resolve()),
        "uniform_bin_config_sha256": sha256(args.bin_config),
    }
    if args.cohort == "ref":
        provenance = args.input.with_suffix(".json")
        metadata["casf_ref_selection_provenance"] = str(provenance.resolve())
        metadata["casf_ref_selection_provenance_sha256"] = sha256(provenance)
        metadata["casf_ref_selected_entries"] = EXPECTED_MOLECULES["ref"]
    atomic_json_dump(metadata_path, metadata)


def merge_ref(args: argparse.Namespace) -> None:
    import cloudpickle

    expected = load_smiles("ref", args.input)
    merged: dict[str, list] = {}
    total_stats: Counter = Counter()
    shard_metadata = []
    for shard_index in range(args.num_shards):
        shard_dir = output_dir(args.work_root, args.run_id, "ref", shard_index, args.num_shards)
        metadata = read_json(shard_dir / "generation_metadata.json")
        with (shard_dir / "generation_results.pickle").open("rb") as handle:
            generations = cloudpickle.load(handle)
        if metadata.get("input_sha256") != sha256(args.input):
            raise ValueError(f"Ref shard {shard_index} used a different input mapping")
        overlap = set(merged).intersection(generations)
        if overlap:
            raise ValueError(f"Duplicate molecules across ref shards: {sorted(overlap)[:3]}")
        merged.update(generations)
        total_stats.update(metadata["stats"])
        shard_metadata.append(metadata)

    if set(merged) != set(expected):
        raise ValueError(
            f"Merged ref population differs: expected={len(expected)}, actual={len(merged)}"
        )
    destination = args.work_root / "gen_results" / f"{args.run_id}_ref"
    atomic_pickle_dump(destination / "generation_results.pickle", merged)
    with (destination / "generation_results.txt").open("w", encoding="utf-8") as handle:
        handle.write(f"stats={total_stats}")
    atomic_json_dump(
        destination / "generation_metadata.json",
        {
            "casf_ref_selected_entries": EXPECTED_MOLECULES["ref"],
            "cohort": "ref",
            "input_path": str(args.input.resolve()),
            "input_sha256": sha256(args.input),
            "num_molecules": len(merged),
            "num_shards": args.num_shards,
            "run_id": args.run_id,
            "samples_per_molecule": shard_metadata[0]["samples_per_molecule"],
            "shards": shard_metadata,
            "stats": dict(total_stats),
        },
    )


def preflight(args: argparse.Namespace) -> None:
    ref_input = args.work_root / "inputs/casf16_ref_dedup_selected_v1.csv"
    selection = prepare_ref_input(args.selection_manifest, ref_input)
    model = validate_model_export(args.model_export)
    populations = {
        "core": len(load_smiles("core", DEFAULT_INPUTS["core"])),
        "ref": len(load_smiles("ref", ref_input)),
        "plinder": len(load_smiles("plinder", DEFAULT_INPUTS["plinder"])),
    }
    atomic_json_dump(
        args.work_root / "preflight.json",
        {"model": model, "populations": populations, "ref_selection": selection},
    )
    print(json.dumps({"model": model, "populations": populations}, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("preflight")
    prepare.add_argument("--model-export", type=Path, default=DEFAULT_MODEL_EXPORT)
    prepare.add_argument("--selection-manifest", type=Path, default=DEFAULT_SELECTION_MANIFEST)
    prepare.add_argument("--work-root", type=Path, default=DEFAULT_WORK_ROOT)
    prepare.set_defaults(func=preflight)

    generate = subparsers.add_parser("generate")
    generate.add_argument("cohort", choices=sorted(DEFAULT_INPUTS))
    generate.add_argument("--input", type=Path)
    generate.add_argument("--model-export", type=Path, default=DEFAULT_MODEL_EXPORT)
    generate.add_argument("--bin-config", type=Path, default=DEFAULT_BIN_CONFIG)
    generate.add_argument("--work-root", type=Path, default=DEFAULT_WORK_ROOT)
    generate.add_argument("--run-id", default=DEFAULT_RUN_ID)
    generate.add_argument("--num-shards", type=int, default=1)
    generate.add_argument("--shard-index", type=int, default=0)
    generate.add_argument("--batch-size", type=int, default=128)
    generate.add_argument("--samples-per-molecule", type=int, default=1000)
    generate.add_argument("--limit-molecules", type=int)
    generate.add_argument("--seed", type=int, default=42)
    generate.set_defaults(func=run_generation)

    merge = subparsers.add_parser("merge-ref")
    merge.add_argument("--input", type=Path, default=DEFAULT_INPUTS["ref"])
    merge.add_argument("--work-root", type=Path, default=DEFAULT_WORK_ROOT)
    merge.add_argument("--run-id", default=DEFAULT_RUN_ID)
    merge.add_argument("--num-shards", type=int, required=True)
    merge.set_defaults(func=merge_ref)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "generate" and args.input is None:
        args.input = DEFAULT_INPUTS[args.cohort]
    args.func(args)


if __name__ == "__main__":
    main()
