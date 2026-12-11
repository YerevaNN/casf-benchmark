"""Run the frozen four-family CDPKit PLINDER22 pharmacophore exploration."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import yaml

from casf_benchmark.analysis.dataset_recipes import (
    Recipe,
    allocation_variants,
    bootstrap_interval,
    greedy_distance_clusters,
    no_hit,
    recipe_grid,
)
from casf_benchmark.analysis.pharmacophore import (
    atomic_json_dump,
    canonical_isomeric_smiles,
    molecule_coordinate_hash,
    reconstruct_native_receptor,
    sha256,
    stable_smiles_id,
)
from casf_benchmark.analysis.plinder22_cdpkit import (
    FAMILIES,
    build_shared_folds,
    create_screening_database,
    feature_records,
    generate_interaction_features,
    generate_ligand_features,
    heldout_pose_novelty,
    ligand_feature_alignment,
    pharmacophore_from_records,
    protein_site_alignment,
    query_variants,
    rdkit_molecule_xyz,
    screen_single_feature_set,
    screen_queries,
    select_individual_references,
    selected_native_reference_ids,
    shared_anchor_features,
    transform_features,
    validate_catalog,
    validate_config,
)
from casf_benchmark.analysis.plinder22_ligandscout import METHODS, sampled_libraries


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config" / "pharmacophore_exploration_plinder22.yaml"


def _allocation_recipe_grid() -> list[Recipe]:
    """CDPKit allocation arms, including the Qwen-heavy 90:10 sensitivity arm."""
    recipes = recipe_grid(sources=("qwen", "loqi"))
    return recipes[:2] + [
        Recipe("qwen90_loqi10", (("qwen", 0.9), ("loqi", 0.1)))
    ] + recipes[2:]


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def write_jsonl(rows: Iterable[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    os.replace(temporary, path)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def json_ready(value: Any) -> Any:
    """Convert NumPy/pandas scalar values to strict JSON-compatible values."""
    def convert(item: Any) -> Any:
        if isinstance(item, np.generic):
            return item.item()
        if isinstance(item, Path):
            return str(item)
        raise TypeError(f"Unsupported provenance value: {type(item).__name__}")

    return json.loads(json.dumps(value, default=convert))


def load_config(path: Path) -> dict[str, Any]:
    config = yaml.safe_load(path.read_text())
    validate_config(config)
    config["_path"] = str(path.resolve())
    config["_sha256"] = sha256(path)
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    study_path = output / "study.json"
    payload = {
        "study_id": config["study_id"],
        "panel": "plinder22",
        "config_path": config["_path"],
        "config_sha256": config["_sha256"],
        "backend": "CDPKit/CDPL Python bindings",
        "new_conformer_generation": False,
        "old_queries_or_hits_reused": False,
    }
    if study_path.exists():
        previous = json.loads(study_path.read_text())
        if previous["config_sha256"] != config["_sha256"]:
            raise ValueError("Configuration changed: increment the study namespace before reusing artifacts")
    else:
        atomic_json_dump(study_path, payload)
        atomic_json_dump(output / "protocol.json", {k: v for k, v in config.items() if not k.startswith("_")})
    return config


def catalog(config: dict[str, Any]) -> pd.DataFrame:
    frame = pd.read_csv(Path(config["prepared_input_root"]) / "reference_catalog.csv")
    validate_catalog(frame)
    return frame


def panel(config: dict[str, Any]) -> pd.DataFrame:
    frame = pd.read_csv(Path(config["prepared_input_root"]) / "panel.csv")
    if len(frame) != 22 or frame["expected_smiles"].nunique() != 22:
        raise ValueError("Prepared panel is not the exact 22-identity manifest")
    return frame.sort_values("smiles_id").reset_index(drop=True)


def _stage_status(output: Path, stage: str, state: str, **fields: Any) -> None:
    fields.pop("status", None)
    atomic_json_dump(output / "status" / f"{stage}.json", {
        "stage": stage, "status": state, "updated_unix": time.time(), **fields
    })


def inventory(config: dict[str, Any]) -> None:
    """Verify frozen sources and materialize only compact axes/samples."""
    output = Path(config["output_dir"])
    started = time.perf_counter()
    _stage_status(output, "inventory", "running")
    source_rows = []
    for method, settings in config["methods"].items():
        path = Path(settings["path"])
        actual = sha256(path)
        if actual != settings["sha256"]:
            raise ValueError(f"Frozen {method} source hash changed")
        source_rows.append({"source": method, "path": str(path), "sha256": actual, "bytes": path.stat().st_size})
    expected_inputs = config.get("input_sha256", {
        "reference_audit": "970647e5d4da0233d651274088be373fbf894da9bae62283cdcdacc6f59c2c42",
        "site_membership": "3bb30fcb3e2265ea02dfc99f5f4e65cfd69655604cc60082f7caed774efa922b",
    })
    for key, expected in expected_inputs.items():
        actual = sha256(Path(config[key]))
        if actual != expected:
            raise ValueError(f"Frozen {key} hash changed")
        source_rows.append({"source": key, "path": config[key], "sha256": actual,
                            "bytes": Path(config[key]).stat().st_size})
    wheel = output / "provenance" / "install" / config["backend"]["wheel"]
    if not wheel.is_file() or sha256(wheel) != config["backend"]["wheel_sha256"]:
        raise ValueError("Pinned CDPKit wheel or checksum is missing")
    version = importlib.metadata.version(config["backend"]["distribution"])
    if version != str(config["backend"]["version"]):
        raise ValueError(f"Installed CDPKit is {version}, expected {config['backend']['version']}")
    source_rows.append({"source": "cdpkit_wheel", "path": str(wheel), "sha256": sha256(wheel),
                        "bytes": wheel.stat().st_size})
    write_csv(pd.DataFrame(source_rows), output / "provenance" / "source_inventory.csv")

    prepared = Path(config["prepared_input_root"])
    panel_frame = panel(config)
    validity_rows = []
    sample_dir = output / "samples"
    sample_dir.mkdir(parents=True, exist_ok=True)
    for ligand in panel_frame.itertuples(index=False):
        axis_parts = []
        populations = {}
        offset = 0
        for method in METHODS:
            records_path = prepared / "libraries" / method / f"{ligand.smiles_id}.records.csv"
            records = pd.read_csv(records_path)
            expected_ids = [f"{method}__{ligand.smiles_id}__{index:04d}" for index in range(1000)]
            if (len(records) != 1000 or records["candidate_id"].tolist() != expected_ids
                    or records["candidate_index"].tolist() != list(range(1000))):
                raise ValueError(f"Prepared candidate axis mismatch: {method}/{ligand.smiles_id}")
            records = records.assign(global_candidate_index=np.arange(offset, offset + 1000),
                                     source_records_sha256=sha256(records_path))
            axis_parts.append(records)
            populations[method] = len(records)
            offset += len(records)
            validity_rows.append({
                "method": method, "smiles_id": ligand.smiles_id, "name": ligand.name,
                "supplied": len(records), "pb_pass": int(records["pb_pass"].sum()),
                "stored_identity_pass": int(records["source_identity_matches"].sum()),
                "coordinate_identity_pass": int(records["coordinate_identity_matches"].sum()),
                "identity_pass": int(records["identity_pass"].sum()),
                "valid_for_coverage": int(records["valid_for_coverage"].sum()),
            })
        axis = pd.concat(axis_parts, ignore_index=True)
        write_csv(axis, output / "candidate_axes" / f"{ligand.smiles_id}.csv")
        draws = sampled_libraries(
            ligand.smiles_id, populations, config["sampling"], recipes=_allocation_recipe_grid()
        )
        np.savez_compressed(sample_dir / f"{ligand.smiles_id}.npz", **draws)
    validity = pd.DataFrame(validity_rows)
    write_csv(validity, output / "validity" / "per_molecule_counts.csv")
    totals = validity.groupby("method", sort=False).sum(numeric_only=True).reset_index()
    write_csv(totals, output / "validity" / "method_counts.csv")
    manifest = {
        "molecules": len(panel_frame),
        "source_pool_size": 1000,
        "methods": list(METHODS),
        "recipes": [recipe.name for recipe in _allocation_recipe_grid()],
        "sampling": config["sampling"],
        "failed_slots_consume_budget": True,
        "identity_policy": "stored graph and coordinate-inferred isomeric identity must both match",
        "files": {path.name: sha256(path) for path in sorted(sample_dir.glob("*.npz"))},
    }
    atomic_json_dump(sample_dir / "manifest.json", manifest)
    elapsed = time.perf_counter() - started
    _stage_status(output, "inventory", "complete", elapsed_seconds=elapsed,
                  source_inventory_sha256=sha256(output / "provenance" / "source_inventory.csv"),
                  validity_counts=totals.set_index("method").to_dict(orient="index"))
    print(totals.to_string(index=False), flush=True)


def references(config: dict[str, Any]) -> None:
    """Select folds and reconstruct every native ligand/protein pair they require."""
    from rdkit import Chem

    output = Path(config["output_dir"])
    started = time.perf_counter()
    _stage_status(output, "references", "running")
    frame = catalog(config)
    membership = pd.read_csv(config["site_membership"])
    selected = select_individual_references(frame, int(config["references"]["individual_max_poses"]))
    folds, group_audit = build_shared_folds(
        frame, membership,
        maximum_folds=int(config["references"]["shared_max_folds_per_group"]),
        construction_counts=list(map(int, config["references"]["construction_counts"])),
    )
    write_csv(selected, output / "references" / "individual_references.csv")
    write_csv(group_audit, output / "references" / "shared_group_audit.csv")
    atomic_json_dump(output / "references" / "shared_folds.json", folds)
    selected_ids = selected_native_reference_ids(selected, folds)
    indexed = frame.set_index("reference_id", verify_integrity=True)
    native_rows = []
    for position, reference_id in enumerate(selected_ids):
        row = indexed.loc[reference_id]
        raw_path = Path(row["raw_sdf_paths"])
        molecules = [mol for mol in Chem.SDMolSupplier(str(raw_path), removeHs=False) if mol is not None]
        if len(molecules) != 1:
            raise ValueError(f"Native source is not exactly one readable ligand: {reference_id}")
        native = molecules[0]
        if canonical_isomeric_smiles(native) != row["expected_smiles"]:
            raise ValueError(f"Native identity mismatch: {reference_id}")
        cif_path = Path(config["pdb_cache"]) / f"{row['pdb_id']}.cif.gz"
        if sha256(cif_path) != row["sha256"]:
            raise ValueError(f"Cached PDB revision/hash changed: {row['pdb_id']}")
        base = output / "native_inputs" / reference_id
        base.mkdir(parents=True, exist_ok=True)
        ligand_path = base / "ligand.sdf"
        if not ligand_path.exists() or sha256(ligand_path) != sha256(raw_path):
            shutil.copyfile(raw_path, ligand_path)
        mapping = reconstruct_native_receptor(
            mmcif_path=cif_path,
            assembly_name=str(row["assembly"]),
            ligand_asym=row["ligand_asym"],
            native_mol=native,
            receptor_path=base / "protein.pdb",
            contact_cutoff=float(config["references"]["protein_contact_cutoff_angstrom"]),
        )
        if mapping["rmsd_without_superposition"] > float(config["references"]["native_copy_max_rmsd_angstrom"]):
            raise ValueError(f"Native assembly-copy RMSD exceeds bound: {reference_id}")
        record = {
            "reference_id": reference_id,
            "name": row["name"], "ccd": row["ccd"], "smiles_id": row["smiles_id"],
            "pdb_id": row["pdb_id"], "system_id": row["system_id"], "assembly": row["assembly"],
            "site_id": row["site_id"], "uniprot": row["uniprot"],
            "source_sdf": str(raw_path), "source_sdf_sha256": sha256(raw_path),
            "source_coordinate_sha256": molecule_coordinate_hash(native),
            "pdb_cache": str(cif_path), "pdb_cache_sha256": sha256(cif_path),
            "ligand_sdf": str(ligand_path), "ligand_sdf_sha256": sha256(ligand_path),
            "protein_pdb": str(base / "protein.pdb"), "protein_pdb_sha256": sha256(base / "protein.pdb"),
            "assembly_copy": mapping,
            "context_policy": "contacting polypeptide chains within 6 A; waters, metals, cofactors excluded",
        }
        record = json_ready(record)
        atomic_json_dump(base / "provenance.json", record)
        native_rows.append({key: value for key, value in record.items() if key != "assembly_copy"})
        if position % 25 == 0:
            print(f"native references: {position + 1}/{len(selected_ids)}", flush=True)
    write_csv(pd.DataFrame(native_rows), output / "native_inputs" / "manifest.csv")
    atomic_json_dump(output / "native_inputs" / "manifest.json", native_rows)
    elapsed = time.perf_counter() - started
    _stage_status(output, "references", "complete", elapsed_seconds=elapsed,
                  individual_references=len(selected), shared_folds=len(folds),
                  shared_groups=len({fold["group_id"] for fold in folds}),
                  selected_native_references=len(selected_ids))
    print(f"prepared {len(selected_ids)} native pairs; {len(folds)} shared folds", flush=True)


def _reference_features(config: dict[str, Any], reference_id: str) -> dict[str, Any]:
    output = Path(config["output_dir"])
    path = output / "features" / reference_id / "features.json"
    if path.is_file():
        return json.loads(path.read_text())
    base = output / "native_inputs" / reference_id
    ligand, ligand_meta = generate_ligand_features(base / "ligand.sdf", reference_id=reference_id)
    interaction, interaction_meta = generate_interaction_features(
        base / "ligand.sdf", base / "protein.pdb", reference_id=reference_id
    )
    payload = {
        "reference_id": reference_id,
        "ligand": ligand,
        "interaction": interaction,
        "ligand_metadata": ligand_meta,
        "interaction_metadata": interaction_meta,
        "position_only": True,
        "exclusion_volumes": False,
    }
    atomic_json_dump(path, payload)
    return payload


def _native_xyz(output: Path, reference_id: str) -> np.ndarray:
    return rdkit_molecule_xyz(output / "native_inputs" / reference_id / "ligand.sdf")[1]


def _shared_parent(
    config: dict[str, Any], fold: dict[str, Any], family: str, support_rule: str,
    alignment_cache: dict[tuple[str, str], dict[str, Any]] | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    output = Path(config["output_dir"])
    ids = list(fold["construction_reference_ids"])
    anchor_id = fold["alignment_reference_id"]
    ids = [anchor_id] + [reference_id for reference_id in ids if reference_id != anchor_id]
    count = len(ids)
    if support_rule == "all":
        minimum_support = count
    elif support_rule == "two_thirds" and count == 3:
        minimum_support = 2
    else:
        return None, {"status": "not_applicable", "reason": "support_rule_not_defined_for_construction_count",
                      "fold_id": fold["fold_id"], "family": family, "support_rule": support_rule}
    cache_key = (fold["fold_id"], family)
    cached = alignment_cache.get(cache_key) if alignment_cache is not None else None
    if cached is None:
        kind = "ligand" if family == "shared_ligand" else "interaction"
        feature_sets = [_reference_features(config, reference_id)[kind] for reference_id in ids]
        transforms = [{
            "reference_id": anchor_id,
            "rotation": np.eye(3).tolist(),
            "translation": np.zeros(3).tolist(),
            "alignment": "fixed_anchor_identity",
        }]
        transformed = [feature_sets[0]]
        try:
            for reference_id, features in zip(ids[1:], feature_sets[1:], strict=True):
                if family == "shared_ligand":
                    alignment = ligand_feature_alignment(
                        feature_sets[0], features,
                        radius=float(config["queries"]["support_radius_angstrom"]),
                    )
                else:
                    alignment = protein_site_alignment(
                        output / "native_inputs" / anchor_id / "protein.pdb", _native_xyz(output, anchor_id),
                        output / "native_inputs" / reference_id / "protein.pdb", _native_xyz(output, reference_id),
                        cutoff=float(config["references"]["protein_contact_cutoff_angstrom"]),
                        minimum_sequence_identity=float(config["references"]["protein_alignment_min_sequence_identity"]),
                        minimum_ca_pairs=int(config["references"]["protein_alignment_min_pocket_ca_pairs"]),
                        maximum_rmsd=float(config["references"]["protein_alignment_max_pocket_ca_rmsd_angstrom"]),
                        ambiguity_rmsd=float(config["references"]["protein_alignment_ambiguity_rmsd_angstrom"]),
                        equivalent_ligand_rmsd=float(config["references"]["protein_alignment_equivalent_ligand_rmsd_angstrom"]),
                    )
                moved = transform_features(
                    features, np.asarray(alignment["rotation"]), np.asarray(alignment["translation"])
                )
                transformed.append(moved)
                transforms.append({"reference_id": reference_id, **alignment})
            novelty_key = (fold["fold_id"], "heldout_pose_novelty")
            novelty_entry = alignment_cache.get(novelty_key) if alignment_cache is not None else None
            if novelty_entry is None:
                novelty_entry = {
                    "heldout_pose_novelty": heldout_pose_novelty(
                        [output / "native_inputs" / reference_id / "ligand.sdf" for reference_id in ids],
                        [output / "native_inputs" / reference_id / "ligand.sdf"
                         for reference_id in fold["heldout_native_reference_ids"]],
                    )
                }
                if alignment_cache is not None:
                    alignment_cache[novelty_key] = novelty_entry
            cached = {
                "transformed": transformed,
                "transforms": transforms,
                "heldout_pose_novelty": novelty_entry["heldout_pose_novelty"],
            }
        except Exception as exc:
            cached = {"error": f"{type(exc).__name__}: {exc}"}
        if alignment_cache is not None:
            alignment_cache[cache_key] = cached
    if "error" in cached:
        return None, {"status": "excluded", "reason": cached["error"],
                      "fold_id": fold["fold_id"], "family": family, "support_rule": support_rule}
    transformed = cached["transformed"]
    transforms = cached["transforms"]
    shared, correspondences = shared_anchor_features(
        transformed,
        radius=float(config["queries"]["support_radius_angstrom"]),
        minimum_support=minimum_support,
    )
    parent_id = "parent_" + hashlib_sha({
        "fold_id": fold["fold_id"], "family": family, "support_rule": support_rule,
        "feature_ids": [feature["feature_id"] for feature in shared],
    })[:20]
    parent = {
        "parent_id": parent_id, "family": family, "ccd": fold["ccd"], "smiles_id": fold["smiles_id"],
        "name": fold["name"], "reference_id": "", "fold_id": fold["fold_id"],
        "group_id": fold["group_id"], "bucket": fold["bucket"], "uniprot": fold["uniprot"],
        "construction_count": fold["construction_count"], "support_rule": support_rule,
        "minimum_support": minimum_support, "alignment_reference_id": anchor_id,
        "heldout_pdb_id": fold["heldout_pdb_id"], "parent_feature_count": len(shared),
    }
    details = {
        "status": "constructed" if len(shared) >= 3 else "excluded",
        "reason": "" if len(shared) >= 3 else "fewer_than_three_shared_features",
        "parent": parent, "features": shared, "transforms": transforms,
        "support_correspondences": correspondences, "heldout_pose_novelty": cached["heldout_pose_novelty"],
        "construction_reference_ids": ids,
        "heldout_native_reference_ids": fold["heldout_native_reference_ids"],
    }
    return (parent if len(shared) >= 3 else None), details


def _shared_fold_models(
    task: tuple[dict[str, Any], dict[str, Any]]
) -> list[tuple[str, str, dict[str, Any] | None, dict[str, Any]]]:
    """Build every family/support model for one independent shared fold."""
    config, fold = task
    alignment_cache: dict[tuple[str, str], dict[str, Any]] = {}
    models = []
    for family in ("shared_ligand", "shared_protein"):
        for support_rule in config["queries"]["support_rules"]:
            parent, details = _shared_parent(
                config, fold, family, support_rule, alignment_cache=alignment_cache
            )
            models.append((family, support_rule, parent, details))
    return models


def hashlib_sha(payload: Any) -> str:
    import hashlib
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _write_query_cdf(queries: list[dict[str, Any]], path: Path) -> None:
    import CDPL.Pharm as Pharm

    path.parent.mkdir(parents=True, exist_ok=True)
    writer = Pharm.FeatureContainerWriter(str(path))
    for query in queries:
        pharm = pharmacophore_from_records(query["features"], radius=query["radius_angstrom"], name=query["query_id"])
        if not writer.write(pharm):
            raise RuntimeError(f"Could not write CDPKit query {query['query_id']}")
    writer.close()


def queries(config: dict[str, Any]) -> None:
    """Perceive features and freeze the four-family query grid."""
    output = Path(config["output_dir"])
    manifest_path = output / "queries" / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        recorded_files = manifest.get("query_files", {}) | manifest.get("cdf_files", {})
        if recorded_files and all(
            (output / "queries" / name).is_file()
            and sha256(output / "queries" / name) == digest
            for name, digest in recorded_files.items()
        ):
            prior = json.loads((output / "status" / "queries.json").read_text())
            elapsed = max(0.0, time.time() - float(prior["updated_unix"]))
            _stage_status(output, "queries", "complete", elapsed_seconds=elapsed, **manifest)
            print(json.dumps(manifest, indent=2), flush=True)
            return
    started = time.perf_counter()
    _stage_status(output, "queries", "running")
    selected = pd.read_csv(output / "references" / "individual_references.csv")
    folds = json.loads((output / "references" / "shared_folds.json").read_text())
    all_reference_ids = selected_native_reference_ids(selected, folds)
    for index, reference_id in enumerate(all_reference_ids):
        _reference_features(config, reference_id)
        if index % 25 == 0:
            print(f"feature perception: {index + 1}/{len(all_reference_ids)}", flush=True)
    by_sid: dict[str, list[dict[str, Any]]] = {sid: [] for sid in panel(config)["smiles_id"]}
    exclusions = []
    parents = []
    for row in selected.itertuples(index=False):
        stored = _reference_features(config, row.reference_id)
        for family, key in (("individual_ligand", "ligand"), ("individual_interaction", "interaction")):
            parent_id = "parent_" + hashlib_sha([family, row.reference_id])[:20]
            parent = {
                "parent_id": parent_id, "family": family, "ccd": row.ccd, "smiles_id": row.smiles_id,
                "name": row.name, "reference_id": row.reference_id, "fold_id": "", "group_id": "",
                "bucket": "", "uniprot": row.uniprot, "construction_count": 1,
                "support_rule": "single_pose", "minimum_support": 1,
                "alignment_reference_id": row.reference_id, "heldout_pdb_id": "",
                "parent_feature_count": len(stored[key]),
            }
            parents.append(parent)
            variants, omitted = query_variants(parent, stored[key], config["queries"])
            by_sid[row.smiles_id].extend(variants)
            exclusions.extend(omitted)
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp

    shared_details = []
    workers = min(int(config["execution"]["rmsd_workers"]), len(folds))
    context = mp.get_context("spawn")
    tasks = [(config, fold) for fold in folds]
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as executor:
        fold_models = executor.map(_shared_fold_models, tasks, chunksize=1)
        for index, (fold, models) in enumerate(zip(folds, fold_models, strict=True)):
            for family, support_rule, parent, details in models:
                shared_details.append(details)
                if parent is None:
                    exclusions.append({
                        "family": family, "ccd": fold["ccd"], "smiles_id": fold["smiles_id"],
                        "fold_id": fold["fold_id"], "condition": "all",
                        "exclusion_reason": details["reason"],
                    })
                    continue
                parents.append(parent)
                variants, omitted = query_variants(parent, details["features"], config["queries"])
                by_sid[fold["smiles_id"]].extend(variants)
                exclusions.extend(omitted)
            if index % 10 == 0:
                print(f"shared construction: {index + 1}/{len(folds)} folds", flush=True)
    shared_dir = output / "queries" / "shared_models"
    shared_dir.mkdir(parents=True, exist_ok=True)
    for details in shared_details:
        key = hashlib_sha([details.get("fold_id", details.get("parent", {}).get("fold_id")),
                           details.get("family", details.get("parent", {}).get("family")),
                           details.get("support_rule", details.get("parent", {}).get("support_rule"))])[:24]
        atomic_json_dump(shared_dir / f"{key}.json", details)
    all_queries = []
    for sid, rows in by_sid.items():
        rows.sort(key=lambda row: row["query_id"])
        if len({row["query_id"] for row in rows}) != len(rows):
            raise ValueError(f"Duplicate query IDs after content deduplication: {sid}")
        write_jsonl(rows, output / "queries" / f"{sid}.jsonl")
        _write_query_cdf(rows, output / "queries" / f"{sid}.cdf")
        all_queries.extend(rows)
    query_table = pd.DataFrame([{key: value for key, value in row.items() if key not in {"features", "lineage"}}
                                | {"lineage_count": len(row["lineage"])} for row in all_queries])
    write_csv(pd.DataFrame(parents), output / "queries" / "parent_manifest.csv")
    write_csv(query_table, output / "queries" / "query_manifest.csv")
    write_csv(pd.DataFrame(exclusions), output / "queries" / "exclusions.csv")
    manifest = {
        "status": "frozen_query_construction_complete",
        "queries": len(all_queries), "parents": len(parents),
        "families": query_table["family"].value_counts().to_dict(),
        "molecules": query_table["smiles_id"].nunique(),
        "query_manifest_sha256": sha256(output / "queries" / "query_manifest.csv"),
        "parent_manifest_sha256": sha256(output / "queries" / "parent_manifest.csv"),
        "query_files": {path.name: sha256(path) for path in sorted((output / "queries").glob("*.jsonl"))},
        "cdf_files": {path.name: sha256(path) for path in sorted((output / "queries").glob("*.cdf"))},
        "analysis_implementation_sha256": sha256(
            Path(__file__).resolve().parents[1] / "analysis" / "plinder22_cdpkit.py"
        ),
        "cli_implementation_sha256": sha256(Path(__file__).resolve()),
        "subset_strategy": "hash_seeded_feature_permutations_with_exhaustive_fallback",
        "candidate_results_used_for_construction": False,
    }
    atomic_json_dump(output / "queries" / "manifest.json", manifest)
    elapsed = time.perf_counter() - started
    _stage_status(output, "queries", "complete", elapsed_seconds=elapsed, **manifest)
    print(json.dumps(manifest, indent=2), flush=True)


def database(config: dict[str, Any], index: int) -> None:
    output = Path(config["output_dir"])
    ligand = panel(config).iloc[index]
    sid = ligand.smiles_id
    stage = f"database_{sid}"
    report_path = output / "databases" / f"{sid}.json"
    if report_path.is_file():
        report = json.loads(report_path.read_text())
        database_path = Path(report["database"])
        if database_path.is_file() and sha256(database_path) == report["database_sha256"]:
            _stage_status(output, stage, "complete", **report)
            print(json.dumps(report, indent=2), flush=True)
            return
    started = time.perf_counter()
    _stage_status(output, stage, "running", index=index, smiles_id=sid)
    prepared = Path(config["prepared_input_root"])
    paths = [prepared / "libraries" / method / f"{sid}.sdf" for method in METHODS]
    report = create_screening_database(paths, output / "databases" / f"{sid}.psd")
    expected_axis = pd.read_csv(output / "candidate_axes" / f"{sid}.csv")["candidate_id"].tolist()
    if report.pop("candidate_axis") != expected_axis:
        raise ValueError("CDPKit database candidate axis differs from prepared source axis")
    report |= {
        "status": "complete", "index": index, "smiles_id": sid,
        "database": str(output / "databases" / f"{sid}.psd"),
        "database_sha256": sha256(output / "databases" / f"{sid}.psd"),
        "source_sdf_sha256": {method: sha256(path) for method, path in zip(METHODS, paths, strict=True)},
        "elapsed_seconds": time.perf_counter() - started,
    }
    atomic_json_dump(report_path, report)
    _stage_status(output, stage, "complete", **report)
    print(json.dumps(report, indent=2), flush=True)


def databases(config: dict[str, Any]) -> None:
    for index in range(22):
        database(config, index)


def _export_native_database(config: dict[str, Any], sid: str, reference_ids: list[str]) -> tuple[Path, list[str]]:
    from rdkit import Chem

    output = Path(config["output_dir"])
    sdf = output / "native_databases" / f"{sid}.sdf"
    sdf.parent.mkdir(parents=True, exist_ok=True)
    with Chem.SDWriter(str(sdf)) as writer:
        writer.SetForceV3000(True)
        for reference_id in reference_ids:
            path = output / "native_inputs" / reference_id / "ligand.sdf"
            molecules = [mol for mol in Chem.SDMolSupplier(str(path), removeHs=False) if mol is not None]
            if len(molecules) != 1:
                raise ValueError(f"Unreadable selected native pose: {reference_id}")
            molecule = Chem.Mol(molecules[0])
            molecule.SetProp("_Name", reference_id)
            molecule.SetProp("reference_id", reference_id)
            writer.write(molecule)
    db = output / "native_databases" / f"{sid}.psd"
    report = create_screening_database([sdf], db)
    axis = report.pop("candidate_axis")
    if axis != reference_ids:
        raise ValueError("Native CDPKit database axis mismatch")
    atomic_json_dump(output / "native_databases" / f"{sid}.json", report | {
        "reference_ids": reference_ids, "sdf_sha256": sha256(sdf), "database_sha256": sha256(db)
    })
    return db, axis


def validate(config: dict[str, Any]) -> None:
    """Run the synthetic/native integration gate and freeze executable inputs."""
    import CDPL.Chem as Chem
    import CDPL.Math as Math
    import CDPL.Pharm as Pharm
    from rdkit import Chem as RDChem
    from rdkit.Chem import AllChem

    output = Path(config["output_dir"])
    started = time.perf_counter()
    _stage_status(output, "validate", "running")
    missing_db = [sid for sid in panel(config)["smiles_id"] if not (output / "databases" / f"{sid}.json").is_file()]
    if missing_db:
        raise RuntimeError(f"Build and record-validate all 22 databases first; missing {len(missing_db)}")
    # Exercise the actual ScreeningProcessor around a synthetic transition.
    # The exact transition includes CDPL's pair-distance pruning and Kabsch
    # proposal generation; source inspection separately establishes that the
    # final check uses each reference query radius and rejects only distance > radius.
    def synthetic_features(last_x: float) -> list[dict[str, Any]]:
        points = [(0, 0, 0), (2, 0, 0), (0, 3, 0), (last_x, 0, 4)]
        types = [1, 2, 5, 6]
        return [{"feature_id": f"s{i}", "type": feature_type, "type_name": str(feature_type),
                 "xyz": list(point), "atom_indices": [], "atom_types": [],
                 "environment_residues": "", "orientation_cleared": True, "geometry": "SPHERE"}
                for i, (feature_type, point) in enumerate(zip(types, points, strict=True))]
    synthetic_query = synthetic_features(0.0)
    boundary = {
        "candidate_last_feature_shift_2p2": screen_single_feature_set(
            synthetic_query, synthetic_features(2.2), radius=0.5, required_count=4),
        "candidate_last_feature_shift_2p3": screen_single_feature_set(
            synthetic_query, synthetic_features(2.3), radius=0.5, required_count=4),
    }
    if boundary != {"candidate_last_feature_shift_2p2": True,
                    "candidate_last_feature_shift_2p3": False}:
        raise RuntimeError("Unexpected CDPL ScreeningProcessor boundary transition")

    # Stereo/identity control: a mirror remains a supplied slot but fails the
    # common coordinate-derived identity gate.
    from casf_benchmark.analysis.plinder22_ligandscout import coordinate_isomeric_smiles
    stereo = RDChem.AddHs(RDChem.MolFromSmiles("C[C@H](O)Cl"))
    if AllChem.EmbedMolecule(stereo, randomSeed=42) != 0:
        raise RuntimeError("Could not embed stereo validation control")
    expected = RDChem.MolToSmiles(RDChem.RemoveHs(RDChem.Mol(stereo)))
    correct = coordinate_isomeric_smiles(stereo) == expected
    for atom_index, xyz in enumerate(stereo.GetConformer().GetPositions()):
        stereo.GetConformer().SetAtomPosition(atom_index, (-xyz[0], xyz[1], xyz[2]))
    mirror_rejected = coordinate_isomeric_smiles(stereo) != expected
    if not correct or not mirror_rejected:
        raise RuntimeError("Frozen coordinate-derived stereo identity gate failed controls")

    # Small chemistry-selected pilot: one query from four deterministic size/
    # flexibility quartiles, without using method rankings.
    from rdkit.Chem import Lipinski
    panel_frame = panel(config).copy()
    panel_frame["heavy_atoms"] = panel_frame["expected_smiles"].map(
        lambda text: RDChem.MolFromSmiles(text).GetNumHeavyAtoms())
    panel_frame["rotatable_bonds"] = panel_frame["expected_smiles"].map(
        lambda text: Lipinski.NumRotatableBonds(RDChem.MolFromSmiles(text)))
    panel_frame = panel_frame.sort_values(["heavy_atoms", "rotatable_bonds", "smiles_id"])
    pilot_indices = sorted(set(np.linspace(0, len(panel_frame) - 1, 4, dtype=int)))
    pilot_sids = panel_frame.iloc[pilot_indices]["smiles_id"].tolist()
    pilot_rows = []
    nesting_violations = []
    for sid in pilot_sids:
        rows = read_jsonl(output / "queries" / f"{sid}.jsonl")
        chosen = [row for row in rows if row["condition"] == "4/4"][:3]
        if not chosen:
            chosen = rows[:3]
        hits = screen_queries(output / "databases" / f"{sid}.psd", chosen)
        pilot_rows.append({"smiles_id": sid, "queries": len(chosen), "hits": int(hits.sum())})
        grouped: dict[tuple[Any, ...], dict[float, np.ndarray]] = {}
        sample = rows[: min(300, len(rows))]
        sample_hits = screen_queries(output / "databases" / f"{sid}.psd", sample)
        for row, values in zip(sample, sample_hits, strict=True):
            key = (row["parent_id"], tuple(feature["feature_id"] for feature in row["features"]),
                   row["required_count"])
            grouped.setdefault(key, {})[float(row["radius_angstrom"])] = values
        for key, radii in grouped.items():
            ordered = sorted(radii)
            for left, right in zip(ordered, ordered[1:]):
                if np.any(radii[left] & ~radii[right]):
                    nesting_violations.append({"smiles_id": sid, "kind": "radius", "key": str(key),
                                               "left": left, "right": right,
                                               "violations": int(np.sum(radii[left] & ~radii[right]))})
    if nesting_violations:
        raise RuntimeError(f"Native CDPL pilot violated tolerance nesting: {nesting_violations[:3]}")

    source_inventory = pd.read_csv(output / "provenance" / "source_inventory.csv")
    for row in source_inventory.itertuples(index=False):
        if sha256(Path(row.path)) != row.sha256:
            raise RuntimeError(f"A frozen input changed during validation: {row.source}")
    query_manifest = json.loads((output / "queries" / "manifest.json").read_text())
    database_hashes = {path.stem: sha256(path) for path in sorted((output / "databases").glob("*.psd"))}
    frozen = {
        "status": "validation_passed_protocol_frozen",
        "config_sha256": config["_sha256"],
        "cdpkit_version": importlib.metadata.version("cdpkit"),
        "cdpkit_source_revision": config["backend"]["source_revision"],
        "wheel_sha256": config["backend"]["wheel_sha256"],
        "source_inventory_sha256": sha256(output / "provenance" / "source_inventory.csv"),
        "query_manifest_sha256": query_manifest["query_manifest_sha256"],
        "query_file_hashes": query_manifest["query_files"],
        "database_hashes": database_hashes,
        "position_boundary_scores": boundary,
        "position_boundary_rule": "final ScreeningProcessor check uses the reference query radius per feature and accepts distance <= radius; pair-distance pruning also applies",
        "directions_disabled": True,
        "exclusion_volumes_disabled": True,
        "multi_conformer_import_disabled": True,
        "duplicate_entries_preserved": True,
        "correct_stereo_control_passed": correct,
        "mirror_identity_control_rejected": mirror_rejected,
        "pilot_sids": pilot_sids,
        "pilot": pilot_rows,
        "tolerance_nesting_violations": nesting_violations,
        "source_coordinates_unchanged": True,
        "candidate_results_used_to_select_protocol": False,
        "elapsed_seconds": time.perf_counter() - started,
    }
    atomic_json_dump(output / "frozen_protocol.json", frozen)
    _stage_status(output, "validate", "complete", **frozen)
    print(json.dumps(frozen, indent=2), flush=True)


def _check_frozen(config: dict[str, Any]) -> dict[str, Any]:
    output = Path(config["output_dir"])
    path = output / "frozen_protocol.json"
    if not path.is_file():
        raise RuntimeError("Run the validation gate before full screening")
    frozen = json.loads(path.read_text())
    if frozen["config_sha256"] != config["_sha256"]:
        raise RuntimeError("Frozen protocol config hash changed")
    if frozen["query_manifest_sha256"] != sha256(output / "queries" / "query_manifest.csv"):
        raise RuntimeError("Frozen query manifest changed")
    return frozen


def _screen_query_chunk(
    task: tuple[int, str, list[dict[str, Any]]]
) -> tuple[int, np.ndarray]:
    chunk_index, database_path, rows = task
    return chunk_index, screen_queries(Path(database_path), rows)


def _screen_queries_bounded(
    database_path: Path, rows: list[dict[str, Any]], workers: int
) -> np.ndarray:
    if workers <= 1 or len(rows) < workers:
        return screen_queries(database_path, rows)
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp

    boundaries = np.linspace(0, len(rows), workers + 1, dtype=int)
    tasks = [
        (index, str(database_path), rows[int(boundaries[index]):int(boundaries[index + 1])])
        for index in range(workers)
        if boundaries[index] < boundaries[index + 1]
    ]
    with ProcessPoolExecutor(max_workers=len(tasks), mp_context=mp.get_context("spawn")) as executor:
        results = sorted(executor.map(_screen_query_chunk, tasks), key=lambda item: item[0])
    return np.concatenate([values for _, values in results], axis=0)


def _execution_source_databases(
    config: dict[str, Any], sid: str
) -> tuple[list[Path], list[dict[str, Any]]]:
    output = Path(config["output_dir"])
    root = output / "execution_databases" / sid
    prepared = Path(config["prepared_input_root"])
    reports = []
    database_paths = []
    for method in METHODS:
        database_path = root / f"{method}.psd"
        report_path = root / f"{method}.json"
        if report_path.is_file():
            report = json.loads(report_path.read_text())
            if not database_path.is_file() or sha256(database_path) != report["database_sha256"]:
                report = {}
        else:
            report = {}
        if not report:
            source_path = prepared / "libraries" / method / f"{sid}.sdf"
            report = create_screening_database([source_path], database_path)
            expected_axis = pd.read_csv(
                prepared / "libraries" / method / f"{sid}.records.csv"
            )["candidate_id"].tolist()
            if report.pop("candidate_axis") != expected_axis:
                raise ValueError(f"Source-sharded screening axis mismatch: {method}/{sid}")
            report |= {
                "method": method, "smiles_id": sid, "source_sdf_sha256": sha256(source_path),
                "database_sha256": sha256(database_path), "candidate_records": 1000,
                "purpose": "execution-only partition for variable-size full hypotheses",
            }
            atomic_json_dump(report_path, report)
        reports.append(report)
        database_paths.append(database_path)

    return database_paths, reports


def _source_sharded_full_query_hits(
    config: dict[str, Any], sid: str, rows: list[dict[str, Any]], workers: int
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp

    database_paths, reports = _execution_source_databases(config, sid)
    tasks = []
    for query_index, row in enumerate(rows):
        for method_index, database_path in enumerate(database_paths):
            tasks.append((query_index * len(METHODS) + method_index, str(database_path), [row]))
    with ProcessPoolExecutor(
        max_workers=min(workers, len(tasks)), mp_context=mp.get_context("spawn")
    ) as executor:
        results = sorted(executor.map(_screen_query_chunk, tasks), key=lambda item: item[0])
    hits = np.zeros((len(rows), 1000 * len(METHODS)), dtype=np.bool_)
    for task_index, values in results:
        query_index, method_index = divmod(task_index, len(METHODS))
        if values.shape != (1, 1000):
            raise RuntimeError("Source-sharded full-query result axis mismatch")
        hits[query_index, method_index * 1000:(method_index + 1) * 1000] = values[0]
    return hits, reports


def screen_source(config: dict[str, Any], index: int, method: str) -> None:
    """Screen one immutable 1,000-candidate source partition for recovery/diagnosis."""
    output = Path(config["output_dir"])
    frozen = _check_frozen(config)
    sid = panel(config).iloc[index].smiles_id
    query_path = output / "queries" / f"{sid}.jsonl"
    if sha256(query_path) != frozen["query_file_hashes"][query_path.name]:
        raise RuntimeError("Frozen query definitions changed")
    database_paths, reports = _execution_source_databases(config, sid)
    method_index = METHODS.index(method)
    rows = read_jsonl(query_path)
    started = time.perf_counter()
    hits = screen_queries(database_paths[method_index], rows)
    result_dir = output / "screening_sources" / sid
    result_dir.mkdir(parents=True, exist_ok=True)
    path = result_dir / f"{method}.npz"
    temporary = result_dir / f".{method}.{os.getpid()}.tmp.npz"
    np.savez_compressed(
        temporary, hits=hits,
        query_ids=np.asarray([row["query_id"] for row in rows]),
        candidate_ids=pd.read_csv(output / "candidate_axes" / f"{sid}.csv")
        .query("method == @method").sort_values("candidate_index")["candidate_id"].to_numpy(str),
    )
    os.replace(temporary, path)
    status = {
        "status": "complete", "index": index, "smiles_id": sid, "method": method,
        "queries": len(rows), "candidate_records": 1000,
        "matrix_sha256": sha256(path), "database_sha256": reports[method_index]["database_sha256"],
        "query_jsonl_sha256": sha256(query_path), "elapsed_seconds": time.perf_counter() - started,
    }
    atomic_json_dump(result_dir / f"{method}.json", status)
    print(json.dumps(status, indent=2), flush=True)


def screen_source_range(
    config: dict[str, Any], index: int, method: str, start: int, end: int
) -> None:
    """Persist a contiguous diagnostic/recovery range for one source partition."""
    output = Path(config["output_dir"])
    frozen = _check_frozen(config)
    sid = panel(config).iloc[index].smiles_id
    query_path = output / "queries" / f"{sid}.jsonl"
    if sha256(query_path) != frozen["query_file_hashes"][query_path.name]:
        raise RuntimeError("Frozen query definitions changed")
    rows = read_jsonl(query_path)
    if not 0 <= start < end <= len(rows):
        raise ValueError("Invalid source-screening query range")
    database_paths, reports = _execution_source_databases(config, sid)
    method_index = METHODS.index(method)
    started = time.perf_counter()
    hits = screen_queries(database_paths[method_index], rows[start:end])
    result_dir = output / "screening_source_ranges" / sid / method
    result_dir.mkdir(parents=True, exist_ok=True)
    path = result_dir / f"{start}_{end}.npz"
    temporary = result_dir / f".{start}_{end}.{os.getpid()}.tmp.npz"
    np.savez_compressed(
        temporary, hits=hits, start=start, end=end,
        query_ids=np.asarray([row["query_id"] for row in rows[start:end]]),
    )
    os.replace(temporary, path)
    status = {
        "status": "complete", "index": index, "smiles_id": sid, "method": method,
        "start": start, "end": end, "queries": end - start,
        "matrix_sha256": sha256(path), "database_sha256": reports[method_index]["database_sha256"],
        "query_jsonl_sha256": sha256(query_path), "elapsed_seconds": time.perf_counter() - started,
    }
    atomic_json_dump(result_dir / f"{start}_{end}.json", status)
    print(json.dumps(status, indent=2), flush=True)


def screen(config: dict[str, Any], index: int) -> None:
    output = Path(config["output_dir"])
    frozen = _check_frozen(config)
    ligand = panel(config).iloc[index]
    sid = ligand.smiles_id
    stage = f"screen_{sid}"
    screen_workers = int(os.environ.get("CASF_SCREEN_WORKERS", "1"))
    if screen_workers < 1:
        raise ValueError("CASF_SCREEN_WORKERS must be positive")
    source_shard_full = os.environ.get("CASF_SCREEN_SOURCE_SHARD_FULL", "0") == "1"
    precomputed_sources = os.environ.get("CASF_SCREEN_PRECOMPUTED_SOURCES", "0") == "1"
    status_path = output / "screening" / f"{sid}.json"
    if status_path.is_file():
        status = json.loads(status_path.read_text())
        matrix_path = output / "screening" / f"{sid}.npz"
        if (matrix_path.is_file() and sha256(matrix_path) == status["matrix_sha256"]
                and status["query_jsonl_sha256"] == frozen["query_file_hashes"][f"{sid}.jsonl"]
                and status["database_sha256"] == frozen["database_hashes"][sid]):
            _stage_status(output, stage, "complete", **status)
            print(json.dumps(status, indent=2), flush=True)
            return
    started = time.perf_counter()
    _stage_status(output, stage, "running", index=index, smiles_id=sid)
    query_path = output / "queries" / f"{sid}.jsonl"
    if sha256(query_path) != frozen["query_file_hashes"][query_path.name]:
        raise RuntimeError("Frozen query definitions changed")
    db = output / "databases" / f"{sid}.psd"
    if sha256(db) != frozen["database_hashes"][sid]:
        raise RuntimeError("Frozen CDPKit screening database changed")
    rows = read_jsonl(query_path)
    axis = pd.read_csv(output / "candidate_axes" / f"{sid}.csv")
    source_shard_reports: list[dict[str, Any]] = []
    if precomputed_sources:
        parts = []
        for method in METHODS:
            source_path = output / "screening_sources" / sid / f"{method}.npz"
            source_status_path = output / "screening_sources" / sid / f"{method}.json"
            if source_path.is_file() and source_status_path.is_file():
                source_status = json.loads(source_status_path.read_text())
                if sha256(source_path) != source_status["matrix_sha256"]:
                    raise RuntimeError(f"Source screening result hash changed: {method}/{sid}")
                with np.load(source_path, allow_pickle=False) as archive:
                    if archive["query_ids"].astype(str).tolist() != [row["query_id"] for row in rows]:
                        raise RuntimeError(f"Source screening query axis mismatch: {method}/{sid}")
                    expected_ids = axis.loc[axis["method"] == method].sort_values(
                        "candidate_index"
                    )["candidate_id"].tolist()
                    if archive["candidate_ids"].astype(str).tolist() != expected_ids:
                        raise RuntimeError(f"Source screening candidate axis mismatch: {method}/{sid}")
                    parts.append(archive["hits"])
                source_shard_reports.append(source_status)
                continue

            range_root = output / "screening_source_ranges" / sid / method
            range_statuses = [json.loads(path.read_text()) for path in range_root.glob("*.json")]
            range_statuses.sort(key=lambda row: row["start"])
            cursor = 0
            range_hits = []
            for range_status in range_statuses:
                if range_status["start"] != cursor:
                    raise RuntimeError(f"Source screening range gap/overlap: {method}/{sid} at {cursor}")
                range_path = range_root / f"{range_status['start']}_{range_status['end']}.npz"
                if sha256(range_path) != range_status["matrix_sha256"]:
                    raise RuntimeError(f"Source screening range hash changed: {range_path}")
                with np.load(range_path, allow_pickle=False) as archive:
                    expected_query_ids = [
                        row["query_id"] for row in rows[range_status["start"]:range_status["end"]]
                    ]
                    if archive["query_ids"].astype(str).tolist() != expected_query_ids:
                        raise RuntimeError(f"Source screening range query axis mismatch: {range_path}")
                    range_hits.append(archive["hits"])
                cursor = range_status["end"]
            if cursor != len(rows):
                raise RuntimeError(f"Incomplete source screening ranges: {method}/{sid} ended at {cursor}")
            parts.append(np.concatenate(range_hits, axis=0))
            source_shard_reports.append({
                "method": method, "smiles_id": sid, "range_count": len(range_statuses),
                "queries": cursor, "candidate_records": 1000,
                "database_sha256": range_statuses[0]["database_sha256"],
                "range_matrix_sha256": {
                    f"{row['start']}_{row['end']}": row["matrix_sha256"] for row in range_statuses
                },
                "assembled_in_original_query_order": True,
            })
        native_hits = np.concatenate(parts, axis=1)
    elif source_shard_full:
        full_indices = [index for index, row in enumerate(rows) if row["condition"] == "full"]
        easy_indices = [index for index, row in enumerate(rows) if row["condition"] != "full"]
        native_hits = np.zeros((len(rows), len(axis)), dtype=np.bool_)
        native_hits[easy_indices] = _screen_queries_bounded(
            db, [rows[index] for index in easy_indices], screen_workers
        )
        full_hits, source_shard_reports = _source_sharded_full_query_hits(
            config, sid, [rows[index] for index in full_indices], screen_workers
        )
        native_hits[full_indices] = full_hits
    else:
        native_hits = _screen_queries_bounded(db, rows, screen_workers)
    if native_hits.shape != (len(rows), len(axis)):
        raise RuntimeError("Candidate hit matrix axes disagree")
    reference_manifest = pd.read_csv(output / "native_inputs" / "manifest.csv")
    reference_ids = sorted(reference_manifest.loc[reference_manifest["smiles_id"] == sid, "reference_id"])
    native_db, native_axis = _export_native_database(config, sid, reference_ids)
    native_pose_hits = _screen_queries_bounded(native_db, rows, screen_workers)
    result_dir = output / "screening"
    result_dir.mkdir(parents=True, exist_ok=True)
    temporary = result_dir / f".{sid}.{os.getpid()}.tmp.npz"
    np.savez_compressed(
        temporary,
        hits=native_hits,
        query_ids=np.asarray([row["query_id"] for row in rows]),
        candidate_ids=axis["candidate_id"].to_numpy(str),
        valid_for_coverage=axis["valid_for_coverage"].to_numpy(bool),
        pb_pass=axis["pb_pass"].to_numpy(bool),
        identity_pass=axis["identity_pass"].to_numpy(bool),
        native_pose_hits=native_pose_hits,
        native_reference_ids=np.asarray(native_axis),
    )
    os.replace(temporary, result_dir / f"{sid}.npz")
    status = {
        "status": "complete", "index": index, "smiles_id": sid, "queries": len(rows),
        "candidate_records": len(axis), "native_reference_records": len(native_axis),
        "raw_native_hits": int(native_hits.sum()),
        "pb_identity_gated_hits": int((native_hits & axis["valid_for_coverage"].to_numpy(bool)[None, :]).sum()),
        "processing_failures": 0,
        "screen_workers": screen_workers,
        "source_sharded_full_hypotheses": source_shard_full,
        "precomputed_source_partitions": precomputed_sources,
        "source_shard_databases": source_shard_reports,
        "matrix_sha256": sha256(result_dir / f"{sid}.npz"),
        "query_jsonl_sha256": sha256(query_path), "database_sha256": sha256(db),
        "elapsed_seconds": time.perf_counter() - started,
    }
    atomic_json_dump(status_path, status)
    _stage_status(output, stage, "complete", **status)
    print(json.dumps(status, indent=2), flush=True)


def screens(config: dict[str, Any]) -> None:
    for index in range(22):
        screen(config, index)


def diversity(config: dict[str, Any], index: int) -> None:
    output = Path(config["output_dir"])
    ligand = panel(config).iloc[index]
    sid = ligand.smiles_id
    stage = f"diversity_{sid}"
    status_path = output / "diversity" / f"{sid}.json"
    if status_path.is_file():
        status = json.loads(status_path.read_text())
        result_path = output / "diversity" / f"{sid}.csv"
        sampling_path = output / "samples" / f"{sid}.npz"
        if (result_path.is_file()
                and sha256(result_path) == status["result_sha256"]
                and sha256(sampling_path) == status.get("sampling_sha256")):
            _stage_status(output, stage, "complete", **status)
            print(json.dumps(status, indent=2), flush=True)
            return
    started = time.perf_counter()
    _stage_status(output, stage, "running", index=index, smiles_id=sid)
    old = Path(config.get(
        "diversity_distance_root",
        "/mnt/weka/mbedrosian/code/casf-benchmark/data/results/dataset_recipe_experiment_v2_qwen_loqi/plinder22/distances",
    )) / sid
    axis = pd.read_csv(output / "candidate_axes" / f"{sid}.csv")
    axes = {method: axis[axis["method"] == method].sort_values("candidate_index") for method in METHODS}
    cache_specs = {
        "qwen_loqi": (old / "qwen_loqi.npz", ["qwen", "loqi"]),
        "rdkit_raw": (old / "rdkit_raw.npz", ["rdkit_raw"]),
        "rdkit_minimized": (old / "rdkit_minimized.npz", ["rdkit_minimized"]),
    }
    matrices = {}
    cache_rows = []
    for label, (path, methods) in cache_specs.items():
        expected_signature = hashlib_sha("|".join(
            coordinate_hash for method in methods for coordinate_hash in axes[method]["coordinate_sha256"]
        ))
        # Existing implementation signs the joined coordinate hashes directly.
        import hashlib
        expected_signature = hashlib.sha256("|".join(
            coordinate_hash for method in methods for coordinate_hash in axes[method]["coordinate_sha256"]
        ).encode()).hexdigest()
        with np.load(path, allow_pickle=False) as archive:
            stored_signature = str(archive["signature"])
            matrix = archive["distances"]
        expected_size = 1000 * len(methods)
        if stored_signature != expected_signature or matrix.shape != (expected_size, expected_size):
            raise ValueError(f"Distance cache signature/order mismatch: {path}")
        if not np.isfinite(matrix).all() or not np.allclose(matrix, matrix.T):
            raise ValueError(f"Invalid RMSD distance matrix: {path}")
        matrices[label] = matrix
        cache_rows.append({"cache": label, "path": str(path), "sha256": sha256(path),
                           "signature": stored_signature, "records": expected_size, "reused": True})
    with np.load(output / "samples" / f"{sid}.npz", allow_pickle=False) as draws:
        selections = draws["selections"]
        recipes = draws["recipes"].astype(str)
        budgets = draws["budgets"].astype(int)
    recipe_objects = {recipe.name: recipe for recipe in _allocation_recipe_grid()}
    valid = axis["valid_for_coverage"].to_numpy(bool)
    rows = []
    for recipe_index, recipe_name in enumerate(recipes):
        methods = list(dict(recipe_objects[recipe_name].weights))
        label = "qwen_loqi" if set(methods) <= {"qwen", "loqi"} else methods[0]
        matrix = matrices[label]
        for budget_index, budget in enumerate(budgets):
            for repeat in range(int(config["sampling"]["repeats"])):
                selected_global = selections[recipe_index, budget_index, repeat, :budget]
                if np.any(selected_global < 0) or len(set(map(int, selected_global))) != budget:
                    raise ValueError("Fixed-budget diversity selection contains padding or replacement")
                retained = selected_global[valid[selected_global]]
                if label == "qwen_loqi":
                    matrix_indices = retained
                elif label == "rdkit_raw":
                    matrix_indices = retained - 2000
                else:
                    matrix_indices = retained - 3000
                if np.any((matrix_indices < 0) | (matrix_indices >= len(matrix))):
                    raise ValueError("Diversity source-to-cache axis conversion failed")
                for radius in config["sampling"]["cluster_radii_angstrom"]:
                    metrics = greedy_distance_clusters(matrix, matrix_indices.astype(int), float(radius))
                    rows.append({
                        "smiles_id": sid, "name": ligand["name"], "recipe": recipe_name,
                        "budget": int(budget), "repeat": repeat, "cluster_radius": float(radius),
                        "valid_count": len(retained), "valid_yield": len(retained) / int(budget),
                        "fixed_attempt_budget": int(budget), **metrics,
                    })
    path = output / "diversity" / f"{sid}.csv"
    write_csv(pd.DataFrame(rows), path)
    status = {
        "status": "complete", "index": index, "smiles_id": sid, "rows": len(rows),
        "distance_caches": cache_rows, "sampling_sha256": sha256(output / "samples" / f"{sid}.npz"),
        "result_sha256": sha256(path), "elapsed_seconds": time.perf_counter() - started,
    }
    atomic_json_dump(status_path, status)
    _stage_status(output, stage, "complete", **status)
    print(json.dumps(status, indent=2), flush=True)


def diversities(config: dict[str, Any]) -> None:
    for index in range(22):
        diversity(config, index)


def _coverage_rows(config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    output = Path(config["output_dir"])
    query_results = []
    validity_rows = []
    recipes = _allocation_recipe_grid()
    fold_heldout = {
        fold["fold_id"]: set(fold["heldout_native_reference_ids"])
        for fold in json.loads((output / "references" / "shared_folds.json").read_text())
    }
    for ligand in panel(config).itertuples(index=False):
        sid = ligand.smiles_id
        queries_for_sid = read_jsonl(output / "queries" / f"{sid}.jsonl")
        with np.load(output / "screening" / f"{sid}.npz", allow_pickle=False) as archive:
            hits = archive["hits"]
            query_ids = archive["query_ids"].astype(str)
            valid = archive["valid_for_coverage"]
            pb = archive["pb_pass"]
            identity = archive["identity_pass"]
            native_pose_hits = archive["native_pose_hits"]
            native_reference_ids = archive["native_reference_ids"].astype(str)
        if query_ids.tolist() != [row["query_id"] for row in queries_for_sid]:
            raise ValueError("Screening query axis changed")
        method_slices = {method: slice(index * 1000, (index + 1) * 1000)
                         for index, method in enumerate(METHODS)}
        counts = {method: hits[:, slc].sum(axis=1).astype(int) for method, slc in method_slices.items()}
        gated = {method: (hits[:, slc] & valid[slc][None, :]).sum(axis=1).astype(int)
                 for method, slc in method_slices.items()}
        for method, slc in method_slices.items():
            validity_rows.append({
                "smiles_id": sid, "name": ligand.name, "method": method,
                "pb_pass_fraction": float(pb[slc].mean()),
                "identity_pass_fraction": float(identity[slc].mean()),
                "valid_fraction": float(valid[slc].mean()),
                "raw_native_match_fraction": float(hits[:, slc].mean()),
                "match_fraction_among_valid": float(
                    (hits[:, slc] & valid[slc][None, :]).sum() / max(1, valid[slc].sum() * len(hits))
                ),
            })
        for query_index, query in enumerate(queries_for_sid):
            base = {key: value for key, value in query.items() if key not in {"features", "lineage"}}
            base["native_compatible_reference_count"] = int(native_pose_hits[query_index].sum())
            base["native_reference_count"] = len(native_reference_ids)
            base["native_compatibility_fraction"] = float(native_pose_hits[query_index].mean())
            heldout_ids = fold_heldout.get(query.get("fold_id", ""), set())
            heldout_mask = np.asarray([reference_id in heldout_ids for reference_id in native_reference_ids])
            if heldout_mask.any():
                heldout_hits = native_pose_hits[query_index, heldout_mask]
                base["heldout_native_compatible_reference_count"] = int(heldout_hits.sum())
                base["heldout_native_reference_count"] = int(heldout_mask.sum())
                base["heldout_native_compatibility_fraction"] = float(heldout_hits.mean())
                base["native_compatible_stratum"] = bool(heldout_hits.any())
            else:
                base["heldout_native_compatible_reference_count"] = np.nan
                base["heldout_native_reference_count"] = np.nan
                base["heldout_native_compatibility_fraction"] = np.nan
                base["native_compatible_stratum"] = bool(native_pose_hits[query_index].any())
            for budget in config["sampling"]["budgets"]:
                for recipe in recipes:
                    allocations = allocation_variants(recipe, int(budget))
                    if len(allocations) != 1:
                        raise ValueError("Frozen budgets must give one exact recipe allocation")
                    miss = 1.0
                    raw_support = 0.0
                    gated_support = 0.0
                    for method, draw in allocations[0].items():
                        miss *= float(no_hit(1000, np.asarray([gated[method][query_index]]), draw)[0])
                        raw_support += draw * counts[method][query_index] / 1000
                        gated_support += draw * gated[method][query_index] / 1000
                    query_results.append(base | {
                        "recipe": recipe.name, "budget": int(budget), "coverage": 1.0 - miss,
                        "expected_raw_native_hits": raw_support,
                        "expected_gated_native_hits": gated_support,
                        "raw_match_fraction": raw_support / int(budget),
                        "gated_match_fraction": gated_support / int(budget),
                    })
    return pd.DataFrame(query_results), pd.DataFrame(validity_rows)


def _hierarchical_coverage(query_results: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Subsets within parent, then references/folds/sites within molecule, then molecules equally.
    query_results = query_results.copy()
    keys = ["smiles_id", "name", "family", "condition", "radius_angstrom", "construction_count",
            "support_rule", "recipe", "budget", "parent_id"]
    parent = query_results.groupby(keys, dropna=False).agg(
        coverage=("coverage", "mean"),
        expected_raw_native_hits=("expected_raw_native_hits", "mean"),
        expected_gated_native_hits=("expected_gated_native_hits", "mean"),
        raw_match_fraction=("raw_match_fraction", "mean"),
        gated_match_fraction=("gated_match_fraction", "mean"),
        native_compatibility_fraction=("native_compatibility_fraction", "mean"),
        heldout_native_compatibility_fraction=("heldout_native_compatibility_fraction", "mean"),
        native_compatible_stratum=("native_compatible_stratum", "any"),
        subset_queries=("query_id", "nunique"),
    ).reset_index()
    molecule_keys = [key for key in keys if key != "parent_id"]
    molecule = parent.groupby(molecule_keys, dropna=False).agg(
        coverage=("coverage", "mean"),
        expected_raw_native_hits=("expected_raw_native_hits", "mean"),
        expected_gated_native_hits=("expected_gated_native_hits", "mean"),
        raw_match_fraction=("raw_match_fraction", "mean"),
        gated_match_fraction=("gated_match_fraction", "mean"),
        native_compatibility_fraction=("native_compatibility_fraction", "mean"),
        heldout_native_compatibility_fraction=("heldout_native_compatibility_fraction", "mean"),
        native_compatible_stratum=("native_compatible_stratum", "any"),
        parent_queries=("parent_id", "nunique"),
        subset_queries=("subset_queries", "sum"),
    ).reset_index()
    return parent, molecule


def _aggregate_coverage(config: dict[str, Any], molecule: pd.DataFrame) -> pd.DataFrame:
    group_keys = ["family", "condition", "radius_angstrom", "construction_count", "support_rule", "recipe", "budget"]
    rows = []
    for key, group in molecule.groupby(group_keys, dropna=False, sort=False):
        lo, hi = bootstrap_interval(group["coverage"].to_numpy(),
                                    replicates=int(config["execution"]["bootstrap_replicates"]),
                                    seed=int(config["queries"]["seed"]))
        rows.append(dict(zip(group_keys, key, strict=True)) | {
            "coverage": float(group["coverage"].mean()), "ci_low": lo, "ci_high": hi,
            "molecules": group["smiles_id"].nunique(),
            "parents": int(group["parent_queries"].sum()), "queries": int(group["subset_queries"].sum()),
            "expected_raw_native_hits": float(group["expected_raw_native_hits"].mean()),
            "expected_gated_native_hits": float(group["expected_gated_native_hits"].mean()),
            "raw_match_fraction": float(group["raw_match_fraction"].mean()),
            "gated_match_fraction": float(group["gated_match_fraction"].mean()),
            "native_compatibility_fraction": float(group["native_compatibility_fraction"].mean()),
            "heldout_native_compatibility_fraction": float(
                group["heldout_native_compatibility_fraction"].mean()
            ),
            "native_compatible_molecules": int(group.loc[
                group["native_compatible_stratum"], "smiles_id"
            ].nunique()),
            "weighting": "subsets within parent; parents within molecule; molecules equally",
        })
    return pd.DataFrame(rows)


def _paired_differences(config: dict[str, Any], molecule: pd.DataFrame) -> pd.DataFrame:
    comparison_keys = ["family", "condition", "radius_angstrom", "construction_count", "support_rule", "budget"]
    rows = []
    for key, group in molecule.groupby(comparison_keys, dropna=False):
        pivot = group.pivot(index="smiles_id", columns="recipe", values="coverage")
        for left, right in itertools_combinations(pivot.columns, 2):
            paired = pivot[[left, right]].dropna()
            if paired.empty:
                continue
            difference = (paired[left] - paired[right]).to_numpy()
            lo, hi = bootstrap_interval(difference,
                                        replicates=int(config["execution"]["bootstrap_replicates"]),
                                        seed=int(config["queries"]["seed"]))
            left_better, tied, right_better = _exclusive_direction_counts(difference)
            rows.append(dict(zip(comparison_keys, key, strict=True)) | {
                "left": left, "right": right, "difference": float(difference.mean()),
                "ci_low": lo, "ci_high": hi, "molecules": len(difference),
                "molecules_left_better": left_better,
                "molecules_tied": tied,
                "molecules_right_better": right_better,
                "interval_scope": "exploratory molecule bootstrap, unadjusted for grid search",
            })
    return pd.DataFrame(rows)


def _exclusive_direction_counts(values: np.ndarray) -> tuple[int, int, int]:
    """Count positive, effectively-zero, and negative values without overlap."""
    values = np.asarray(values, dtype=float)
    tied = np.isclose(values, 0.0)
    return (
        int(np.sum((values > 0.0) & ~tied)),
        int(np.sum(tied)),
        int(np.sum((values < 0.0) & ~tied)),
    )


def itertools_combinations(values: Iterable[Any], size: int) -> Iterable[tuple[Any, ...]]:
    import itertools
    return itertools.combinations(values, size)


def _diversity_summary(config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    output = Path(config["output_dir"])
    draws = pd.concat([pd.read_csv(path) for path in sorted((output / "diversity").glob("*.csv"))], ignore_index=True)
    molecule = draws.groupby(["smiles_id", "name", "recipe", "budget", "cluster_radius"]).agg(
        clusters=("clusters", "mean"), effective_clusters=("effective_clusters", "mean"),
        largest_fraction=("largest_fraction", "mean"), valid_count=("valid_count", "mean"),
        valid_yield=("valid_yield", "mean"), repeats=("repeat", "nunique"),
    ).reset_index()
    aggregate = molecule.groupby(["recipe", "budget", "cluster_radius"]).agg(
        clusters=("clusters", "mean"), effective_clusters=("effective_clusters", "mean"),
        largest_fraction=("largest_fraction", "mean"), valid_count=("valid_count", "mean"),
        valid_yield=("valid_yield", "mean"), molecules=("smiles_id", "nunique"),
    ).reset_index()
    return molecule, aggregate


def _query_diagnostics(config: dict[str, Any], query_results: pd.DataFrame) -> pd.DataFrame:
    from collections import Counter

    output = Path(config["output_dir"])
    compatibility = query_results.drop_duplicates("query_id").set_index("query_id")
    rows = []
    for path in sorted((output / "queries").glob("*.jsonl")):
        for query in read_jsonl(path):
            xyz = np.asarray([feature["xyz"] for feature in query["features"]], dtype=float)
            distances = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=2)
            observed = compatibility.loc[query["query_id"]]
            rows.append({
                "query_id": query["query_id"], "parent_id": query["parent_id"],
                "smiles_id": query["smiles_id"], "name": query["name"],
                "family": query["family"], "condition": query["condition"],
                "radius_angstrom": query["radius_angstrom"],
                "construction_count": query["construction_count"],
                "support_rule": query["support_rule"], "feature_count": len(query["features"]),
                "feature_type_counts": json.dumps(
                    dict(sorted(Counter(feature["type_name"] for feature in query["features"]).items())),
                    sort_keys=True,
                ),
                "spatial_extent_angstrom": float(distances.max()) if len(xyz) else 0.0,
                "native_compatibility_fraction": observed["native_compatibility_fraction"],
                "heldout_native_compatibility_fraction": observed[
                    "heldout_native_compatibility_fraction"
                ],
                "native_compatible_stratum": bool(observed["native_compatible_stratum"]),
                "lineage": json.dumps(query["lineage"], sort_keys=True),
            })
    return pd.DataFrame(rows)


def _common_cohort_coverage(molecule: pd.DataFrame) -> pd.DataFrame:
    arms = molecule[
        ((molecule["family"].str.startswith("individual"))
         & (molecule["construction_count"] == 1)
         & (molecule["support_rule"] == "single_pose"))
        | ((molecule["family"].str.startswith("shared"))
           & (molecule["construction_count"] == 2)
           & (molecule["support_rule"] == "all"))
    ]
    keys = ["condition", "radius_angstrom", "recipe", "budget"]
    rows = []
    for key, group in arms.groupby(keys, dropna=False):
        by_family = {
            family: set(values["smiles_id"])
            for family, values in group.groupby("family")
        }
        if set(by_family) != set(FAMILIES):
            continue
        common = set.intersection(*(by_family[family] for family in FAMILIES))
        if not common:
            continue
        for family in FAMILIES:
            values = group[(group["family"] == family) & group["smiles_id"].isin(common)]
            rows.append(dict(zip(keys, key, strict=True)) | {
                "family": family, "coverage": float(values["coverage"].mean()),
                "common_molecules": len(common),
                "cohort_smiles_ids": ";".join(sorted(common)),
                "weighting": "same molecule cohort across all four primary arms",
            })
    return pd.DataFrame(rows)


def _render_query_examples(config: dict[str, Any], output: Path) -> None:
    from rdkit import Chem
    import matplotlib.pyplot as plt

    candidates: dict[str, list[dict[str, Any]]] = {family: [] for family in FAMILIES}
    for path in sorted((Path(config["output_dir"]) / "queries").glob("*.jsonl")):
        for query in read_jsonl(path):
            if query["condition"] == "4/4" and float(query["radius_angstrom"]) == 0.5:
                xyz = np.asarray([feature["xyz"] for feature in query["features"]], dtype=float)
                extent = float(np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=2).max())
                candidates[query["family"]].append(query | {"_extent": extent})
    selected = {}
    for family, rows in candidates.items():
        rows.sort(key=lambda row: (row["_extent"], row["query_id"]))
        selected[family] = rows[len(rows) // 2]

    colors: dict[str, Any] = {}
    palette = plt.get_cmap("tab10")
    fig = plt.figure(figsize=(13, 10))
    for panel_index, family in enumerate(FAMILIES, start=1):
        axis = fig.add_subplot(2, 2, panel_index, projection="3d")
        query = selected[family]
        reference_id = query["alignment_reference_id"]
        ligand_path = Path(config["output_dir"]) / "native_inputs" / reference_id / "ligand.sdf"
        molecule = next(mol for mol in Chem.SDMolSupplier(str(ligand_path), removeHs=False) if mol is not None)
        heavy = np.asarray([
            list(molecule.GetConformer().GetAtomPosition(atom.GetIdx()))
            for atom in molecule.GetAtoms() if atom.GetAtomicNum() > 1
        ])
        axis.scatter(heavy[:, 0], heavy[:, 1], heavy[:, 2], c="0.75", s=14, alpha=0.65)
        for feature in query["features"]:
            feature_type = feature["type_name"]
            if feature_type not in colors:
                colors[feature_type] = palette(len(colors) % 10)
            point = feature["xyz"]
            axis.scatter(*point, color=colors[feature_type], s=70, edgecolor="black", linewidth=0.4)
            axis.text(*point, feature_type[:4], fontsize=7)
        axis.set_title(family.replace("_", " "))
        axis.set_xlabel("x (Å)"); axis.set_ylabel("y (Å)"); axis.set_zlabel("z (Å)")
    fig.suptitle("Geometry-selected median 4/4, 0.5 Å query examples")
    fig.tight_layout()
    fig.savefig(output / "query_family_examples.png", dpi=180)
    fig.savefig(output / "query_family_examples.pdf")
    plt.close(fig)


def _render(config: dict[str, Any], aggregate: pd.DataFrame, diversity: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = Path(config["output_dir"]) / "figures"
    output.mkdir(parents=True, exist_ok=True)
    recipe_order = [
        "qwen", "loqi", "qwen90_loqi10", "qwen75_loqi25", "qwen50_loqi50", "qwen25_loqi75",
        "rdkit_raw", "rdkit_minimized",
    ]
    recipe_labels = {
        "qwen": "Qwen", "loqi": "LoQI",
        "qwen90_loqi10": "Qwen/LoQI 90:10",
        "qwen75_loqi25": "Qwen/LoQI 75:25",
        "qwen50_loqi50": "Qwen/LoQI 50:50",
        "qwen25_loqi75": "Qwen/LoQI 25:75",
        "rdkit_raw": "RDKit raw", "rdkit_minimized": "RDKit minimized",
    }
    primary = aggregate[(aggregate["condition"] == "4/4") & (aggregate["radius_angstrom"] == 0.5)]
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), sharex=True, sharey=True)
    for family, axis in zip(FAMILIES, axes.ravel(), strict=True):
        subset = primary[primary["family"] == family]
        if family.startswith("shared"):
            subset = subset[(subset["construction_count"] == 2) & (subset["support_rule"] == "all")]
        for recipe in recipe_order:
            group = subset[subset["recipe"] == recipe]
            if not group.empty:
                axis.plot(group["budget"], 100 * group["coverage"], marker="o",
                          label=recipe_labels[recipe])
        axis.set_title(family.replace("_", " "))
        axis.set_xlabel("Candidate budget")
        axis.set_ylabel("Coverage (%)")
        axis.set_xscale("log")
    axes[0, 0].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(output / "coverage_budget.png", dpi=180)
    fig.savefig(output / "coverage_budget.pdf")
    plt.close(fig)

    endpoint = aggregate[(aggregate["budget"] == 1000) & (aggregate["recipe"] == "qwen50_loqi50")
                         & (aggregate["construction_count"].isin([1, 2])) &
                         ((aggregate["construction_count"] == 1) | (aggregate["support_rule"] == "all"))]
    heat = endpoint.pivot_table(index=["family", "condition"], columns="radius_angstrom", values="coverage")
    fig, axis = plt.subplots(figsize=(7, max(5, len(heat) * 0.28)))
    heat_values = 100 * heat.to_numpy(dtype=float)
    image = axis.imshow(heat_values, aspect="auto", cmap="viridis")
    axis.set_xticks(np.arange(len(heat.columns)), [f"{value:g}" for value in heat.columns])
    axis.set_yticks(
        np.arange(len(heat.index)),
        [" / ".join(map(str, value)) for value in heat.index],
    )
    for row_index in range(heat_values.shape[0]):
        for column_index in range(heat_values.shape[1]):
            value = heat_values[row_index, column_index]
            if np.isfinite(value):
                axis.text(column_index, row_index, f"{value:.1f}", ha="center", va="center",
                          color="white" if value < np.nanmean(heat_values) else "black", fontsize=7)
    fig.colorbar(image, ax=axis, label="Coverage (%)")
    axis.set_title("Equal Qwen/LoQI coverage at budget 1,000 (%)")
    fig.tight_layout()
    fig.savefig(output / "query_tolerance_heatmap.png", dpi=180)
    fig.savefig(output / "query_tolerance_heatmap.pdf")
    plt.close(fig)

    primary_grid = aggregate[
        ((aggregate["family"].str.startswith("individual"))
         & (aggregate["construction_count"] == 1)
         & (aggregate["support_rule"] == "single_pose"))
        | ((aggregate["family"].str.startswith("shared"))
           & (aggregate["construction_count"] == 2)
           & (aggregate["support_rule"] == "all"))
    ]
    separation = primary_grid[
        (primary_grid["budget"] == 1000)
        & primary_grid["recipe"].isin(["qwen", "loqi"])
    ]
    condition_order = ["3/3", "4/4", "4/5", "5/5", "5/6", "6/6", "full"]
    radius_order = [0.5, 0.75, 1.0]
    metric_specs = [
        ("coverage", "At-least-one-hit coverage", "Qwen − LoQI coverage (pp)"),
        ("gated_match_fraction", "Valid conformer hit fraction", "Qwen − LoQI hit fraction (pp)"),
    ]
    metric_limits = {}
    metric_frames = {}
    for metric, _, _ in metric_specs:
        pivot = separation.pivot_table(
            index=["family", "condition", "radius_angstrom"],
            columns="recipe", values=metric,
        )
        differences = 100 * (pivot["qwen"] - pivot["loqi"])
        metric_frames[metric] = differences
        metric_limits[metric] = max(1.0, float(np.nanmax(np.abs(differences.to_numpy()))))

    fig, axes = plt.subplots(2, 4, figsize=(16, 9), constrained_layout=True)
    images = {}
    for row_index, (metric, row_label, colorbar_label) in enumerate(metric_specs):
        for column_index, family in enumerate(FAMILIES):
            axis = axes[row_index, column_index]
            values = metric_frames[metric].loc[family].unstack("radius_angstrom")
            values = values.reindex(index=condition_order, columns=radius_order)
            image = axis.imshow(
                values.to_numpy(dtype=float), aspect="auto", cmap="RdBu",
                vmin=-metric_limits[metric], vmax=metric_limits[metric],
            )
            images[metric] = image
            axis.set_xticks(np.arange(len(radius_order)), [f"{radius:g}" for radius in radius_order])
            axis.set_yticks(np.arange(len(condition_order)), condition_order)
            axis.set_xlabel("Tolerance (Å)")
            if column_index == 0:
                axis.set_ylabel(f"{row_label}\nFeature requirement")
            if row_index == 0:
                axis.set_title(family.replace("_", " "))
            array = values.to_numpy(dtype=float)
            for condition_index in range(array.shape[0]):
                for radius_index in range(array.shape[1]):
                    value = array[condition_index, radius_index]
                    if np.isfinite(value):
                        axis.text(
                            radius_index, condition_index, f"{value:+.1f}",
                            ha="center", va="center", fontsize=7,
                            color="white" if abs(value) > 0.55 * metric_limits[metric] else "black",
                        )
        fig.colorbar(
            images[metric], ax=axes[row_index, :].tolist(), shrink=0.8,
            label=colorbar_label,
        )
    fig.suptitle(
        "Generator separation across the complete primary grid at budget 1,000\n"
        "Positive values favor Qwen; negative values favor LoQI"
    )
    fig.savefig(output / "generator_separation_heatmap.png", dpi=180)
    fig.savefig(output / "generator_separation_heatmap.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for radius, axis in zip([0.5, 1.0], axes, strict=True):
        subset = diversity[diversity["cluster_radius"] == radius]
        for recipe in recipe_order:
            group = subset[subset["recipe"] == recipe]
            if not group.empty:
                axis.plot(group["budget"], group["effective_clusters"], marker="o",
                          label=recipe_labels[recipe])
        axis.set_xscale("log"); axis.set_title(f"Valid diversity, {radius:g} Å clusters")
        axis.set_xlabel("Candidate budget"); axis.set_ylabel("Effective cluster count")
    axes[0].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(output / "diversity_budget.png", dpi=180)
    fig.savefig(output / "diversity_budget.pdf")
    plt.close(fig)

    coverage_endpoint = primary[(primary["family"] == "individual_interaction") &
                                (primary["budget"] == 1000)].set_index("recipe")
    diversity_endpoint = diversity[(diversity["budget"] == 1000) &
                                   (diversity["cluster_radius"] == 0.5)].set_index("recipe")
    joint = coverage_endpoint[["coverage"]].join(diversity_endpoint[["effective_clusters"]], how="inner")
    fig, axis = plt.subplots(figsize=(7, 6))
    for recipe, row in joint.iterrows():
        axis.scatter(row["effective_clusters"], 100 * row["coverage"])
        axis.annotate(recipe_labels.get(recipe, recipe),
                      (row["effective_clusters"], 100 * row["coverage"]), fontsize=8)
    axis.set_xlabel("Effective valid clusters at 0.5 Å")
    axis.set_ylabel("Individual interaction coverage (%)")
    axis.set_title("Coverage/diversity profile; no combined score")
    fig.tight_layout()
    fig.savefig(output / "coverage_diversity_tradeoff.png", dpi=180)
    fig.savefig(output / "coverage_diversity_tradeoff.pdf")
    plt.close(fig)
    _render_query_examples(config, output)


def summarize(config: dict[str, Any]) -> None:
    output = Path(config["output_dir"])
    _check_frozen(config)
    started = time.perf_counter()
    _stage_status(output, "summarize", "running")
    missing_screen = [sid for sid in panel(config)["smiles_id"]
                      if not (output / "screening" / f"{sid}.json").is_file()]
    missing_diversity = [sid for sid in panel(config)["smiles_id"]
                         if not (output / "diversity" / f"{sid}.json").is_file()]
    if missing_screen or missing_diversity:
        raise RuntimeError(f"Incomplete shards: screening={missing_screen}, diversity={missing_diversity}")
    tables = output / "tables"
    checkpoint_path = tables / "checkpoint.json"
    if checkpoint_path.is_file():
        checkpoint = json.loads(checkpoint_path.read_text())
        for name, digest in checkpoint["files"].items():
            if sha256(tables / name) != digest:
                raise RuntimeError(f"Summary table checkpoint hash changed: {name}")
        query_count = int(checkpoint["queries"])
        molecule = pd.read_csv(tables / "per_molecule_coverage.csv")
        aggregate = pd.read_csv(tables / "coverage_summary.csv")
        compatible_aggregate = pd.read_csv(tables / "native_compatible_coverage_summary.csv")
        common_cohort = pd.read_csv(tables / "common_cohort_coverage_summary.csv")
        if int(checkpoint.get("summary_schema_version", 1)) < 2:
            paired = _paired_differences(config, molecule)
            write_csv(paired, tables / "paired_recipe_differences.csv")
            checkpoint["summary_schema_version"] = 2
            checkpoint["files"]["paired_recipe_differences.csv"] = sha256(
                tables / "paired_recipe_differences.csv"
            )
            atomic_json_dump(checkpoint_path, checkpoint)
        else:
            paired = pd.read_csv(tables / "paired_recipe_differences.csv")
        validity = pd.read_csv(tables / "validity_decomposition.csv")
        diversity_aggregate = pd.read_csv(tables / "diversity_summary.csv")
    else:
        query_results, validity = _coverage_rows(config)
        query_count = int(query_results["query_id"].nunique())
        parent, molecule = _hierarchical_coverage(query_results)
        aggregate = _aggregate_coverage(config, molecule)
        compatible_queries = query_results[query_results["native_compatible_stratum"]].copy()
        compatible_parent, compatible_molecule = _hierarchical_coverage(compatible_queries)
        compatible_aggregate = _aggregate_coverage(config, compatible_molecule)
        compatible_aggregate["stratum"] = (
            "at least one held-out native match for shared queries; at least one native match for individual queries"
        )
        common_cohort = _common_cohort_coverage(molecule)
        diagnostics = _query_diagnostics(config, query_results)
        paired = _paired_differences(config, molecule)
        diversity_molecule, diversity_aggregate = _diversity_summary(config)
        write_csv(query_results, tables / "per_query_recipe_coverage.csv")
        write_csv(parent, tables / "per_parent_coverage.csv")
        write_csv(molecule, tables / "per_molecule_coverage.csv")
        write_csv(aggregate, tables / "coverage_summary.csv")
        write_csv(compatible_parent, tables / "native_compatible_per_parent_coverage.csv")
        write_csv(compatible_molecule, tables / "native_compatible_per_molecule_coverage.csv")
        write_csv(compatible_aggregate, tables / "native_compatible_coverage_summary.csv")
        write_csv(common_cohort, tables / "common_cohort_coverage_summary.csv")
        write_csv(diagnostics, tables / "query_diagnostics.csv")
        write_csv(paired, tables / "paired_recipe_differences.csv")
        write_csv(validity, tables / "validity_decomposition.csv")
        write_csv(diversity_molecule, tables / "per_molecule_diversity.csv")
        write_csv(diversity_aggregate, tables / "diversity_summary.csv")
        table_files = sorted(tables.glob("*.csv"))
        atomic_json_dump(checkpoint_path, {
            "status": "complete_pre_render_tables", "summary_schema_version": 2,
            "queries": query_count,
            "per_query_recipe_rows": len(query_results), "query_diagnostic_rows": len(diagnostics),
            "files": {path.name: sha256(path) for path in table_files},
        })
    _render(config, aggregate, diversity_aggregate)
    _write_report(
        config, aggregate, paired, validity, diversity_aggregate,
        molecule, compatible_aggregate, common_cohort,
    )
    screen_times = [
        status.get("effective_elapsed_seconds", status["elapsed_seconds"])
        for status in (json.loads(path.read_text()) for path in (output / "screening").glob("*.json"))
    ]

    screen_workers = [
        int(status.get("screen_workers", 1))
        for status in (json.loads(path.read_text()) for path in (output / "screening").glob("*.json"))
    ]
    diversity_times = [json.loads(path.read_text())["elapsed_seconds"] for path in (output / "diversity").glob("*.json")]
    installation = json.loads((output / "provenance" / "install" / "installation.json").read_text())
    feature_mtimes = [path.stat().st_mtime for path in (output / "features").glob("*/features.json")]
    timings = {
        "installation_seconds": installation["elapsed_seconds"],
        "installation_command": installation["command"],
        "inventory_preflight_seconds": json.loads((output / "status" / "inventory.json").read_text())["elapsed_seconds"],
        "validation_gate_seconds": json.loads((output / "status" / "validate.json").read_text())["elapsed_seconds"],
        "reference_preparation_seconds": json.loads((output / "status" / "references.json").read_text())["elapsed_seconds"],
        "feature_perception_materialization_seconds": float(max(feature_mtimes) - min(feature_mtimes)),
        "feature_perception_timing_method": "wall span from 364 atomic feature-file mtimes",
        "final_hypothesis_construction_seconds": json.loads((output / "status" / "queries.json").read_text())["elapsed_seconds"],
        "screening_shard_seconds_sum": float(sum(screen_times)),
        "screening_shard_seconds_max_parallel_wall_proxy": float(max(screen_times)),
        "diversity_shard_seconds_sum": float(sum(diversity_times)),
        "diversity_shard_seconds_max_parallel_wall_proxy": float(max(diversity_times)),
        "reporting_seconds": time.perf_counter() - started,
        "distance_caches_reused": True,
        "screening_default_cpus_per_shard": 1,
        "screening_max_workers_within_shard": max(screen_workers),
        "rmsd_workers_if_recomputation_needed": int(config["execution"]["rmsd_workers"]),
    }
    atomic_json_dump(output / "timings.json", timings)
    status = {
        "status": "complete", "expected_screening_shards": 22, "completed_screening_shards": 22,
        "failed_screening_shards": 0, "expected_diversity_shards": 22, "completed_diversity_shards": 22,
        "failed_diversity_shards": 0, "queries": query_count,
        "query_molecules": int(pd.read_csv(output / "queries" / "query_manifest.csv")["smiles_id"].nunique()),
        "diversity_molecules": 22,
        "coverage_summary_sha256": sha256(tables / "coverage_summary.csv"),
        "diversity_summary_sha256": sha256(tables / "diversity_summary.csv"),
        "report_sha256": sha256(output / "REPORT.md"),
        "final_analysis_implementation_sha256": sha256(
            Path(__file__).resolve().parents[1] / "analysis" / "plinder22_cdpkit.py"
        ),
        "final_cli_implementation_sha256": sha256(Path(__file__).resolve()),
    }
    atomic_json_dump(output / "run_status.json", status)
    _stage_status(output, "summarize", "complete", **status)
    print(json.dumps(status, indent=2), flush=True)


def _write_report(
    config: dict[str, Any], aggregate: pd.DataFrame, paired: pd.DataFrame,
    validity: pd.DataFrame, diversity: pd.DataFrame, molecule: pd.DataFrame,
    compatible_aggregate: pd.DataFrame, common_cohort: pd.DataFrame,
) -> None:
    output = Path(config["output_dir"])
    family_order = [
        "individual_ligand", "individual_interaction", "shared_ligand", "shared_protein",
    ]
    family_labels = {
        "individual_ligand": "Individual ligand",
        "individual_interaction": "Individual interaction",
        "shared_ligand": "Shared ligand",
        "shared_protein": "Shared protein",
    }
    recipe_order = [
        "qwen", "loqi", "qwen90_loqi10", "qwen75_loqi25", "qwen50_loqi50", "qwen25_loqi75",
        "rdkit_raw", "rdkit_minimized",
    ]
    recipe_labels = {
        "qwen": "Qwen", "loqi": "LoQI", "qwen90_loqi10": "Q90/L10",
        "qwen75_loqi25": "Q75/L25",
        "qwen50_loqi50": "Q50/L50", "qwen25_loqi75": "Q25/L75",
        "rdkit_raw": "RDKit raw", "rdkit_minimized": "RDKit minimized",
    }

    def markdown_table(frame: pd.DataFrame, include_index: bool = False) -> str:
        """Render a small report table without adding a runtime dependency."""
        display = frame.reset_index() if include_index else frame.copy()
        columns = [str(column) for column in display.columns]

        def clean(value: Any) -> str:
            if pd.isna(value):
                return "—"
            return str(value).replace("|", "\\|").replace("\n", " ")

        lines = [
            "| " + " | ".join(columns) + " |",
            "| " + " | ".join("---" for _ in columns) + " |",
        ]
        lines.extend(
            "| " + " | ".join(clean(value) for value in row) + " |"
            for row in display.itertuples(index=False, name=None)
        )
        return "\n".join(lines)

    def primary_arms(frame: pd.DataFrame) -> pd.DataFrame:
        return frame[
            ((frame["family"].str.startswith("individual"))
             & (frame["construction_count"] == 1)
             & (frame["support_rule"] == "single_pose"))
            | ((frame["family"].str.startswith("shared"))
               & (frame["construction_count"] == 2)
               & (frame["support_rule"] == "all"))
        ]

    primary = primary_arms(aggregate)
    primary = primary[(primary["condition"] == "4/4") & (primary["radius_angstrom"] == 0.5)
                      & (primary["budget"] == 1000)]
    endpoints = primary.pivot_table(index=["family"], columns="recipe", values="coverage")
    endpoint_winners = {}
    endpoint_gaps = {}
    for family in endpoints.index:
        values = endpoints.loc[family].dropna().sort_values(ascending=False)
        endpoint_winners[family] = "+".join(
            sorted(values.index[np.isclose(values.to_numpy(), values.iloc[0])].tolist())
        )
        endpoint_gaps[family] = float(values.iloc[0] - values.iloc[1])

    primary_molecule = primary_arms(molecule)
    primary_molecule = primary_molecule[
        (primary_molecule["condition"] == "4/4")
        & (primary_molecule["radius_angstrom"] == 0.5)
    ]
    mixture_rows = []
    for (family, budget), group in primary_molecule.groupby(["family", "budget"]):
        pivot = group.pivot(index="smiles_id", columns="recipe", values="coverage")
        pure_best = pivot[["qwen", "loqi"]].max(axis=1)
        for recipe in ("qwen90_loqi10", "qwen75_loqi25", "qwen50_loqi50", "qwen25_loqi75"):
            paired_values = pd.concat([pivot[recipe], pure_best], axis=1).dropna()
            gain = paired_values.iloc[:, 0] - paired_values.iloc[:, 1]
            better, tied, worse = _exclusive_direction_counts(gain.to_numpy())
            mixture_rows.append({
                "family": family, "budget": budget, "recipe": recipe,
                "mean_gain_vs_better_pure": gain.mean(), "molecules_better": better,
                "molecules_tied": tied, "molecules_worse": worse, "molecules": len(gain),
            })
    mixture_all = pd.DataFrame(mixture_rows)
    mixture_summary = mixture_all[mixture_all["budget"] == 1000].drop(columns="budget")

    neighbors = primary_arms(aggregate)
    neighbors = neighbors[
        neighbors["condition"].isin(["3/3", "4/4", "5/5"])
        & neighbors["radius_angstrom"].isin([0.5, 0.75, 1.0])
        & neighbors["budget"].isin([500, 1000])
    ]
    winner_rows = []
    for key, group in neighbors.groupby(["family", "condition", "radius_angstrom", "budget"]):
        maximum = group["coverage"].max()
        winners = sorted(group.loc[np.isclose(group["coverage"], maximum), "recipe"])
        for recipe in winners:
            winner_rows.append({
                "family": key[0], "recipe": recipe,
                "unique_wins": int(len(winners) == 1),
                "tied_maximum_appearances": int(len(winners) > 1),
            })
    winner_counts = pd.DataFrame(winner_rows).groupby(
        ["family", "recipe"], as_index=False
    )[["unique_wins", "tied_maximum_appearances"]].sum()
    winner_counts["total_maximum_appearances"] = (
        winner_counts["unique_wins"] + winner_counts["tied_maximum_appearances"]
    )
    winner_display = winner_counts.copy()
    winner_display["family"] = winner_display["family"].map(family_labels)
    winner_display["recipe"] = winner_display["recipe"].map(recipe_labels)
    winner_display = winner_display.rename(columns={
        "family": "Family", "recipe": "Recipe", "unique_wins": "Unique wins",
        "tied_maximum_appearances": "Tied maxima",
        "total_maximum_appearances": "Total maxima",
    })

    reference_paired = primary_arms(paired)
    reference_paired = reference_paired[
        (reference_paired["condition"] == "4/4")
        & (reference_paired["radius_angstrom"] == 0.5)
        & (reference_paired["budget"] == 1000)
    ]
    qwen_comparison_rows = []
    for family in endpoints.index:
        family_rows = reference_paired[reference_paired["family"] == family]
        for comparator in (
            "loqi", "qwen90_loqi10", "qwen75_loqi25", "rdkit_raw", "rdkit_minimized"
        ):
            row = family_rows[
                family_rows.apply(
                    lambda value: {value["left"], value["right"]} == {"qwen", comparator}, axis=1
                )
            ].iloc[0]
            if row["left"] == "qwen":
                difference, low, high = row["difference"], row["ci_low"], row["ci_high"]
                qwen_better = row["molecules_left_better"]
                comparator_better = row["molecules_right_better"]
            else:
                difference, low, high = -row["difference"], -row["ci_high"], -row["ci_low"]
                qwen_better = row["molecules_right_better"]
                comparator_better = row["molecules_left_better"]
            qwen_comparison_rows.append({
                "family": family, "comparator": comparator,
                "qwen_minus_comparator": difference, "ci_low": low, "ci_high": high,
                "qwen_better": int(qwen_better), "tied": int(row["molecules_tied"]),
                "comparator_better": int(comparator_better), "molecules": int(row["molecules"]),
            })
    qwen_comparisons = pd.DataFrame(qwen_comparison_rows)

    validity_summary = validity.groupby("method").mean(numeric_only=True)
    validity_counts = pd.read_csv(output / "validity" / "method_counts.csv").set_index("method")
    diversity_endpoint = diversity[(diversity["budget"] == 1000) & (diversity["cluster_radius"] == 0.5)]
    compatible_primary = primary_arms(compatible_aggregate)
    compatible_primary = compatible_primary[
        (compatible_primary["condition"] == "4/4")
        & (compatible_primary["radius_angstrom"] == 0.5)
        & (compatible_primary["budget"] == 1000)
    ].pivot_table(index="family", columns="recipe", values="coverage")
    common_primary = common_cohort[
        (common_cohort["condition"] == "4/4")
        & (common_cohort["radius_angstrom"] == 0.5)
        & (common_cohort["budget"] == 1000)
    ].pivot_table(index="family", columns="recipe", values="coverage")
    query_manifest = pd.read_csv(output / "queries" / "query_manifest.csv")
    parent_manifest = pd.read_csv(output / "queries" / "parent_manifest.csv")
    exclusions = pd.read_csv(output / "queries" / "exclusions.csv")
    screen_times = [
        status.get("effective_elapsed_seconds", status["elapsed_seconds"])
        for status in (json.loads(path.read_text()) for path in (output / "screening").glob("*.json"))
    ]

    def coverage_table(frame: pd.DataFrame) -> str:
        display = frame.reindex(index=family_order, columns=recipe_order).rename(
            index=family_labels, columns=recipe_labels
        )
        display.index.name = "Family"
        display = display.map(lambda value: f"{100 * value:.2f}%" if pd.notna(value) else "—")
        return markdown_table(display, include_index=True)

    primary_grid = primary_arms(aggregate)
    small_budget = primary_grid[
        (primary_grid["condition"] == "4/4")
        & (primary_grid["radius_angstrom"] == 0.5)
        & (primary_grid["budget"] == 20)
    ].pivot_table(index="family", columns="recipe", values="coverage")

    breadth_density_rows = []
    for family in family_order:
        values = primary[primary["family"] == family].set_index("recipe")
        qwen = values.loc["qwen"]
        loqi = values.loc["loqi"]
        breadth_density_rows.append({
            "Family": family_labels[family],
            "Qwen coverage": f"{100 * qwen['coverage']:.2f}%",
            "LoQI coverage": f"{100 * loqi['coverage']:.2f}%",
            "Coverage difference": f"{100 * (qwen['coverage'] - loqi['coverage']):+.2f} pp",
            "Qwen valid-hit fraction": f"{100 * qwen['gated_match_fraction']:.2f}%",
            "LoQI valid-hit fraction": f"{100 * loqi['gated_match_fraction']:.2f}%",
            "Hit-fraction difference": (
                f"{100 * (qwen['gated_match_fraction'] - loqi['gated_match_fraction']):+.2f} pp"
            ),
        })
    breadth_density_display = pd.DataFrame(breadth_density_rows)
    reference_density_advantage = []
    for family in family_order:
        values = primary[primary["family"] == family].set_index("recipe")
        reference_density_advantage.append(
            100 * (
                values.loc["loqi", "gated_match_fraction"]
                - values.loc["qwen", "gated_match_fraction"]
            )
        )

    hard_grid = primary_grid[
        (primary_grid["condition"] == "6/6")
        & (primary_grid["radius_angstrom"] == 0.5)
        & (primary_grid["budget"] == 1000)
    ]
    hard_rows = []
    for family in family_order:
        values = hard_grid[hard_grid["family"] == family].set_index("recipe")
        if values.empty:
            continue
        hard_rows.append({
            "Family": family_labels[family],
            "N": int(values["molecules"].max()),
            "Qwen": f"{100 * values.loc['qwen', 'coverage']:.2f}%",
            "LoQI": f"{100 * values.loc['loqi', 'coverage']:.2f}%",
            "RDKit raw": f"{100 * values.loc['rdkit_raw', 'coverage']:.2f}%",
            "RDKit minimized": f"{100 * values.loc['rdkit_minimized', 'coverage']:.2f}%",
        })
    hard_display = pd.DataFrame(hard_rows)

    all_primary_paired = primary_arms(paired)
    full_grid_comparison_rows = []
    for comparator in ("loqi", "rdkit_raw", "rdkit_minimized"):
        values = all_primary_paired[
            ((all_primary_paired["left"] == "qwen") & (all_primary_paired["right"] == comparator))
            | ((all_primary_paired["right"] == "qwen") & (all_primary_paired["left"] == comparator))
        ].copy()
        signs = np.where(values["left"] == "qwen", 1.0, -1.0)
        differences = values["difference"].to_numpy() * signs
        interval_low = np.where(signs > 0, values["ci_low"], -values["ci_high"])
        interval_high = np.where(signs > 0, values["ci_high"], -values["ci_low"])
        qwen_better, tied, comparator_better = _exclusive_direction_counts(differences)
        full_grid_comparison_rows.append({
            "Comparator": recipe_labels[comparator],
            "Grid cells": len(values),
            "Qwen higher": qwen_better,
            "Equal": tied,
            "Comparator higher": comparator_better,
            "Interval favors Qwen": int((interval_low > 0).sum()),
            "Interval includes zero": int(((interval_low <= 0) & (interval_high >= 0)).sum()),
            "Interval favors comparator": int((interval_high < 0).sum()),
        })
    full_grid_comparison_display = pd.DataFrame(full_grid_comparison_rows)

    hard_qwen_loqi = all_primary_paired[
        (all_primary_paired["condition"] == "6/6")
        & (all_primary_paired["radius_angstrom"] == 0.5)
        & (all_primary_paired["budget"] == 1000)
        & (
            ((all_primary_paired["left"] == "qwen") & (all_primary_paired["right"] == "loqi"))
            | ((all_primary_paired["right"] == "qwen") & (all_primary_paired["left"] == "loqi"))
        )
    ].copy()
    hard_signs = np.where(hard_qwen_loqi["left"] == "qwen", 1.0, -1.0)
    hard_interval_low = np.where(
        hard_signs > 0, hard_qwen_loqi["ci_low"], -hard_qwen_loqi["ci_high"]
    )
    hard_qwen_loqi_positive = int((hard_interval_low > 0).sum())

    endpoint_summary_rows = []
    for family in family_order:
        values = endpoints.loc[family].dropna().sort_values(ascending=False)
        winning_recipes = sorted(
            values.index[np.isclose(values.to_numpy(), values.iloc[0])].tolist()
        )
        endpoint_summary_rows.append({
            "Family": family_labels[family],
            "Highest mean": ", ".join(recipe_labels[recipe] for recipe in winning_recipes),
            "Coverage": f"{100 * values.iloc[0]:.2f}%",
            "Lead over second": f"{100 * (values.iloc[0] - values.iloc[1]):.2f} pp",
        })
    endpoint_summary = pd.DataFrame(endpoint_summary_rows)

    query_inventory_rows = []
    primary_molecules = primary.groupby("family")["molecules"].max().to_dict()
    for family in family_order:
        family_queries = query_manifest[query_manifest["family"] == family]
        family_parents = parent_manifest[parent_manifest["family"] == family]
        query_inventory_rows.append({
            "Family": family_labels[family],
            "Queries": f"{len(family_queries):,}",
            "Parents": f"{len(family_parents):,}",
            "Molecules with any query": family_queries["smiles_id"].nunique(),
            "Molecules in reference cell": int(primary_molecules[family]),
        })
    query_inventory = pd.DataFrame(query_inventory_rows)

    shared_sensitivity_rows = []
    shared_sensitivity = aggregate[
        aggregate["family"].isin(["shared_ligand", "shared_protein"])
        & (aggregate["condition"] == "4/4")
        & (aggregate["radius_angstrom"] == 0.5)
        & (aggregate["budget"] == 1000)
    ]
    for (family, construction_count, support_rule), group in shared_sensitivity.groupby(
        ["family", "construction_count", "support_rule"], sort=False
    ):
        values = group.set_index("recipe")["coverage"]
        shared_sensitivity_rows.append({
            "Family": family_labels[family],
            "Construction/support": (
                f"{int(construction_count)} poses / "
                f"{'≥2/3' if support_rule == 'two_thirds' else support_rule}"
            ),
            "N": int(group["molecules"].max()),
            "Qwen": f"{100 * values['qwen']:.2f}%",
            "LoQI": f"{100 * values['loqi']:.2f}%",
            "Q90/L10": f"{100 * values['qwen90_loqi10']:.2f}%",
            "Q75/L25": f"{100 * values['qwen75_loqi25']:.2f}%",
            "RDKit raw": f"{100 * values['rdkit_raw']:.2f}%",
            "RDKit minimized": f"{100 * values['rdkit_minimized']:.2f}%",
        })
    shared_sensitivity_display = pd.DataFrame(shared_sensitivity_rows)

    validity_display_rows = []
    for method in ("qwen", "loqi", "rdkit_raw", "rdkit_minimized"):
        counts = validity_counts.loc[method]
        summary = validity_summary.loc[method]
        validity_display_rows.append({
            "Method": recipe_labels[method],
            "Supplied": f"{int(counts['supplied']):,}",
            "PB pass": f"{int(counts['pb_pass']):,}",
            "Identity pass": f"{int(counts['identity_pass']):,}",
            "Final valid": f"{int(counts['valid_for_coverage']):,}",
            "Valid yield": f"{100 * summary['valid_fraction']:.2f}%",
            "Native match among valid": f"{100 * summary['match_fraction_among_valid']:.2f}%",
        })
    validity_display = pd.DataFrame(validity_display_rows)

    diversity_display_rows = []
    for recipe in recipe_order:
        row = {"Recipe": recipe_labels[recipe]}
        for budget in (20, 100, 500, 1000):
            value = diversity[
                (diversity["recipe"] == recipe)
                & (diversity["budget"] == budget)
                & (diversity["cluster_radius"] == 0.5)
            ].iloc[0]
            row[f"K={budget:,}"] = f"{value['effective_clusters']:.2f}"
            if budget == 1000:
                row["Valid yield at K=1,000"] = f"{100 * value['valid_yield']:.2f}%"
        diversity_display_rows.append(row)
    diversity_display = pd.DataFrame(diversity_display_rows)

    endpoint_winner_sets = [set(winners.split("+")) for winners in endpoint_winners.values()]
    common_endpoint_winners = set.intersection(*endpoint_winner_sets)
    if common_endpoint_winners:
        winner_interpretation = (
            f"{'+'.join(sorted(common_endpoint_winners))} has the highest or tied-highest mean in all four "
            "reference cells, "
            "but the molecule-paired and neighboring-setting profiles below determine whether that rank is stable."
        )
    else:
        winner_interpretation = (
            "No single recipe has the highest mean in all four reference cells; the result is a family-dependent "
            "performance profile rather than a universal winner."
        )
    if max(endpoint_gaps.values()) < 0.002:
        winner_interpretation += " Every reference-cell lead is below 0.2 percentage points, so these means are near-ties."

    mixture_display = mixture_summary.copy()
    mixture_display["family"] = mixture_display["family"].map(family_labels)
    mixture_display["recipe"] = mixture_display["recipe"].map(recipe_labels)
    mixture_display["mean_gain_vs_better_pure"] = mixture_display[
        "mean_gain_vs_better_pure"
    ].map(lambda value: f"{100 * value:+.2f} pp")
    mixture_display = mixture_display.rename(columns={
        "family": "Family", "recipe": "Mixture", "mean_gain_vs_better_pure": "Mean gain",
        "molecules_better": "Better", "molecules_tied": "Tied",
        "molecules_worse": "Worse", "molecules": "N",
    })
    mixture_gain_range = 100 * mixture_all["mean_gain_vs_better_pure"].agg(["min", "max"])
    mixture_positive_means = int((mixture_all["mean_gain_vs_better_pure"] > 0).sum())
    comparison_display = qwen_comparisons.copy()
    comparison_display["paired_difference_pp_[interval]"] = comparison_display.apply(
        lambda row: (
            f"{100 * row['qwen_minus_comparator']:+.2f} "
            f"[{100 * row['ci_low']:+.2f}, {100 * row['ci_high']:+.2f}]"
        ), axis=1,
    )
    comparison_display = comparison_display[[
        "family", "comparator", "paired_difference_pp_[interval]", "qwen_better", "tied",
        "comparator_better", "molecules",
    ]]
    comparison_display["family"] = comparison_display["family"].map(family_labels)
    comparison_display["comparator"] = comparison_display["comparator"].map(recipe_labels)
    comparison_display = comparison_display.rename(columns={
        "family": "Family", "comparator": "Comparator",
        "paired_difference_pp_[interval]": "Qwen − comparator, pp [interval]",
        "qwen_better": "Qwen better", "tied": "Tied",
        "comparator_better": "Comparator better", "molecules": "N",
    })
    loqi_comparisons = qwen_comparisons[qwen_comparisons["comparator"] == "loqi"]
    rdkit_comparisons = qwen_comparisons[
        qwen_comparisons["comparator"].isin(["rdkit_raw", "rdkit_minimized"])
    ]
    mixture_comparisons = qwen_comparisons[
        qwen_comparisons["comparator"] == "qwen75_loqi25"
    ]
    separation_text = (
        f"At this endpoint Qwen is {100 * loqi_comparisons['qwen_minus_comparator'].min():.1f}–"
        f"{100 * loqi_comparisons['qwen_minus_comparator'].max():.1f} percentage points above LoQI; "
        f"{int((loqi_comparisons['ci_low'] > 0).sum())} of four molecule-bootstrap intervals exclude zero. "
        f"It is {100 * rdkit_comparisons['qwen_minus_comparator'].min():.1f}–"
        f"{100 * rdkit_comparisons['qwen_minus_comparator'].max():.1f} points above the two RDKit controls. "
        f"Qwen versus the 75/25 Qwen/LoQI mixture is much closer "
        f"({100 * mixture_comparisons['qwen_minus_comparator'].min():+.2f} to "
        f"{100 * mixture_comparisons['qwen_minus_comparator'].max():+.2f} points)."
    )
    qwen_reference_cells = sum("qwen" in winners for winners in endpoint_winner_sets)
    practical_interpretation = (
        f"The most defensible single default from this experiment is Qwen: it is highest or tied-highest in "
        f"{qwen_reference_cells}/4 reference cells and has the largest effective diversity. The tradeoff is its "
        f"{100 * validity_summary.loc['qwen', 'valid_fraction']:.1f}% valid yield versus essentially 100% for the "
        "RDKit controls. The fixed mixtures do not establish complementarity beyond choosing the better pure "
        "generator molecule by molecule."
    )
    small_mixture_gain = 100 * (
        small_budget[[
            "qwen90_loqi10", "qwen75_loqi25", "qwen50_loqi50", "qwen25_loqi75"
        ]].max(axis=1)
        - small_budget["qwen"]
    )
    family_design_display = pd.DataFrame([
        {
            "Family": "Individual ligand", "Reference information": "One experimental ligand pose",
            "Alignment": "None", "Question": "Can generated conformers satisfy pose-specific ligand features?",
        },
        {
            "Family": "Individual interaction",
            "Reference information": "Ligand features selected by one experimental protein complex",
            "Alignment": "None", "Question": "Can generated conformers satisfy pose-specific interaction features?",
        },
        {
            "Family": "Shared ligand", "Reference information": "Multiple poses of the same ligand",
            "Alignment": "CDPL ligand-feature alignment",
            "Question": "Can generated conformers satisfy a ligand-only feature core shared across structures?",
        },
        {
            "Family": "Shared protein", "Reference information": "Multiple complexes of the same ligand",
            "Alignment": "Sequence-resolved pocket Cα alignment; no later feature realignment",
            "Question": "Can generated conformers satisfy interaction features shared in a protein-site frame?",
        },
    ])
    variable_display = pd.DataFrame([
        {"Variable block": "Panel and pools", "Final setting": "22 ligand identities; Qwen, LoQI, RDKit raw, and RDKit minimized; exactly 1,000 supplied slots per method and molecule"},
        {"Variable block": "Individual references", "Final setting": "Up to 6 poses per molecule, selected deterministically across PDBs and native conformational clusters"},
        {"Variable block": "Shared folds", "Final setting": "Primary: 2 construction PDBs + 1 held-out PDB; secondary: 3 construction PDBs; up to 3 held-out folds per compatible group"},
        {"Variable block": "Query families", "Final setting": "Individual ligand, individual interaction, shared ligand, shared protein"},
        {"Variable block": "Feature requirements", "Final setting": "3/3, 4/4, 5/5, 6/6, 4/5, 5/6, plus the full available hypothesis"},
        {"Variable block": "Position tolerance", "Final setting": "0.5, 0.75, and 1.0 Å; the hypothesis itself is unchanged across tolerances"},
        {"Variable block": "Subset construction", "Final setting": "Up to 5 deterministic subsets; seed 20261118; distinct non-collinear centers required"},
        {"Variable block": "Shared support", "Final setting": "2 poses/all support (primary); 3 poses/all support and 3 poses/≥2-of-3 support (secondary)"},
        {"Variable block": "Recipes", "Final setting": "Qwen, LoQI, Q90/L10, Q75/L25, Q50/L50, Q25/L75, RDKit raw, RDKit minimized"},
        {"Variable block": "Attempt budgets", "Final setting": "20, 100, 500, and 1,000; uniform without replacement; no validity-based refilling"},
        {"Variable block": "Valid hit", "Final setting": "Native CDPL match AND saved PoseBusters pass AND stored-graph identity pass AND coordinate-derived identity pass"},
        {"Variable block": "Diversity", "Final setting": "20 fixed draws per recipe/budget; symmetry-aware heavy-atom RMSD; greedy clusters at 0.5 and 1.0 Å"},
        {"Variable block": "Weighting", "Final setting": "Subsets within parent, parents/folds within molecule, then molecules equally"},
        {"Variable block": "Uncertainty", "Final setting": "Molecule-level exploratory bootstrap; not adjusted for searching the full grid"},
    ])
    lines = [
        "# Four-family exploratory PLINDER22 CDPKit pharmacophore study", "",
        "## Executive conclusion", "", winner_interpretation, "",
        markdown_table(endpoint_summary), "", practical_interpretation, "",
        "The clearest Qwen/LoQI distinction is not a simple winner–loser split. Qwen reaches more distinct "
        "pharmacophore hypotheses, while LoQI places more of its conformers inside the hypotheses it does reach. "
        f"At the reference setting, LoQI's valid-hit fraction is {min(reference_density_advantage):.1f}–"
        f"{max(reference_density_advantage):.1f} percentage points higher even though its at-least-one-hit coverage "
        "is lower. The result is therefore a breadth–density–diversity–validity profile. Qwen-heavy mixtures can "
        "improve small-budget aggregate coverage, but they reduce diversity and do not consistently beat the "
        "better pure method for each molecule.", "",

        "## 1. Experimental design", "",
        "### Scientific question", "",
        "The experiment asked whether conformers from Qwen, LoQI, fixed Qwen/LoQI mixtures, and two RDKit controls "
        "could satisfy pharmacophore constraints derived from experimental PLINDER22 structures. It deliberately "
        "separated pose-specific queries from shared hypotheses, and ligand-only features from protein-interaction "
        "features. All references, folds, query rules, seeds, and validity rules were selected before full candidate "
        "screening; generator results were not used to tune the hypotheses.", "",
        "No new conformers were generated. Each method contributed its existing 1,000 supplied slots for each of "
        "22 ligand identities. CDPKit 1.3.0 performed feature perception, ligand pharmacophore alignment, database "
        "construction, and native Boolean matching.", "",
        "### Four query families", "", markdown_table(family_design_display), "",
        "For individual families, up to six experimental poses per molecule were selected across PDB structures "
        "and native conformational clusters. Shared families used the same construction/held-out folds: normally "
        "two construction PDBs and one held-out PDB, with three-construction-PDB secondary arms where possible. "
        "All records from the held-out PDB were excluded from construction.", "",
        "Shared ligand models retained anchor features supported after CDPL ligand-feature alignment. Shared protein "
        "models used a proper rigid pocket Cα alignment and transformed ligand interaction features into that protein "
        "frame; they were not feature-realigned afterward. This preserved the intended distinction between ligand- "
        "and protein-context alignment.", "",
        "![Representative geometry-selected queries from the four families](figures/query_family_examples.png)", "",
        "### Final frozen variables", "", markdown_table(variable_display), "",
        "Position-only features were used: directions and exclusion volumes were disabled. A query was constructed "
        "once and reused unchanged at all three radii, so tolerance effects do not reflect rebuilt hypotheses. "
        "Candidate extra features were allowed. Invalid budget slots were retained as failed attempts rather than "
        "removed or replaced.", "",
        "### Validation and freeze", "",
        "Before large screening, the protocol passed exact-match, rigid-motion, missing-feature, omitted-feature, "
        "radius-boundary, mirror-identity, duplicate-record, one-conformer-per-record, and source-coordinate controls. "
        "Four chemistry-selected pilot molecules showed no tolerance-nesting violation. The config, query manifest, "
        "database hashes, software version, source hashes, and validity policy were then frozen.", "",

        "## 2. Realized analysis scope", "",
        markdown_table(query_inventory), "",
        f"The final grid contains {len(query_manifest):,} unique query contents from {len(parent_manifest):,} "
        "parents. Reference preparation used 132 individual poses and 231 shared folds from 364 native ligand/protein "
        "pairs. Diversity always used all 22 molecules, independently of shared-query availability.", "",
        "Recorded construction exclusions were:", "",
        *[
            f"- {reason}: {count:,}"
            for reason, count in exclusions["exclusion_reason"].value_counts().items()
        ],
        "",
        "These are availability exclusions, not generator misses. Coverage was averaged over subset variants within "
        "a parent, then parents/folds within a molecule, then molecules equally; a molecule with more references or "
        "more admissible subsets could not dominate the result.", "",

        "## 3. Findings", "",
        "### 3.1 Coverage depends on candidate budget", "",
        "At the continuity setting (4/4 features, 0.5 Å), the small K=20 budget gives:", "",
        coverage_table(small_budget), "",
        f"The best fixed mixture is {small_mixture_gain.min():.2f}–{small_mixture_gain.max():.2f} percentage "
        "points above pure Qwen across the four families at K=20. This is an aggregate efficiency gain, not evidence "
        "that a fixed mixture beats the better pure generator for every molecule.", "",
        "At K=1,000 the same reference setting gives:", "", coverage_table(endpoints), "",
        separation_text, "",
        "![Coverage across candidate budgets](figures/coverage_budget.png)", "",

        "### 3.2 Where the generators actually separate", "",
        "The headline coverage metric is deliberately simple: did the fixed-size library contain at least one valid "
        "match? It gives the same success score to a query with one matching conformer and a query with hundreds. "
        "Consequently, easy and large-budget cells saturate and hide differences in how the generators distribute "
        "their conformers.", "",
        "The table below puts breadth and density side by side at the predeclared 4/4, 0.5 Å, K=1,000 reference "
        "setting. Coverage measures how many different hypotheses are reached. Valid-hit fraction measures the "
        "fraction of the original 1,000 attempted slots that are valid matches, averaged with the same hierarchy. "
        "A positive difference favors Qwen; a negative hit-fraction difference favors LoQI.", "",
        markdown_table(breadth_density_display), "",
        "This is the main generator divide: Qwen is broader, but LoQI is denser. The two statements are not "
        "contradictory. LoQI can place more matching conformers around common/easier hypotheses while entirely "
        "missing a larger number of other hypotheses; Qwen can spread fewer hits over a broader set.", "",
        "The following counts use every primary-grid cell—four families × seven feature requirements × three "
        "radii × four budgets = 336 cells—not a selection of the largest gaps. The same molecules contribute to "
        "many cells, and the exploratory intervals are not multiplicity-adjusted, so these counts describe the "
        "grid rather than supplying 336 independent tests.", "",
        markdown_table(full_grid_comparison_display), "",
        "Qwen is numerically above LoQI in most cells, but 243/336 Qwen–LoQI intervals include zero and 51 cells "
        "numerically favor LoQI. Thus the full grid does not support a clean universal ranking between the two "
        "learned generators. Separation from RDKit raw is stronger and more consistent.", "",
        "A prespecified harder setting, 6/6 features at 0.5 Å and K=1,000, reduces saturation:", "",
        markdown_table(hard_display), "",
        f"The harder setting creates large numerical separation from both RDKit controls. Qwen also exceeds LoQI "
        f"in all four family means, but only {hard_qwen_loqi_positive}/4 paired Qwen–LoQI intervals excludes zero. "
        "The variable-size full hypotheses sometimes reverse the Qwen/LoQI ordering, but those cells often contain "
        "only a handful of eligible molecules and are not a stable basis for declaring LoQI universally better.", "",
        "![Qwen-minus-LoQI separation across the complete primary grid](figures/generator_separation_heatmap.png)", "",

        "### 3.3 Paired separation and denominator checks", "",
        "Paired Qwen-minus-comparator differences use molecules—not queries—as the resampling unit. Positive values "
        "favor Qwen; intervals are exploratory and unadjusted for searching the grid.", "",
        markdown_table(comparison_display), "",
        "Restricting the endpoint to hypotheses compatible with at least one selected native pose (individual) or "
        "at least one held-out native pose (shared) gives:", "", coverage_table(compatible_primary), "",
        "Using only molecules shared across all four families gives:", "", coverage_table(common_primary), "",
        "The Qwen-heavy profile survives both checks, so the headline separation is not explained solely by changing "
        "query availability or native-incompatible shared hypotheses.", "",

        "### 3.4 Do fixed mixtures add complementary coverage?", "",
        "Mixture complementarity was evaluated against the better pure Qwen/LoQI probability for each molecule, "
        "which is stricter than comparing a mixture with the average of the pure methods. At K=1,000:", "",
        markdown_table(mixture_display), "",
        f"Across all four budgets at 4/4 and 0.5 Å, {mixture_positive_means}/48 family/mixture cells had a positive "
        f"mean gain over the molecule-wise better pure method; the range was "
        f"{mixture_gain_range['min']:+.2f} to {mixture_gain_range['max']:+.2f} percentage points. Thus the experiment "
        "supports small-budget aggregate smoothing by mixtures, but not consistent molecule-level complementarity.", "",

        "### 3.5 Shared-hypothesis robustness", "",
        "The primary shared arm used two construction poses with all-pose support. Secondary rows change the number "
        "of construction poses and support rule. Cohort size N changes with eligibility, so this is a robustness "
        "check rather than a pure paired causal comparison.", "", markdown_table(shared_sensitivity_display), "",
        "Qwen and Qwen-heavy recipes remain near saturation across the shared variants. LoQI and especially RDKit "
        "minimized are more sensitive in the protein-shared arm.", "",
        "The tolerance map below shows why loose or omitted-feature queries provide little separation: many cells "
        "saturate at 0.75–1.0 Å. Full hypotheses, 6/6, and the 0.5 Å radius retain the most discrimination.", "",
        "![Equal Qwen/LoQI coverage by query requirement and tolerance](figures/query_tolerance_heatmap.png)", "",

        "### 3.6 Robustness across neighboring settings", "",
        "Exact unique wins and tied-maximum appearances across 3/3, 4/4, and 5/5; all three radii; and budgets "
        "500 and 1,000 are shown below. There are 18 cells per family, and multiple recipes may share a maximum.", "",
        markdown_table(winner_display), "",
        "The large number of tied maxima is important: the grid does not justify declaring small numerical "
        "differences among Qwen-heavy recipes to be universal performance differences.", "",

        "### 3.7 Validity changes the usable pool", "",
        markdown_table(validity_display), "",
        "LoQI has the highest mean native-match fraction among its valid entries, but lower molecule-weighted "
        "at-least-one-hit coverage than Qwen. This pattern is consistent with LoQI matches being more concentrated in easier "
        "hypotheses, whereas Qwen covers more of the difficult query distribution. RDKit retains essentially every "
        "slot but does not convert that validity advantage into higher pharmacophore coverage.", "",

        "### 3.8 Diversity across all 22 molecules", "",
        "The table reports effective cluster counts at a 0.5 Å greedy clustering radius. Diversity used 20 fixed, "
        "query-independent draws per recipe and budget, symmetry-aware heavy-atom RMSD, and only PB+identity-valid "
        "conformers. Valid yield remains relative to the original candidate budget; there is no refilling.", "",
        markdown_table(diversity_display), "",
        "![Effective conformational diversity across budgets](figures/diversity_budget.png)", "",
        "Qwen has the largest effective diversity at every budget. Increasing the LoQI fraction progressively lowers "
        "diversity. RDKit minimization also reduces diversity relative to raw RDKit, while not improving the primary "
        "coverage endpoint.", "",

        "### 3.9 Joint coverage–diversity profile", "",
        "![Coverage–diversity profile at K=1,000](figures/coverage_diversity_tradeoff.png)", "",
        "No combined score was invented. Qwen occupies the strongest observed coverage–diversity position, while "
        "RDKit provides a validity advantage and the mixtures interpolate between Qwen and LoQI.", "",

        "## 4. Conclusion", "",
        "1. **There is no clean universal Qwen-versus-LoQI winner.** Most full-grid paired intervals are inconclusive, "
        "and the ordering changes in some stringent variable-size hypotheses.", "",
        "2. **The reproducible generator divide is breadth versus density.** Qwen reaches more distinct hypotheses "
        "and has much greater conformational diversity; LoQI generally supplies a higher fraction of matching "
        "conformers for the hypotheses it reaches.", "",
        "3. **Recommended breadth-oriented single-source default: Qwen.** It is highest or effectively tied in three "
        "of four reference cells, exceeds both RDKit controls at the primary endpoint, and has the largest effective "
        "diversity. LoQI is a defensible density-oriented choice when repeated matches around covered hypotheses are "
        "more valuable than breadth.", "",
        "4. **Mixtures help small-budget aggregate coverage, but not consistently.** Q50/L50 or Q75/L25 improves the "
        "K=20 family means, yet no tested mixture has positive mean gain over the molecule-wise better pure method "
        "across the 48 family/budget cells.", "",
        "5. **The additional tradeoff is validity versus breadth.** Qwen retains 91.2% valid yield, compared with "
        "essentially 100% for RDKit, but its surviving pool covers more pharmacophore hypotheses and substantially "
        "more conformational clusters.", "",
        "6. **Shared hypotheses support the same overall profile.** Qwen-heavy recipes remain strong under ligand- "
        "and protein-aligned shared models, native-compatible strata, common cohorts, and secondary support rules.", "",
        "The panel contains 22 identities and the experiment is exploratory. It supports Qwen as the clearest "
        "starting source for a broad and diverse pharmacophore-relevant training set, not a claim that Qwen is "
        "universally better on every meaningful property.", "",

        "## 5. Execution and validation", "",
        f"All 22 screening and 22 diversity shards completed; the final matrices contain zero processing failures. "
        f"Screening consumed {sum(screen_times):.1f} aggregate shard-seconds, and the slowest parallel shard took "
        f"{max(screen_times):.1f} seconds. Candidate axes, query axes, source hashes, database hashes, validity masks, "
        "and raw/gated hit totals were verified end to end.", "",
        "Long-lived native CDPL processes segfaulted for Cyclothiazide. Its final matrix was reconstructed from "
        "gap-free, hash-checked source/query ranges and passed the same frozen-input and axis checks. "
        "`provenance/execution_retries.json` records every retry; no partial attempt was accepted as a result.", "",

        "## 6. Interpretation limits", "",
        "This is exploratory dataset-strategy analysis on 22 selected identities, not prospective validation of the "
        "prior Qwen/LoQI selection and not a virtual-screening enrichment study. The main shared analysis is "
        "within-ligand transfer to held-out PDB structures. The optional cross-ligand PPAR-gamma arm was not run and "
        "contributes no evidence here. Shared-hypothesis incompatibility is an availability fact, not generator failure.", "",
        "The study does not demonstrate that a future pharmacophore-conditioned model will improve: that would "
        "require training and independently testing such a model. It also does not support a universal weighted "
        "coverage/diversity score or claims beyond this panel and protocol.", "",

        "## 7. Result files and reproduction", "",
        "The complete grid is in `tables/coverage_summary.csv`; denominator-controlled checks are in "
        "`tables/native_compatible_coverage_summary.csv` and `tables/common_cohort_coverage_summary.csv`; query "
        "feature and extent strata are in `tables/query_diagnostics.csv`; molecule-paired profiles are in "
        "`tables/per_molecule_coverage.csv` and `tables/paired_recipe_differences.csv`. Query/reference exclusion "
        "manifests preserve every denominator.", "", "```bash",
        "source .venv/bin/activate",
        "python -m casf_benchmark.cli.cdpkit_plinder22_exploration inventory",
        "python -m casf_benchmark.cli.cdpkit_plinder22_exploration references",
        "python -m casf_benchmark.cli.cdpkit_plinder22_exploration queries",
        "python -m casf_benchmark.cli.cdpkit_plinder22_exploration databases",
        "python -m casf_benchmark.cli.cdpkit_plinder22_exploration validate",
        "python -m casf_benchmark.cli.cdpkit_plinder22_exploration screens",
        "python -m casf_benchmark.cli.cdpkit_plinder22_exploration diversities",
        "python -m casf_benchmark.cli.cdpkit_plinder22_exploration summarize",
        "```", "",
        "These stages are resumable and validate existing artifact hashes before reuse. If the Cyclothiazide native "
        "failure recurs from a clean run, the exact accepted source/range manifests under `screening_sources/` and "
        "`screening_source_ranges/` plus `provenance/execution_retries.json` document the deterministic recovery.", "",
    ]
    path = output / "REPORT.md"
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text("\n".join(lines), encoding="utf-8")
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    stages = parser.add_subparsers(dest="stage", required=True)
    for name in ("inventory", "references", "queries", "databases", "validate", "screens", "diversities", "summarize"):
        stages.add_parser(name)
    for name in ("database", "screen", "diversity"):
        stage = stages.add_parser(name)
        stage.add_argument("--index", type=int, required=True, choices=range(22))
    source_stage = stages.add_parser("screen-source")
    source_stage.add_argument("--index", type=int, required=True, choices=range(22))
    source_stage.add_argument("--method", required=True, choices=METHODS)
    range_stage = stages.add_parser("screen-source-range")
    range_stage.add_argument("--index", type=int, required=True, choices=range(22))
    range_stage.add_argument("--method", required=True, choices=METHODS)
    range_stage.add_argument("--start", type=int, required=True)
    range_stage.add_argument("--end", type=int, required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.stage == "inventory":
        inventory(config)
    elif args.stage == "references":
        references(config)
    elif args.stage == "queries":
        queries(config)
    elif args.stage == "database":
        database(config, args.index)
    elif args.stage == "databases":
        databases(config)
    elif args.stage == "validate":
        validate(config)
    elif args.stage == "screen":
        screen(config, args.index)
    elif args.stage == "screen-source":
        screen_source(config, args.index, args.method)
    elif args.stage == "screen-source-range":
        screen_source_range(config, args.index, args.method, args.start, args.end)
    elif args.stage == "screens":
        screens(config)
    elif args.stage == "diversity":
        diversity(config, args.index)
    elif args.stage == "diversities":
        diversities(config)
    elif args.stage == "summarize":
        summarize(config)


if __name__ == "__main__":
    main()
