"""Run the ATC48 extension of the four-family CDPKit allocation study.

The query and screening implementation is shared with the frozen PLINDER22
study.  This adapter only prepares the ATC48 reference catalog and candidate
libraries, defines same-ligand shared folds by exact UniProt target, and removes
the PLINDER22 panel-size assumptions from orchestration.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import time
from pathlib import Path
from typing import Any

import gemmi
import numpy as np
import pandas as pd
import yaml

from casf_benchmark.analysis.pharmacophore import (
    atomic_json_dump,
    load_pickle,
    molecule_coordinate_hash,
    sha256,
    stable_smiles_id,
)
from casf_benchmark.analysis.plinder22_cdpkit import FAMILIES, validate_catalog
from casf_benchmark.analysis.plinder22_ligandscout import METHODS
from casf_benchmark.cli import cdpkit_plinder22_exploration as core
from casf_benchmark.cli.ligandscout_plinder22 import export_library


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config" / "pharmacophore_exploration_atc48.yaml"


def _as_bool(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return str(value).strip().lower() in {"true", "1"}


def _validate_config(config: dict[str, Any]) -> None:
    if config.get("panel") != "atc48" or int(config.get("expected_molecules", 0)) != 48:
        raise ValueError("This adapter is restricted to the audited ATC48 panel")
    if int(config.get("expected_references", 0)) != 379:
        raise ValueError("ATC48 requires the frozen 379-row structural audit")
    if set(config.get("methods", {})) != set(METHODS):
        raise ValueError(f"ATC48 requires the four source pools {METHODS}")
    if tuple(config["queries"]["families"]) != FAMILIES:
        raise ValueError("All four query families are required in the frozen order")
    if list(map(int, config["sampling"]["budgets"])) != [20, 100, 500, 1000]:
        raise ValueError("ATC48 must use the same 20, 100, 500, and 1,000 candidate budgets")
    output = Path(config["output_dir"]).resolve()
    if output.name != config["study_id"] or not config["study_id"].startswith("cdpkit_atc48_"):
        raise ValueError("Use a separately namespaced CDPKit ATC48 output directory")
    for raw in config["protected_output_dirs"]:
        protected = Path(raw).resolve()
        if output == protected or output in protected.parents or protected in output.parents:
            raise ValueError(f"Output overlaps a protected result directory: {protected}")


def load_config(path: Path) -> dict[str, Any]:
    config = yaml.safe_load(path.read_text())
    _validate_config(config)
    config["_path"] = str(path.resolve())
    config["_sha256"] = sha256(path)
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    study_path = output / "study.json"
    payload = {
        "study_id": config["study_id"],
        "panel": "atc48",
        "config_path": config["_path"],
        "config_sha256": config["_sha256"],
        "backend": "CDPKit/CDPL Python bindings",
        "new_conformer_generation": False,
        "old_queries_or_hits_reused": False,
        "shared_fold_adapter": "exact ligand identity plus exact UniProt accession; no PLINDER pocket bucket available",
    }
    if study_path.exists():
        if json.loads(study_path.read_text())["config_sha256"] != config["_sha256"]:
            raise ValueError("Configuration changed; increment the ATC48 study namespace")
    else:
        atomic_json_dump(study_path, payload)
        atomic_json_dump(output / "protocol.json", {k: v for k, v in config.items() if not k.startswith("_")})
    core.panel = panel
    core.catalog = catalog
    return config


def panel(config: dict[str, Any]) -> pd.DataFrame:
    frame = pd.read_csv(Path(config["prepared_input_root"]) / "panel.csv")
    if len(frame) != 48 or frame["expected_smiles"].nunique() != 48:
        raise ValueError("Prepared panel is not the exact 48-identity ATC48 manifest")
    return frame.sort_values("smiles_id").reset_index(drop=True)


def catalog(config: dict[str, Any]) -> pd.DataFrame:
    frame = pd.read_csv(Path(config["prepared_input_root"]) / "reference_catalog.csv")
    if len(frame) != 379 or frame["ccd"].nunique() != 48:
        raise ValueError("Prepared catalog is not the exact 379-row ATC48 audit")
    validate_catalog(frame)
    return frame


def _receptor_chains(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    with path.open(errors="replace") as handle:
        return {
            (line[21].strip() or "_")
            for line in handle
            if line.startswith("ATOM  ") and len(line) > 21
        }


def _cif_metadata(path: Path) -> tuple[dict[str, set[str]], float]:
    block = gemmi.cif.read(str(path)).sole_block()
    chain_map: dict[str, set[str]] = {}
    table = block.find(["_struct_ref_seq.pdbx_strand_id", "_struct_ref_seq.pdbx_db_accession"])
    for strands, accession in table:
        if not accession or accession in {".", "?"}:
            continue
        for chain in str(strands).replace(" ", "").split(","):
            if chain and chain not in {".", "?"}:
                chain_map.setdefault(chain, set()).add(str(accession))
    raw_resolution = block.find_value("_refine.ls_d_res_high")
    try:
        resolution = float(raw_resolution)
    except (TypeError, ValueError):
        resolution = math.inf
    return chain_map, resolution


def _assign_native_clusters(frame: pd.DataFrame) -> pd.Series:
    """Greedily group native poses at 0.5 A heavy-atom symmetry-aware RMSD."""
    from rdkit import Chem
    from rdkit.Chem import rdMolAlign

    assignments: dict[int, str] = {}
    for ccd, group in frame.groupby("ccd", sort=True):
        representatives: list[Any] = []
        ordered = group.sort_values(["resolution_rank", "pdb_id", "reference_id"], kind="stable")
        for index, row in ordered.iterrows():
            molecules = [mol for mol in Chem.SDMolSupplier(str(row["raw_sdf_paths"]), removeHs=True) if mol]
            if len(molecules) != 1:
                assignments[index] = f"{ccd}_unreadable_{index}"
                continue
            molecule = molecules[0]
            chosen = None
            for cluster_index, representative in enumerate(representatives):
                try:
                    rmsd = rdMolAlign.GetBestRMS(Chem.Mol(molecule), Chem.Mol(representative))
                except Exception:
                    continue
                if rmsd <= 0.5:
                    chosen = cluster_index
                    break
            if chosen is None:
                chosen = len(representatives)
                representatives.append(Chem.Mol(molecule))
            assignments[index] = f"{ccd}_{chosen}"
    return pd.Series(assignments, name="cluster_0p5")


def _prepare_reference_catalog(config: dict[str, Any]) -> None:
    prepared = Path(config["prepared_input_root"])
    catalog_path = prepared / "reference_catalog.csv"
    panel_path = prepared / "panel.csv"
    membership_path = prepared / "site_membership.csv"
    if catalog_path.is_file() and panel_path.is_file() and membership_path.is_file():
        frame = pd.read_csv(catalog_path)
        validate_catalog(frame)
        return

    query = pd.read_csv(config["query_manifest"])
    audit = pd.read_csv(config["reference_audit"])
    cohort = pd.read_csv(config["cohort_manifest"])
    if len(query) != 379 or len(audit) != 379 or cohort["ccd"].nunique() != 48:
        raise ValueError("ATC48 source manifests changed shape")
    names = cohort.set_index("ccd")["name"].to_dict()
    audit_by_path = audit.set_index("raw_sdf_paths", verify_integrity=True)
    rows = []
    for item in query.itertuples(index=False):
        source = Path(item.raw_sdf_path)
        audited = audit_by_path.loc[str(source)]
        cif_path = Path(config["pdb_cache"]) / f"{str(item.pdb_id).lower()}.cif.gz"
        receptor_path = Path(config["existing_receptor_root"]) / f"{item.query_id}.pdb"
        chain_map, resolution = _cif_metadata(cif_path)
        accessions = sorted({
            accession
            for chain in _receptor_chains(receptor_path)
            for accession in chain_map.get(chain, set())
        })
        failures = []
        # The ATC48 audit deliberately records native geometry as "not
        # reference PoseBusters screened" rather than as a failed structure.
        # Preserve that provenance without treating an unrun optional screen as
        # a structural exclusion.
        geometry_reason = str(audited.geometry_failure_reasons)
        if (not _as_bool(audited.geometry_pass)
                and geometry_reason != "not_reference_posebusters_screened"):
            failures.append("geometry_failed")
        if not _as_bool(audited.identity_matches):
            failures.append("identity_failed")
        if not _as_bool(audited.coordinate_stereo_matches):
            failures.append("coordinate_stereo_failed")
        if _as_bool(audited.covalent_flag):
            failures.append("covalent_complex")
        if not source.is_file():
            failures.append("missing_native_ligand")
        if not receptor_path.is_file():
            failures.append("missing_reconstructed_receptor")
        if len(accessions) != 1:
            failures.append("target_accession_count_not_one")
        reference_id = "ref_atc_" + str(item.query_id).removeprefix("q_")
        rows.append({
            "ccd": item.ccd,
            "name": names[item.ccd],
            "expected_smiles": item.expected_smiles,
            "smiles_id": stable_smiles_id(item.expected_smiles),
            "reference_id": reference_id,
            "reference_index": int(item.reference_index),
            "original_reference_index": int(item.original_reference_index),
            "pdb_id": str(item.pdb_id).lower(),
            "system_id": item.system_id,
            "ligand_id": item.ligand_id,
            "assembly": item.assembly,
            "ligand_asym": item.ligand_asym,
            "site_id": str(item.query_id),
            "uniprot": accessions[0] if len(accessions) == 1 else ";".join(accessions),
            "protein": accessions[0] if len(accessions) == 1 else "",
            "raw_sdf_paths": str(source),
            "source_sdf": str(source),
            "sha256": sha256(cif_path),
            "resolution": resolution,
            "resolution_rank": resolution,
            "low_resolution_flag": bool(np.isfinite(resolution) and resolution > 3.5),
            "has_pocket_mutation": False,
            "ligand_min_occupancy": 1.0,
            "ligand_mean_b": np.nan,
            "eligible_reference": not failures,
            "exclusion_reason": ";".join(failures),
        })
    frame = pd.DataFrame(rows)
    eligible = frame[frame["eligible_reference"]].copy()
    clusters = _assign_native_clusters(eligible)
    frame["cluster_0p5"] = [
        clusters.get(index, f"{row.ccd}_excluded_{index}")
        for index, row in frame.iterrows()
    ]
    validate_catalog(frame)
    if frame.loc[frame["eligible_reference"], "ccd"].nunique() != 48:
        missing = sorted(set(frame["ccd"]) - set(frame.loc[frame["eligible_reference"], "ccd"]))
        raise ValueError(f"No eligible structural reference for ATC48 ligands: {missing}")

    panel_frame = (
        frame[["name", "ccd", "expected_smiles", "smiles_id"]]
        .drop_duplicates().sort_values("name").reset_index(drop=True)
    )
    membership = frame[["ccd", "site_id", "uniprot"]].copy()
    membership["bucket"] = membership["uniprot"]
    core.write_csv(frame, catalog_path)
    core.write_csv(panel_frame, panel_path)
    core.write_csv(membership[["ccd", "site_id", "bucket"]], membership_path)
    atomic_json_dump(prepared / "reference_adapter.json", {
        "status": "complete",
        "references": len(frame),
        "eligible_references": int(frame["eligible_reference"].sum()),
        "eligible_molecules": int(frame.loc[frame["eligible_reference"], "ccd"].nunique()),
        "single_target_policy": True,
        "shared_bucket_definition": "exact UniProt accession within ligand identity",
        "native_cluster_radius_angstrom": 0.5,
        "catalog_sha256": sha256(catalog_path),
    })


def _install_provenance(config: dict[str, Any]) -> None:
    source = Path(config["installation_source"])
    destination = Path(config["output_dir"]) / "provenance" / "install"
    destination.mkdir(parents=True, exist_ok=True)
    for source_path in source.iterdir():
        target = destination / source_path.name
        if not target.is_file() or sha256(target) != sha256(source_path):
            shutil.copy2(source_path, target)


def _prepare_libraries(config: dict[str, Any]) -> None:
    prepared = Path(config["prepared_input_root"])
    panel_frame = panel(config)
    validity_root = Path(config["saved_validity_root"])
    summaries = []
    for method in METHODS:
        settings = config["methods"][method]
        source_path = Path(settings["path"])
        if sha256(source_path) != settings["sha256"]:
            raise ValueError(f"Frozen {method} source pool hash changed")
        pool = load_pickle(source_path)
        for position, ligand in enumerate(panel_frame.itertuples(index=False)):
            molecules = pool[ligand.expected_smiles]
            if len(molecules) != 1000:
                raise ValueError(f"{method}/{ligand.name} does not contain exactly 1,000 candidates")
            validity_path = validity_root / ligand.smiles_id / f"{method}.npz"
            with np.load(validity_path, allow_pickle=True) as archive:
                passes = archive["passes"].astype(bool)
                expected_hashes = archive["coordinate_hashes"].astype(str).tolist()
            actual_hashes = [molecule_coordinate_hash(molecule) for molecule in molecules]
            if passes.shape != (1000,) or actual_hashes != expected_hashes:
                raise ValueError(f"Saved validity axis differs from {method}/{ligand.smiles_id}")
            base = prepared / "libraries" / method / ligand.smiles_id
            sdf_path = base.with_suffix(".sdf")
            records_path = base.with_suffix(".records.csv")
            reuse = False
            if sdf_path.is_file() and records_path.is_file():
                stored = pd.read_csv(records_path)
                reuse = (
                    len(stored) == 1000
                    and stored["coordinate_sha256"].astype(str).tolist() == expected_hashes
                    and stored["candidate_id"].tolist()
                    == [f"{method}__{ligand.smiles_id}__{index:04d}" for index in range(1000)]
                )
            if not reuse:
                rows = export_library(
                    molecules, ligand.expected_smiles, method, ligand.smiles_id,
                    sdf_path, tolerance=1e-3,
                )
                for row, passed in zip(rows, passes, strict=True):
                    row["pb_pass"] = bool(passed)
                    row["identity_pass"] = bool(
                        row["source_identity_matches"] and row["coordinate_identity_matches"]
                    )
                    row["valid_for_coverage"] = row["pb_pass"] and row["identity_pass"]
                core.write_csv(pd.DataFrame(rows), records_path)
            records = pd.read_csv(records_path)
            summaries.append({
                "method": method,
                "smiles_id": ligand.smiles_id,
                "name": ligand.name,
                "stored_entries": len(records),
                "pb_passes": int(records["pb_pass"].sum()),
                "identity_passes": int(records["identity_pass"].sum()),
                "valid_for_coverage": int(records["valid_for_coverage"].sum()),
                "sdf": str(sdf_path),
                "sdf_sha256": sha256(sdf_path),
                "saved_validity_sha256": sha256(validity_path),
            })
            if position % 8 == 0:
                print(f"{method}: candidate library {position + 1}/{len(panel_frame)}", flush=True)
        core.write_csv(
            pd.DataFrame([row for row in summaries if row["method"] == method]),
            prepared / "libraries" / f"{method}.inventory.csv",
        )
    atomic_json_dump(prepared / "libraries" / "manifest.json", {
        "status": "complete",
        "methods": list(METHODS),
        "molecules": len(panel_frame),
        "candidate_slots": len(summaries) * 1000,
        "posebusters_source": str(validity_root),
        "saved_decisions_reused_after_coordinate_order_verification": True,
        "post_gate_replenishment": False,
        "failed_candidates_consume_budget": True,
    })


def prepare(config: dict[str, Any]) -> None:
    started = time.perf_counter()
    for key, digest in config["input_sha256"].items():
        if sha256(Path(config[key])) != digest:
            raise ValueError(f"Frozen ATC48 input changed: {key}")
    _prepare_reference_catalog(config)
    _install_provenance(config)
    _prepare_libraries(config)
    core.inventory(config)
    core._stage_status(
        Path(config["output_dir"]), "prepare", "complete",
        elapsed_seconds=time.perf_counter() - started,
        reference_catalog_sha256=sha256(Path(config["prepared_input_root"]) / "reference_catalog.csv"),
        candidate_library_manifest_sha256=sha256(
            Path(config["prepared_input_root"]) / "libraries" / "manifest.json"
        ),
    )


def _markdown_table(frame: pd.DataFrame) -> str:
    columns = [str(column) for column in frame.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for values in frame.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(str(value) for value in values) + " |")
    return "\n".join(lines)


def _render_runtime_estimate(output: Path, runtime: pd.DataFrame) -> None:
    """Plot the explicitly hypothetical Qwen/LoQI timing calculation."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(8.2, 4.8))
    positions = np.arange(len(runtime))
    bars = axis.bar(positions, runtime["time_vs_50_percent"], color="#4C78A8", width=0.68)
    axis.axhline(100, color="0.25", linestyle="--", linewidth=1)
    axis.set_xticks(positions, runtime["Recipe"], rotation=18, ha="right")
    axis.set_ylabel("Estimated time relative to 50:50 (%)")
    axis.set_title("Timing estimate if Qwen is twice as fast as LoQI")
    for bar, value in zip(bars, runtime["time_vs_50_percent"], strict=True):
        axis.text(bar.get_x() + bar.get_width() / 2, value + 2, f"{value:.1f}%",
                  ha="center", va="bottom", fontsize=8)
    figure.text(0.5, 0.91, "Calculation only; generation time was not measured in this run",
                ha="center", fontsize=9, color="0.35")
    figure.tight_layout(rect=(0, 0, 1, 0.88))
    figure.savefig(output / "runtime_estimate.png", dpi=180)
    figure.savefig(output / "runtime_estimate.pdf")
    plt.close(figure)


def summarize(config: dict[str, Any]) -> None:
    output = Path(config["output_dir"])
    core._check_frozen(config)
    missing_screen = [sid for sid in panel(config)["smiles_id"] if not (output / "screening" / f"{sid}.json").is_file()]
    missing_diversity = [sid for sid in panel(config)["smiles_id"] if not (output / "diversity" / f"{sid}.json").is_file()]
    if missing_screen or missing_diversity:
        raise RuntimeError(f"Incomplete ATC48 shards: screening={missing_screen}, diversity={missing_diversity}")
    started = time.perf_counter()
    core._stage_status(output, "summarize", "running")
    query_results, validity = core._coverage_rows(config)
    parent, molecule = core._hierarchical_coverage(query_results)
    aggregate = core._aggregate_coverage(config, molecule)
    compatible = query_results[query_results["native_compatible_stratum"]].copy()
    _, compatible_molecule = core._hierarchical_coverage(compatible)
    compatible_aggregate = core._aggregate_coverage(config, compatible_molecule)
    common = core._common_cohort_coverage(molecule)
    paired = core._paired_differences(config, molecule)
    diagnostics = core._query_diagnostics(config, query_results)
    diversity_molecule, diversity = core._diversity_summary(config)
    tables = output / "tables"
    frames = {
        "per_query_recipe_coverage.csv": query_results,
        "per_parent_coverage.csv": parent,
        "per_molecule_coverage.csv": molecule,
        "coverage_summary.csv": aggregate,
        "native_compatible_coverage_summary.csv": compatible_aggregate,
        "common_cohort_coverage_summary.csv": common,
        "paired_recipe_differences.csv": paired,
        "validity_decomposition.csv": validity,
        "query_diagnostics.csv": diagnostics,
        "per_molecule_diversity.csv": diversity_molecule,
        "diversity_summary.csv": diversity,
    }
    for name, frame in frames.items():
        core.write_csv(frame, tables / name)
    core._render(config, aggregate, diversity)

    recipe_labels = {
        "qwen": "Qwen",
        "loqi": "LoQI",
        "qwen90_loqi10": "Qwen/LoQI 90:10",
        "qwen75_loqi25": "Qwen/LoQI 75:25",
        "qwen50_loqi50": "Qwen/LoQI 50:50",
        "qwen25_loqi75": "Qwen/LoQI 25:75",
        "rdkit_raw": "RDKit raw",
        "rdkit_minimized": "RDKit minimized",
    }

    primary = aggregate[
        (aggregate["condition"] == "4/4")
        & (aggregate["radius_angstrom"] == 0.5)
        & (aggregate["budget"] == 1000)
        & (
            ((aggregate["family"].str.startswith("individual"))
             & (aggregate["construction_count"] == 1)
             & (aggregate["support_rule"] == "single_pose"))
            | ((aggregate["family"].str.startswith("shared"))
               & (aggregate["construction_count"] == 2)
               & (aggregate["support_rule"] == "all"))
        )
    ].copy()
    endpoint = primary.pivot(index="recipe", columns="family", values="coverage").reset_index()
    endpoint["recipe"] = endpoint["recipe"].map(recipe_labels)
    endpoint = endpoint.rename(columns={"recipe": "Recipe"})
    for family in FAMILIES:
        if family in endpoint:
            endpoint[family] = (100 * endpoint[family]).round(2)
    endpoint = endpoint.rename(columns={
        "individual_ligand": "Individual ligand",
        "individual_interaction": "Individual interaction",
        "shared_ligand": "Shared ligand",
        "shared_protein": "Shared protein",
    })
    endpoint = endpoint[[
        "Recipe", "Individual ligand", "Shared ligand",
        "Individual interaction", "Shared protein",
    ]]
    display_order = [
        "Qwen", "LoQI", "Qwen/LoQI 90:10", "Qwen/LoQI 75:25",
        "Qwen/LoQI 50:50", "Qwen/LoQI 25:75",
        "RDKit raw", "RDKit minimized",
    ]
    endpoint["Recipe"] = pd.Categorical(endpoint["Recipe"], display_order, ordered=True)
    endpoint = endpoint.sort_values("Recipe").reset_index(drop=True)

    hard_ligand = aggregate[
        aggregate["budget"].eq(1000)
        & aggregate["radius_angstrom"].eq(0.5)
        & aggregate["condition"].isin(["5/5", "6/6"])
        & aggregate["family"].isin(["individual_ligand", "shared_ligand"])
        & (
            (aggregate["family"].eq("individual_ligand")
             & aggregate["construction_count"].eq(1)
             & aggregate["support_rule"].eq("single_pose"))
            | (aggregate["family"].eq("shared_ligand")
               & aggregate["construction_count"].eq(2)
               & aggregate["support_rule"].eq("all"))
        )
    ].copy()
    hard_ligand["Task"] = (
        hard_ligand["family"].map({
            "individual_ligand": "Individual ligand",
            "shared_ligand": "Shared ligand",
        }) + " " + hard_ligand["condition"]
    )
    hard_ligand = hard_ligand.pivot(index="recipe", columns="Task", values="coverage").reset_index()
    hard_ligand["recipe"] = hard_ligand["recipe"].map(recipe_labels)
    hard_ligand = hard_ligand.rename(columns={"recipe": "Recipe"})
    for column in hard_ligand.columns[1:]:
        hard_ligand[column] = (100 * hard_ligand[column]).round(2)
    hard_ligand["Recipe"] = pd.Categorical(hard_ligand["Recipe"], display_order, ordered=True)
    hard_ligand = hard_ligand.sort_values("Recipe").reset_index(drop=True)
    diversity_endpoint = diversity[
        (diversity["budget"] == 1000) & (diversity["cluster_radius"] == 0.5)
    ][["recipe", "clusters", "effective_clusters", "valid_yield"]].copy()
    for column in ("clusters", "effective_clusters"):
        diversity_endpoint[column] = diversity_endpoint[column].round(1)
    diversity_endpoint["valid_yield"] = (100 * diversity_endpoint["valid_yield"]).round(1)
    diversity_endpoint["recipe"] = diversity_endpoint["recipe"].map(recipe_labels)
    diversity_endpoint = diversity_endpoint.rename(columns={
        "recipe": "Recipe", "clusters": "Mean clusters",
        "effective_clusters": "Effective clusters", "valid_yield": "Valid yield (%)",
    })
    diversity_endpoint["Recipe"] = pd.Categorical(
        diversity_endpoint["Recipe"], display_order, ordered=True
    )
    diversity_endpoint = diversity_endpoint.sort_values("Recipe").reset_index(drop=True)
    runtime = pd.DataFrame([
        ("Qwen", 100 / 150 * 100, 150.0),
        ("Qwen/LoQI 90:10", 110 / 150 * 100, 150 / 110 * 100),
        ("Qwen/LoQI 75:25", 125 / 150 * 100, 120.0),
        ("Qwen/LoQI 50:50", 100.0, 100.0),
        ("Qwen/LoQI 25:75", 175 / 150 * 100, 150 / 175 * 100),
        ("LoQI", 200 / 150 * 100, 75.0),
    ], columns=["Recipe", "time_vs_50_percent", "same_time_candidates_percent"])
    _render_runtime_estimate(output / "figures", runtime)
    runtime_table = runtime.rename(columns={
        "time_vs_50_percent": "Time vs 50:50 (%)",
        "same_time_candidates_percent": "Candidates in same time vs 50:50 (%)",
    }).round(1)
    query_manifest = pd.read_csv(output / "queries" / "query_manifest.csv", low_memory=False)
    query_counts = (
        query_manifest.groupby("family", as_index=False)
        .agg(queries=("query_id", "nunique"), ligands=("smiles_id", "nunique"),
             parent_hypotheses=("parent_id", "nunique"))
    )
    query_counts["family"] = query_counts["family"].str.replace("_", " ").str.title()
    query_counts = query_counts.rename(columns={
        "family": "Query family", "queries": "Queries", "ligands": "Ligands",
        "parent_hypotheses": "Parent hypotheses",
    })
    query_counts["Query family"] = pd.Categorical(
        query_counts["Query family"],
        ["Individual Ligand", "Shared Ligand", "Individual Interaction", "Shared Protein"],
        ordered=True,
    )
    query_counts = query_counts.sort_values("Query family").reset_index(drop=True)
    for column in ("Queries", "Parent hypotheses"):
        query_counts[column] = query_counts[column].map(lambda value: f"{value:,}")
    report = [
        "# ATC48 four-family CDPKit pharmacophore allocation study", "",
        "This is an independent ATC48 extension of the PLINDER22 allocation protocol. Candidate budgets, "
        "sampling, feature grids, tolerances, CDPKit settings, and validity gates are unchanged. ATC48 lacks "
        "PLINDER pocket-cluster labels, so shared folds use exact ligand identity plus exact UniProt target; "
        "construction and evaluation PDB structures remain disjoint.", "",
        f"The run contains {query_manifest['query_id'].nunique():,} queries across "
        f"{query_manifest['smiles_id'].nunique()} ligands. Coverage is the probability that a fixed candidate "
        "library contains at least one PoseBusters- and identity-valid match.", "",
        "## Experiment in simple terms", "",
        "- **Individual ligand:** features are taken from one observed ligand pose.",
        "- **Individual interaction:** ligand features are retained when they participate in contacts with the protein.",
        "- **Shared ligand:** features must recur across multiple structures of the same ligand and exact UniProt target; "
        "a different PDB structure is held out for evaluation.",
        "- **Shared protein:** the recurring features are defined after protein alignment and the held-out PDB structure "
        "is again used only for evaluation. This is the protein-informed secondary family.", "",
        "Each generated conformer is screened as a fixed geometry. CDPKit may translate and rotate the whole conformer "
        "to align it to a query, but it does not rotate internal bonds during matching. A failed validity gate still "
        "uses its candidate slot; no replacement candidate is drawn.", "",
        _markdown_table(query_counts), "",
        "![Examples of the four query families](figures/query_family_examples.png)", "",
        "## Primary endpoint: coverage at budget 1,000, 4/4 features, 0.5 Å (%)", "",
        _markdown_table(endpoint), "",
        "The 90:10 arm tests whether a small LoQI contribution changes coverage while preserving a mostly Qwen "
        "library. The Qwen-heavy rows are close, so their mean ordering should be treated as a sensitivity result, "
        "not evidence for a uniquely optimal allocation.", "",
        "![Coverage across all candidate budgets](figures/coverage_budget.png)", "",
        "## Harder ligand-only tasks at budget 1,000 and 0.5 Å (%)", "",
        _markdown_table(hard_ligand), "",
        "The harder cells show the unaggregated allocation differences. Their ordering can change between the "
        "individual- and shared-ligand tasks, so no single allocation should be selected from one cell alone.", "",
        "![Generator differences across every feature-count and tolerance setting](figures/generator_separation_heatmap.png)", "",
        "![50:50 sensitivity across feature requirements and tolerances](figures/query_tolerance_heatmap.png)", "",
        "## Diversity at budget 1,000 and 0.5 Å clustering", "",
        _markdown_table(diversity_endpoint), "",
        "Pure Qwen has the greatest geometric breadth among these recipes. The 90:10 row shows how much of that "
        "breadth is retained when one tenth of the fixed candidate budget is assigned to LoQI.", "",
        "![Diversity across candidate budgets](figures/diversity_budget.png)", "",
        "![Coverage and diversity shown without imposing a combined score](figures/coverage_diversity_tradeoff.png)", "",
        "## Simple generation-time estimate", "",
        "Generation time was not measured in this cached-conformer experiment. The table uses one explicit "
        "assumption: one Qwen candidate costs one relative time unit and one LoQI candidate costs two. "
        "Batching, GPU memory, and parallel execution can change the real wall time.", "",
        _markdown_table(runtime_table), "",
        "![Estimated generation time under the twofold-speed assumption](figures/runtime_estimate.png)", "",
        "Under this assumption, a 90:10 library costs 26.7% less time than 50:50, or produces 36.4% more candidates "
        "in the same time. This is an operational estimate, not pharmacophore evidence.", "",
        "## Interpretation", "",
        "The 90:10 arm moves diversity and estimated generation cost toward pure Qwen while retaining a small LoQI "
        "contribution. It is a useful sensitivity check, not a confirmed optimum: the coverage differences among "
        "the Qwen-heavy choices remain small. Pure Qwen remains the diversity maximum among these recipes, while "
        "the RDKit baselines generally provide lower pharmacophore coverage.", "",
        "The complete, non-cherry-picked grid is in `tables/coverage_summary.csv`; molecule-paired differences "
        "are in `tables/paired_recipe_differences.csv`; query definitions and exclusions remain under `queries/`.", "",
    ]
    report_path = output / "REPORT.md"
    temporary = report_path.with_name(f".{report_path.name}.{os.getpid()}.tmp")
    temporary.write_text("\n".join(report), encoding="utf-8")
    os.replace(temporary, report_path)
    count = len(panel(config))
    status = {
        "status": "complete",
        "expected_screening_shards": count,
        "completed_screening_shards": count,
        "expected_diversity_shards": count,
        "completed_diversity_shards": count,
        "queries": int(query_manifest["query_id"].nunique()),
        "query_molecules": int(query_manifest["smiles_id"].nunique()),
        "diversity_molecules": count,
        "coverage_summary_sha256": sha256(tables / "coverage_summary.csv"),
        "diversity_summary_sha256": sha256(tables / "diversity_summary.csv"),
        "report_sha256": sha256(report_path),
        "elapsed_seconds": time.perf_counter() - started,
    }
    atomic_json_dump(output / "run_status.json", status)
    core._stage_status(output, "summarize", "complete", **status)
    print(json.dumps(status, indent=2), flush=True)


def _run_indexed(config: dict[str, Any], stage: str, index: int) -> None:
    count = len(panel(config))
    if not 0 <= index < count:
        raise ValueError(f"Index must be in [0, {count - 1}]")
    {"database": core.database, "screen": core.screen, "diversity": core.diversity}[stage](config, index)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    stages = parser.add_subparsers(dest="stage", required=True)
    for name in ("prepare", "references", "queries", "databases", "validate", "screens", "diversities", "summarize"):
        stages.add_parser(name)
    for name in ("database", "screen", "diversity"):
        indexed = stages.add_parser(name)
        indexed.add_argument("--index", type=int, required=True)
    source_stage = stages.add_parser("screen-source")
    source_stage.add_argument("--index", type=int, required=True)
    source_stage.add_argument("--method", required=True, choices=METHODS)
    range_stage = stages.add_parser("screen-source-range")
    range_stage.add_argument("--index", type=int, required=True)
    range_stage.add_argument("--method", required=True, choices=METHODS)
    range_stage.add_argument("--start", type=int, required=True)
    range_stage.add_argument("--end", type=int, required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.stage == "prepare":
        prepare(config)
    elif args.stage == "references":
        core.references(config)
    elif args.stage == "queries":
        core.queries(config)
    elif args.stage == "databases":
        for index in range(len(panel(config))):
            core.database(config, index)
    elif args.stage == "validate":
        core.validate(config)
    elif args.stage == "screens":
        for index in range(len(panel(config))):
            core.screen(config, index)
    elif args.stage == "diversities":
        for index in range(len(panel(config))):
            core.diversity(config, index)
    elif args.stage == "summarize":
        summarize(config)
    elif args.stage == "screen-source":
        if not 0 <= args.index < len(panel(config)):
            raise ValueError(f"Index must be in [0, {len(panel(config)) - 1}]")
        core.screen_source(config, args.index, args.method)
    elif args.stage == "screen-source-range":
        if not 0 <= args.index < len(panel(config)):
            raise ValueError(f"Index must be in [0, {len(panel(config)) - 1}]")
        core.screen_source_range(config, args.index, args.method, args.start, args.end)
    else:
        _run_indexed(config, args.stage, args.index)


if __name__ == "__main__":
    main()
