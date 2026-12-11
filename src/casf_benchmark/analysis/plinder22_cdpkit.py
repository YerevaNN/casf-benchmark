"""Core logic for the frozen CDPKit PLINDER22 pharmacophore exploration.

CDPL performs feature perception, pharmacophore alignment, interaction analysis,
and the operational database search.  This module supplies deterministic cohort
selection, provenance-preserving serialization, shared-feature support, and
fixed-budget query construction around those native operations.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

from casf_benchmark.analysis.dataset_recipes import stable_seed
from casf_benchmark.analysis.pharmacophore import proper_kabsch, stable_smiles_id
from casf_benchmark.analysis.plinder22_ligandscout import METHODS, PANEL_CCDS, content_id


FAMILIES = (
    "individual_ligand",
    "individual_interaction",
    "shared_ligand",
    "shared_protein",
)
FEATURE_TYPE_NAMES = {
    0: "UNKNOWN",
    1: "HYDROPHOBIC",
    2: "AROMATIC",
    3: "NEGATIVE_IONIZABLE",
    4: "POSITIVE_IONIZABLE",
    5: "H_BOND_DONOR",
    6: "H_BOND_ACCEPTOR",
    7: "HALOGEN_BOND_DONOR",
    8: "HALOGEN_BOND_ACCEPTOR",
    9: "EXCLUSION_VOLUME",
}


def validate_config(config: dict[str, Any]) -> None:
    if config.get("panel") != "plinder22" or int(config.get("expected_molecules", 0)) != 22:
        raise ValueError("This experiment is restricted to the exact PLINDER22 panel")
    if int(config.get("expected_references", 0)) != 1067:
        raise ValueError("The frozen experiment requires the 1,067-reference audit")
    if set(config.get("methods", {})) != set(METHODS):
        raise ValueError(f"Only the four frozen source pools are allowed: {METHODS}")
    if tuple(config["queries"]["families"]) != FAMILIES:
        raise ValueError("All four main query families are required in their frozen order")
    expected_requirements = {(3, 3), (4, 4), (5, 5), (6, 6), (4, 5), (5, 6)}
    requirements = {tuple(map(int, item)) for item in config["queries"]["requirements"]}
    if requirements != expected_requirements:
        raise ValueError("The complete 3/3, 4/4, 5/5, 6/6, 4/5, and 5/6 grid is required")
    if list(map(float, config["queries"]["radii_angstrom"])) != [0.5, 0.75, 1.0]:
        raise ValueError("The frozen candidate matching radii are 0.5, 0.75, and 1.0 A")
    if list(map(int, config["sampling"]["budgets"])) != [20, 100, 500, 1000]:
        raise ValueError("The frozen fixed-attempt budgets are 20, 100, 500, and 1,000")
    if any(int(value) % 4 for value in config["sampling"]["budgets"]):
        raise ValueError("Every budget must permit exact 25% mixture allocations")
    backend = config["backend"]
    if (not backend["position_only"] or backend["exclusion_volumes"]
            or backend["hit_report_mode"] != "FIRST_MATCHING_CONF"
            or backend["multi_conformer_import"]):
        raise ValueError("CDPKit must use position-only, no exclusion volumes, first-match, record-wise import")
    output = Path(config["output_dir"]).resolve()
    if output.name != config["study_id"] or not config["study_id"].startswith("cdpkit_plinder22_"):
        raise ValueError("Use a new CDPKit-specific study ID and output directory")
    for raw in config["protected_output_dirs"]:
        protected = Path(raw).resolve()
        if output == protected or output in protected.parents or protected in output.parents:
            raise ValueError(f"Output overlaps protected input/result directory: {protected}")


def validate_catalog(catalog: pd.DataFrame) -> None:
    required = {
        "ccd", "expected_smiles", "reference_id", "eligible_reference", "pdb_id",
        "cluster_0p5", "raw_sdf_paths", "uniprot",
    }
    missing = required - set(catalog)
    if missing:
        raise ValueError(f"Reference catalog is missing required columns: {sorted(missing)}")
    if catalog.empty or catalog["reference_id"].duplicated().any():
        raise ValueError("Reference catalog identities or stable reference IDs are invalid")
    if catalog.groupby("ccd")["expected_smiles"].nunique().max() != 1:
        raise ValueError("A CCD maps to more than one expected identity")
    if catalog.groupby("expected_smiles")["ccd"].nunique().max() != 1:
        raise ValueError("Distinct CCDs do not map to distinct ligand identities")
    # Preserve the original frozen-panel guard when the catalog is PLINDER22,
    # while allowing the same query machinery to operate on an independently
    # namespaced panel adapter such as ATC48.
    if set(catalog["ccd"]) == PANEL_CCDS:
        if len(catalog) != 1067 or catalog["expected_smiles"].nunique() != 22:
            raise ValueError("Reference catalog is not the frozen 1,067-row PLINDER22 audit")


def _quality_order(frame: pd.DataFrame) -> pd.DataFrame:
    ordered = frame.copy()
    ordered["_low_resolution"] = ordered["low_resolution_flag"].map(_as_bool)
    ordered["_pocket_mutation"] = ordered["has_pocket_mutation"].map(_as_bool)
    ordered["_resolution"] = pd.to_numeric(ordered["resolution"], errors="coerce").fillna(np.inf)
    ordered["_occupancy"] = -pd.to_numeric(ordered["ligand_min_occupancy"], errors="coerce").fillna(-np.inf)
    ordered["_b"] = pd.to_numeric(ordered["ligand_mean_b"], errors="coerce").fillna(np.inf)
    return ordered.sort_values(
        ["_low_resolution", "_pocket_mutation", "_resolution", "_occupancy", "_b", "pdb_id", "reference_id"],
        kind="stable",
    )


def _as_bool(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return str(value).strip().lower() in {"true", "1"}


def select_individual_references(catalog: pd.DataFrame, maximum: int) -> pd.DataFrame:
    """Select quality-ranked poses while spreading first over clusters and PDBs."""
    validate_catalog(catalog)
    rows: list[pd.Series] = []
    for _, group in catalog[catalog["eligible_reference"].map(_as_bool)].groupby("ccd", sort=True):
        ordered = _quality_order(group)
        selected: list[int] = []
        seen_clusters: set[Any] = set()
        seen_pdbs: set[str] = set()
        # First pass: independent conformational clusters and PDB structures.
        for index, row in ordered.iterrows():
            if row["cluster_0p5"] in seen_clusters or row["pdb_id"] in seen_pdbs:
                continue
            selected.append(index)
            seen_clusters.add(row["cluster_0p5"])
            seen_pdbs.add(row["pdb_id"])
            if len(selected) == maximum:
                break
        # Second pass: additional independent PDBs, even within an existing cluster.
        if len(selected) < maximum:
            for index, row in ordered.iterrows():
                if index in selected or row["pdb_id"] in seen_pdbs:
                    continue
                selected.append(index)
                seen_pdbs.add(row["pdb_id"])
                if len(selected) == maximum:
                    break
        for rank, index in enumerate(selected):
            row = catalog.loc[index].copy()
            row["individual_selection_rank"] = rank
            row["individual_selection_policy"] = "quality_ranked_cluster_then_pdb_spread"
            rows.append(row)
    result = pd.DataFrame(rows).reset_index(drop=True)
    if (result["ccd"].nunique() != catalog["ccd"].nunique()
            or result.duplicated(["ccd", "pdb_id"]).any()):
        raise ValueError("Individual-pose selection lost a molecule or repeated a PDB")
    return result


def build_shared_folds(
    catalog: pd.DataFrame,
    membership: pd.DataFrame,
    *,
    maximum_folds: int,
    construction_counts: Sequence[int],
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """Build same-ligand, same-pocket, exact-target PDB-held-out folds."""
    validate_catalog(catalog)
    site = membership[["ccd", "site_id", "bucket"]].copy()
    if site.duplicated(["ccd", "site_id"]).any():
        raise ValueError("Pocket membership is ambiguous")
    eligible = catalog[catalog["eligible_reference"].map(_as_bool)].merge(
        site, on=["ccd", "site_id"], how="left", validate="one_to_one"
    )
    if eligible["bucket"].isna().any():
        raise ValueError("An eligible reference lacks audited pocket membership")
    folds: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    keys = ["ccd", "bucket", "uniprot"]
    for key, group in eligible.groupby(keys, sort=True, dropna=False):
        ccd, bucket, uniprot = key
        reason = ""
        if not isinstance(uniprot, str) or not uniprot.strip():
            reason = "missing_target_accession"
        elif ";" in uniprot:
            reason = "multiple_target_accessions"
        representatives = (
            _quality_order(group).drop_duplicates("pdb_id", keep="first").reset_index(drop=True)
        )
        if not reason and representatives["pdb_id"].nunique() < 3:
            reason = "fewer_than_three_independent_pdbs"
        audit_rows.append({
            "ccd": ccd,
            "bucket": bucket,
            "uniprot": uniprot,
            "references": len(group),
            "independent_pdbs": representatives["pdb_id"].nunique(),
            "eligible_for_fold_construction": reason == "",
            "exclusion_reason": reason,
        })
        if reason:
            continue
        # Held-out PDBs are spread across native 0.5 A clusters before quality fill.
        heldout_rows: list[Any] = []
        seen_clusters: set[Any] = set()
        for row in representatives.itertuples(index=False):
            if row.cluster_0p5 in seen_clusters:
                continue
            heldout_rows.append(row)
            seen_clusters.add(row.cluster_0p5)
            if len(heldout_rows) == maximum_folds:
                break
        if len(heldout_rows) < maximum_folds:
            chosen = {row.reference_id for row in heldout_rows}
            for row in representatives.itertuples(index=False):
                if row.reference_id in chosen:
                    continue
                heldout_rows.append(row)
                if len(heldout_rows) == maximum_folds:
                    break
        group_id = "group_" + content_id([ccd, bucket, uniprot])[:20]
        for heldout_rank, heldout in enumerate(heldout_rows):
            candidates = representatives[representatives["pdb_id"] != heldout.pdb_id]
            candidates = _quality_order(candidates)
            for construction_count in construction_counts:
                if len(candidates) < int(construction_count):
                    continue
                construction: list[Any] = []
                used_clusters: set[Any] = set()
                for row in candidates.itertuples(index=False):
                    if row.cluster_0p5 in used_clusters:
                        continue
                    construction.append(row)
                    used_clusters.add(row.cluster_0p5)
                    if len(construction) == construction_count:
                        break
                if len(construction) < construction_count:
                    chosen = {row.reference_id for row in construction}
                    construction.extend(
                        row for row in candidates.itertuples(index=False)
                        if row.reference_id not in chosen
                    )
                    construction = construction[:construction_count]
                construction_ids = [row.reference_id for row in construction]
                heldout_ids = sorted(group.loc[group["pdb_id"] == heldout.pdb_id, "reference_id"])
                if set(construction_ids) & set(heldout_ids):
                    raise ValueError("Held-out PDB leaked into shared-hypothesis construction")
                alignment_reference = min(
                    construction,
                    key=lambda row: (
                        float(row.resolution_rank), row.pdb_id, row.reference_id
                    ),
                )
                payload = [group_id, heldout.pdb_id, construction_count, construction_ids, heldout_ids]
                folds.append({
                    "fold_id": "fold_" + content_id(payload)[:20],
                    "group_id": group_id,
                    "ccd": ccd,
                    "smiles_id": stable_smiles_id(group["expected_smiles"].iloc[0]),
                    "name": group["name"].iloc[0],
                    "bucket": bucket,
                    "uniprot": uniprot,
                    "heldout_rank": heldout_rank,
                    "construction_count": int(construction_count),
                    "construction_reference_ids": construction_ids,
                    "construction_pdb_ids": [row.pdb_id for row in construction],
                    "alignment_reference_id": alignment_reference.reference_id,
                    "heldout_pdb_id": heldout.pdb_id,
                    "heldout_native_reference_ids": heldout_ids,
                    "all_heldout_pdb_records_excluded": True,
                    "families": ["shared_ligand", "shared_protein"],
                })
    return folds, pd.DataFrame(audit_rows)


def selected_native_reference_ids(
    individual: pd.DataFrame, folds: Sequence[dict[str, Any]]
) -> list[str]:
    result = set(individual["reference_id"])
    for fold in folds:
        result.update(fold["construction_reference_ids"])
        result.update(fold["heldout_native_reference_ids"])
    return sorted(result)


def _cdpl_xyz(vector: Any) -> np.ndarray:
    return np.asarray([float(vector[0]), float(vector[1]), float(vector[2])])


def read_cdpl_molecule(path: Path, *, prepare: bool = True) -> tuple[Any, dict[str, Any]]:
    """Read exactly one record and optionally add calculated hydrogens on a copy."""
    import CDPL.Chem as Chem
    import CDPL.Pharm as Pharm

    reader = Chem.MoleculeReader(str(path))
    Chem.setMultiConfImportParameter(reader, False)
    if reader.numRecords != 1:
        raise ValueError(f"Expected one molecule record in {path}, found {reader.numRecords}")
    molecule = Chem.BasicMolecule()
    if not reader.read(molecule):
        raise ValueError(f"Could not read molecule from {path}")
    if reader.read(Chem.BasicMolecule()):
        raise ValueError(f"More than one molecule was imported from {path}")
    reader.close()
    original_atoms = int(molecule.numAtoms)
    original_xyz = np.asarray([_cdpl_xyz(Chem.get3DCoordinates(molecule.getAtom(i))) for i in range(original_atoms)])
    original_types = [int(Chem.getType(molecule.getAtom(i))) for i in range(original_atoms)]
    if prepare:
        Pharm.prepareForPharmacophoreGeneration(molecule)
        Chem.calcAtomCIPConfigurations(molecule, False)
        Chem.calcBondCIPConfigurations(molecule, False)
    prepared_xyz = np.asarray([_cdpl_xyz(Chem.get3DCoordinates(molecule.getAtom(i))) for i in range(original_atoms)])
    if original_types != [int(Chem.getType(molecule.getAtom(i))) for i in range(original_atoms)]:
        raise ValueError("CDPL preparation changed source atom ordering or element types")
    displacement = float(np.max(np.linalg.norm(prepared_xyz - original_xyz, axis=1))) if original_atoms else 0.0
    if displacement > 1e-12:
        raise ValueError("CDPL preparation moved source atoms")
    return molecule, {
        "input_atoms": original_atoms,
        "prepared_atoms": int(molecule.numAtoms),
        "added_hydrogens": int(molecule.numAtoms) - original_atoms,
        "max_input_atom_displacement": displacement,
        "multi_conformer_import": False,
    }


def prepare_receptor(path: Path) -> tuple[Any, dict[str, Any]]:
    """Apply the official interaction-pharmacophore receptor preparation."""
    import CDPL.Biomol as Biomol
    import CDPL.Chem as Chem
    import CDPL.MolProp as MolProp

    reader = Chem.MoleculeReader(str(path))
    receptor = Chem.BasicMolecule()
    if not reader.read(receptor):
        raise ValueError(f"Could not read receptor {path}")
    reader.close()
    input_atoms = int(receptor.numAtoms)
    input_xyz = np.asarray([_cdpl_xyz(Chem.get3DCoordinates(receptor.getAtom(i))) for i in range(input_atoms)])
    Chem.perceiveSSSR(receptor, False)
    Chem.setRingFlags(receptor, False)
    Chem.calcImplicitHydrogenCounts(receptor, False)
    Chem.perceiveHybridizationStates(receptor, False)
    Chem.setAromaticityFlags(receptor, False)
    if Chem.makeHydrogenComplete(receptor):
        Chem.calcHydrogen3DCoordinates(receptor)
        Biomol.setHydrogenResidueSequenceInfo(receptor, False)
    MolProp.calcAtomHydrophobicities(receptor, False)
    after = np.asarray([_cdpl_xyz(Chem.get3DCoordinates(receptor.getAtom(i))) for i in range(input_atoms)])
    displacement = float(np.max(np.linalg.norm(after - input_xyz, axis=1))) if input_atoms else 0.0
    if displacement > 1e-12:
        raise ValueError("CDPL receptor preparation moved source protein atoms")
    return receptor, {
        "input_atoms": input_atoms,
        "prepared_atoms": int(receptor.numAtoms),
        "added_hydrogens": int(receptor.numAtoms) - input_atoms,
        "max_input_atom_displacement": displacement,
    }


def feature_records(pharmacophore: Any, molecule: Any, *, reference_id: str) -> list[dict[str, Any]]:
    import CDPL.Chem as Chem
    import CDPL.Pharm as Pharm

    Pharm.clearOrientations(pharmacophore)
    Pharm.removePositionalDuplicates(pharmacophore)
    records = []
    for index in range(pharmacophore.numFeatures):
        feature = pharmacophore.getFeature(index)
        feature_type = int(Pharm.getType(feature))
        if feature_type == int(Pharm.FeatureType.EXCLUSION_VOLUME):
            continue
        xyz = _cdpl_xyz(Chem.get3DCoordinates(feature))
        atom_indices: list[int] = []
        atom_types: list[int] = []
        if Pharm.hasSubstructure(feature):
            for atom in Pharm.getSubstructure(feature).atoms:
                atom_indices.append(int(molecule.getAtomIndex(atom)))
                atom_types.append(int(Chem.getType(atom)))
        environment = Pharm.getEnvironmentResidueInfo(feature) if Pharm.hasEnvironmentResidueInfo(feature) else ""
        payload = [reference_id, feature_type, np.round(xyz, 6).tolist(), atom_indices, environment]
        records.append({
            "feature_id": "ftr_" + content_id(payload)[:20],
            "source_feature_index": index,
            "type": feature_type,
            "type_name": FEATURE_TYPE_NAMES[feature_type],
            "xyz": xyz.tolist(),
            "atom_indices": atom_indices,
            "atom_types": atom_types,
            "environment_residues": environment,
            "orientation_cleared": True,
            "geometry": "SPHERE",
        })
    return records


def generate_ligand_features(ligand_path: Path, *, reference_id: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import CDPL.Pharm as Pharm

    molecule, preparation = read_cdpl_molecule(ligand_path, prepare=True)
    pharmacophore = Pharm.BasicPharmacophore()
    Pharm.DefaultPharmacophoreGenerator().generate(molecule, pharmacophore)
    features = feature_records(pharmacophore, molecule, reference_id=reference_id)
    return features, preparation | {"feature_count": len(features), "feature_histogram": _feature_histogram(features)}


def generate_interaction_features(
    ligand_path: Path, receptor_path: Path, *, reference_id: str
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import CDPL.Pharm as Pharm

    ligand, ligand_prep = read_cdpl_molecule(ligand_path, prepare=True)
    receptor, receptor_prep = prepare_receptor(receptor_path)
    generator = Pharm.InteractionPharmacophoreGenerator()
    generator.addExclusionVolumes(False)
    pharmacophore = Pharm.BasicPharmacophore()
    generator.generate(ligand, receptor, pharmacophore, True)
    features = feature_records(pharmacophore, ligand, reference_id=reference_id)
    return features, {
        "ligand_preparation": ligand_prep,
        "receptor_preparation": receptor_prep,
        "feature_count": len(features),
        "feature_histogram": _feature_histogram(features),
        "exclusion_volumes": False,
    }


def _feature_histogram(features: Sequence[dict[str, Any]]) -> dict[str, int]:
    result: dict[str, int] = {}
    for feature in features:
        result[feature["type_name"]] = result.get(feature["type_name"], 0) + 1
    return result


def pharmacophore_from_records(
    features: Sequence[dict[str, Any]], *, radius: float, name: str = ""
) -> Any:
    import CDPL.Chem as Chem
    import CDPL.Math as Math
    import CDPL.Pharm as Pharm

    pharmacophore = Pharm.BasicPharmacophore()
    for record in features:
        feature = pharmacophore.addFeature()
        Pharm.setType(feature, int(record["type"]))
        Pharm.setTolerance(feature, float(radius))
        Pharm.setGeometry(feature, Pharm.FeatureGeometry.SPHERE)
        Pharm.clearOrientation(feature)
        Chem.set3DCoordinates(feature, Math.Vector3D(list(map(float, record["xyz"]))))
    if name:
        Pharm.setName(pharmacophore, name)
    return pharmacophore


def transform_features(
    features: Sequence[dict[str, Any]], rotation: np.ndarray, translation: np.ndarray
) -> list[dict[str, Any]]:
    rotation = np.asarray(rotation, dtype=float)
    translation = np.asarray(translation, dtype=float)
    if not math.isclose(float(np.linalg.det(rotation)), 1.0, abs_tol=1e-6):
        raise ValueError("Feature transform is not a proper rotation")
    result = json.loads(json.dumps(features))
    for feature in result:
        feature["xyz"] = (np.asarray(feature["xyz"]) @ rotation + translation).tolist()
    return result


def _maximum_typed_matching(
    anchor: Sequence[dict[str, Any]], mobile: Sequence[dict[str, Any]], radius: float
) -> tuple[int, dict[int, int], list[float]]:
    domains = []
    for source in anchor:
        source_xyz = np.asarray(source["xyz"], dtype=float)
        values = [
            (index, float(np.linalg.norm(np.asarray(target["xyz"], dtype=float) - source_xyz)))
            for index, target in enumerate(mobile)
            if int(target["type"]) == int(source["type"])
            and np.linalg.norm(np.asarray(target["xyz"], dtype=float) - source_xyz) < float(radius)
        ]
        domains.append(sorted(values, key=lambda item: (item[1], item[0])))
    order = sorted(range(len(anchor)), key=lambda index: (len(domains[index]), index))
    best: dict[int, int] = {}
    best_distances: list[float] = []

    def visit(position: int, used: set[int], mapping: dict[int, int], distances: list[float]) -> None:
        nonlocal best, best_distances
        if len(mapping) + len(order) - position < len(best):
            return
        if position == len(order):
            if (len(mapping), -sum(distances), sorted(mapping.items())) > (
                len(best), -sum(best_distances), sorted(best.items())
            ):
                best = dict(mapping)
                best_distances = list(distances)
            return
        anchor_index = order[position]
        for mobile_index, distance in domains[anchor_index]:
            if mobile_index in used:
                continue
            mapping[anchor_index] = mobile_index
            used.add(mobile_index)
            visit(position + 1, used, mapping, distances + [distance])
            used.remove(mobile_index)
            del mapping[anchor_index]
        visit(position + 1, used, mapping, distances)

    visit(0, set(), {}, [])
    return len(best), best, best_distances


def ligand_feature_alignment(
    anchor: Sequence[dict[str, Any]],
    mobile: Sequence[dict[str, Any]],
    *,
    radius: float,
    maximum_solutions: int = 100000,
) -> dict[str, Any]:
    """Use CDPL native alignment and rank solutions without candidate results."""
    import CDPL.Math as Math
    import CDPL.Pharm as Pharm

    anchor_ph4 = pharmacophore_from_records(anchor, radius=radius)
    mobile_ph4 = pharmacophore_from_records(mobile, radius=radius)
    alignment = Pharm.PharmacophoreAlignment(True)
    alignment.addFeatures(anchor_ph4, True)
    alignment.addFeatures(mobile_ph4, False)
    alignment.setMinTopologicalMappingSize(3)
    # CDPL's exhaustive mode recursively adds every smaller submapping down to
    # three features. Maximal typed mappings are sufficient here because the
    # study ranks candidate transforms by shared feature support first.
    alignment.performExhaustiveSearch(False)
    fit = Pharm.PharmacophoreFitScore(True)
    best: dict[str, Any] | None = None
    count = 0
    while alignment.nextAlignment():
        count += 1
        if count > maximum_solutions:
            raise RuntimeError("CDPL alignment solution limit exceeded")
        matrix = alignment.getTransform()
        transform = np.asarray([[float(matrix[i, j]) for j in range(4)] for i in range(4)])
        # CDPL uses column-vector transforms. Convert to the row-vector convention used here.
        rotation = transform[:3, :3].T
        translation = transform[:3, 3]
        moved = transform_features(mobile, rotation, translation)
        support, mapping, distances = _maximum_typed_matching(anchor, moved, radius)
        score = float(fit(anchor_ph4, mobile_ph4, Math.Matrix4D(matrix)))
        key = (support, score, -sum(distances), tuple(np.round(transform.ravel(), 10)))
        if best is None or key > best["_key"]:
            best = {
                "_key": key,
                "rotation": rotation.tolist(),
                "translation": translation.tolist(),
                "support": support,
                "fit_score": score,
                "mapping": {str(k): int(v) for k, v in sorted(mapping.items())},
                "distances": distances,
                "transform_matrix": transform.tolist(),
            }
    if best is None:
        raise ValueError("CDPL found no three-feature ligand pharmacophore alignment")
    best.pop("_key")
    best["solutions_evaluated"] = count
    best["exhaustive_submapping_search"] = False
    best["support_radius_angstrom"] = float(radius)
    return best


def shared_anchor_features(
    feature_sets: Sequence[Sequence[dict[str, Any]]],
    *,
    radius: float,
    minimum_support: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if len(feature_sets) < 2 or not 1 <= minimum_support <= len(feature_sets):
        raise ValueError("Invalid shared-feature support request")
    anchor = json.loads(json.dumps(feature_sets[0]))
    support_sets = [{index for index in range(len(anchor))}]
    correspondences: list[dict[str, Any]] = []
    for pose_index, mobile in enumerate(feature_sets[1:], start=1):
        count, mapping, distances = _maximum_typed_matching(anchor, mobile, radius)
        support_sets.append(set(mapping))
        correspondences.append({
            "pose_index": pose_index,
            "matched_anchor_features": sorted(mapping),
            "mobile_feature_mapping": {str(k): int(v) for k, v in sorted(mapping.items())},
            "distances_angstrom": distances,
            "matched_count": count,
        })
    retained = []
    for index, feature in enumerate(anchor):
        count = sum(index in support for support in support_sets)
        if count >= minimum_support:
            feature["construction_support"] = count
            feature["construction_pose_count"] = len(feature_sets)
            retained.append(feature)
    return retained, correspondences


def _residue_chains(receptor_path: Path, ligand_xyz: np.ndarray, cutoff: float) -> list[dict[str, Any]]:
    import gemmi
    from scipy.spatial.distance import cdist

    three_to_one = {
        "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
        "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
        "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
        "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
        "MSE": "M",
    }
    structure = gemmi.read_structure(str(receptor_path))
    result = []
    for chain in structure[0]:
        residues = []
        for residue in chain:
            if residue.name not in three_to_one:
                continue
            atoms = [atom for atom in residue if atom.element.name.upper() != "H"]
            ca = next((atom for atom in atoms if atom.name.strip() == "CA"), None)
            if ca is None or not atoms:
                continue
            xyz = np.asarray([[a.pos.x, a.pos.y, a.pos.z] for a in atoms], dtype=float)
            residues.append({
                "id": f"{chain.name}:{residue.seqid.num}{str(residue.seqid.icode).strip()}",
                "aa": three_to_one[residue.name],
                "ca": [ca.pos.x, ca.pos.y, ca.pos.z],
                "pocket": bool(cdist(ligand_xyz, xyz).min() <= cutoff),
            })
        if residues:
            result.append({"chain": chain.name, "sequence": "".join(r["aa"] for r in residues), "residues": residues})
    return result


def _sequence_correspondence(left: str, right: str) -> tuple[float, list[tuple[int, int]]]:
    # Deterministic Needleman-Wunsch; mismatches remain available for identity reporting.
    n, m = len(left), len(right)
    score = np.zeros((n + 1, m + 1), dtype=np.int32)
    trace = np.zeros((n + 1, m + 1), dtype=np.int8)
    score[:, 0] = -2 * np.arange(n + 1)
    score[0, :] = -2 * np.arange(m + 1)
    trace[1:, 0] = 1
    trace[0, 1:] = 2
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            values = (score[i - 1, j - 1] + (2 if left[i - 1] == right[j - 1] else -1),
                      score[i - 1, j] - 2, score[i, j - 1] - 2)
            choice = int(np.argmax(values))
            score[i, j] = values[choice]
            trace[i, j] = choice
    pairs = []
    i, j = n, m
    while i or j:
        choice = int(trace[i, j])
        if i and j and choice == 0:
            pairs.append((i - 1, j - 1)); i -= 1; j -= 1
        elif i and (not j or choice == 1):
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    identity = sum(left[i] == right[j] for i, j in pairs) / max(1, len(pairs))
    return float(identity), pairs


def protein_site_alignment(
    anchor_receptor: Path,
    anchor_ligand_xyz: np.ndarray,
    mobile_receptor: Path,
    mobile_ligand_xyz: np.ndarray,
    *,
    cutoff: float,
    minimum_sequence_identity: float,
    minimum_ca_pairs: int,
    maximum_rmsd: float,
    ambiguity_rmsd: float,
    equivalent_ligand_rmsd: float,
) -> dict[str, Any]:
    """Align corresponding pocket C-alpha atoms with a proper rigid transform."""
    anchor_chains = _residue_chains(anchor_receptor, anchor_ligand_xyz, cutoff)
    mobile_chains = _residue_chains(mobile_receptor, mobile_ligand_xyz, cutoff)
    candidates: dict[tuple[int, int], dict[str, Any]] = {}
    for ai, anchor in enumerate(anchor_chains):
        for mi, mobile in enumerate(mobile_chains):
            identity, pairs = _sequence_correspondence(anchor["sequence"], mobile["sequence"])
            ca_pairs = [
                (a, b) for a, b in pairs
                if anchor["residues"][a]["aa"] == mobile["residues"][b]["aa"]
                and anchor["residues"][a]["pocket"] and mobile["residues"][b]["pocket"]
            ]
            if identity >= minimum_sequence_identity and ca_pairs:
                candidates[(ai, mi)] = {"identity": identity, "pairs": ca_pairs}
    solutions: list[dict[str, Any]] = []

    def enumerate_assignments(ai: int, used_mobile: set[int], selected: list[tuple[int, int]]) -> None:
        if ai == len(anchor_chains):
            if not selected:
                return
            anchor_points, mobile_points, residue_pairs = [], [], []
            identities = []
            for pair in selected:
                data = candidates[pair]
                identities.append(data["identity"])
                anchor, mobile = anchor_chains[pair[0]], mobile_chains[pair[1]]
                for a, b in data["pairs"]:
                    anchor_points.append(anchor["residues"][a]["ca"])
                    mobile_points.append(mobile["residues"][b]["ca"])
                    residue_pairs.append([anchor["residues"][a]["id"], mobile["residues"][b]["id"]])
            if len(anchor_points) < minimum_ca_pairs:
                return
            rotation, translation, rmsd = proper_kabsch(np.asarray(mobile_points), np.asarray(anchor_points))
            solutions.append({
                "assignment": [[anchor_chains[a]["chain"], mobile_chains[m]["chain"]] for a, m in selected],
                "matched_residue_pairs": residue_pairs,
                "matched_pocket_ca_count": len(anchor_points),
                "mean_sequence_identity": float(np.mean(identities)),
                "rotation": rotation.tolist(),
                "translation": translation.tolist(),
                "pocket_ca_rmsd_angstrom": rmsd,
            })
            return
        enumerate_assignments(ai + 1, used_mobile, selected)
        for mi in range(len(mobile_chains)):
            if mi in used_mobile or (ai, mi) not in candidates:
                continue
            used_mobile.add(mi)
            enumerate_assignments(ai + 1, used_mobile, selected + [(ai, mi)])
            used_mobile.remove(mi)

    enumerate_assignments(0, set(), [])
    if not solutions:
        raise ValueError("No compatible sequence-resolved pocket C-alpha alignment")
    solutions.sort(key=lambda row: (-row["matched_pocket_ca_count"], row["pocket_ca_rmsd_angstrom"],
                                    -row["mean_sequence_identity"], row["assignment"]))
    best = solutions[0]
    if best["pocket_ca_rmsd_angstrom"] > maximum_rmsd:
        raise ValueError(f"Pocket C-alpha RMSD {best['pocket_ca_rmsd_angstrom']:.3f} exceeds limit")
    ambiguous = False
    if len(solutions) > 1:
        alternate = solutions[1]
        if (alternate["matched_pocket_ca_count"] == best["matched_pocket_ca_count"]
                and abs(alternate["pocket_ca_rmsd_angstrom"] - best["pocket_ca_rmsd_angstrom"]) <= ambiguity_rmsd):
            first = mobile_ligand_xyz @ np.asarray(best["rotation"]) + np.asarray(best["translation"])
            second = mobile_ligand_xyz @ np.asarray(alternate["rotation"]) + np.asarray(alternate["translation"])
            transformed_rmsd = float(np.sqrt(np.mean(np.sum((first - second) ** 2, axis=1))))
            ambiguous = transformed_rmsd > equivalent_ligand_rmsd
            best["alternate_transformed_ligand_rmsd_angstrom"] = transformed_rmsd
    if ambiguous:
        raise ValueError("Ambiguous protein-chain assignment gives different ligand transforms")
    best["proper_rotation_determinant"] = float(np.linalg.det(np.asarray(best["rotation"])))
    best["candidate_assignments"] = len(solutions)
    best["alignment_ambiguous"] = False
    return best


def subset_geometry_valid(
    features: Sequence[dict[str, Any]],
    indices: Sequence[int],
    required_count: int,
    *,
    separation: float,
    minimum_triangle_area: float,
) -> bool:
    if len(indices) < required_count or required_count < 3:
        return False
    xyz = np.asarray([features[index]["xyz"] for index in indices], dtype=float)
    distances = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=2)
    if np.any(distances[np.triu_indices(len(xyz), 1)] < separation):
        return False
    for retained in itertools.combinations(range(len(xyz)), required_count):
        maximum = 0.0
        for i, j, k in itertools.combinations(retained, 3):
            area = 0.5 * float(np.linalg.norm(np.cross(xyz[j] - xyz[i], xyz[k] - xyz[i])))
            maximum = max(maximum, area)
        if maximum < minimum_triangle_area:
            return False
    return True


def deterministic_feature_subsets(
    features: Sequence[dict[str, Any]],
    *,
    parent_key: str,
    feature_count: int,
    required_count: int,
    maximum: int,
    seed: int,
    separation: float,
    minimum_triangle_area: float,
) -> list[list[int]]:
    if feature_count > len(features):
        return []
    candidates: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()

    # Propose deterministic, hash-seeded feature permutations instead of
    # materializing every n-choose-k subset when only a handful are retained.
    # The fallback below remains exhaustive, so rare valid geometries are not
    # silently treated as unavailable.
    for proposal in range(maximum * 50):
        ranked = sorted(
            range(len(features)),
            key=lambda index: hashlib.sha256(
                f"{seed}|{parent_key}|{feature_count}|{proposal}|".encode()
                + features[index]["feature_id"].encode()
            ).digest(),
        )
        indices = tuple(sorted(ranked[:feature_count]))
        if indices in seen:
            continue
        seen.add(indices)
        if subset_geometry_valid(
            features, indices, required_count, separation=separation,
            minimum_triangle_area=minimum_triangle_area,
        ):
            candidates.append(list(indices))
            if len(candidates) == maximum:
                return candidates

    for indices in itertools.combinations(range(len(features)), feature_count):
        if indices in seen:
            continue
        if subset_geometry_valid(
            features, indices, required_count, separation=separation,
            minimum_triangle_area=minimum_triangle_area,
        ):
            candidates.append(list(indices))
            if len(candidates) == maximum:
                break
    return candidates


def query_variants(
    parent: dict[str, Any], features: Sequence[dict[str, Any]], settings: dict[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Create the frozen subset/omission/radius grid with content deduplication."""
    variants: dict[str, dict[str, Any]] = {}
    exclusions: list[dict[str, Any]] = []
    parent_id = parent["parent_id"]
    geometry = {
        "separation": float(settings["minimum_center_separation_angstrom"]),
        "minimum_triangle_area": float(settings["minimum_triangle_area_angstrom2"]),
    }
    for required, available in map(lambda item: map(int, item), settings["requirements"]):
        subsets = deterministic_feature_subsets(
            features,
            parent_key=parent_id,
            feature_count=available,
            required_count=required,
            maximum=int(settings["max_subsets_per_feature_count"]),
            seed=int(settings["seed"]),
            **geometry,
        )
        if not subsets:
            exclusions.append(parent | {
                "condition": f"{required}/{available}",
                "exclusion_reason": "insufficient_distinct_noncollinear_features",
            })
        for subset_rank, indices in enumerate(subsets):
            chosen = [features[index] for index in indices]
            for radius in settings["radii_angstrom"]:
                payload = {
                    "family": parent["family"],
                    "parent_id": parent_id,
                    "feature_ids": [feature["feature_id"] for feature in chosen],
                    "required_count": required,
                    "radius_angstrom": float(radius),
                }
                digest = content_id(payload)
                lineage = {"condition": f"{required}/{available}", "subset_rank": subset_rank}
                if digest in variants:
                    variants[digest]["lineage"].append(lineage)
                    continue
                variants[digest] = parent | {
                    "query_id": "qry_" + digest[:24],
                    "query_content_sha256": digest,
                    "condition": f"{required}/{available}",
                    "required_count": required,
                    "feature_count": available,
                    "max_omitted_features": available - required,
                    "radius_angstrom": float(radius),
                    "subset_rank": subset_rank,
                    "full_hypothesis": False,
                    "features": chosen,
                    "lineage": [lineage],
                }
    if settings["include_full_hypothesis"] and len(features) >= 3:
        indices = list(range(len(features)))
        if subset_geometry_valid(features, indices, len(indices), **geometry):
            for radius in settings["radii_angstrom"]:
                payload = {
                    "family": parent["family"], "parent_id": parent_id,
                    "feature_ids": [feature["feature_id"] for feature in features],
                    "required_count": len(features), "radius_angstrom": float(radius),
                }
                digest = content_id(payload)
                lineage = {"condition": "full", "subset_rank": 0}
                if digest in variants:
                    variants[digest]["lineage"].append(lineage)
                    variants[digest]["full_hypothesis"] = True
                    continue
                variants[digest] = parent | {
                    "query_id": "qry_" + digest[:24],
                    "query_content_sha256": digest,
                    "condition": "full",
                    "required_count": len(features),
                    "feature_count": len(features),
                    "max_omitted_features": 0,
                    "radius_angstrom": float(radius),
                    "subset_rank": 0,
                    "full_hypothesis": True,
                    "features": list(features),
                    "lineage": [lineage],
                }
    return sorted(variants.values(), key=lambda row: row["query_id"]), exclusions


def create_screening_database(
    sdf_paths: Sequence[Path], database_path: Path
) -> dict[str, Any]:
    """Create a duplicate-preserving, one-record/one-conformer native PSD database."""
    import CDPL.Chem as Chem
    import CDPL.Pharm as Pharm

    database_path.parent.mkdir(parents=True, exist_ok=True)
    if database_path.exists():
        database_path.unlink()
    creator = Pharm.PSDScreeningDBCreator(
        str(database_path), Pharm.ScreeningDBCreator.CREATE, True
    )
    names: list[str] = []
    source_records = 0
    added_hydrogens = 0
    maximum_displacement = 0.0
    for path in sdf_paths:
        reader = Chem.MoleculeReader(str(path))
        Chem.setMultiConfImportParameter(reader, False)
        molecule = Chem.BasicMolecule()
        while reader.read(molecule):
            source_records += 1
            name = Chem.getName(molecule).strip()
            if not name or name in set(names):
                raise ValueError(f"Missing or duplicate candidate name in {path}: {name!r}")
            original_atoms = int(molecule.numAtoms)
            before = np.asarray([_cdpl_xyz(Chem.get3DCoordinates(molecule.getAtom(i))) for i in range(original_atoms)])
            Pharm.prepareForPharmacophoreGeneration(molecule)
            Chem.calcAtomCIPConfigurations(molecule, False)
            Chem.calcBondCIPConfigurations(molecule, False)
            after = np.asarray([_cdpl_xyz(Chem.get3DCoordinates(molecule.getAtom(i))) for i in range(original_atoms)])
            displacement = float(np.max(np.linalg.norm(after - before, axis=1))) if original_atoms else 0.0
            maximum_displacement = max(maximum_displacement, displacement)
            added_hydrogens += int(molecule.numAtoms) - original_atoms
            if displacement > 1e-12:
                raise ValueError("Candidate preparation moved source atoms")
            if not creator.process(molecule):
                raise ValueError("CDPKit unexpectedly rejected a duplicate-allowed database record")
            names.append(name)
        reader.close()
    counts = {
        "processed": int(creator.numProcessed),
        "inserted": int(creator.numInserted),
        "rejected": int(creator.numRejected),
    }
    creator.close()
    accessor = Pharm.PSDScreeningDBAccessor(str(database_path))
    recovered_names = []
    conformers = []
    for index in range(accessor.numMolecules):
        molecule = Chem.BasicMolecule()
        accessor.getMolecule(index, molecule)
        recovered_names.append(Chem.getName(molecule).strip())
        conformers.append(int(accessor.getNumPharmacophores(index)))
    report = counts | {
        "source_records": source_records,
        "database_molecules": int(accessor.numMolecules),
        "database_pharmacophores": int(accessor.numPharmacophores),
        "all_records_one_conformer": all(value == 1 for value in conformers),
        "candidate_axis": recovered_names,
        "candidate_axis_preserved": recovered_names == names,
        "duplicate_entries_allowed": True,
        "multi_conformer_import": False,
        "added_hydrogens_total": added_hydrogens,
        "max_source_atom_displacement": maximum_displacement,
    }
    accessor.close()
    if not (counts["processed"] == counts["inserted"] == source_records
            and counts["rejected"] == 0 and report["database_molecules"] == source_records
            and report["database_pharmacophores"] == source_records
            and report["all_records_one_conformer"] and report["candidate_axis_preserved"]):
        raise ValueError("CDPKit screening database failed record/conformer/axis validation")
    return report


def screen_queries(database_path: Path, queries: Sequence[dict[str, Any]]) -> np.ndarray:
    """Return native CDPL Boolean membership, one row per query and DB molecule."""
    import CDPL.Pharm as Pharm

    accessor = Pharm.PSDScreeningDBAccessor(str(database_path))
    result = np.zeros((len(queries), int(accessor.numMolecules)), dtype=np.bool_)
    processor = Pharm.ScreeningProcessor(accessor)
    processor.hitReportMode = Pharm.ScreeningProcessor.FIRST_MATCHING_CONF
    processor.checkXVolumes = False
    processor.bestAlignments = False
    current_row = 0

    def hit_callback(hit: Any, score: float) -> bool:
        result[current_row, int(hit.hitMoleculeIndex)] = True
        return True

    processor.hitCallback = hit_callback
    for current_row, query in enumerate(queries):
        pharmacophore = pharmacophore_from_records(
            query["features"], radius=float(query["radius_angstrom"]), name=query["query_id"]
        )
        processor.maxNumOmittedFeatures = int(query["max_omitted_features"])
        reported = int(processor.searchDB(pharmacophore))
        if reported != int(result[current_row].sum()):
            raise RuntimeError("CDPKit hit callback count disagrees with searchDB")
    accessor.close()
    return result


def screen_single_feature_set(
    query_features: Sequence[dict[str, Any]],
    candidate_features: Sequence[dict[str, Any]],
    *,
    radius: float,
    required_count: int,
) -> bool:
    """Exercise ScreeningProcessor directly against an in-memory feature set.

    This is used for synthetic boundary/invariance validation. Production
    candidate membership uses the on-disk PSD databases in :func:`screen_queries`.
    """
    import CDPL.Chem as Chem
    import CDPL.Pharm as Pharm

    query = pharmacophore_from_records(query_features, radius=radius, name="synthetic_query")
    candidate = pharmacophore_from_records(candidate_features, radius=99.0, name="synthetic_candidate")
    histogram = Pharm.FeatureTypeHistogram()
    Pharm.generateFeatureTypeHistogram(candidate, histogram)
    molecule = Chem.BasicMolecule()

    class Accessor(Pharm.ScreeningDBAccessor):
        def __init__(self) -> None:
            super().__init__()

        def open(self, name: str) -> None:
            return None

        def close(self) -> None:
            return None

        def getDatabaseName(self) -> str:
            return "in_memory_validation"

        def getNumMolecules(self) -> int:
            return 1

        def getNumPharmacophores(self, *args: Any) -> int:
            return 1

        def getMolecule(self, index: int, target: Any, overwrite: bool = True) -> None:
            target.assign(molecule)

        def getPharmacophore(self, *args: Any) -> None:
            target = args[-2]
            target.assign(candidate)

        def getMoleculeIndex(self, index: int) -> int:
            return 0

        def getConformationIndex(self, index: int) -> int:
            return 0

        def getFeatureCounts(self, *args: Any) -> Any:
            return histogram

    accessor = Accessor()
    processor = Pharm.ScreeningProcessor(accessor)
    processor.hitReportMode = Pharm.ScreeningProcessor.FIRST_MATCHING_CONF
    processor.checkXVolumes = False
    processor.bestAlignments = False
    processor.maxNumOmittedFeatures = len(query_features) - int(required_count)
    return bool(processor.searchDB(query))


def rdkit_molecule_xyz(path: Path) -> tuple[Any, np.ndarray]:
    from rdkit import Chem

    molecules = [mol for mol in Chem.SDMolSupplier(str(path), removeHs=False) if mol is not None]
    if len(molecules) != 1:
        raise ValueError(f"Expected exactly one RDKit molecule in {path}")
    molecule = Chem.RemoveHs(Chem.Mol(molecules[0]))
    return molecule, np.asarray(molecule.GetConformer().GetPositions(), dtype=float)


def heldout_pose_novelty(construction_paths: Sequence[Path], heldout_paths: Sequence[Path]) -> dict[str, Any]:
    from rdkit import Chem
    from rdkit.Chem import rdMolAlign

    construction = [Chem.RemoveHs(rdkit_molecule_xyz(path)[0]) for path in construction_paths]
    values = []
    for path in heldout_paths:
        heldout = Chem.RemoveHs(rdkit_molecule_xyz(path)[0])
        rmsds = [float(rdMolAlign.GetBestRMS(Chem.Mol(heldout), Chem.Mol(mol), maxMatches=100000))
                 for mol in construction]
        values.append({"heldout_path": str(path), "minimum_construction_rmsd_angstrom": min(rmsds),
                       "construction_rmsds_angstrom": rmsds})
    return {
        "heldout_poses": values,
        "minimum_rmsd_angstrom": min(row["minimum_construction_rmsd_angstrom"] for row in values),
        "maximum_rmsd_angstrom": max(row["minimum_construction_rmsd_angstrom"] for row in values),
        "method": "RDKit RemoveHs + GetBestRMS, heavy atoms, maxMatches=100000",
    }
