"""Input audit and sampling for the independent LigandScout PLINDER22 study.

There is deliberately no replacement pharmacophore engine here. LigandScout
must construct and screen the hypotheses; these helpers handle provenance,
leakage-free folds and fixed-budget sampling only.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from casf_benchmark.analysis.dataset_recipes import (
    Recipe,
    allocation_variants,
    no_hit,
    recipe_grid,
    stable_seed,
)
from casf_benchmark.analysis.pharmacophore import (
    molecule_coordinate_hash,
    sha256,
    stable_smiles_id,
)


METHODS = ("qwen", "loqi", "rdkit_raw", "rdkit_minimized")
FAMILIES = ("ligand_based", "protein_aligned")
PANEL_CCDS = frozenset(
    "478 AZM BB2 BMF CLM CYZ DEX DIF EF2 FOM IBM IMN LOC NCT OHT STI STO TCL TOP TPF TSN W11".split()
)
REVIEW_COLUMNS = ("reference_id", "site_group", "approved", "review_note")


def content_id(payload: Any) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def as_bool(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if str(value).strip().lower() in {"true", "1"}:
        return True
    if str(value).strip().lower() in {"false", "0", ""}:
        return False
    raise ValueError(f"Not a Boolean: {value!r}")


def coordinate_isomeric_smiles(mol: Any) -> str:
    """Read stereochemistry from a copy of the coordinates, not stored graph tags."""
    from rdkit import Chem
    from casf_benchmark.analysis.pharmacophore import canonical_isomeric_smiles

    inferred = Chem.Mol(mol)
    Chem.RemoveStereochemistry(inferred)
    Chem.AssignStereochemistryFrom3D(inferred, replaceExistingTags=True)
    return canonical_isomeric_smiles(inferred)


def validate_config(config: dict) -> None:
    if config["panel"] != "plinder22" or int(config["expected_molecules"]) != 22:
        raise ValueError("This experiment supports PLINDER22 only")
    if set(config["methods"]) != set(METHODS):
        raise ValueError(f"Only these four source pools are allowed: {METHODS}")
    if tuple(config["query"]["families"]) != FAMILIES:
        raise ValueError("Both ligand-based and protein-aligned families are required")
    query = config["query"]
    if (query["directions"] or query["exclusion_volumes"] or not query["all_features_required"]
            or query["additional_conformers"] or query["minimize"]):
        raise ValueError("The first pilot requires all features, position-only, without exclusion volumes")
    radii = query["radii_angstrom"]
    if not radii or len(set(radii)) != len(radii) or any(float(r) <= 0 for r in radii):
        raise ValueError("Query radii must be distinct positive values")
    if query["primary_radius_angstrom"] not in radii:
        raise ValueError("Primary query radius must occur in the sensitivity grid")
    if int(query["minimum_distinct_centers"]) < 3 or float(query["minimum_triangle_area"]) <= 0:
        raise ValueError("At least three non-collinear centers are required")
    budgets = config["sampling"]["budgets"]
    if not budgets or any(int(k) != k or k <= 0 or k % 4 for k in budgets):
        raise ValueError("Budgets must be positive multiples of four for exact 25% mixture quotas")
    if int(config["sampling"]["repeats"]) <= 0:
        raise ValueError("Sampling requires at least one repeat")
    if int(config["sampling"]["source_pool_size"]) < max(budgets):
        raise ValueError("Source pools must support the largest pure-method budget without refill")
    if query["protein_context"] != "contacting_protein_only":
        raise ValueError("Only the documented protein-only context policy is implemented")
    out = Path(config["output_dir"]).resolve()
    if not config["study_id"].startswith("ligandscout_plinder22_") or out.name != config["study_id"]:
        raise ValueError("Use a separate, study-specific LigandScout PLINDER22 output directory")
    reads = [config["reference_audit"], config["site_membership"], config["pdb_cache"]]
    for settings in config["methods"].values():
        reads += [settings["path"], settings["pb_dir"], settings["pb_records_dir"], settings["pb_manifest"]]
    for raw in [*reads, *config["protected_output_dirs"]]:
        source = Path(raw).resolve()
        if out == source or out in source.parents or source in out.parents:
            raise ValueError(f"New output directory overlaps a protected input/result path: {source}")


def reference_catalog(audit: pd.DataFrame, membership: pd.DataFrame) -> pd.DataFrame:
    """Join audited native references to contacting targets, never to old queries."""
    if set(audit["ccd"]) != PANEL_CCDS or audit["expected_smiles"].nunique() != 22:
        raise ValueError("Reference audit is not the exact PLINDER22 identity panel")
    if audit.groupby("ccd")["expected_smiles"].nunique().max() != 1:
        raise ValueError("A CCD is associated with multiple ligand identities")
    if audit.groupby("expected_smiles")["ccd"].nunique().max() != 1:
        raise ValueError("Distinct CCDs are not distinct ligand identities")
    keys = ["ccd", "site_id"]
    if membership.duplicated(keys).any():
        raise ValueError("Site membership contains ambiguous target annotations")
    target = membership[keys + ["uniprot", "protein"]]
    frame = audit.merge(target, on=keys, how="left", validate="many_to_one", indicator=True)
    if (frame["_merge"] != "both").any():
        raise ValueError("At least one reference has no contacting-target annotation")
    frame["reference_id"] = [
        "ref_" + content_id([row.ccd, int(row.reference_index), row.site_id])[:20]
        for row in frame.itertuples(index=False)
    ]
    if frame["reference_id"].duplicated().any():
        raise ValueError("Duplicate audited reference IDs")
    frame["smiles_id"] = frame["expected_smiles"].map(stable_smiles_id)
    frame["resolution_rank"] = pd.to_numeric(frame["resolution"], errors="coerce").fillna(np.inf)
    reasons = []
    for row in frame.itertuples(index=False):
        failed = []
        for field in ("identity_matches", "coordinate_stereo_matches", "finite_coordinates", "geometry_pass"):
            if not as_bool(getattr(row, field)):
                failed.append(field + "_failed")
        if as_bool(row.covalent_flag):
            failed.append("covalent_complex")
        if row.status != "ok":
            failed.append("source_status_not_ok")
        if not isinstance(row.uniprot, str) or not row.uniprot.strip():
            failed.append("missing_target_accession")
        reasons.append(";".join(failed))
    frame["exclusion_reason"] = reasons
    frame["eligible_reference"] = frame["exclusion_reason"] == ""
    return frame.drop(columns="_merge")


def target_audit(catalog: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for accession, group in catalog[catalog.eligible_reference].groupby("uniprot", sort=True):
        names = sorted(group["name"].unique())
        n_ligands = group.smiles_id.nunique()
        rows.append({
            "uniprot": accession, "proteins": ";".join(sorted(group.protein.unique())),
            "n_ligands": n_ligands, "ligands": ";".join(names),
            "n_references": len(group), "n_sites": group.site_id.nunique(),
            "enough_identities_for_heldout": n_ligands >= 3,
            "status": "requires_site_review" if n_ligands >= 3 else "fewer_than_three_ligands",
        })
    return pd.DataFrame(rows)


def build_folds(catalog: pd.DataFrame, review: pd.DataFrame) -> list[dict]:
    """Only reviewed same-site groups may become leave-one-identity-out folds."""
    if not set(REVIEW_COLUMNS) <= set(review):
        raise ValueError(f"Site review must contain {REVIEW_COLUMNS}")
    if review.reference_id.duplicated().any():
        raise ValueError("A reference occurs twice in the site review")
    if not set(review.reference_id) <= set(catalog.reference_id):
        raise ValueError("Review includes references outside PLINDER22")
    approved = review.loc[review.approved.map(as_bool), list(REVIEW_COLUMNS)].copy()
    if approved.empty:
        return []
    if (approved.site_group.str.strip() == "").any() or (approved.review_note.str.strip() == "").any():
        raise ValueError("Approval requires a same-site group and compatibility review note")
    approved = approved.merge(catalog, on="reference_id", validate="one_to_one")
    if not approved.eligible_reference.all():
        raise ValueError("Review cannot override reference eligibility failures")
    folds = []
    for site_group, group in approved.groupby("site_group", sort=True):
        if group.uniprot.nunique() != 1:
            raise ValueError("The strict pilot does not combine different target accessions")
        identities = sorted(group.smiles_id.unique())
        if len(identities) < 3:
            raise ValueError(f"Reviewed site {site_group!r} needs two construction identities and one held out")
        representatives = (group.sort_values(["resolution_rank", "pdb_id", "reference_id"])
                           .drop_duplicates("smiles_id").set_index("smiles_id"))
        for heldout in identities:
            training = [representatives.loc[sid, "reference_id"] for sid in identities if sid != heldout]
            excluded = sorted(catalog.loc[catalog.smiles_id == heldout, "reference_id"])
            native = sorted(group.loc[group.smiles_id == heldout, "reference_id"])
            if set(training) & set(excluded):
                raise ValueError("Held-out identity leaked into query construction")
            folds.append({
                "fold_id": "fold_" + content_id([site_group, heldout, training, native])[:20],
                "site_group": site_group, "uniprot": group.uniprot.iloc[0],
                "heldout_smiles_id": heldout,
                "heldout_name": group.loc[group.smiles_id == heldout, "name"].iloc[0],
                "construction_reference_ids": training,
                "alignment_reference_id": training[0],
                "heldout_native_reference_ids": native,
                "excluded_heldout_reference_ids": excluded,
                "families": list(FAMILIES),
            })
    return folds


def validated_pb_mask(molecules: list, smiles: str, settings: dict) -> tuple[np.ndarray, dict]:
    """Reuse saved PB decisions only after exact candidate/order/check verification."""
    sid = stable_smiles_id(smiles)
    records_path = Path(settings["pb_records_dir"]) / f"{sid}.records.json"
    mask_path = Path(settings["pb_dir"]) / f"{sid}.npz"
    checks_path = Path(settings["pb_dir"]) / f"{sid}.checks.jsonl"
    records = json.loads(records_path.read_text())
    if len(records) != len(molecules):
        raise ValueError("PB provenance length differs from the source pool")
    for index, (mol, record) in enumerate(zip(molecules, records, strict=True)):
        if (record["candidate_index"] != index or record["smiles"] != smiles
                or record["coordinate_sha256"] != molecule_coordinate_hash(mol)):
            raise ValueError(f"PB provenance identity/order/coordinate mismatch at candidate {index}")
    with np.load(mask_path, allow_pickle=False) as archive:
        raw_mask = archive["passes"]
        if raw_mask.dtype != np.bool_ or raw_mask.shape != (len(molecules),):
            raise ValueError("PB mask is not a candidate-level Boolean vector")
        mask = raw_mask.copy()
    checks = [json.loads(line) for line in checks_path.read_text().splitlines()]
    if len(checks) != len(mask):
        raise ValueError("PB check rows differ from mask length")
    for index, row in enumerate(checks):
        decisions = [as_bool(value) for key, value in row.items() if key not in {"candidate_index", "candidate_id"}]
        if (row["candidate_index"] != index or row["candidate_id"] != records[index]["candidate_id"]
                or not decisions or all(decisions) != bool(mask[index])):
            raise ValueError(f"PB check rows and mask disagree at candidate {index}")
    manifest_path = Path(settings["pb_manifest"])
    manifest = json.loads(manifest_path.read_text())
    if manifest["post_gate_replenishment"] or not manifest["failed_candidates_consume_budget"]:
        raise ValueError("PB archive does not follow the no-refill protocol")
    return mask, {str(path): sha256(path) for path in (records_path, mask_path, checks_path, manifest_path)}


def sampled_libraries(
    smiles_id: str,
    populations: dict[str, int],
    sampling: dict,
    recipes: list[Recipe] | None = None,
) -> dict:
    """Compact indices into the four concatenated, unfiltered candidate pools.

    The final axis is padded with -1 beyond the requested budget. PB failures
    occupy their original slots. Source permutations couple budgets and recipes;
    the final shuffle avoids source-order bias in subsequent greedy clustering.
    """
    recipes = list(recipes) if recipes is not None else recipe_grid(sources=("qwen", "loqi"))
    budgets = list(map(int, sampling["budgets"]))
    offsets = {name: sum(populations[n] for n in METHODS[:i]) for i, name in enumerate(METHODS)}
    selections = np.full((len(recipes), len(budgets), int(sampling["repeats"]), max(budgets)), -1, dtype=np.int32)
    for recipe_index, recipe in enumerate(recipes):
        for budget_index, budget in enumerate(budgets):
            variants = allocation_variants(recipe, int(budget))
            if len(variants) != 1:
                raise ValueError("Ambiguous integer mixture allocation")
            quotas = variants[0]
            for repeat in range(int(sampling["repeats"])):
                selected = []
                for method, quota in quotas.items():
                    if populations[method] < quota:
                        raise ValueError(f"{method} has fewer than {quota} stored candidates; no refill allowed")
                    # Shared permutations couple recipes and budgets without query-dependent selection.
                    rng = np.random.default_rng(stable_seed(sampling["seed"], smiles_id, method, repeat))
                    indices = rng.permutation(populations[method])[:quota]
                    selected.extend(offsets[method] + indices)
                rng = np.random.default_rng(stable_seed(sampling["seed"], smiles_id, recipe.name, budget, repeat))
                selections[recipe_index, budget_index, repeat, :budget] = rng.permutation(selected)
    return {"selections": selections, "recipes": np.asarray([r.name for r in recipes]),
            "budgets": np.asarray(budgets), "methods": np.asarray(METHODS),
            "offsets": np.asarray([offsets[m] for m in METHODS]),
            "populations": np.asarray([populations[m] for m in METHODS])}


def expected_coverage(populations: dict[str, int], valid_hits: dict[str, np.ndarray], budget: int) -> dict:
    """Exact fixed-budget probabilities from *new* candidate-level PB-valid hits.

    This is statistics, not a matcher. Input hits must already include the common
    PB and chemical-identity gates. Separate sources are sampled independently
    without replacement.
    """
    if set(populations) != set(METHODS) or set(valid_hits) != set(METHODS):
        raise ValueError("All four method pools are required")
    shape = np.asarray(valid_hits[METHODS[0]]).shape
    if len(shape) != 1 or not shape[0]:
        raise ValueError("Expected a nonempty one-dimensional array of query hit counts")
    if any(np.asarray(values).shape != shape for values in valid_hits.values()):
        raise ValueError("Hit-count arrays must refer to the same query sequence")
    for method, values in valid_hits.items():
        counts = np.asarray(values)
        if not np.isfinite(counts).all() or not np.equal(counts, np.floor(counts)).all():
            raise ValueError("Hit counts must be finite integers")
        if np.any((counts < 0) | (counts > populations[method])):
            raise ValueError("Hit counts exceed the source population")
    result = {}
    for recipe in recipe_grid(sources=("qwen", "loqi")):
        probabilities = []
        for quotas in allocation_variants(recipe, budget):
            miss = np.ones(shape, dtype=float)
            for method, quota in quotas.items():
                miss *= no_hit(populations[method], valid_hits[method], quota)
            probabilities.append(1 - miss)
        result[recipe.name] = np.mean(probabilities, axis=0)
    return result
