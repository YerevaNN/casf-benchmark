from __future__ import annotations

import copy
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from rdkit import Chem
from rdkit.Chem import AllChem

from casf_benchmark.analysis.pharmacophore import molecule_coordinate_hash, stable_smiles_id
from casf_benchmark.analysis.plinder22_ligandscout import (
    METHODS,
    PANEL_CCDS,
    build_folds,
    coordinate_isomeric_smiles,
    expected_coverage,
    reference_catalog,
    sampled_libraries,
    target_audit,
    validate_config,
    validated_pb_mask,
)
from casf_benchmark.cli.ligandscout_plinder22 import DEFAULT_CONFIG, doctor, export_library, load_config


@pytest.fixture
def configuration(tmp_path):
    config = yaml.safe_load(DEFAULT_CONFIG.read_text())
    config["output_dir"] = str(tmp_path / config["study_id"])
    return config


@pytest.fixture
def source_tables():
    rows, membership = [], []
    for index, ccd in enumerate(sorted(PANEL_CCDS)):
        site = f"site_{index}"
        rows.append({"ccd": ccd, "site_id": site, "reference_index": 0,
                     "name": ccd, "expected_smiles": "C" * (index + 1), "pdb_id": f"p{index:03d}",
                     "resolution": 2.0, "identity_matches": True, "coordinate_stereo_matches": True,
                     "finite_coordinates": True, "geometry_pass": True, "covalent_flag": False, "status": "ok"})
        membership.append({"ccd": ccd, "site_id": site, "uniprot": "P_SHARED" if index < 3 else f"P{index}",
                           "protein": "protein"})
    extra = {**rows[0], "site_id": "extra_site", "reference_index": 1, "resolution": 1.5}
    rows.append(extra)
    membership.append({**membership[0], "site_id": "extra_site"})
    return pd.DataFrame(rows), pd.DataFrame(membership)


def reviewed(frame):
    subset = frame[frame.uniprot == "P_SHARED"]
    return pd.DataFrame({"reference_id": subset.reference_id, "site_group": "same_site",
                         "approved": True, "review_note": "Same pocket and compatible binding modes checked"})


def test_strict_panel_and_isolated_output(configuration):
    validate_config(configuration)
    bad = copy.deepcopy(configuration)
    bad["panel"] = "atc48"
    with pytest.raises(ValueError, match="PLINDER22 only"):
        validate_config(bad)
    bad = copy.deepcopy(configuration)
    bad["methods"]["flowr"] = bad["methods"]["qwen"]
    with pytest.raises(ValueError, match="four source pools"):
        validate_config(bad)
    bad = copy.deepcopy(configuration)
    bad["methods"]["qwen"]["path"] = str(Path(bad["output_dir"]) / "source.pickle")
    with pytest.raises(ValueError, match="overlaps"):
        validate_config(bad)


@pytest.mark.parametrize("field", ["minimize", "additional_conformers", "directions", "exclusion_volumes"])
def test_no_hidden_geometry_or_matching_changes(configuration, field):
    configuration["query"][field] = True
    with pytest.raises(ValueError, match="position-only"):
        validate_config(configuration)


def test_study_config_cannot_reuse_stale_outputs(configuration, tmp_path):
    path = tmp_path / "study.yaml"
    path.write_text(yaml.safe_dump(configuration))
    load_config(path)
    configuration["sampling"]["seed"] += 1
    path.write_text(yaml.safe_dump(configuration))
    with pytest.raises(ValueError, match="Configuration changed"):
        load_config(path)


def test_missing_backend_is_explicit_and_no_fallback(configuration, tmp_path):
    configuration["ligandscout"]["bin_dir"] = str(tmp_path / "absent")
    report = doctor(configuration)
    assert report["status"] == "ligandscout_not_installed"
    assert not report["scientific_preflight_passed"]
    assert not report["license_verified"]
    assert not report["screening_implemented"]


def test_target_overlap_is_not_automatically_approved(source_tables):
    frame = reference_catalog(*source_tables)
    targets = target_audit(frame)
    shared = targets.set_index("uniprot").loc["P_SHARED"]
    assert shared["n_ligands"] == 3
    assert shared["status"] == "requires_site_review"
    assert build_folds(frame, reviewed(frame).assign(approved=False)) == []


def test_exact_panel_required(source_tables):
    audit, membership = source_tables
    with pytest.raises(ValueError, match="exact PLINDER22"):
        reference_catalog(audit[audit.ccd != "STI"], membership)
    with pytest.raises(ValueError, match="ambiguous target"):
        reference_catalog(audit, pd.concat([membership, membership.iloc[:1]]))


def test_leave_one_identity_out_excludes_every_structure(source_tables):
    frame = reference_catalog(*source_tables)
    folds = build_folds(frame, reviewed(frame))
    assert len(folds) == 3
    for fold in folds:
        train = frame.set_index("reference_id").loc[fold["construction_reference_ids"]]
        assert train.smiles_id.nunique() == 2
        assert fold["heldout_smiles_id"] not in set(train.smiles_id)
        assert not set(fold["construction_reference_ids"]) & set(fold["excluded_heldout_reference_ids"])
        assert fold["alignment_reference_id"] in set(train.index)
    first_sid = frame.iloc[0].smiles_id
    heldout = next(f for f in folds if f["heldout_smiles_id"] == first_sid)
    assert len(heldout["excluded_heldout_reference_ids"]) == 2
    best_ref = frame.loc[frame.site_id == "extra_site", "reference_id"].iloc[0]
    assert all(best_ref in f["construction_reference_ids"] for f in folds if f["heldout_smiles_id"] != first_sid)


def test_review_cannot_approve_ineligible_or_unrelated_inputs(source_tables):
    frame = reference_catalog(*source_tables)
    review = reviewed(frame)
    with pytest.raises(ValueError, match="review note"):
        build_folds(frame, review.assign(review_note=""))
    with pytest.raises(ValueError, match="outside PLINDER22"):
        build_folds(frame, review.assign(reference_id=[f"bad{i}" for i in range(len(review))]))
    audit, membership = source_tables
    audit.loc[0, "geometry_pass"] = False
    with pytest.raises(ValueError, match="eligibility"):
        build_folds(reference_catalog(audit, membership), review)
    with pytest.raises(ValueError, match="two construction"):
        build_folds(frame, review.iloc[:2])  # Only two identities, not two distinct training plus heldout.


def test_source_geometry_is_not_changed_by_export(tmp_path):
    mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    assert AllChem.EmbedMolecule(mol, randomSeed=17) == 0
    before = molecule_coordinate_hash(mol)
    path = tmp_path / "library.sdf"
    rows = export_library([mol, mol], "CCO", "qwen", stable_smiles_id("CCO"), path, 0.0001)
    assert molecule_coordinate_hash(mol) == before
    assert len({row["candidate_id"] for row in rows}) == 2
    assert all(row["sdf_max_atom_displacement"] < 0.0001 for row in rows)
    mol.GetConformer().SetAtomPosition(0, (float("nan"), 0, 0))
    with pytest.raises(ValueError, match="non-finite"):
        export_library([mol], "CCO", "qwen", "id", path, 0.0001)


def test_coordinate_identity_detects_mirror_without_repairing_graph_tags(tmp_path):
    mol = Chem.AddHs(Chem.MolFromSmiles("C[C@H](O)Cl"))
    assert AllChem.EmbedMolecule(mol, randomSeed=42) == 0
    smiles = Chem.MolToSmiles(Chem.RemoveHs(Chem.Mol(mol)))
    assert coordinate_isomeric_smiles(mol) == smiles
    for index, xyz in enumerate(mol.GetConformer().GetPositions()):
        mol.GetConformer().SetAtomPosition(index, (-xyz[0], xyz[1], xyz[2]))
    before = molecule_coordinate_hash(mol)
    assert coordinate_isomeric_smiles(mol) != smiles
    rows = export_library([mol], smiles, "qwen", "id", tmp_path / "mirror.sdf", 0.0001)
    assert rows[0]["source_identity_matches"]
    assert not rows[0]["coordinate_identity_matches"]
    assert molecule_coordinate_hash(mol) == before


def pb_archive(tmp_path):
    mol = Chem.MolFromSmiles("CCO")
    assert AllChem.EmbedMolecule(mol, randomSeed=17) == 0
    smiles = "CCO"
    sid = stable_smiles_id(smiles)
    records = [{"candidate_index": i, "candidate_id": f"old_{i}", "smiles": smiles,
                "coordinate_sha256": molecule_coordinate_hash(mol)} for i in range(2)]
    (tmp_path / f"{sid}.records.json").write_text(json.dumps(records))
    np.savez(tmp_path / f"{sid}.npz", passes=np.asarray([True, False]))
    checks = [{"candidate_index": i, "candidate_id": f"old_{i}", "geometry": not bool(i)} for i in range(2)]
    (tmp_path / f"{sid}.checks.jsonl").write_text("\n".join(json.dumps(r) for r in checks))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"post_gate_replenishment": False, "failed_candidates_consume_budget": True}))
    return [mol, Chem.Mol(mol)], smiles, {"pb_records_dir": str(tmp_path), "pb_dir": str(tmp_path),
                                       "pb_manifest": str(manifest)}


def test_pb_reuse_requires_coordinate_hash_and_exact_order(tmp_path):
    mols, smiles, settings = pb_archive(tmp_path)
    mask, evidence = validated_pb_mask(mols, smiles, settings)
    assert mask.tolist() == [True, False]
    assert len(evidence) == 4
    mols[0].GetConformer().SetAtomPosition(0, (99, 99, 99))
    with pytest.raises(ValueError, match="identity/order/coordinate mismatch"):
        validated_pb_mask(mols, smiles, settings)


def test_pb_reuse_requires_check_agreement(tmp_path):
    mols, smiles, settings = pb_archive(tmp_path)
    np.savez(tmp_path / f"{stable_smiles_id(smiles)}.npz", passes=np.asarray([True, True]))
    with pytest.raises(ValueError, match="mask disagree"):
        validated_pb_mask(mols, smiles, settings)


def test_sampling_is_reproducible_and_does_not_refill():
    settings = {"budgets": [4, 8], "repeats": 3, "seed": 20261118}
    populations = {method: 8 for method in METHODS}
    sample = sampled_libraries("ligand", populations, settings)
    assert np.array_equal(sample["selections"], sampled_libraries("ligand", populations, settings)["selections"])
    for recipe_index, recipe in enumerate(sample["recipes"]):
        for budget_index, budget in enumerate(sample["budgets"]):
            for selected in sample["selections"][recipe_index, budget_index]:
                slots = selected[:budget]
                assert len(set(slots)) == budget
                assert (selected[budget:] == -1).all()
                if recipe == "qwen25_loqi75":
                    assert np.sum(slots < 8) == budget // 4
                    assert np.sum((slots >= 8) & (slots < 16)) == 3 * budget // 4
    populations["qwen"] = 7
    with pytest.raises(ValueError, match="no refill allowed"):
        sampled_libraries("ligand", populations, settings)


def test_exact_mixture_coverage_matches_exhaustive_subsets():
    populations = {method: 4 for method in METHODS}
    hits = {method: np.asarray([1]) for method in METHODS}
    result = expected_coverage(populations, hits, budget=4)
    assert result["qwen"][0] == 1.0
    subsets = list(itertools.product(itertools.combinations(range(4), 2), repeat=2))
    expected = sum(0 in q or 0 in l for q, l in subsets) / len(subsets)
    assert result["qwen50_loqi50"][0] == pytest.approx(expected)
    with pytest.raises(ValueError, match="draw count"):
        expected_coverage(populations, hits, budget=8)
    hits["qwen"] = np.asarray([0.5])
    with pytest.raises(ValueError, match="finite integers"):
        expected_coverage(populations, hits, budget=4)
