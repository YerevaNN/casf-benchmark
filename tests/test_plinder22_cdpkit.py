import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from rdkit import Chem
from rdkit.Chem import AllChem

from casf_benchmark.analysis.pharmacophore import molecule_coordinate_hash
from casf_benchmark.analysis.plinder22_cdpkit import (
    create_screening_database,
    deterministic_feature_subsets,
    generate_ligand_features,
    pharmacophore_from_records,
    protein_site_alignment,
    query_variants,
    screen_single_feature_set,
    screen_queries,
    subset_geometry_valid,
    transform_features,
    validate_config,
)
from casf_benchmark.cli.cdpkit_plinder22_exploration import (
    _allocation_recipe_grid,
    _exclusive_direction_counts,
)


def test_frozen_config_has_complete_grid_and_separate_namespace():
    path = Path(__file__).resolve().parents[1] / "src/casf_benchmark/config/pharmacophore_exploration_plinder22.yaml"
    config = yaml.safe_load(path.read_text())
    validate_config(config)
    assert config["backend"]["version"] == "1.3.0"
    assert config["queries"]["families"] == [
        "individual_ligand", "individual_interaction", "shared_ligand", "shared_protein"
    ]
    assert config["sampling"]["budgets"] == [20, 100, 500, 1000]
    changed = json.loads(json.dumps(config))
    changed["backend"]["exclusion_volumes"] = True
    with pytest.raises(ValueError, match="position-only"):
        validate_config(changed)


def test_directional_summary_counts_near_zero_values_only_as_ties():
    values = np.asarray([0.1, 1e-10, 0.0, -1e-10, -0.2])
    assert _exclusive_direction_counts(values) == (1, 3, 1)


def test_cdpkit_allocation_grid_includes_exact_qwen_90_loqi_10_arm():
    recipes = _allocation_recipe_grid()
    assert [recipe.name for recipe in recipes] == [
        "qwen", "loqi", "qwen90_loqi10", "qwen75_loqi25",
        "qwen50_loqi50", "qwen25_loqi75", "rdkit_raw", "rdkit_minimized",
    ]
    recipe = next(recipe for recipe in recipes if recipe.name == "qwen90_loqi10")
    assert dict(recipe.weights) == {"qwen": 0.9, "loqi": 0.1}


def _embedded_amprenavir():
    smiles = "CC(C)CN(C[C@@H](O)[C@H](Cc1ccccc1)NC(=O)O[C@H]1CCOC1)S(=O)(=O)c1ccc(N)cc1"
    molecule = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(molecule, randomSeed=7123) == 0
    return Chem.RemoveHs(molecule)


def _write_single(molecule, path, name="candidate"):
    copy = Chem.Mol(molecule)
    copy.SetProp("_Name", name)
    with Chem.SDWriter(str(path)) as writer:
        writer.SetForceV3000(True)
        writer.write(copy)


def test_cdpl_database_preserves_duplicate_records_and_exact_native_hits(tmp_path):
    molecule = _embedded_amprenavir()
    source_hash = molecule_coordinate_hash(molecule)
    query_sdf = tmp_path / "query.sdf"
    _write_single(molecule, query_sdf, "query")
    features, metadata = generate_ligand_features(query_sdf, reference_id="native")
    assert len(features) >= 6
    assert metadata["max_input_atom_displacement"] == 0
    assert molecule_coordinate_hash(molecule) == source_hash

    library = tmp_path / "library.sdf"
    with Chem.SDWriter(str(library)) as writer:
        writer.SetForceV3000(True)
        for name in ("first", "second"):
            copy = Chem.Mol(molecule)
            copy.SetProp("_Name", name)
            writer.write(copy)
    database = tmp_path / "library.psd"
    report = create_screening_database([library], database)
    assert report["database_molecules"] == report["database_pharmacophores"] == 2
    assert report["candidate_axis"] == ["first", "second"]
    assert report["duplicate_entries_allowed"]
    assert report["all_records_one_conformer"]
    assert report["max_source_atom_displacement"] == 0

    queries = []
    for required, available in ((3, 3), (4, 4), (5, 5), (6, 6), (4, 5), (5, 6)):
        queries.append({
            "query_id": f"q{required}_{available}",
            "features": features[:available],
            "radius_angstrom": 0.5,
            "max_omitted_features": available - required,
        })
    hits = screen_queries(database, queries)
    assert hits.shape == (6, 2)
    assert hits.all()

    source_hits = []
    for candidate_index, name in enumerate(("first", "second")):
        source = tmp_path / f"source_{candidate_index}.sdf"
        _write_single(molecule, source, name)
        source_database = tmp_path / f"source_{candidate_index}.psd"
        create_screening_database([source], source_database)
        source_hits.append(screen_queries(source_database, queries))
    np.testing.assert_array_equal(np.concatenate(source_hits, axis=1), hits)

    missing = json.loads(json.dumps(queries[1]))
    missing["query_id"] = "missing"
    missing["features"][0]["type"] = 0
    omitted = json.loads(json.dumps(missing))
    omitted["query_id"] = "omitted"
    omitted["max_omitted_features"] = 1
    missing_hits, omitted_hits = screen_queries(database, [missing, omitted])
    assert not missing_hits.any()
    assert omitted_hits.all()


def test_position_only_query_is_rigid_invariant_and_uses_proper_rotation(tmp_path):
    molecule = _embedded_amprenavir()
    sdf = tmp_path / "molecule.sdf"
    _write_single(molecule, sdf)
    features, _ = generate_ligand_features(sdf, reference_id="native")
    database = tmp_path / "molecule.psd"
    create_screening_database([sdf], database)
    angle = 0.73
    rotation = np.asarray([
        [np.cos(angle), -np.sin(angle), 0.0],
        [np.sin(angle), np.cos(angle), 0.0],
        [0.0, 0.0, 1.0],
    ])
    moved = transform_features(features[:6], rotation, np.asarray([8.0, -3.0, 2.0]))
    queries = [{"query_id": "original", "features": features[:6], "radius_angstrom": 0.5,
                "max_omitted_features": 0},
               {"query_id": "moved", "features": moved, "radius_angstrom": 0.5,
                "max_omitted_features": 0}]
    hits = screen_queries(database, queries)
    np.testing.assert_array_equal(hits[0], hits[1])
    assert hits.all()
    reflected = np.diag([-1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="proper rotation"):
        transform_features(features[:6], reflected, np.zeros(3))


def test_cdpl_screening_processor_has_reproducible_boundary_transition():
    def records(last_x):
        points = [(0, 0, 0), (2, 0, 0), (0, 3, 0), (last_x, 0, 4)]
        return [
            {"feature_id": f"f{i}", "type": feature_type, "type_name": str(feature_type),
             "xyz": list(point), "atom_indices": [], "atom_types": [], "environment_residues": "",
             "orientation_cleared": True, "geometry": "SPHERE"}
            for i, (feature_type, point) in enumerate(zip([1, 2, 5, 6], points, strict=True))
        ]
    query = records(0.0)
    # Candidate feature tolerances are set to 99 A inside the helper, but query
    # mode still transitions according to the 0.5 A reference spheres plus the
    # native pair-distance/alignment checks.
    assert screen_single_feature_set(query, records(2.2), radius=0.5, required_count=4)
    assert not screen_single_feature_set(query, records(2.3), radius=0.5, required_count=4)


def _features(points):
    return [
        {"feature_id": f"f{index}", "type": 1, "type_name": "HYDROPHOBIC", "xyz": list(point),
         "atom_indices": [index], "atom_types": [6], "environment_residues": "",
         "orientation_cleared": True, "geometry": "SPHERE"}
        for index, point in enumerate(points)
    ]


def test_subset_geometry_enforces_distinct_noncollinear_retained_centers():
    features = _features([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1), (2, 0, 1)])
    assert subset_geometry_valid(features, [0, 1, 2], 3, separation=0.1, minimum_triangle_area=0.1)
    coincident = _features([(0, 0, 0), (0.05, 0, 0), (0, 1, 0)])
    assert not subset_geometry_valid(coincident, [0, 1, 2], 3, separation=0.1, minimum_triangle_area=0.1)
    collinear = _features([(0, 0, 0), (1, 0, 0), (2, 0, 0)])
    assert not subset_geometry_valid(collinear, [0, 1, 2], 3, separation=0.1, minimum_triangle_area=0.1)
    subsets = deterministic_feature_subsets(features, parent_key="p", feature_count=5, required_count=4,
                                            maximum=5, seed=20261118, separation=0.1,
                                            minimum_triangle_area=0.1)
    assert subsets == deterministic_feature_subsets(features, parent_key="p", feature_count=5, required_count=4,
                                                     maximum=5, seed=20261118, separation=0.1,
                                                     minimum_triangle_area=0.1)
    assert len(subsets) <= 5


def test_query_grid_deduplicates_content_and_retains_lineage():
    features = _features([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1), (2, 0, 1)])
    settings = {
        "requirements": [[3, 3], [4, 4], [5, 5], [6, 6], [4, 5], [5, 6]],
        "radii_angstrom": [0.5, 0.75, 1.0], "max_subsets_per_feature_count": 5,
        "minimum_center_separation_angstrom": 0.1, "minimum_triangle_area_angstrom2": 0.1,
        "include_full_hypothesis": True, "seed": 20261118,
    }
    parent = {"parent_id": "parent", "family": "individual_ligand", "ccd": "X",
              "smiles_id": "sid", "name": "test", "reference_id": "ref", "fold_id": "",
              "group_id": "", "bucket": "", "uniprot": "X", "construction_count": 1,
              "support_rule": "single_pose", "minimum_support": 1, "alignment_reference_id": "ref",
              "heldout_pdb_id": "", "parent_feature_count": 6}
    queries, exclusions = query_variants(parent, features, settings)
    assert not exclusions
    assert len({query["query_id"] for query in queries}) == len(queries)
    assert {query["condition"] for query in queries} >= {"3/3", "4/4", "5/5", "6/6", "4/5", "5/6"}
    exact_six = [query for query in queries if query["condition"] == "6/6"]
    assert exact_six
    assert all({entry["condition"] for entry in query["lineage"]} == {"6/6", "full"}
               for query in exact_six)
    assert all(query["full_hypothesis"] for query in exact_six)
    assert all(query["max_omitted_features"] == query["feature_count"] - query["required_count"] for query in queries)


def _write_protein(path, coords):
    residues = ["ALA", "GLY", "SER", "VAL"]
    lines = []
    serial = 1
    for index, (name, xyz) in enumerate(zip(residues, coords, strict=True), start=1):
        for atom_name, offset, element in (("CA", np.zeros(3), "C"), ("CB", np.array([0.0, 0.5, 0.0]), "C")):
            point = np.asarray(xyz) + offset
            lines.append(f"ATOM  {serial:5d} {atom_name:>4s} {name:>3s} A{index:4d}    "
                         f"{point[0]:8.3f}{point[1]:8.3f}{point[2]:8.3f}  1.00 20.00           {element:>2s}\n")
            serial += 1
    lines.extend(["TER\n", "END\n"])
    path.write_text("".join(lines))


def test_protein_site_alignment_uses_sequence_resolved_pocket_ca_and_proper_transform(tmp_path):
    anchor = np.asarray([(0, 0, 0), (1, 0, 0), (0, 2, 0), (0, 0, 3)], dtype=float)
    angle = 0.4
    forward_rotation = np.asarray([
        [np.cos(angle), -np.sin(angle), 0.0],
        [np.sin(angle), np.cos(angle), 0.0],
        [0.0, 0.0, 1.0],
    ])
    shift = np.asarray([4.0, -2.0, 1.0])
    mobile = anchor @ forward_rotation + shift
    anchor_path, mobile_path = tmp_path / "anchor.pdb", tmp_path / "mobile.pdb"
    _write_protein(anchor_path, anchor)
    _write_protein(mobile_path, mobile)
    anchor_ligand = anchor + np.asarray([0.1, 0.1, 0.1])
    mobile_ligand = anchor_ligand @ forward_rotation + shift
    result = protein_site_alignment(
        anchor_path, anchor_ligand, mobile_path, mobile_ligand,
        cutoff=1.0, minimum_sequence_identity=0.9, minimum_ca_pairs=3,
        maximum_rmsd=0.01, ambiguity_rmsd=0.001, equivalent_ligand_rmsd=0.01,
    )
    recovered = mobile @ np.asarray(result["rotation"]) + np.asarray(result["translation"])
    np.testing.assert_allclose(recovered, anchor, atol=1e-3)
    assert result["matched_pocket_ca_count"] == 4
    assert result["proper_rotation_determinant"] == pytest.approx(1.0)
    assert result["pocket_ca_rmsd_angstrom"] < 1e-3
