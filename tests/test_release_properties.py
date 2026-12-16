import numpy as np
import pyarrow as pa
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from casf_benchmark.analysis.common_protocol import common_energy
from casf_benchmark.validation.finalize_release_properties import (
    merge_summaries,
    sample_rows,
)
from casf_benchmark.validation.release_diversity import expected_clusters
from casf_benchmark.validation.release_properties import SHAPES, ensemble


def test_equal_budget_mixture_uses_fixed_pooled_cluster_assignments():
    # Two shared attempts in the first cluster, two method-specific singletons.
    sizes = [(1, 1), (1, 0), (0, 1)]
    assert expected_clusters(sizes, 2, 2, 0) == 2
    assert expected_clusters(sizes, 2, 0, 2) == 2
    assert expected_clusters(sizes, 2, 1, 1) == 1.75


@pytest.mark.parametrize("hydrogens", [False, True])
def test_fixed_geometry_ensemble_matches_individual_scoring(hydrogens):
    mol = Chem.AddHs(Chem.MolFromSmiles("C[C@H](O)CCCF"))
    AllChem.EmbedMultipleConfs(mol, numConfs=5, randomSeed=992)
    if not hydrogens:
        mol = Chem.RemoveHs(mol)
    coords = np.array([c.GetPositions() for c in mol.GetConformers()], dtype=np.float32)
    assert len(coords) == 5
    coords.flags.writeable = False
    prior = mol.ToBinary()
    shape, energies, codes, fallback = ensemble(mol, coords, verify=True)
    assert not fallback and not codes.any() and mol.ToBinary() == prior
    assert np.ptp(energies) > 0.1
    for i, x in enumerate(coords):
        ref = Chem.Mol(mol)
        ref.RemoveAllConformers()
        c = Chem.Conformer(len(x))
        c.SetPositions(x.astype(float))
        ref.AddConformer(c)
        assert energies[i] == pytest.approx(common_energy(ref)["energy"], abs=1e-8)
        expected = [fn(Chem.RemoveHs(ref)) for fn in SHAPES.values()]
        np.testing.assert_allclose(shape[i], expected, rtol=1e-6)


def test_merge_keeps_unsupported_and_unpaired_energies_distinct():
    index = pa.table(
        {
            "ligand_id": ["a", "b", "c"],
            "total_atom_count": [3, 4, 5],
            "qwen_valid": [2, 0, 1],
            "loqi_valid": [1, 0, 1],
        }
    )
    q = pa.table(
        {
            "ligand_id": ["b", "a", "c"],
            "template_smiles": ["B", "A", "C"],
            "parent_smiles": ["B", "A", "C"],
            "valid": [0, 2, 1],
            "scored": [0, 2, 1],
            "min_kcal_mol": [None, -3.0, 2.0],
            "ring_count": [0, 0, 1],
        }
    )
    l = pa.table(
        {
            "ligand_id": ["c", "a", "b"],
            "template_smiles": ["different", "A", "B"],
            "valid": [1, 1, 0],
            "scored": [1, 0, 0],
            "min_kcal_mol": [-4.0, None, None],
        }
    )
    merged = merge_summaries(index, q, l)
    assert merged["pool_min_kcal_mol"].to_pylist() == [-3.0, None, None]
    assert merged["templates_match_parent"].to_pylist() == [True, True, False]
    with pytest.raises(ValueError, match="Unmatched"):
        merge_summaries(index, q, l.slice(1))


def test_sample_projection_preserves_order_and_rejects_absent_attempts():
    table = pa.table(
        {
            "ligand_id": ["z", "z", "a"],
            "generator": ["loqi"] * 3,
            "attempt_id": pa.array([0, 7, 0], type=pa.uint32()),
            "energy": [3.0, 4.0, None],
        }
    )
    keys = table.take([2, 1]).drop(["energy"])
    assert sample_rows(table, keys).equals(table.take([2, 1]))
    with pytest.raises(ValueError, match="attempt"):
        sample_rows(table, keys.set_column(2, "attempt_id", pa.array([0, 3])))
