from rdkit import Chem

from casf_benchmark.chembl_index.builder import _qwen_tokens
from casf_benchmark.chembl_index.stereo import (
    _make_qwen_compatible,
    resolve_one_stereoisomer,
)


def _unspecified(smiles: str) -> tuple[int, int]:
    mol = Chem.MolFromSmiles(smiles)
    atom = bond = 0
    for stereo in Chem.FindPotentialStereo(mol):
        if stereo.specified == Chem.StereoSpecified.Specified:
            continue
        if stereo.type == Chem.StereoType.Atom_Tetrahedral:
            atom += 1
        elif stereo.type == Chem.StereoType.Bond_Double:
            bond += 1
    return atom, bond


def test_resolve_one_stereoisomer_is_deterministic() -> None:
    first = resolve_one_stereoisomer("source", "CCC(F)C=CC")
    second = resolve_one_stereoisomer("source", "CCC(F)C=CC")

    assert first == second
    assert first.changed
    assert _unspecified(first.resolved_smiles) == (0, 0)
    assert "@" in first.resolved_smiles
    assert "/" in first.resolved_smiles or "\\" in first.resolved_smiles


def test_resolve_preserves_existing_assignment() -> None:
    source = "C[C@H](F)CC(O)Cl"
    result = resolve_one_stereoisomer("source", source)

    source_mol = Chem.MolFromSmiles(source)
    resolved_mol = Chem.MolFromSmiles(result.resolved_smiles)
    source_centers = dict(Chem.FindMolChiralCenters(source_mol, includeUnassigned=True))
    resolved_centers = dict(Chem.FindMolChiralCenters(resolved_mol, includeUnassigned=True))
    assigned_source = {index: value for index, value in source_centers.items() if value != "?"}

    assert assigned_source
    assert all(resolved_centers[index] == value for index, value in assigned_source.items())
    assert _unspecified(result.resolved_smiles) == (0, 0)


def test_unencodable_potential_stereo_is_audited() -> None:
    result = resolve_one_stereoisomer("source", "N=C(N)NCCC")

    assert result.assignment_method == "no_smiles_encodable_assignment"
    assert result.residual_unencodable_double_bond_stereo == 1
    assert result.resolved_smiles == result.source_smiles


def test_unsupported_invented_atom_stereo_is_removed() -> None:
    source = "COc1ccc2c(c1)c(C1=NCC3(CN4CCC3CC4)O1)cn2C"
    resolution = resolve_one_stereoisomer("source", source)
    vocabulary = frozenset(
        token
        for token in _qwen_tokens(resolution.resolved_smiles)
        if token not in {"[N@]", "[N@@]"}
    ) | {"[C@]", "[C@@]", "[C@H]", "[C@@H]"}

    compatible = _make_qwen_compatible(resolution, vocabulary)

    assert not ({"[N@]", "[N@@]"} & set(_qwen_tokens(compatible.resolved_smiles)))
    assert compatible.assignment_method == "rdkit_deterministic_with_model_residual"

