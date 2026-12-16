import pytest
import hashlib
import json
import sqlite3
from types import SimpleNamespace
from rdkit import Chem
from casf_benchmark.chembl_index.strict_stereo import StrictStereoPolicy, resolve_strict, unspecified, connectivity_key


@pytest.mark.parametrize("smiles", [
    "CCC(F)C=CC", "C[C@H](F)CC(O)Cl", "C/C=C/CC(O)Cl", "N=C(N)NCCC", "CC=N",
    "CN1[C@@H]2CC[C@@H]1CC(OC(=O)c1c[nH]c3ccccc13)C2",
    "NC1(C(=O)O)CC(=CP(=O)(O)O)C1", "CC(C(=O)O)=C1CCC(c2ccccc2)CC1",
    "COc1ccc2c(c1)c(C1=NCC3(CN4CCC3CC4)O1)cn2C", "CC12CN3CN(C1)C[C@](C)(C3)C2=NO",
    "[13CH3]C(F)Cl", "[NH3+][C@@H](C)C(=O)[O-]", "CC(=O)O",
    "CP(F)(Cl)(Br)I",
    "CCOC(=O)c1ccc(N(CCCCCCCCCCCP(Br)(c2ccccc2)(c2ccccc2)c2ccccc2)C(=O)OCc2ccccc2)cc1",
    "C=C1CC2(CCC3(CC2)CC(=C)C(=O)O3)OC1=O",
])
def test_strict_completion_round_trips_and_preserves_source(smiles):
    result = resolve_strict("test", smiles, StrictStereoPolicy())
    assert result == resolve_strict("test", smiles, StrictStereoPolicy())
    previous = Chem.GetUseLegacyStereoPerception()
    Chem.SetUseLegacyStereoPerception(False)
    try:
        original, completed = Chem.MolFromSmiles(smiles), Chem.MolFromSmiles(result["smiles"])
        assert unspecified(completed) == 0
        assert connectivity_key(original) == connectivity_key(completed)
        assert completed.HasSubstructMatch(original, useChirality=True)
    finally:
        Chem.SetUseLegacyStereoPerception(previous)


def test_known_achiral_and_explicit_inputs_unchanged():
    for smiles in ("CCO", "C[C@H](F)Cl", "C/C=C/C"):
        assert resolve_strict("test", smiles, StrictStereoPolicy())["smiles"] == smiles


@pytest.mark.parametrize("smiles", [
    "N=C(Nc1ccccc1)Nc1ccccc1",
    "O=[As]c1ccccc1",
    "CCCN(CCC)C1CCC(=C(C#N)C#N)CC1",
])
def test_nonrepresentable_potential_stereo_is_flagged_without_fake_markers(smiles):
    result = resolve_strict("test", smiles, StrictStereoPolicy())
    assert result["encodable_stereo_complete"] is True
    assert result["residual_nonrepresentable_stereo"] > 0
    assert result["residual_nonrepresentable_details"]
    assert result == resolve_strict("test", smiles, StrictStereoPolicy())


def test_stereo_perception_setting_restored():
    previous = Chem.GetUseLegacyStereoPerception()
    resolve_strict("test", "CCC(F)Cl", StrictStereoPolicy())
    assert Chem.GetUseLegacyStereoPerception() == previous


def test_invalid_smiles_and_invalid_policy_fail_closed():
    with pytest.raises(Exception):
        resolve_strict("test", "invalid", StrictStereoPolicy())
    with pytest.raises(ValueError):
        resolve_strict("test", "CCO", StrictStereoPolicy(candidate_cap=0))


def test_complete_index_preserves_every_record_and_flags_codec_limits(tmp_path, monkeypatch):
    from casf_benchmark.chembl_index import strict_stereo as module
    from casf_benchmark.chembl_index.builder import _create_output_schema, _qwen_tokens, _stereo_counts, load_index_policy
    monkeypatch.setattr(module.shutil, "disk_usage", lambda path: SimpleNamespace(free=100 * 2**30))
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    source_db = source_dir / "chembl34_generation_index.sqlite"
    connection = sqlite3.connect(source_db)
    _create_output_schema(connection)
    basic = Chem.MolToSmiles(Chem.MolFromSmiles("CC(F)C(C)O"))
    basic_id = "ch34_" + hashlib.sha256(basic.encode()).hexdigest()[:24]
    selected = resolve_strict(basic_id, basic, StrictStereoPolicy())["smiles"]
    texts = (basic, selected, "CCCCCC", "N=C(N)NCCC",
             "COc1ccc2c(c1)c(C1=NCC3(CN4CCC3CC4)O1)cn2C",
             "N=C(Nc1ccccc1)Nc1ccccc1")
    vocab = set()
    for index, text in enumerate(texts, 1):
        text = Chem.MolToSmiles(Chem.MolFromSmiles(text), canonical=True, isomericSmiles=True)
        mol = Chem.MolFromSmiles(text)
        digest = hashlib.sha256(text.encode()).hexdigest()
        ligand_id = "ch34_" + digest[:24]
        stereo = _stereo_counts(mol)
        row = (ligand_id, digest, text, Chem.MolToSmiles(mol,isomericSmiles=False),
               index, f"CHEMBL{index}", "SOURCEKEY", "C,N,O,F", Chem.GetFormalCharge(mol),
               mol.GetNumHeavyAtoms(), Chem.AddHs(mol).GetNumAtoms(), 0, 0, 0, 100.0,
               len(_qwen_tokens(text)), *stereo[:4], stereo[4])
        connection.execute("INSERT INTO ligands VALUES ("+",".join("?" for _ in row)+")", row)
        alias_columns = list(connection.execute("PRAGMA table_info(parent_aliases)"))
        alias = {r[1]:0 if r[3] else None for r in alias_columns}
        alias.update(parent_molregno=index,parent_chembl_id=f"CHEMBL{index}",ligand_id=ligand_id,source_canonical_smiles=text)
        connection.execute("INSERT INTO parent_aliases VALUES ("+",".join("?" for _ in alias)+")",tuple(alias.values()))
        vocab.update(_qwen_tokens(text))
    vocab -= {"[H]", "[N@]", "[N@@]"}
    connection.executemany("INSERT INTO metadata VALUES (?,?)",[("index_version",json.dumps("test-v1")),("policy",json.dumps(load_index_policy().serializable()))])
    connection.commit(); connection.execute("PRAGMA wal_checkpoint(TRUNCATE)"); connection.close()
    (source_dir / "qwen_fsq_vocab.json").write_text(json.dumps(sorted(vocab)))
    original_hash = module._sha256(source_db)
    output_dir = tmp_path / "completed"
    result = module.build_strict_index(source_dir,output_dir,workers=2,progress_every=0)
    assert result["source_records"] == result["records_independently_audited"] == 6
    assert result["parent_aliases"] == 6
    assert result["collapsed_duplicates"] >= 1
    assert result["unique_qwen_incompatible"] >= 1
    assert result["encodable_unresolved_stereo"] == 0
    assert result["residual_nonrepresentable_records"] == 1
    assert module._sha256(source_db) == original_hash
    with sqlite3.connect(output_dir / "chembl34_generation_index.sqlite") as output:
        assert output.execute("SELECT count(*) FROM record_assignments").fetchone()[0] == 6
        assert output.execute(
            "SELECT count(*) FROM ligands WHERE encodable_stereo_complete != 1"
        ).fetchone()[0] == 0
        assert output.execute(
            "SELECT count(*) FROM ligands WHERE residual_nonrepresentable_stereo > 0"
        ).fetchone()[0] == 1
    with pytest.raises(Exception,match="overwrite"):
        module.build_strict_index(source_dir,output_dir,workers=1)
