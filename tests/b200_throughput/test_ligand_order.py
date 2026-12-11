import pytest

from core import shard_rows


def test_atom_order_preserves_fixed_ownership_and_stable_ties():
    rows=[{'topology_id':str(i), 'generator_prompt_smiles':s} for i,s in enumerate(
        ['CCC','CC','C','CCCC','C','CC','CCC','C','CC','C','CC','CC'])]
    ordered=[]
    for rank in range(4):
        assert shard_rows(rows,rank)==rows[rank::4]
        shard=shard_rows(rows,rank,'atom_count')
        assert {r['topology_id'] for r in shard}=={r['topology_id'] for r in rows[rank::4]}
        counts=[len(r['generator_prompt_smiles']) for r in shard]
        assert counts==sorted(counts)
        ordered.extend(shard)
    assert len(ordered)==len(rows) and len({r['topology_id'] for r in ordered})==len(rows)
    assert [r['topology_id'] for r in shard_rows(rows,1,'atom_count')]==['9','1','5']


def test_unknown_order_and_invalid_frozen_smiles_are_rejected():
    with pytest.raises(ValueError,match='Unknown ligand order'):
        shard_rows([],0,'unknown')
    with pytest.raises(ValueError,match='invalid frozen ligand'):
        shard_rows([{'topology_id':'broken','generator_prompt_smiles':'bad-smiles'}],0,'atom_count')
