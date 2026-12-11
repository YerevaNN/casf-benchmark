import pytest

from casf_benchmark.final_generation.qualification import row_sha256, validate_qualification, validate_rows


def test_four_ranks_cannot_use_production_campaign():
    with pytest.raises(ValueError, match="eight workers"):
        validate_qualification({"generation": {"world_size": 4}}, {"world_size": 8})


def test_qualification_rejects_modified_source_smiles():
    original = {"topology_id": "ch34_test", "generator_prompt_smiles": "CC", "worker_rank": "0", "rank_sequence": "19"}
    row = {**original, "rank_sequence": "0", "qualification_source_job": "0", "qualification_source_rank": "0",
           "qualification_source_sequence": "19", "qualification_source_row_sha256": row_sha256(original)}
    validate_rows([row])
    row["generator_prompt_smiles"] = "CCC"
    with pytest.raises(ValueError, match="source row changed"):
        validate_rows([row])
