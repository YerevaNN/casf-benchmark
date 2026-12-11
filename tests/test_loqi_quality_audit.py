import importlib.util
from pathlib import Path

import numpy as np
import pytest

from casf_benchmark.pilot.schema import ATTEMPT_DTYPE, plan_attempts


SCRIPT = Path(__file__).parents[1] / "scripts/audit_loqi_optimization_quality.py"
SPEC = importlib.util.spec_from_file_location("loqi_quality_audit", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def _row(identity="ligand-a"):
    return {
        "topology_id": identity,
        "generator_prompt_smiles": "CCO",
        "heavy_atom_count": "3",
        "total_atom_count": "9",
    }


def test_cohort_mapping_uses_identity_and_rejects_changed_topology():
    cohort = [_row("b"), _row("a")]
    full = [_row("c"), _row("a"), _row("b")]
    assert MODULE._map_cohort_to_workload(cohort, full) == {2: 0, 1: 1}
    full[1]["generator_prompt_smiles"] = "COC"
    with pytest.raises(ValueError, match="generator_prompt_smiles"):
        MODULE._map_cohort_to_workload(cohort, full)


def test_comparison_prefix_checks_seeds_and_preserves_original_records():
    row = _row()
    records = np.zeros(5, dtype=ATTEMPT_DTYPE)
    records["target_ordinal"] = 543
    records["attempt_index"] = np.arange(5)
    records["seed"] = [
        spec.seed for spec in plan_attempts([row], method="loqi", n_attempts=5)
    ]
    original = records.copy()
    metadata = {"targets": [{"topology_id": "ligand-a", "target_ordinal": 543}]}
    prefix = MODULE._comparison_prefix(
        metadata, records, row, original=543, target=0, size=3
    )
    assert np.array_equal(prefix["attempt_index"], [0, 1, 2])
    assert np.all(prefix["target_ordinal"] == 0)
    assert np.array_equal(records, original)
    records["seed"][1] = 0
    with pytest.raises(ValueError, match="seeds"):
        MODULE._comparison_prefix(
            metadata, records, row, original=543, target=0, size=3
        )


def test_quality_comparison_rejects_a_missing_ligand():
    records = np.zeros(1, dtype=ATTEMPT_DTYPE)
    coords = {0: np.zeros((3, 3), dtype=np.float32)}
    baseline = {4: (records, coords), 9: (records, coords)}
    observed = MODULE._compare(baseline, {4: (records, coords)})
    assert observed["attempt_identities_equal"] is False


def test_remapped_shards_ignore_partial_and_require_every_cohort_ligand(tmp_path):
    complete = tmp_path / "slot0/workers/worker/shards/target_0543_rep_00"
    complete.mkdir(parents=True)
    (complete / "shard.json").write_text("{}")
    assert MODULE._remapped_candidate_shards(tmp_path, 0, {543: 0}) == {0: complete}
    partial = tmp_path / "slot1/workers/worker/shards/target_0630_rep_00"
    partial.mkdir(parents=True)
    with pytest.raises(ValueError, match="every frozen-cohort ligand"):
        MODULE._remapped_candidate_shards(tmp_path, 0, {543: 0, 630: 1})
