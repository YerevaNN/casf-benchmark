import importlib.util
from pathlib import Path
from types import SimpleNamespace


SCRIPT = Path(__file__).parents[1] / "scripts" / "run_loqi_mixed_batch_screen.py"
SPEC = importlib.util.spec_from_file_location("run_loqi_mixed_batch_screen", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def _spec(name, atoms):
    return SimpleNamespace(name=name, total_atom_count=atoms)


def test_pack_groups_preserves_order_and_obeys_both_limits():
    groups = [
        [_spec("a0", 10), _spec("a1", 10)],
        [_spec("b0", 20), _spec("b1", 20)],
    ]
    batches = MODULE._pack_groups(groups, cost_limit=500, max_graphs=3)
    assert [[spec.name for spec in batch] for batch in batches] == [
        ["a0", "a1"],
        ["b0"],
        ["b1"],
    ]
    assert all(
        sum(spec.total_atom_count**2 for spec in batch) <= 500
        for batch in batches
    )
    assert all(len(batch) <= 3 for batch in batches)


def test_pack_groups_rejects_a_graph_larger_than_cost_capacity():
    try:
        MODULE._pack_groups([[_spec("large", 30)]], cost_limit=899, max_graphs=1)
    except ValueError as exc:
        assert "single graph cost" in str(exc)
    else:
        raise AssertionError("oversized graph was accepted")


def test_partition_indexes_balances_and_covers_targets_once():
    rows = [{"total_atom_count": str(10 + index)} for index in range(17)]
    shards = MODULE._partition_indexes(list(range(17)), rows, 4)
    assert sorted(index for shard in shards for index in shard) == list(range(17))
    assert len({index for shard in shards for index in shard}) == 17
    loads = [
        sum(int(rows[index]["total_atom_count"]) ** 2 for index in shard)
        for shard in shards
    ]
    assert max(loads) - min(loads) < 26**2


def test_all_workload_panel_requires_frozen_checksum():
    rows = [{"total_atom_count": "20"} for _ in range(5)]
    digest = MODULE.hashlib.sha256(b"0,1,2,3,4").hexdigest()
    plan = {
        "panel": {
            "algorithm": "all_workload_target_indexes_v1",
            "size": 5,
            "target_indexes_sha256": digest,
        }
    }
    assert MODULE._panel_indexes(plan, rows) == [0, 1, 2, 3, 4]


def test_generate_cohort_passes_multiple_topologies_in_one_call():
    rows = [
        {
            "topology_id": "topology-a",
            "generator_prompt_smiles": "CC",
            "heavy_atom_count": "2",
            "total_atom_count": "8",
            "rotatable_bond_count": "0",
        },
        {
            "topology_id": "topology-b",
            "generator_prompt_smiles": "CCC",
            "heavy_atom_count": "3",
            "total_atom_count": "11",
            "rotatable_bond_count": "0",
        },
    ]
    observed = []

    def generate(specs):
        observed.append(specs)
        return [SimpleNamespace(spec=spec) for spec in specs]

    results, generation_seconds = MODULE._generate_cohort(
        rows,
        attempts=3,
        generate=generate,
    )

    assert len(observed) == 1
    assert len(observed[0]) == 6
    assert {spec.topology_id for spec in observed[0]} == {
        "topology-a",
        "topology-b",
    }
    assert [result.spec for result in results] == observed[0]
    assert generation_seconds >= 0
