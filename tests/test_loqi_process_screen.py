import importlib.util
import json
from pathlib import Path


SCRIPT = Path(__file__).parents[1] / "scripts" / "run_loqi_process_screen.py"
SPEC = importlib.util.spec_from_file_location("run_loqi_process_screen", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def _rows(count=100):
    return [
        {
            "selection_rank": str(index + 1),
            "topology_id": f"ligand-{index}",
            "total_atom_count": str(10 + index),
        }
        for index in range(count)
    ]


def test_quantile_panel_includes_range_and_is_deterministic():
    rows = _rows()
    assert MODULE._quantile_panel(rows, 4) == [0, 33, 66, 99]
    assert MODULE._quantile_panel(rows, 4) == MODULE._quantile_panel(rows, 4)


def test_bf16_compiled_diagnostic_seals_two_pass_configs():
    root = SCRIPT.parents[1]
    plan = json.loads((root / "deployment/experiments/loqi_bf16_egnn_compiled_diagnostic_v1.json").read_text())
    assert plan["repetitions"] == 2
    assert plan["required_config"]["execution"] == "compile_dynamics"
    assert plan["panel"]["target_indexes"] == [53, 75, 14]
    for candidate in plan["candidates"]:
        config = root / "deployment" / candidate["generator_config"]
        assert MODULE._sha256(config) == candidate["generator_config_sha256"]
        assert candidate["process_count"] == 1
    for candidate in plan["candidates"][1:]:
        assert candidate["required_config"]["precision_scope"] == "dit_egnn_features"
        assert candidate["required_config"]["bf16_reduced_precision_reduction"] is False


def test_bf16_all_linears_diagnostic_exposes_coordinate_precision_scope():
    root = SCRIPT.parents[1]
    plan = json.loads((root / "deployment/experiments/loqi_bf16_all_linears_compiled_diagnostic_v1.json").read_text())
    assert plan["repetitions"] == 2
    assert plan["required_config"]["coordinate_head_implementation"] == "upstream_separate"
    for candidate in plan["candidates"]:
        config = root / "deployment" / candidate["generator_config"]
        assert MODULE._sha256(config) == candidate["generator_config_sha256"]
    for candidate in plan["candidates"][1:]:
        assert candidate["required_config"]["precision_scope"] == "all_dynamics_linears"
        assert candidate["required_config"]["bf16_reduced_precision_reduction"] is False


def test_fused_bf16_diagnostics_preserve_small_conditioning_and_seal_configs():
    root = SCRIPT.parents[1]
    for scope in ("dit", "all"):
        plan = json.loads((root / f"deployment/experiments/loqi_triton_bf16x3_{scope}_diagnostic_v1.json").read_text())
        assert plan["repetitions"] == 2
        assert len(plan["candidates"]) == 2
        candidate = plan["candidates"][1]
        assert candidate["required_config"]["precision_linear_implementation"] == "triton_bf16x3_fp32_output"
        assert candidate["required_config"]["precision_linear_minimum_rows"] == 1024
        for candidate in plan["candidates"]:
            config = root / "deployment" / candidate["generator_config"]
            assert MODULE._sha256(config) == candidate["generator_config_sha256"]


def test_factored_fp32_full_cohort_plan_shards_shapes_without_changing_sampling():
    root = SCRIPT.parents[1]
    for version in (1, 2):
        plan = json.loads((root / f"deployment/experiments/loqi_factored_message_full100_v{version}.json").read_text())
        assert plan["experiment_id"] == f"loqi-factored-message-full100-v{version}"
        assert plan["panel"]["size"] == 100 and plan["repetitions"] == 2
        assert plan["attempts_per_ligand"] == 200
        assert plan["required_config"]["precision"] == "float32"
        assert plan["required_config"]["n_steps"] == 25
        for slot, candidate in enumerate(plan["candidates"]):
            assert candidate["slot"] == slot
            assert candidate["panel_shard"] == dict(count=4, index=slot, strategy="group_total_atom_count_v1")
            assert MODULE._sha256(root / "deployment" / candidate["generator_config"]) == candidate["generator_config_sha256"]


def test_factored_dit_plan_isolates_one_change_and_seals_full_cohort():
    root = SCRIPT.parents[1]
    plan = json.loads((root / "deployment/experiments/loqi_factored_dit_full100_v1.json").read_text())
    assert plan["panel"]["size"] == 100 and plan["repetitions"] == 2
    assert plan["attempts_per_ligand"] == 200
    assert plan["required_config"]["precision"] == "float32"
    assert plan["required_config"]["n_steps"] == 25
    assert plan["required_config"]["egnn_message_projection"] == "upstream_concat"
    assert plan["required_config"]["dit_message_projection"] == "factored_invariant_fp32"
    for slot, candidate in enumerate(plan["candidates"]):
        assert candidate["slot"] == slot
        assert candidate["panel_shard"] == dict(count=4, index=slot, strategy="group_total_atom_count_v1")
        assert MODULE._sha256(root / "deployment" / candidate["generator_config"]) == candidate["generator_config_sha256"]


def test_all_workload_panel_requires_frozen_index_checksum():
    rows = _rows(5)
    digest = MODULE.hashlib.sha256(b"0,1,2,3,4").hexdigest()
    panel = MODULE._panel_from_plan(
        rows,
        {
            "algorithm": "all_workload_target_indexes_v1",
            "size": 5,
            "target_indexes_sha256": digest,
        },
    )
    assert panel == [0, 1, 2, 3, 4]


def test_factored_combination_preserves_sampling_and_full_cohort():
    root = SCRIPT.parents[1]
    single = json.loads((root / "deployment/experiments/loqi_factored_dit_full100_v1.json").read_text())
    combined = json.loads((root / "deployment/experiments/loqi_factored_both_full100_v1.json").read_text())
    assert combined["panel"] == single["panel"]
    assert combined["workload_sha256"] == single["workload_sha256"]
    assert combined["attempts_per_ligand"] == 200 and combined["repetitions"] == 2
    expected = dict(single["required_config"], egnn_message_projection="factored_invariant_fp32")
    assert combined["required_config"] == expected
    for slot, candidate in enumerate(combined["candidates"]):
        assert candidate["slot"] == slot
        assert candidate["panel_shard"] == single["candidates"][slot]["panel_shard"]
        assert MODULE._sha256(root / "deployment" / candidate["generator_config"]) == candidate["generator_config_sha256"]


def test_factored_production_configs_only_add_200_request_chunking():
    import yaml

    root = SCRIPT.parents[1] / "deployment/configs"
    for scope in ("dit", "both"):
        screen = yaml.safe_load((root / f"firebird_loqi_opt_factored_{scope}_compile_v1.yaml").read_text())
        production = yaml.safe_load((root / f"firebird_loqi_opt_factored_{scope}_prod200_v1.yaml").read_text())
        assert production == dict(screen, benchmark_request_chunk_size=200)


def test_factored_million_plan_preserves_primary_ligands_and_attempt_budget():
    import yaml

    root = SCRIPT.parents[1]
    previous = json.loads((root / "deployment/experiments/loqi_million_benchmark_v2.json").read_text())
    plan = json.loads((root / "deployment/experiments/loqi_million_benchmark_v3.json").read_text())
    assert plan["panel"] == previous["panel"]
    assert plan["workload_sha256"] == previous["workload_sha256"]
    assert plan["attempts_per_ligand"] == 1000 and plan.get("repetitions", 1) == 1
    assert plan["warmup_target_index"] == previous["warmup_target_index"]
    assert plan["reference_benchmark"]["allocated_wall_seconds"] == 4970
    expected = dict(previous["required_config"], dit_message_projection="factored_invariant_fp32", egnn_message_projection="factored_invariant_fp32")
    assert plan["required_config"] == expected
    for slot, candidate in enumerate(plan["candidates"]):
        assert candidate["slot"] == slot
        assert candidate["panel_shard"] == previous["candidates"][slot]["panel_shard"]
        path = root / "deployment" / candidate["generator_config"]
        assert MODULE._sha256(path) == candidate["generator_config_sha256"]
        config = yaml.safe_load(path.read_text())
        assert all(config[field] == value for field, value in plan["required_config"].items())


def test_four_gpu_retry_keeps_the_qualified_million_workload_unchanged():
    root = SCRIPT.parents[1] / "deployment/experiments"
    previous = json.loads((root / "loqi_million_benchmark_v3.json").read_text())
    retry = json.loads((root / "loqi_million_benchmark_v4.json").read_text())
    for field in ("workload_sha256", "attempts_per_ligand", "warmup_target_index", "panel", "required_config", "required_quality_screen", "reference_benchmark"):
        assert retry[field] == previous[field]
    assert retry["resource_contract"]["allocated_gpu_count"] == 4
    assert retry["resource_contract"]["node_name"] == "b200-4c"
    assert retry["resource_contract"]["cancelled_startup_sealed_ligands"] == 0
    for old, new in zip(previous["candidates"], retry["candidates"]):
        expected = dict(old, candidate_id=old["candidate_id"].replace("-v3-", "-v4-"))
        assert new == expected


def test_panel_shards_are_disjoint_and_cover_all_targets():
    rows = _rows(17)
    shards = MODULE._partition_panel(list(range(17)), rows, 4)
    assert sorted(index for shard in shards for index in shard) == list(range(17))
    assert len({index for shard in shards for index in shard}) == 17


def test_partition_covers_panel_once_and_balances_expensive_targets():
    rows = _rows(16)
    panel = list(range(16))
    partitions = MODULE._partition_panel(panel, rows, 4)
    assert sorted(index for group in partitions for index in group) == panel
    assert all(partitions)
    loads = [sum(int(rows[index]["total_atom_count"]) ** 2 for index in group) for group in partitions]
    assert max(loads) - min(loads) < max(int(row["total_atom_count"]) ** 2 for row in rows)


def test_atom_count_partition_never_splits_a_compiled_shape():
    rows = [
        {
            "selection_rank": str(index + 1),
            "topology_id": f"ligand-{index}",
            "total_atom_count": str(20 + index % 8),
        }
        for index in range(32)
    ]
    panel = list(range(len(rows)))
    partitions = MODULE._partition_panel_by_atom_count(panel, rows, 4)

    assert sorted(index for group in partitions for index in group) == panel
    assert all(partitions)
    destinations = {}
    for destination, indexes in enumerate(partitions):
        for index in indexes:
            destinations.setdefault(rows[index]["total_atom_count"], set()).add(
                destination
            )
    assert all(len(value) == 1 for value in destinations.values())
    assert partitions == MODULE._partition_panel_by_atom_count(panel, rows, 4)


def test_atom_count_partition_balances_group_costs():
    rows = [
        {
            "selection_rank": str(index + 1),
            "topology_id": f"ligand-{index}",
            "total_atom_count": str(atom_count),
        }
        for index, atom_count in enumerate([10, 10, 20, 20, 30, 30, 40, 40])
    ]
    partitions = MODULE._partition_panel_by_atom_count(list(range(8)), rows, 2)
    loads = [
        sum(int(rows[index]["total_atom_count"]) ** 2 for index in indexes)
        for indexes in partitions
    ]

    assert max(loads) - min(loads) <= 2 * 20**2


def test_validate_report_requires_exact_attempt_accounting(tmp_path):
    report_path = tmp_path / "benchmark.json"
    payload = {
        "status": "complete",
        "method": "loqi",
        "target_indexes": [2, 5],
        "attempts_per_target": 200,
        "repetitions": 1,
        "workload_sha256": "abc",
        "config": {"precision": "float32", "n_steps": 25},
        "summary": {"attempts": 400},
        "results": [],
    }
    report_path.write_text(json.dumps(payload))
    observed = MODULE._validate_report(
        report_path,
        expected_indexes=[2, 5],
        attempts=200,
        repetitions=1,
        required_config={"precision": "float32", "n_steps": 25},
        workload_sha256="abc",
    )
    assert observed == payload

    payload["summary"]["attempts"] = 399
    report_path.write_text(json.dumps(payload))
    try:
        MODULE._validate_report(
            report_path,
            expected_indexes=[2, 5],
            attempts=200,
            repetitions=1,
            required_config={"precision": "float32", "n_steps": 25},
            workload_sha256="abc",
        )
    except MODULE.ScreenError:
        pass
    else:
        raise AssertionError("incomplete attempt accounting was accepted")


def test_coordinate_fusion_compile_plan_seals_two_pass_configs():
    plan_path = (
        SCRIPT.parents[1]
        / "deployment"
        / "experiments"
        / "loqi_coordinate_fusion_compile_screen_v1.json"
    )
    plan = json.loads(plan_path.read_text())

    assert plan["repetitions"] == 2
    assert [candidate["slot"] for candidate in plan["candidates"]] == [0, 1, 2, 3]
    assert [
        candidate["required_config"]["execution"]
        for candidate in plan["candidates"]
    ] == ["eager", "eager", "compile_dynamics", "cuda_graph"]
    for candidate in plan["candidates"]:
        config = plan_path.parent.parent / candidate["generator_config"]
        assert MODULE._sha256(config) == candidate["generator_config_sha256"]


def test_time_conditioning_cache_plan_pairs_eager_and_compiled_controls():
    plan_path = (
        SCRIPT.parents[1]
        / "deployment"
        / "experiments"
        / "loqi_time_conditioning_cache_screen_v1.json"
    )
    plan = json.loads(plan_path.read_text())

    assert plan["repetitions"] == 2
    assert [candidate["slot"] for candidate in plan["candidates"]] == [0, 1, 2, 3]
    assert [
        (
            candidate["required_config"]["execution"],
            candidate["required_config"]["time_embedding_cache"],
        )
        for candidate in plan["candidates"]
    ] == [
        ("eager", "upstream"),
        ("eager", "batch_size"),
        ("compile_dynamics", "upstream"),
        ("compile_dynamics", "batch_size"),
    ]
    assert plan["required_config"]["time_embedding_cache_entries"] == 4
    for candidate in plan["candidates"]:
        config = plan_path.parent.parent / candidate["generator_config"]
        assert MODULE._sha256(config) == candidate["generator_config_sha256"]


def test_dynamic_compile_plan_seals_static_and_dynamic_modes():
    plan_path = (
        SCRIPT.parents[1]
        / "deployment"
        / "experiments"
        / "loqi_dynamic_compile_screen_v1.json"
    )
    plan = json.loads(plan_path.read_text())

    assert plan["repetitions"] == 2
    assert [candidate["slot"] for candidate in plan["candidates"]] == [0, 1, 2, 3]
    assert [
        candidate["required_config"]["compile_dynamic"]
        for candidate in plan["candidates"]
    ] == [False, True, True, True]
    assert [
        candidate["required_config"].get("compile_mode")
        for candidate in plan["candidates"]
    ] == [None, None, "reduce-overhead", "max-autotune-no-cudagraphs"]
    for candidate in plan["candidates"]:
        config = plan_path.parent.parent / candidate["generator_config"]
        assert MODULE._sha256(config) == candidate["generator_config_sha256"]


def test_recompile_limit_plan_seals_static_limit_screen():
    plan_path = (
        SCRIPT.parents[1]
        / "deployment"
        / "experiments"
        / "loqi_recompile_limit_screen_v1.json"
    )
    plan = json.loads(plan_path.read_text())

    assert plan["repetitions"] == 2
    assert [candidate["slot"] for candidate in plan["candidates"]] == [0, 1, 2, 3]
    assert plan["required_config"]["compile_dynamic"] is False
    assert [
        candidate["required_config"]["compile_recompile_limit"]
        for candidate in plan["candidates"]
    ] == [8, 16, 32, 64]
    for candidate in plan["candidates"]:
        config = plan_path.parent.parent / candidate["generator_config"]
        assert MODULE._sha256(config) == candidate["generator_config_sha256"]


def test_recompile_limit128_plan_pairs_selected_control_and_candidate():
    plan_path = (
        SCRIPT.parents[1]
        / "deployment"
        / "experiments"
        / "loqi_recompile_limit128_screen_v1.json"
    )
    plan = json.loads(plan_path.read_text())

    assert plan["repetitions"] == 2
    assert [candidate["slot"] for candidate in plan["candidates"]] == [0, 1]
    assert plan["required_config"]["compile_dynamic"] is False
    assert [
        candidate["required_config"]["compile_recompile_limit"]
        for candidate in plan["candidates"]
    ] == [64, 128]
    for candidate in plan["candidates"]:
        config = plan_path.parent.parent / candidate["generator_config"]
        assert MODULE._sha256(config) == candidate["generator_config_sha256"]


def test_million_v2_plan_seals_selected_config_and_grouped_shards():
    plan_path = (
        SCRIPT.parents[1]
        / "deployment"
        / "experiments"
        / "loqi_million_benchmark_v2.json"
    )
    plan = json.loads(plan_path.read_text())

    assert plan["attempts_per_ligand"] == 1000
    assert plan["panel"]["size"] == 1000
    assert plan["required_config"]["benchmark_request_chunk_size"] == 200
    assert plan["required_config"]["execution"] == "compile_dynamics"
    assert plan["required_config"]["compile_recompile_limit"] == 64
    assert plan["required_config"]["precision"] == "float32"
    assert [candidate["slot"] for candidate in plan["candidates"]] == [0, 1, 2, 3]
    assert all(
        candidate["panel_shard"]["strategy"] == "group_total_atom_count_v1"
        for candidate in plan["candidates"]
    )
    for candidate in plan["candidates"]:
        config = plan_path.parent.parent / candidate["generator_config"]
        assert MODULE._sha256(config) == candidate["generator_config_sha256"]


def test_bf16_diagnostic_seals_precision_scopes_and_one_gpu_workers():
    plan_path = (
        SCRIPT.parents[1] / "deployment/experiments/loqi_bf16_scoped_diagnostic_v1.json"
    )
    plan = json.loads(plan_path.read_text())
    assert plan["panel"]["size"] == 3
    assert plan["attempts_per_ligand"] == 200
    assert [candidate["required_config"].get("precision_scope") for candidate in plan["candidates"]] == [
        None, "full_model", "dit_ffn", "dit_features"
    ]
    assert all(candidate["process_count"] == 1 for candidate in plan["candidates"])
    for candidate in plan["candidates"]:
        config = plan_path.parent.parent / candidate["generator_config"]
        assert MODULE._sha256(config) == candidate["generator_config_sha256"]


def test_bf16_fp32_output_diagnostic_seals_accuracy_levels():
    plan_path = SCRIPT.parents[1] / "deployment/experiments/loqi_bf16_fp32_output_diagnostic_v1.json"
    plan = json.loads(plan_path.read_text())
    assert [c["required_config"].get("precision_linear_implementation") for c in plan["candidates"]] == [
        None, "bf16_fp32_output", "bf16x3_fp32_output", "bf16x6_fp32_output"
    ]
    for candidate in plan["candidates"]:
        config = plan_path.parent.parent / candidate["generator_config"]
        assert MODULE._sha256(config) == candidate["generator_config_sha256"]
    assert all(c["required_config"]["bf16_reduced_precision_reduction"] is False for c in plan["candidates"][1:])
