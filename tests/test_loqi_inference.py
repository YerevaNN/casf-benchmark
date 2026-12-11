from __future__ import annotations

from collections import defaultdict
from types import MethodType, SimpleNamespace

import numpy as np
import pytest

from casf_benchmark.pilot.loqi import (
    LoqiGenerator,
    _group_by_atom_bucket,
    effective_batch_size,
    generation_config,
)
from casf_benchmark.pilot.loqi_graph import prepare_molecule
from casf_benchmark.pilot.schema import (
    AttemptDetail,
    AttemptResult,
    AttemptSpec,
    AttemptStatus,
)


def _spec(
    ordinal: int,
    attempt: int,
    *,
    topology: str | None = None,
    total_atoms: int = 9,
) -> AttemptSpec:
    return AttemptSpec(
        target_ordinal=ordinal,
        topology_id=topology or f"mol-{ordinal}",
        smiles="CCO",
        attempt_index=attempt,
        seed=1000 + ordinal * 10 + attempt,
        heavy_atom_count=3,
        total_atom_count=total_atoms,
        prompt_atom_count=3,
    )


def test_loqi_capacity_uses_explicit_h_total_atom_count():
    prepared = prepare_molecule("CCO", add_hs=True)
    assert prepared.error is None
    assert prepared.molecule.GetNumAtoms() == 9
    assert effective_batch_size(9, 512, max_batch_size=2048) == 2048
    assert effective_batch_size(50, 512, max_batch_size=2048) == 512
    assert effective_batch_size(100, 512, max_batch_size=2048) == 128


def test_molecule_preparation_rejects_unsupported_elements():
    prepared = prepare_molecule("[Na+]", add_hs=True)
    assert prepared.molecule is None
    assert "Unsupported element" in prepared.error


def test_atom_buckets_are_deterministic_but_output_order_is_preserved():
    specs = [
        _spec(3, 0, total_atoms=60),
        _spec(1, 0, total_atoms=9),
        _spec(3, 1, total_atoms=60),
        _spec(2, 0, total_atoms=30),
    ]
    groups = _group_by_atom_bucket(specs, 8)
    assert [group[0].target_ordinal for group in groups] == [1, 2, 3]

    generator = LoqiGenerator.__new__(LoqiGenerator)
    generator.config = {"atom_bucket_width": 8}
    processed = []

    def fake_generate(self, group, *, record_timing):
        assert record_timing is True
        processed.append(group[0].target_ordinal)
        return [
            AttemptResult(spec, AttemptStatus.SUCCESS, AttemptDetail.NONE, None)
            for spec in group
        ]

    generator._generate_molecule = MethodType(fake_generate, generator)
    results = generator.generate(specs)
    assert processed == [1, 2, 3]
    assert [result.spec for result in results] == specs


def test_manifest_explicit_h_mismatch_fails_every_attempt_before_sampling():
    generator = LoqiGenerator.__new__(LoqiGenerator)
    generator.config = {
        "add_hs": True,
        "reference_batch_size": 768,
        "reference_size": 50,
        "max_batch_size": 2048,
        "graph_preparation": "invariant_reuse",
        "use_stereo_bonds": True,
    }
    generator._numeric_metrics = defaultdict(float)
    generator._effective_batches = {}
    results = generator._generate_molecule(
        [_spec(0, 0, total_atoms=8), _spec(0, 1, total_atoms=8)],
        record_timing=True,
    )
    assert [result.spec.attempt_index for result in results] == [0, 1]
    assert all(result.status is AttemptStatus.ATOM_COUNT_MISMATCH for result in results)
    assert all("explicit-H count=9" in result.error for result in results)


def test_loqi_options_freeze_steps_and_explicit_fallback_policies():
    generator = LoqiGenerator.__new__(LoqiGenerator)
    generator.config = {
        "n_steps": 24,
        "graph_preparation": "invariant_reuse",
        "sampler_implementation": "upstream",
        "dynamics_dispatch": "upstream",
        "dynamics_wrapper": "upstream",
        "dynamics_layout": "flattened_edges",
        "self_conditioning_dispatch": "upstream",
        "attention_implementation": "upstream_masked_flat",
        "dit_message_aggregation": "upstream_scatter",
        "egnn_coordinate_aggregation": "upstream_scatter",
        "coordinate_normalization_implementation": "upstream_scatter",
        "coordinate_head_implementation": "upstream_separate",
        "static_embedding_cache": "upstream",
        "egnn_graph_reduction": "upstream_flat_nodes",
        "normalization_implementation": "upstream_scatter",
        "execution": "eager",
        "precision": "float32",
        "compile_failure_policy": "fail",
        "oom_fallback_policy": "fail_attempts",
    }
    with pytest.raises(ValueError, match="exactly 25"):
        generator._validate_options()
    generator.config["n_steps"] = 25
    generator.config["compile_failure_policy"] = "eager"
    with pytest.raises(ValueError, match="separate run"):
        generator._validate_options()
    generator.config["compile_failure_policy"] = "fail"
    generator.config["oom_fallback_policy"] = "shrink_silently"
    with pytest.raises(ValueError, match="fail_attempts"):
        generator._validate_options()


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("sampler_implementation", "approximate", "sampler_implementation"),
        ("dynamics_dispatch", "latest_weights", "dynamics_dispatch"),
        ("dynamics_wrapper", "none", "dynamics_wrapper"),
        ("dynamics_layout", "ragged", "dynamics_layout"),
        (
            "self_conditioning_dispatch",
            "latest_weights",
            "self_conditioning_dispatch",
        ),
        ("attention_implementation", "global_dense", "attention_implementation"),
        ("dit_message_aggregation", "segment", "dit_message_aggregation"),
        (
            "egnn_coordinate_aggregation",
            "segment",
            "egnn_coordinate_aggregation",
        ),
        (
            "coordinate_normalization_implementation",
            "batch",
            "coordinate_normalization_implementation",
        ),
        (
            "coordinate_head_implementation",
            "combined",
            "coordinate_head_implementation",
        ),
        ("static_embedding_cache", "all", "static_embedding_cache"),
        ("time_embedding_cache", "global", "time_embedding_cache"),
        ("egnn_graph_reduction", "intended", "egnn_graph_reduction"),
        (
            "normalization_implementation",
            "batch_norm",
            "normalization_implementation",
        ),
    ],
)
def test_loqi_optimized_paths_reject_undeclared_semantics(key, value, message):
    generator = LoqiGenerator.__new__(LoqiGenerator)
    generator.config = {
        "n_steps": 25,
        "graph_preparation": "invariant_reuse",
        "sampler_implementation": "upstream",
        "dynamics_dispatch": "upstream",
        "dynamics_wrapper": "upstream",
        "dynamics_layout": "flattened_edges",
        "self_conditioning_dispatch": "upstream",
        "attention_implementation": "upstream_masked_flat",
        "dit_message_aggregation": "upstream_scatter",
        "egnn_coordinate_aggregation": "upstream_scatter",
        "coordinate_normalization_implementation": "upstream_scatter",
        "coordinate_head_implementation": "upstream_separate",
        "static_embedding_cache": "upstream",
        "egnn_graph_reduction": "upstream_flat_nodes",
        "normalization_implementation": "upstream_scatter",
        "execution": "eager",
        "precision": "float32",
        "compile_failure_policy": "fail",
        "oom_fallback_policy": "fail_attempts",
    }
    generator.config[key] = value
    with pytest.raises(ValueError, match=message):
        generator._validate_options()


def test_coordinate_only_dynamics_wrapper_requires_specialized_sampler():
    generator = LoqiGenerator.__new__(LoqiGenerator)
    generator.config = {
        "n_steps": 25,
        "graph_preparation": "invariant_reuse",
        "sampler_implementation": "upstream",
        "dynamics_dispatch": "direct_ema",
        "dynamics_wrapper": "coordinate_only",
        "dynamics_layout": "flattened_edges",
        "self_conditioning_dispatch": "upstream",
        "attention_implementation": "upstream_masked_flat",
        "dit_message_aggregation": "upstream_scatter",
        "egnn_coordinate_aggregation": "upstream_scatter",
        "coordinate_normalization_implementation": "upstream_scatter",
        "coordinate_head_implementation": "upstream_separate",
        "static_embedding_cache": "upstream",
        "egnn_graph_reduction": "upstream_flat_nodes",
        "normalization_implementation": "upstream_scatter",
        "execution": "eager",
        "precision": "float32",
        "compile_failure_policy": "fail",
        "oom_fallback_policy": "fail_attempts",
    }
    with pytest.raises(ValueError, match="requires coordinate_only_cached"):
        generator._validate_options()


def test_homogeneous_attention_requires_direct_ema_dispatch():
    generator = LoqiGenerator.__new__(LoqiGenerator)
    generator.config = {
        "n_steps": 25,
        "graph_preparation": "invariant_reuse",
        "sampler_implementation": "coordinate_only_cached",
        "dynamics_dispatch": "upstream",
        "dynamics_wrapper": "upstream",
        "dynamics_layout": "flattened_edges",
        "self_conditioning_dispatch": "upstream",
        "attention_implementation": "homogeneous_batched",
        "dit_message_aggregation": "upstream_scatter",
        "egnn_coordinate_aggregation": "upstream_scatter",
        "coordinate_normalization_implementation": "upstream_scatter",
        "coordinate_head_implementation": "upstream_separate",
        "static_embedding_cache": "upstream",
        "egnn_graph_reduction": "upstream_flat_nodes",
        "normalization_implementation": "upstream_scatter",
        "execution": "eager",
        "precision": "float32",
        "compile_failure_policy": "fail",
        "oom_fallback_policy": "fail_attempts",
    }
    with pytest.raises(ValueError, match="requires direct_ema"):
        generator._validate_options()


def test_direct_self_conditioning_dispatch_requires_specialized_sampler():
    generator = LoqiGenerator.__new__(LoqiGenerator)
    generator.config = {
        "n_steps": 25,
        "graph_preparation": "invariant_reuse",
        "sampler_implementation": "upstream",
        "dynamics_dispatch": "upstream",
        "dynamics_wrapper": "upstream",
        "dynamics_layout": "flattened_edges",
        "self_conditioning_dispatch": "direct_ema",
        "attention_implementation": "upstream_masked_flat",
        "dit_message_aggregation": "upstream_scatter",
        "egnn_coordinate_aggregation": "upstream_scatter",
        "coordinate_normalization_implementation": "upstream_scatter",
        "coordinate_head_implementation": "upstream_separate",
        "static_embedding_cache": "upstream",
        "egnn_graph_reduction": "upstream_flat_nodes",
        "normalization_implementation": "upstream_scatter",
        "execution": "eager",
        "precision": "float32",
        "compile_failure_policy": "fail",
        "oom_fallback_policy": "fail_attempts",
    }
    with pytest.raises(ValueError, match="requires coordinate_only_cached"):
        generator._validate_options()


def test_static_embedding_cache_requires_fully_specialized_dispatch():
    generator = LoqiGenerator.__new__(LoqiGenerator)
    generator.config = {
        "n_steps": 25,
        "graph_preparation": "invariant_reuse",
        "sampler_implementation": "coordinate_only_cached",
        "dynamics_dispatch": "upstream",
        "dynamics_wrapper": "coordinate_only",
        "dynamics_layout": "flattened_edges",
        "self_conditioning_dispatch": "upstream",
        "attention_implementation": "upstream_masked_flat",
        "dit_message_aggregation": "upstream_scatter",
        "egnn_coordinate_aggregation": "upstream_scatter",
        "coordinate_normalization_implementation": "upstream_scatter",
        "coordinate_head_implementation": "upstream_separate",
        "static_embedding_cache": "atom_edge",
        "egnn_graph_reduction": "upstream_flat_nodes",
        "normalization_implementation": "upstream_scatter",
        "execution": "eager",
        "precision": "float32",
        "compile_failure_policy": "fail",
        "oom_fallback_policy": "fail_attempts",
    }
    with pytest.raises(ValueError, match="requires coordinate_only_cached"):
        generator._validate_options()


def test_graph_count_reduction_requires_direct_ema_dispatch():
    generator = LoqiGenerator.__new__(LoqiGenerator)
    generator.config = {
        "n_steps": 25,
        "graph_preparation": "invariant_reuse",
        "sampler_implementation": "coordinate_only_cached",
        "dynamics_dispatch": "upstream",
        "dynamics_wrapper": "upstream",
        "dynamics_layout": "flattened_edges",
        "self_conditioning_dispatch": "upstream",
        "attention_implementation": "upstream_masked_flat",
        "dit_message_aggregation": "upstream_scatter",
        "egnn_coordinate_aggregation": "upstream_scatter",
        "coordinate_normalization_implementation": "upstream_scatter",
        "coordinate_head_implementation": "upstream_separate",
        "static_embedding_cache": "upstream",
        "egnn_graph_reduction": "graph_count",
        "normalization_implementation": "upstream_scatter",
        "execution": "eager",
        "precision": "float32",
        "compile_failure_policy": "fail",
        "oom_fallback_policy": "fail_attempts",
    }
    with pytest.raises(ValueError, match="require direct_ema"):
        generator._validate_options()


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("dit_message_aggregation", "source_sorted_reshape"),
        ("egnn_coordinate_aggregation", "target_major_reshape"),
        ("coordinate_normalization_implementation", "homogeneous_reshape"),
    ],
)
def test_complete_graph_aggregations_require_homogeneous_specialization(key, value):
    generator = LoqiGenerator.__new__(LoqiGenerator)
    generator.config = generation_config()
    generator.config[key] = value
    with pytest.raises(ValueError, match="homogeneous complete-graph"):
        generator._validate_options()


def test_target_major_aggregation_rejects_graph_count_reduction():
    generator = LoqiGenerator.__new__(LoqiGenerator)
    generator.config = generation_config()
    generator.config.update(
        {
            "sampler_implementation": "coordinate_only_cached",
            "dynamics_dispatch": "direct_ema",
            "dynamics_wrapper": "coordinate_only",
            "attention_implementation": "homogeneous_batched",
            "egnn_coordinate_aggregation": "target_major_reshape",
            "egnn_graph_reduction": "graph_count",
        }
    )
    with pytest.raises(ValueError, match="cannot be combined"):
        generator._validate_options()


def test_fused_coordinate_heads_require_specialized_homogeneous_egnn():
    generator = LoqiGenerator.__new__(LoqiGenerator)
    generator.config = generation_config()
    generator.config.update(
        {
            "sampler_implementation": "coordinate_only_cached",
            "dynamics_dispatch": "direct_ema",
            "dynamics_wrapper": "coordinate_only",
            "coordinate_head_implementation": "fused_first_projection",
        }
    )
    with pytest.raises(ValueError, match="specialized homogeneous EGNN"):
        generator._validate_options()

    generator.config.update(
        {
            "attention_implementation": "homogeneous_batched",
            "egnn_coordinate_aggregation": "target_major_reshape",
        }
    )
    generator._validate_options()


def test_fused_coordinate_heads_preserve_pinned_mlp_values():
    torch = pytest.importorskip("torch")

    class MLP:
        def __init__(self):
            self.layers = [
                torch.nn.Linear(11, 7),
                torch.nn.SiLU(),
                torch.nn.Linear(7, 3),
            ]

        def __call__(self, values):
            for layer in self.layers:
                values = layer(values)
            return values

    wrapper_type = type("MegaFNV3ConfWrapper", (), {})
    wrapper_type.__module__ = "megalodon.models.denoising_models"
    layer_type = type("XEGNNK", (), {})
    layer_type.__module__ = "megalodon.dynamics.fn_model"
    module = wrapper_type()
    layer = layer_type()
    layer.use_cross_product = True
    layer.phi_x = MLP()
    layer.phi_x_cross = MLP()
    module.egnn_layers = [layer]
    torch.manual_seed(9182)
    messages = torch.randn(19, 11, dtype=torch.float32)
    expected = (layer.phi_x(messages), layer.phi_x_cross(messages))

    LoqiGenerator._install_fused_egnn_coordinate_heads(module)
    actual = layer._casf_coordinate_heads(messages)

    torch.testing.assert_close(actual[0], expected[0], rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(actual[1], expected[1], rtol=1e-6, atol=1e-6)


def test_time_embedding_cache_requires_specialized_homogeneous_path():
    generator = LoqiGenerator.__new__(LoqiGenerator)
    generator.config = generation_config()
    generator.config["time_embedding_cache"] = "batch_size"
    with pytest.raises(ValueError, match="specialized homogeneous"):
        generator._validate_options()

    generator.config.update(
        {
            "sampler_implementation": "coordinate_only_cached",
            "dynamics_dispatch": "direct_ema",
            "dynamics_wrapper": "coordinate_only",
            "attention_implementation": "homogeneous_batched",
            "coordinate_normalization_implementation": "homogeneous_reshape",
        }
    )
    generator._validate_options()
    generator.config["time_embedding_cache_entries"] = 0
    with pytest.raises(ValueError, match="must be positive"):
        generator._validate_options()


def test_selective_bf16_requires_explicit_precision_and_specialized_path():
    generator = LoqiGenerator.__new__(LoqiGenerator)
    generator.config = generation_config()
    generator.config["precision_scope"] = "dit_ffn"
    with pytest.raises(ValueError, match="require bfloat16"):
        generator._validate_options()
    generator.config["precision"] = "bfloat16"
    with pytest.raises(ValueError, match="specialized homogeneous"):
        generator._validate_options()
    generator.config.update(
        {
            "sampler_implementation": "coordinate_only_cached",
            "dynamics_dispatch": "direct_ema",
            "attention_implementation": "homogeneous_batched",
        }
    )
    generator._validate_options()


def test_factored_egnn_message_projection_requires_specialized_fp32_path():
    generator = LoqiGenerator.__new__(LoqiGenerator)
    generator.config = generation_config()
    generator.config["egnn_message_projection"] = "factored_invariant_fp32"
    with pytest.raises(ValueError, match="specialized strict-FP32"):
        generator._validate_options()
    generator.config.update({
        "sampler_implementation": "coordinate_only_cached", "dynamics_dispatch": "direct_ema",
        "dynamics_wrapper": "coordinate_only", "attention_implementation": "homogeneous_batched",
        "egnn_coordinate_aggregation": "target_major_reshape",
    })
    generator._validate_options()
    generator.config["precision"] = "bfloat16"
    with pytest.raises(ValueError, match="specialized strict-FP32"):
        generator._validate_options()


def test_factored_dit_projection_requires_specialized_fp32():
    generator = LoqiGenerator.__new__(LoqiGenerator)
    generator.config = generation_config()
    generator.config["dit_message_projection"] = "factored_invariant_fp32"
    with pytest.raises(ValueError, match="specialized strict-FP32"):
        generator._validate_options()
    generator.config.update({
        "sampler_implementation": "coordinate_only_cached", "dynamics_dispatch": "direct_ema",
        "dynamics_wrapper": "coordinate_only", "attention_implementation": "homogeneous_batched",
    })
    generator._validate_options()
    generator.config["precision"] = "bfloat16"
    with pytest.raises(ValueError, match="specialized strict-FP32"):
        generator._validate_options()


def test_factored_dit_projection_runs_real_pinned_forward_without_original_mlp(monkeypatch):
    torch = pytest.importorskip("torch")
    fn_model = pytest.importorskip("megalodon.dynamics.fn_model")
    wrapper_type = type("MegaFNV3ConfWrapper", (torch.nn.Module,), {"__module__": "megalodon.models.denoising_models"})
    module = wrapper_type()
    torch.manual_seed(73)
    layer = fn_model.DiTeBlock(8, 8, 2, use_z=False, dist_size=3)
    module.dit_layers = torch.nn.ModuleList([layer])
    with pytest.raises(RuntimeError, match="active homogeneous dispatch"):
        LoqiGenerator._install_factored_dit_message_projection(module)
    LoqiGenerator._install_homogeneous_batched_attention(module)
    local = torch.tensor([[1, 2, 0, 2, 0, 1], [0, 0, 1, 1, 2, 2]])
    edge_index = torch.cat([local, local + 3], dim=1)
    batch = torch.tensor([0, 0, 0, 1, 1, 1])
    args = (
        batch, torch.randn(6, 8), torch.randn(2, 8), torch.randn(12, 8),
        edge_index, torch.randn(2, 8), torch.randn(12, 3), batch[edge_index[0]],
    )
    state = {key: value.clone() for key, value in module.state_dict().items()}
    with torch.no_grad():
        expected = layer(*args)
    LoqiGenerator._install_factored_dit_message_projection(module)

    def forbid_original(*args):
        raise AssertionError("active DiT dispatch bypassed factored projection")

    monkeypatch.setattr(layer.feature_embedder, "forward", forbid_original)
    with torch.no_grad():
        actual = layer(*args)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=5e-6)
    assert set(module.state_dict()) == set(state)
    for key, value in module.state_dict().items():
        torch.testing.assert_close(value, state[key], rtol=0, atol=0)


def test_factored_dit_and_egnn_compose_on_real_pinned_layers(monkeypatch):
    torch = pytest.importorskip("torch")
    fn_model = pytest.importorskip("megalodon.dynamics.fn_model")
    wrapper_type = type("MegaFNV3ConfWrapper", (torch.nn.Module,), {"__module__": "megalodon.models.denoising_models"})
    module = wrapper_type()
    torch.manual_seed(91)
    dit = fn_model.DiTeBlock(8, 8, 2, use_z=False, dist_size=3)
    egnn = fn_model.XEGNNK(8, 8, n_vector_features=4, dist_size=3)
    module.dit_layers = torch.nn.ModuleList([dit])
    module.egnn_layers = torch.nn.ModuleList([egnn])
    LoqiGenerator._install_homogeneous_batched_attention(module)
    LoqiGenerator._install_homogeneous_egnn_reductions(module, target_major=True, homogeneous_coordinates=True)
    local = torch.tensor([[1, 2, 0, 2, 0, 1], [0, 0, 1, 1, 2, 2]])
    edge_index = torch.cat([local, local + 3], dim=1)
    batch = torch.tensor([0, 0, 0, 1, 1, 1])
    egnn._casf_complete_graph_layout = dict(
        edge_index=edge_index, degree=2, total_nodes=6, graph_count=2, nodes_per_graph=3
    )
    nodes, edges, distances = torch.randn(6, 8), torch.randn(12, 8), torch.randn(12, 3)
    coordinates, node_times, edge_times = torch.randn(6, 3, 4), torch.randn(2, 8), torch.randn(2, 8)

    def forward():
        hidden, bonds = dit(batch, nodes, node_times, edges, edge_index, edge_times, distances, batch[edge_index[0]])
        return hidden, bonds, egnn(batch, coordinates, hidden, edge_index, bonds, edge_times)

    state = {key: value.clone() for key, value in module.state_dict().items()}
    with torch.no_grad():
        expected = forward()
    LoqiGenerator._install_factored_dit_message_projection(module)
    LoqiGenerator._install_factored_egnn_message_projection(module)

    def forbid_original(*args):
        raise AssertionError("combined active forward bypassed a factored projection")

    monkeypatch.setattr(dit.feature_embedder, "forward", forbid_original)
    monkeypatch.setattr(egnn.phi_message, "forward", forbid_original)
    with torch.no_grad():
        actual = forward()
    torch.testing.assert_close(actual, expected, rtol=5e-5, atol=5e-6)
    assert all(value.dtype == torch.float32 for value in actual)
    assert set(module.state_dict()) == set(state)
    for key, value in module.state_dict().items():
        torch.testing.assert_close(value, state[key], rtol=0, atol=0)


def test_factored_egnn_message_projection_preserves_weights_and_field_order():
    torch = pytest.importorskip("torch")
    wrapper_type = type("MegaFNV3ConfWrapper", (torch.nn.Module,), {"__module__": "megalodon.models.denoising_models"})
    layer_type = type("XEGNNK", (torch.nn.Module,), {"__module__": "megalodon.dynamics.fn_model"})
    module, layer = wrapper_type(), layer_type()
    width, distance = 16, 3
    layer.prune_edges = False
    layer._casf_egnn_dispatch = "homogeneous_reductions"
    layer.h_projection = torch.nn.Sequential(torch.nn.Linear(width, width), torch.nn.SiLU())
    layer.coord_projection = torch.nn.Linear(8, distance)
    layer.phi_message = torch.nn.Module()
    layer.phi_message.layers = torch.nn.Sequential(
        torch.nn.Linear(4 * width + distance, width), torch.nn.SiLU(), torch.nn.Linear(width, width)
    )
    module.egnn_layers = torch.nn.ModuleList([layer])
    torch.manual_seed(73)
    nodes, times = torch.randn(6, width), torch.randn(2, width)
    batch = torch.tensor([0, 0, 0, 1, 1, 1])
    source = torch.tensor([0, 1, 2, 3, 4, 5, 0, 3])
    target = torch.tensor([1, 2, 0, 4, 5, 3, 2, 5])
    edges = torch.randn(len(source), width + distance)
    state = {key: value.clone() for key, value in module.state_dict().items()}
    with torch.no_grad():
        reference = layer.phi_message.layers(torch.cat(
            [nodes[target], nodes[source], edges, times[batch[source]]], dim=-1
        ))
    LoqiGenerator._install_factored_egnn_message_projection(module)
    with torch.no_grad():
        actual = layer._casf_factored_messages(nodes, edges, times, source, target, batch)
    torch.testing.assert_close(actual, reference, rtol=2e-5, atol=3e-6)
    assert actual.dtype == torch.float32 and set(module.state_dict()) == set(state)
    for key, value in module.state_dict().items():
        torch.testing.assert_close(value, state[key], rtol=0, atol=0)


def test_factored_projection_is_called_by_active_homogeneous_egnn_forward(monkeypatch):
    import sys
    torch = pytest.importorskip("torch")
    monkeypatch.setitem(sys.modules, "megalodon.dynamics.fn_model", SimpleNamespace())
    wrapper_type = type("MegaFNV3ConfWrapper", (torch.nn.Module,), {"__module__": "megalodon.models.denoising_models"})
    layer_type = type("XEGNNK", (torch.nn.Module,), {"__module__": "megalodon.dynamics.fn_model"})
    module, layer = wrapper_type(), layer_type()
    width, vectors, distance = 8, 4, 3
    layer.prune_edges = False
    layer.use_cross_product = False
    layer.coor_update_clamp_value = 10.0
    layer.h_projection = torch.nn.Sequential(torch.nn.Linear(width, width), torch.nn.SiLU())
    layer.h_norm = lambda value, batch: value
    layer.x_norm = SimpleNamespace(weight=torch.ones(1, 1, vectors), eps=1e-5)
    layer.coord_projection = torch.nn.Linear(vectors, distance)
    layer.phi_message = torch.nn.Module()
    layer.phi_message.layers = torch.nn.Sequential(
        torch.nn.Linear(4 * width + distance, width), torch.nn.SiLU(), torch.nn.Linear(width, width)
    )
    layer.phi_message.forward = layer.phi_message.layers.forward
    layer.phi_x = torch.nn.Linear(width, vectors)
    module.egnn_layers = torch.nn.ModuleList([layer])
    LoqiGenerator._install_homogeneous_egnn_reductions(module, target_major=True, homogeneous_coordinates=True)
    assert layer._casf_egnn_dispatch == "homogeneous_reductions"
    edge_index = torch.tensor([[1, 2, 0, 2, 0, 1], [0, 0, 1, 1, 2, 2]])
    layer._casf_complete_graph_layout = dict(
        edge_index=edge_index, degree=2, total_nodes=3, graph_count=1, nodes_per_graph=3
    )
    batch = torch.zeros(3, dtype=torch.long)
    coordinates, nodes = torch.randn(3, 3, vectors), torch.randn(3, width)
    edges, times = torch.randn(6, width), torch.randn(1, width)
    with torch.no_grad():
        expected = layer(batch, coordinates, nodes, edge_index, edges, times)
    LoqiGenerator._install_factored_egnn_message_projection(module)

    def forbid_original(*args):
        raise AssertionError("active homogeneous dispatch bypassed factored projection")

    layer.phi_message.forward = forbid_original
    with torch.no_grad():
        actual = layer(batch, coordinates, nodes, edge_index, edges, times)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=5e-6)


@pytest.mark.parametrize("scope", ["dit_ffn", "dit_features", "dit_egnn_features"])
def test_selective_bf16_preserves_fp32_boundaries_and_master_weights(scope):
    torch = pytest.importorskip("torch")
    wrapper_type = type("MegaFNV3ConfWrapper", (), {})
    wrapper_type.__module__ = "megalodon.models.denoising_models"
    layer_type = type("DiTeBlock", (), {})
    layer_type.__module__ = "megalodon.dynamics.fn_model"
    module = wrapper_type()
    layer = layer_type()
    names = (
        "ffn", "ffn_edge", "feature_embedder", "qkv_proj",
        "out_projection", "lin_edge0", "lin_edge1",
    )
    for name in names:
        setattr(layer, name, torch.nn.Linear(16, 16))
    coordinate_head = torch.nn.Linear(16, 3)
    layer.coordinate_head = coordinate_head
    module.dit_layers = [layer]
    egnn_type = type("XEGNNK", (), {})
    egnn_type.__module__ = "megalodon.dynamics.fn_model"
    egnn = egnn_type()
    for name in ("h_projection", "phi_message", "coord_projection", "phi_x", "phi_x_cross"):
        setattr(egnn, name, torch.nn.Linear(16, 16))
    module.egnn_layers = [egnn]
    weights = layer.ffn.weight.detach().clone()
    values = torch.randn(8, 16, dtype=torch.float32)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        expected = layer.ffn(values).float()
    LoqiGenerator._install_selective_bfloat16(module, scope)
    with torch.no_grad():
        actual = layer.ffn(values)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.dtype == torch.float32
    assert layer.ffn.weight.dtype == torch.float32
    torch.testing.assert_close(layer.ffn.weight, weights, rtol=0, atol=0)
    assert not hasattr(coordinate_head, "_casf_fp32_forward")
    assert hasattr(layer.feature_embedder, "_casf_fp32_forward") == (scope != "dit_ffn")
    for name in ("h_projection", "phi_message"):
        assert hasattr(getattr(egnn, name), "_casf_fp32_forward") == (scope == "dit_egnn_features")
        with torch.no_grad():
            assert getattr(egnn, name)(values).dtype == torch.float32
    for name in ("coord_projection", "phi_x", "phi_x_cross"):
        assert not hasattr(getattr(egnn, name), "_casf_fp32_forward")
    with pytest.raises(RuntimeError, match="FP32 input"):
        layer.ffn(values.bfloat16())


def test_bf16_component_products_recover_accuracy_without_changing_inputs(monkeypatch):
    torch = pytest.importorskip("torch")
    native_mm = torch.mm

    def reference_bf16_mm(left, right, *, out_dtype):
        assert left.dtype == right.dtype == torch.bfloat16
        assert out_dtype == torch.float32
        return native_mm(left.float(), right.float())

    monkeypatch.setattr(torch, "mm", reference_bf16_mm)
    torch.manual_seed(73)
    values = torch.randn(37, 29)
    weights = torch.randn(23, 29)
    original = values.clone()
    reference = native_mm(values, weights.t())
    errors = []
    for components in (1, 2, 3):
        actual = LoqiGenerator._bfloat16_product_fp32(
            LoqiGenerator._split_bfloat16(values, components),
            LoqiGenerator._split_bfloat16(weights, components),
        )
        errors.append(float(torch.linalg.vector_norm(actual - reference)))
        assert actual.dtype == torch.float32
    assert errors[1] < 0.01 * errors[0]
    assert errors[2] < 0.1 * errors[1]
    torch.testing.assert_close(values, original, rtol=0, atol=0)


def test_bf16_fp32_output_requires_selective_scope_and_fp32_reductions():
    generator = LoqiGenerator.__new__(LoqiGenerator)
    generator.config = generation_config()
    generator.config["precision_linear_implementation"] = "bf16x6_fp32_output"
    with pytest.raises(ValueError, match="selective precision scope"):
        generator._validate_options()
    generator.config.update({
        "precision": "bfloat16", "precision_scope": "dit_features",
        "sampler_implementation": "coordinate_only_cached",
        "dynamics_dispatch": "direct_ema",
        "attention_implementation": "homogeneous_batched",
    })
    with pytest.raises(ValueError, match="full-precision reductions"):
        generator._validate_options()
    generator.config["bf16_reduced_precision_reduction"] = False
    generator._validate_options()

    generator.config["precision_scope"] = "all_dynamics_linears"
    generator.config["dynamics_wrapper"] = "coordinate_only"
    generator.config["coordinate_normalization_implementation"] = "homogeneous_reshape"
    generator.config["coordinate_head_implementation"] = "fused_first_projection"
    with pytest.raises(ValueError, match="unfused coordinate heads"):
        generator._validate_options()
    generator.config["coordinate_head_implementation"] = "upstream_separate"
    generator._validate_options()
    generator.config["precision_linear_implementation"] = "autocast"
    with pytest.raises(ValueError, match="FP32-output products"):
        generator._validate_options()


def test_fused_bf16_keeps_small_conditioning_matrices_fp32(monkeypatch):
    import sys
    torch = pytest.importorskip("torch")
    calls = []

    def fused(value, weight, bias, *, precision):
        calls.append((tuple(value.shape), precision))
        assert value.dtype == weight.dtype == torch.float32
        return torch.nn.functional.linear(value, weight, bias)

    monkeypatch.setitem(sys.modules, "casf_benchmark.pilot.loqi_matmul", SimpleNamespace(fused_linear=fused))
    wrapper = type("MegaFNV3ConfWrapper", (), {"__module__": "megalodon.models.denoising_models"})()
    layer = type("DiTeBlock", (), {"__module__": "megalodon.dynamics.fn_model"})()
    for name in ("ffn", "ffn_edge", "feature_embedder", "qkv_proj", "out_projection", "lin_edge0", "lin_edge1"):
        setattr(layer, name, torch.nn.Linear(16, 16))
    wrapper.dit_layers = [layer]
    small, large = torch.randn(200, 16), torch.randn(1024, 16)
    original = layer.ffn(small).detach()
    weight = layer.ffn.weight.detach().clone()
    LoqiGenerator._install_selective_bfloat16(
        wrapper, "dit_features", linear_implementation="triton_bf16x3_fp32_output",
        minimum_rows=1024,
    )
    torch.testing.assert_close(layer.ffn(small), original, rtol=0, atol=0)
    assert not calls
    assert layer.ffn(large).dtype == torch.float32
    assert calls == [((1024, 16), "bf16x3")]
    torch.testing.assert_close(layer.ffn.weight, weight, rtol=0, atol=0)
    assert set(layer.ffn.state_dict()) == {"weight", "bias"}


@pytest.mark.parametrize("policy", ["bf16x3_fp32_output", "bf16x6_fp32_output"])
def test_all_dynamics_linears_preserve_fp32_state_and_batched_shapes(monkeypatch, policy):
    torch = pytest.importorskip("torch")
    native_mm = torch.mm

    def reference_mm(left, right, *, out_dtype):
        assert out_dtype == torch.float32
        return native_mm(left.float(), right.float())

    monkeypatch.setattr(torch, "mm", reference_mm)
    wrapper_type = type("MegaFNV3ConfWrapper", (torch.nn.Module,), {})
    wrapper_type.__module__ = "megalodon.models.denoising_models"
    dit_type = type("DiTeBlock", (torch.nn.Module,), {})
    dit_type.__module__ = "megalodon.dynamics.fn_model"
    egnn_type = type("XEGNNK", (torch.nn.Module,), {})
    egnn_type.__module__ = "megalodon.dynamics.fn_model"
    module, dit, egnn = wrapper_type(), dit_type(), egnn_type()
    for name in ("ffn", "ffn_edge", "feature_embedder", "qkv_proj", "out_projection", "lin_edge0", "lin_edge1"):
        setattr(dit, name, torch.nn.Linear(16, 16))
    for name in ("h_projection", "phi_message", "coord_projection", "phi_x", "phi_x_cross"):
        setattr(egnn, name, torch.nn.Linear(16, 16))
    module.dit_layers = torch.nn.ModuleList([dit])
    module.egnn_layers = torch.nn.ModuleList([egnn])
    module.output_projection = torch.nn.Linear(16, 3)
    state = {key: value.clone() for key, value in module.state_dict().items()}
    values = [torch.randn(*shape) for shape in ((16,), (8, 16), (5, 3, 16))]
    with torch.no_grad():
        expected = [egnn.coord_projection(value) for value in values]
    LoqiGenerator._install_selective_bfloat16(
        module, "all_dynamics_linears", linear_implementation=policy
    )
    assert set(module.state_dict()) == set(state)
    for key, value in module.state_dict().items():
        torch.testing.assert_close(value, state[key], rtol=0, atol=0)
    assert hasattr(module.output_projection, "_casf_fp32_forward")
    with torch.no_grad():
        for value, reference in zip(values, expected):
            actual = egnn.coord_projection(value)
            assert actual.shape == reference.shape and actual.dtype == torch.float32
            relative_error = torch.linalg.vector_norm(actual - reference) / torch.linalg.vector_norm(reference)
            assert relative_error < (1e-5 if policy == "bf16x3_fp32_output" else 1e-6)


def test_dense_complete_layout_requires_all_structural_switches():
    generator = LoqiGenerator.__new__(LoqiGenerator)
    generator.config = generation_config()
    generator.config["dynamics_layout"] = "homogeneous_dense_complete"
    with pytest.raises(ValueError, match="fully specialized homogeneous path"):
        generator._validate_options()

    generator.config.update(
        {
            "sampler_implementation": "coordinate_only_cached",
            "dynamics_dispatch": "direct_ema",
            "dynamics_wrapper": "coordinate_only",
            "attention_implementation": "homogeneous_batched",
            "dit_message_aggregation": "source_sorted_reshape",
            "egnn_coordinate_aggregation": "target_major_reshape",
            "coordinate_normalization_implementation": "homogeneous_reshape",
            "static_embedding_cache": "atom_edge",
            "normalization_implementation": "homogeneous_reshape",
        }
    )
    generator._validate_options()


def test_specialized_execution_compiles_patched_dynamics_target():
    generator = LoqiGenerator.__new__(LoqiGenerator)
    upstream = object()
    specialized = object()
    compiled = object()
    calls = []

    class TorchStub:
        _dynamo = SimpleNamespace(config=SimpleNamespace(recompile_limit=8))

        @staticmethod
        def compile(target, **kwargs):
            calls.append((target, kwargs))
            return compiled

    generator.torch = TorchStub()
    generator.model = SimpleNamespace(dynamics=upstream)
    generator._inference_dynamics = specialized
    generator._inference_state_dynamics = specialized
    generator.config = {
        "sampler_implementation": "coordinate_only_cached",
        "execution": "cuda_graph",
        "compile_recompile_limit": 19,
        "compile_fullgraph": True,
    }

    generator._configure_execution()

    assert calls == [
        (
            specialized,
            {"dynamic": False, "fullgraph": True, "mode": "reduce-overhead"},
        )
    ]
    assert generator._inference_dynamics is compiled
    assert generator._inference_state_dynamics is specialized
    assert generator.model.dynamics is upstream
    assert TorchStub._dynamo.config.recompile_limit == 19


def test_specialized_execution_forwards_dynamic_compile_option():
    generator = LoqiGenerator.__new__(LoqiGenerator)
    specialized = object()
    compiled = object()
    calls = []

    class TorchStub:
        _dynamo = SimpleNamespace(config=SimpleNamespace(recompile_limit=8))

        @staticmethod
        def compile(target, **kwargs):
            calls.append((target, kwargs))
            return compiled

    generator.torch = TorchStub()
    generator.model = SimpleNamespace(dynamics=object())
    generator._inference_dynamics = specialized
    generator._inference_state_dynamics = specialized
    generator.config = {
        "sampler_implementation": "coordinate_only_cached",
        "execution": "compile_dynamics",
        "compile_dynamic": True,
        "compile_recompile_limit": 37,
        "compile_fullgraph": False,
    }

    generator._configure_execution()

    assert calls == [(specialized, {"dynamic": True, "fullgraph": False})]
    assert generator._inference_dynamics is compiled
    assert generator._inference_state_dynamics is specialized
    assert TorchStub._dynamo.config.recompile_limit == 37


def test_loqi_resident_validation_rejects_failed_warmup():
    generator = LoqiGenerator.__new__(LoqiGenerator)
    generator.warmup_seconds = 0.0

    def failed(self, specs, *, record_timing):
        assert record_timing is False
        return [
            AttemptResult(
                specs[0],
                AttemptStatus.GENERATOR_EXCEPTION,
                AttemptDetail.EXCEPTION,
                None,
                error="sample failed",
            )
        ]

    generator._generate_molecule = MethodType(failed, generator)
    with pytest.raises(RuntimeError, match="resident validation failed"):
        generator.warmup(_spec(0, 0))


class _FakeTensor:
    def __init__(self, values):
        self.values = np.asarray(values)

    def detach(self):
        return self

    def float(self):
        return _FakeTensor(self.values.astype(np.float32))

    def cpu(self):
        return self

    def numpy(self):
        return self.values


def test_coordinate_slots_map_exactly_to_attempt_order():
    sample = {
        "x": _FakeTensor(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [10.0, 0.0, 0.0],
                [11.0, 0.0, 0.0],
                [12.0, 0.0, 0.0],
            ]
        ),
        "batch": _FakeTensor([0, 0, 0, 1, 1, 1]),
    }
    coords = LoqiGenerator._coords_by_slot(sample, 2)
    assert coords[0][0, 0] == 0.0
    assert coords[1][0, 0] == 10.0
    assert all(array.dtype == np.float32 for array in coords)

    sample["batch"] = _FakeTensor([0, 0, 0, 2, 2, 2])
    with pytest.raises(RuntimeError, match="do not match attempt slots"):
        LoqiGenerator._coords_by_slot(sample, 2)


def test_coordinate_slots_convert_low_precision_output_to_float32():
    sample = {
        "x": _FakeTensor(np.asarray([[1.0, 2.0, 3.0]], dtype=np.float16)),
        "batch": _FakeTensor([0]),
    }
    coords = LoqiGenerator._coords_by_slot(sample, 1)
    assert coords[0].dtype == np.float32
    np.testing.assert_array_equal(coords[0], [[1.0, 2.0, 3.0]])


def test_repeated_pyg_template_matches_rebuilt_graphs():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    from casf_benchmark.pilot.loqi_graph import (
        collate_graphs,
        collate_repeated_graph,
        molecule_to_graph,
    )

    prepared = prepare_molecule("CCO", add_hs=True)
    template = molecule_to_graph(prepared.molecule, use_stereo_bonds=True)
    original = {key: value.clone() for key, value in template.items()}
    reused = collate_repeated_graph(template, 3)
    rebuilt = collate_graphs(
        [
            molecule_to_graph(prepared.molecule, use_stereo_bonds=True)
            for _ in range(3)
        ]
    )
    for key in ("x", "edge_index", "edge_attr", "pos", "charges", "batch"):
        assert torch.equal(reused[key], rebuilt[key])
    assert reused.ptr.tolist() == [0, 9, 18, 27]
    assert "attempt_index" not in template.keys()
    for key, value in original.items():
        assert torch.equal(template[key], value)
