"""Resident raw 25-step LoQI conformer generation.

The worker preserves method-local attempt indexes, keeps the model resident,
and never invokes AIMNet, iRMSD pruning, or a minimizer. Capacity is computed
from the manifest's explicit-H total atom count.
"""

from __future__ import annotations

import importlib
import math
import os
import time
from collections import OrderedDict, defaultdict
from pathlib import Path
from types import MethodType
from typing import Any

import numpy as np

from casf_benchmark.pilot.identity import batch_seed
from casf_benchmark.pilot.loqi_graph import (
    collate_graphs,
    collate_repeated_graph,
    molecule_to_graph,
    prepare_molecule,
)
from casf_benchmark.pilot.schema import (
    RAW_OUTPUT_STATEMENT,
    AttemptDetail,
    AttemptResult,
    AttemptSpec,
    AttemptStatus,
    classify_coordinates,
)


def generation_config() -> dict[str, Any]:
    artifact_root = os.environ.get("CASF_ARTIFACT_ROOT")

    def artifact(relative: str) -> str:
        return str(Path(artifact_root) / relative) if artifact_root else ""

    return {
        "method": "loqi",
        "statement": RAW_OUTPUT_STATEMENT,
        "config_path": artifact("loqi/config.yaml"),
        "ckpt_path": artifact("loqi/loqi.ckpt"),
        "node_distribution_path": artifact("loqi/node_distribution.pickle"),
        "n_steps": 25,
        "reference_batch_size": 768,
        "reference_size": 50,
        "max_batch_size": 2048,
        "atom_bucket_width": 1,
        "graph_preparation": "invariant_reuse",
        "sampler_implementation": "upstream",
        "dynamics_dispatch": "upstream",
        "dynamics_wrapper": "upstream",
        "dynamics_layout": "flattened_edges",
        "self_conditioning_dispatch": "upstream",
        "attention_implementation": "upstream_masked_flat",
        "dit_message_aggregation": "upstream_scatter",
        "dit_message_projection": "upstream_concat",
        "egnn_coordinate_aggregation": "upstream_scatter",
        "coordinate_normalization_implementation": "upstream_scatter",
        "coordinate_head_implementation": "upstream_separate",
        "static_embedding_cache": "upstream",
        "time_embedding_cache": "upstream",
        "time_embedding_cache_entries": 4,
        "egnn_graph_reduction": "upstream_flat_nodes",
        "egnn_message_projection": "upstream_concat",
        "normalization_implementation": "upstream_scatter",
        "execution": "eager",
        "compile_dynamic": False,
        "compile_recompile_limit": 8,
        "precision": "float32",
        "precision_scope": "full_model",
        "precision_linear_implementation": "autocast",
        "precision_linear_minimum_rows": 0,
        "bf16_reduced_precision_reduction": None,
        "compile_failure_policy": "fail",
        "oom_fallback_policy": "fail_attempts",
        "add_hs": True,
        "use_stereo_bonds": True,
        "atom_aware_random_window": False,
        "postprocess": "none",
        "post_generation_minimization": False,
    }


def effective_batch_size(
    n_atoms: int,
    reference_batch_size: int,
    reference_size: int = 50,
    max_batch_size: int = 2048,
) -> int:
    """LoQI's quadratic capacity rule, clipped to a recorded maximum."""
    size = max(int(n_atoms), 1)
    raw = math.floor(reference_batch_size * (reference_size / size) ** 2)
    return max(1, min(int(max_batch_size), int(raw)))


def _import_loqi() -> dict[str, Any]:
    """Import the pinned, installed LoQI project without path mutation."""
    return {
        "BatchPreProcessor": importlib.import_module(
            "megalodon.data.batch_preprocessor"
        ).BatchPreProcessor,
        "Graph3DInterpolantModel": importlib.import_module(
            "megalodon.models.module"
        ).Graph3DInterpolantModel,
        "OmegaConf": importlib.import_module("omegaconf").OmegaConf,
    }


def _group_by_atom_bucket(
    specs: list[AttemptSpec], bucket_width: int
) -> list[list[AttemptSpec]]:
    """Group topologies deterministically while retaining final attempt order."""
    if bucket_width < 1:
        raise ValueError("atom_bucket_width must be positive")
    groups: dict[tuple[int, str], list[AttemptSpec]] = {}
    for spec in specs:
        groups.setdefault((spec.target_ordinal, spec.topology_id), []).append(spec)
    return sorted(
        groups.values(),
        key=lambda group: (
            group[0].total_atom_count // bucket_width,
            group[0].total_atom_count,
            group[0].target_ordinal,
            group[0].topology_id,
        ),
    )


def _time_embeddings(module: Any, time: Any, time_index: Any) -> tuple[Any, Any]:
    """Resolve exact precomputed time embeddings for one homogeneous batch."""
    cache = getattr(module, "_casf_time_embedding_cache", None)
    if cache is None:
        return module.node_time_embedding(time), module.edge_time_embedding(time)
    if time_index is None or int(cache["batch_size"]) != int(time.shape[0]):
        raise RuntimeError("LoQI time embedding cache does not match the active batch")
    index = time_index.reshape(1)
    node = cache["node"].index_select(0, index).squeeze(0)
    edge = cache["edge"].index_select(0, index).squeeze(0)
    if node.shape[0] != time.shape[0] or edge.shape[0] != time.shape[0]:
        raise RuntimeError("LoQI time embedding cache returned an invalid shape")
    return node, edge


class LoqiGenerator:
    """One resident LoQI worker with explicit execution candidates."""

    def __init__(self, config: dict | None = None):
        self.config = generation_config()
        if config:
            self.config.update(config)
        self._resolve_artifacts()
        self.modules = _import_loqi()
        import torch

        self.torch = torch
        self._validate_options()
        bf16_reduction = self.config.get("bf16_reduced_precision_reduction")
        if self.config["precision"] == "bfloat16" and bf16_reduction is not None:
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = bf16_reduction
        started = time.perf_counter()
        cfg = self.modules["OmegaConf"].load(self.config["config_path"])
        cfg.sample.node_distribution = self.config["node_distribution_path"]
        preprocessor = self.modules["BatchPreProcessor"](
            cfg.data.aug_rotations,
            cfg.data.scale_coords,
        )
        model = self.modules["Graph3DInterpolantModel"].load_from_checkpoint(
            self.config["ckpt_path"],
            loss_params=cfg.loss,
            interpolant_params=cfg.interpolant,
            sampling_params=cfg.sample,
            batch_preprocessor=preprocessor,
            weights_only=False,
        )
        self.device = str(
            self.config.get("device")
            or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model = model.to(self.device).eval()
        self.model.batch_preprocessor = preprocessor
        self._configure_inference_dispatch()
        self._inference_state_dynamics = self._inference_dynamics
        self._configure_execution()
        self._time_embedding_caches: OrderedDict[int, dict[str, Any]] = OrderedDict()
        self.load_seconds = time.perf_counter() - started
        self.generate_seconds = 0.0
        self.decode_seconds = 0.0
        self.warmup_seconds = 0.0
        self.cfg = cfg
        self._numeric_metrics: dict[str, float] = defaultdict(float)
        self._latest_metrics: dict[str, Any] = {}
        self._effective_batches: dict[str, int] = {}

    def _resolve_artifacts(self) -> None:
        root_value = self.config.get("artifact_root") or os.environ.get(
            "CASF_ARTIFACT_ROOT"
        )
        for key in ("config_path", "ckpt_path", "node_distribution_path"):
            value = str(self.config.get(key) or "")
            if not value:
                raise ValueError(
                    f"{key} is unset; set CASF_ARTIFACT_ROOT or provide an explicit path"
                )
            path = Path(value)
            if not path.is_absolute():
                if not root_value:
                    raise ValueError(
                        f"Relative {key}={value!r} requires CASF_ARTIFACT_ROOT"
                    )
                path = Path(str(root_value)) / path
            if not path.is_file():
                raise FileNotFoundError(f"Required LoQI artifact is missing: {path}")
            self.config[key] = str(path.resolve())

    def _validate_options(self) -> None:
        if int(self.config["n_steps"]) != 25:
            raise ValueError("Production LoQI inference requires exactly 25 raw steps")
        if self.config["graph_preparation"] not in {"rebuild", "invariant_reuse"}:
            raise ValueError("graph_preparation must be rebuild or invariant_reuse")
        if self.config["sampler_implementation"] not in {
            "upstream",
            "coordinate_only_cached",
        }:
            raise ValueError(
                "sampler_implementation must be upstream or coordinate_only_cached"
            )
        if self.config["dynamics_dispatch"] not in {"upstream", "direct_ema"}:
            raise ValueError("dynamics_dispatch must be upstream or direct_ema")
        if self.config["self_conditioning_dispatch"] not in {
            "upstream",
            "direct_ema",
        }:
            raise ValueError(
                "self_conditioning_dispatch must be upstream or direct_ema"
            )
        if (
            self.config["self_conditioning_dispatch"] == "direct_ema"
            and self.config["sampler_implementation"] != "coordinate_only_cached"
        ):
            raise ValueError(
                "direct_ema self-conditioning requires coordinate_only_cached sampling"
            )
        if self.config["dynamics_wrapper"] not in {
            "upstream",
            "coordinate_only",
        }:
            raise ValueError(
                "dynamics_wrapper must be upstream or coordinate_only"
            )
        if (
            self.config["dynamics_wrapper"] == "coordinate_only"
            and self.config["sampler_implementation"] != "coordinate_only_cached"
        ):
            raise ValueError(
                "coordinate_only dynamics_wrapper requires coordinate_only_cached sampling"
            )
        if self.config["dynamics_layout"] not in {
            "flattened_edges",
            "homogeneous_dense_complete",
        }:
            raise ValueError(
                "dynamics_layout must be flattened_edges or "
                "homogeneous_dense_complete"
            )
        if self.config["attention_implementation"] not in {
            "upstream_masked_flat",
            "homogeneous_batched",
        }:
            raise ValueError(
                "attention_implementation must be upstream_masked_flat or homogeneous_batched"
            )
        if (
            self.config["attention_implementation"] == "homogeneous_batched"
            and self.config["dynamics_dispatch"] != "direct_ema"
        ):
            raise ValueError(
                "homogeneous_batched attention requires direct_ema dynamics dispatch"
            )
        if self.config["dit_message_aggregation"] not in {
            "upstream_scatter",
            "source_sorted_reshape",
        }:
            raise ValueError(
                "dit_message_aggregation must be upstream_scatter or "
                "source_sorted_reshape"
            )
        if self.config["egnn_coordinate_aggregation"] not in {
            "upstream_scatter",
            "target_major_reshape",
        }:
            raise ValueError(
                "egnn_coordinate_aggregation must be upstream_scatter or "
                "target_major_reshape"
            )
        if self.config["coordinate_normalization_implementation"] not in {
            "upstream_scatter",
            "homogeneous_reshape",
        }:
            raise ValueError(
                "coordinate_normalization_implementation must be upstream_scatter "
                "or homogeneous_reshape"
            )
        if self.config["coordinate_head_implementation"] not in {
            "upstream_separate",
            "fused_first_projection",
        }:
            raise ValueError(
                "coordinate_head_implementation must be upstream_separate or "
                "fused_first_projection"
            )
        message_projection = self.config.get("egnn_message_projection", "upstream_concat")
        if message_projection not in {"upstream_concat", "factored_invariant_fp32", "factored_invariant_bf16"}:
            raise ValueError("unsupported egnn_message_projection")
        if message_projection.startswith("factored_invariant_") and (
            self.config["precision"] != ("float32" if message_projection.endswith("fp32") else "bfloat16")
            or (message_projection.endswith("bf16") and self.config.get("precision_scope", "full_model") != "full_model")
            or self.config["sampler_implementation"] != "coordinate_only_cached"
            or self.config["dynamics_dispatch"] != "direct_ema"
            or self.config["dynamics_wrapper"] != "coordinate_only"
            or self.config["dynamics_layout"] != "flattened_edges"
            or self.config["attention_implementation"] != "homogeneous_batched"
            or self.config["egnn_coordinate_aggregation"] != "target_major_reshape"
        ):
            raise ValueError("factored EGNN projection requires the specialized strict-FP32 or full-model BF16 path with matching precision")
        dit_projection = self.config.get("dit_message_projection", "upstream_concat")
        if dit_projection not in {"upstream_concat", "factored_invariant_fp32", "factored_invariant_bf16"}:
            raise ValueError("unsupported dit_message_projection")
        if dit_projection.startswith("factored_invariant_") and (
            self.config["precision"] != ("float32" if dit_projection.endswith("fp32") else "bfloat16")
            or (dit_projection.endswith("bf16") and self.config.get("precision_scope", "full_model") != "full_model")
            or self.config["sampler_implementation"] != "coordinate_only_cached"
            or self.config["dynamics_dispatch"] != "direct_ema"
            or self.config["dynamics_wrapper"] != "coordinate_only"
            or self.config["dynamics_layout"] != "flattened_edges"
            or self.config["attention_implementation"] != "homogeneous_batched"
        ):
            raise ValueError("factored DiT projection requires the specialized strict-FP32 or full-model BF16 path with matching precision")
        if (
            self.config["coordinate_head_implementation"]
            == "fused_first_projection"
        ):
            if (
                self.config["sampler_implementation"] != "coordinate_only_cached"
                or self.config["dynamics_dispatch"] != "direct_ema"
                or self.config["dynamics_wrapper"] != "coordinate_only"
            ):
                raise ValueError(
                    "fused coordinate heads require coordinate_only_cached, "
                    "direct_ema, and coordinate_only dynamics"
                )
            if self.config["egnn_graph_reduction"] != "upstream_flat_nodes":
                raise ValueError(
                    "fused coordinate heads cannot be combined with graph_count "
                    "EGNN reductions"
                )
            if (
                self.config["dynamics_layout"] != "homogeneous_dense_complete"
                and self.config["egnn_coordinate_aggregation"]
                != "target_major_reshape"
                and self.config["coordinate_normalization_implementation"]
                != "homogeneous_reshape"
            ):
                raise ValueError(
                    "fused coordinate heads require a specialized homogeneous "
                    "EGNN path"
                )
        if (
            self.config["dit_message_aggregation"] == "source_sorted_reshape"
            or self.config["egnn_coordinate_aggregation"]
            == "target_major_reshape"
            or self.config["coordinate_normalization_implementation"]
            == "homogeneous_reshape"
        ) and (
            self.config["sampler_implementation"] != "coordinate_only_cached"
            or self.config["dynamics_dispatch"] != "direct_ema"
            or self.config["dynamics_wrapper"] != "coordinate_only"
            or self.config["attention_implementation"] != "homogeneous_batched"
        ):
            raise ValueError(
                "homogeneous complete-graph aggregations require "
                "coordinate_only_cached, direct_ema, and homogeneous_batched "
                "attention"
            )
        if (
            self.config["egnn_coordinate_aggregation"]
            == "target_major_reshape"
            and self.config["egnn_graph_reduction"] != "upstream_flat_nodes"
        ):
            raise ValueError(
                "target_major_reshape EGNN aggregation cannot be combined with "
                "graph_count EGNN reductions"
            )
        if self.config["static_embedding_cache"] not in {
            "upstream",
            "atom_edge",
        }:
            raise ValueError(
                "static_embedding_cache must be upstream or atom_edge"
            )
        if (
            self.config["static_embedding_cache"] == "atom_edge"
            and (
                self.config["sampler_implementation"] != "coordinate_only_cached"
                or self.config["dynamics_dispatch"] != "direct_ema"
                or self.config["dynamics_wrapper"] != "coordinate_only"
            )
        ):
            raise ValueError(
                "atom_edge static embedding cache requires coordinate_only_cached, "
                "direct_ema, and coordinate_only dynamics"
            )
        if self.config.get("time_embedding_cache", "upstream") not in {
            "upstream",
            "batch_size",
        }:
            raise ValueError("time_embedding_cache must be upstream or batch_size")
        if self.config.get("time_embedding_cache", "upstream") == "batch_size":
            if int(self.config.get("time_embedding_cache_entries", 4)) < 1:
                raise ValueError("time_embedding_cache_entries must be positive")
            if (
                self.config["sampler_implementation"] != "coordinate_only_cached"
                or self.config["dynamics_dispatch"] != "direct_ema"
                or self.config["dynamics_wrapper"] != "coordinate_only"
                or self.config["dynamics_layout"] != "flattened_edges"
                or self.config["coordinate_normalization_implementation"]
                != "homogeneous_reshape"
            ):
                raise ValueError(
                    "batch_size time embedding cache requires the specialized "
                    "homogeneous coordinate-only path"
                )
        if self.config["egnn_graph_reduction"] not in {
            "upstream_flat_nodes",
            "graph_count",
        }:
            raise ValueError(
                "egnn_graph_reduction must be upstream_flat_nodes or graph_count"
            )
        if (
            self.config["egnn_graph_reduction"] == "graph_count"
            and self.config["dynamics_dispatch"] != "direct_ema"
        ):
            raise ValueError(
                "graph_count EGNN reductions require direct_ema dynamics dispatch"
            )
        if self.config["normalization_implementation"] not in {
            "upstream_scatter",
            "homogeneous_reshape",
        }:
            raise ValueError(
                "normalization_implementation must be upstream_scatter or "
                "homogeneous_reshape"
            )
        if (
            self.config["normalization_implementation"] == "homogeneous_reshape"
            and (
                self.config["sampler_implementation"] != "coordinate_only_cached"
                or self.config["dynamics_dispatch"] != "direct_ema"
                or self.config["attention_implementation"] != "homogeneous_batched"
            )
        ):
            raise ValueError(
                "homogeneous_reshape normalization requires coordinate_only_cached, "
                "direct_ema, and homogeneous_batched attention"
            )
        if self.config["dynamics_layout"] == "homogeneous_dense_complete":
            required = {
                "sampler_implementation": "coordinate_only_cached",
                "dynamics_dispatch": "direct_ema",
                "dynamics_wrapper": "coordinate_only",
                "attention_implementation": "homogeneous_batched",
                "dit_message_aggregation": "source_sorted_reshape",
                "egnn_coordinate_aggregation": "target_major_reshape",
                "coordinate_normalization_implementation": "homogeneous_reshape",
                "static_embedding_cache": "atom_edge",
                "egnn_graph_reduction": "upstream_flat_nodes",
                "normalization_implementation": "homogeneous_reshape",
            }
            mismatches = [
                f"{key}={self.config[key]!r}"
                for key, expected in required.items()
                if self.config[key] != expected
            ]
            if mismatches:
                raise ValueError(
                    "homogeneous_dense_complete requires the fully specialized "
                    "homogeneous path; mismatches: " + ", ".join(mismatches)
                )
        if self.config["execution"] not in {
            "eager",
            "compile_dynamics",
            "cuda_graph",
        }:
            raise ValueError(
                "execution must be eager, compile_dynamics, or cuda_graph"
            )
        if not isinstance(self.config.get("compile_dynamic", False), bool):
            raise ValueError("compile_dynamic must be true or false")
        if int(self.config.get("compile_recompile_limit", 8)) < 1:
            raise ValueError("compile_recompile_limit must be positive")
        if self.config["precision"] not in {"float32", "bfloat16", "float16"}:
            raise ValueError("precision must be float32, bfloat16, or float16")
        precision_scope = self.config.get("precision_scope", "full_model")
        if precision_scope not in {
            "full_model", "dit_ffn", "dit_features", "dit_egnn_features", "all_dynamics_linears"
        }:
            raise ValueError("unsupported precision_scope")
        if precision_scope != "full_model":
            if self.config["precision"] != "bfloat16":
                raise ValueError("selective precision scopes require bfloat16")
            if (
                self.config["sampler_implementation"] != "coordinate_only_cached"
                or self.config["dynamics_dispatch"] != "direct_ema"
                or self.config["attention_implementation"] != "homogeneous_batched"
                or self.config["dynamics_layout"] != "flattened_edges"
            ):
                raise ValueError("selective BF16 requires the specialized homogeneous path")
        linear_implementation = self.config.get("precision_linear_implementation", "autocast")
        if linear_implementation not in {
            "autocast", "bf16_fp32_output", "bf16x3_fp32_output", "bf16x6_fp32_output",
            "triton_bf16x3_fp32_output",
        }:
            raise ValueError("unsupported precision_linear_implementation")
        if int(self.config.get("precision_linear_minimum_rows", 0)) < 0:
            raise ValueError("precision_linear_minimum_rows must be nonnegative")
        if linear_implementation == "autocast" and int(self.config.get("precision_linear_minimum_rows", 0)):
            raise ValueError("precision_linear_minimum_rows requires FP32-output products")
        if linear_implementation != "autocast" and precision_scope == "full_model":
            raise ValueError("BF16 FP32-output linears require a selective precision scope")
        if precision_scope == "all_dynamics_linears" and (
            linear_implementation == "autocast"
            or self.config["coordinate_head_implementation"] != "upstream_separate"
        ):
            raise ValueError(
                "all_dynamics_linears requires FP32-output products and unfused coordinate heads"
            )
        bf16_reduction = self.config.get("bf16_reduced_precision_reduction")
        if bf16_reduction is not None and not isinstance(bf16_reduction, bool):
            raise ValueError("bf16_reduced_precision_reduction must be true, false, or null")
        if linear_implementation != "autocast" and bf16_reduction is not False:
            raise ValueError("BF16 FP32-output linears require full-precision reductions")
        if self.config["compile_failure_policy"] != "fail":
            raise ValueError(
                "LoQI compiled candidates must fail clearly; benchmark eager as a separate run"
            )
        if self.config["oom_fallback_policy"] != "fail_attempts":
            raise ValueError(
                "Only the explicit fail_attempts OOM policy is currently supported"
            )

    def _configure_inference_dispatch(self) -> None:
        """Select explicitly equivalent inference wrappers without changing weights."""
        self._inference_dynamics = self.model.dynamics
        self._inference_self_conditioning = self.model.self_conditioning_module
        if self.config["dynamics_dispatch"] == "direct_ema":
            dynamics = self.model.dynamics
            if dynamics.training or not bool(getattr(dynamics, "ema", False)):
                raise RuntimeError(
                    "direct_ema requires an eval-mode ModelWithEMA with EMA enabled"
                )
            averaged = getattr(dynamics, "ema_model", None)
            target = getattr(averaged, "module", None)
            if target is None:
                raise RuntimeError("direct_ema could not resolve ema_model.module")
            self._inference_dynamics = target

        if self.config["self_conditioning_dispatch"] == "direct_ema":
            conditioning = self.model.self_conditioning_module
            if conditioning is None:
                raise RuntimeError(
                    "direct_ema self-conditioning requires a self-conditioning module"
                )
            if conditioning.training or not bool(getattr(conditioning, "ema", False)):
                raise RuntimeError(
                    "direct_ema self-conditioning requires an eval-mode ModelWithEMA "
                    "with EMA enabled"
                )
            target = getattr(getattr(conditioning, "ema_model", None), "module", None)
            if target is None:
                raise RuntimeError(
                    "direct_ema could not resolve the self-conditioning ema_model.module"
                )
            self._inference_self_conditioning = target

        if (
            self.config["coordinate_head_implementation"]
            == "fused_first_projection"
        ):
            self._install_fused_egnn_coordinate_heads(self._inference_dynamics)

        if self.config["dynamics_layout"] == "homogeneous_dense_complete":
            self._install_homogeneous_dense_dynamics(self._inference_dynamics)
            return

        if self.config["dynamics_wrapper"] == "coordinate_only":
            self._install_coordinate_only_megafn_forward(
                self._inference_dynamics,
                cache_static_embeddings=(
                    self.config["static_embedding_cache"] == "atom_edge"
                ),
                homogeneous_coordinates=(
                    self.config["coordinate_normalization_implementation"]
                    == "homogeneous_reshape"
                ),
            )
        if self.config["attention_implementation"] == "homogeneous_batched":
            self._install_homogeneous_batched_attention(
                self._inference_dynamics,
                message_aggregation=self.config["dit_message_aggregation"],
            )
        if (
            self.config["egnn_coordinate_aggregation"] == "target_major_reshape"
            or self.config["coordinate_normalization_implementation"]
            == "homogeneous_reshape"
        ):
            self._install_homogeneous_egnn_reductions(
                self._inference_dynamics,
                target_major=(
                    self.config["egnn_coordinate_aggregation"]
                    == "target_major_reshape"
                ),
                homogeneous_coordinates=(
                    self.config["coordinate_normalization_implementation"]
                    == "homogeneous_reshape"
                ),
            )
        if self.config["egnn_graph_reduction"] == "graph_count":
            self._install_graph_count_egnn_reductions(self._inference_dynamics)
        if self.config["normalization_implementation"] == "homogeneous_reshape":
            self._install_homogeneous_graph_normalization(self._inference_dynamics)
        egnn_projection = self.config.get("egnn_message_projection", "upstream_concat")
        if egnn_projection.startswith("factored_invariant_"):
            self._install_factored_egnn_message_projection(
                self._inference_dynamics, accumulate_fp32=egnn_projection.endswith("bf16")
            )
        dit_projection = self.config.get("dit_message_projection", "upstream_concat")
        if dit_projection.startswith("factored_invariant_"):
            self._install_factored_dit_message_projection(
                self._inference_dynamics, accumulate_fp32=dit_projection.endswith("bf16")
            )
        precision_scope = self.config.get("precision_scope", "full_model")
        if precision_scope != "full_model":
            self._install_selective_bfloat16(
                self._inference_dynamics,
                precision_scope,
                linear_implementation=self.config.get("precision_linear_implementation", "autocast"),
                minimum_rows=int(self.config.get("precision_linear_minimum_rows", 0)),
            )

    @staticmethod
    def _split_bfloat16(value: Any, components: int) -> tuple[Any, ...]:
        torch = importlib.import_module("torch")
        parts = []
        remainder = value
        for index in range(components):
            part = remainder.to(dtype=torch.bfloat16)
            parts.append(part)
            if index + 1 < components:
                remainder = remainder - part.float()
        return tuple(parts)

    @staticmethod
    def _bfloat16_product_fp32(left: tuple[Any, ...], right: tuple[Any, ...]) -> Any:
        """Accumulate 1/3/6 leading BF16 matrix products into an FP32 output."""
        torch = importlib.import_module("torch")
        if len(left) != len(right) or len(left) not in {1, 2, 3}:
            raise ValueError("BF16 product requires matching 1/2/3-component inputs")
        result = None
        # Sum smaller contributions before the leading product. Keeping terms
        # with i+j < components gives 1, 3, or 6 products respectively.
        for degree in reversed(range(len(left))):
            for i in range(degree + 1):
                product = torch.mm(left[i], right[degree - i].t(), out_dtype=torch.float32)
                if result is None:
                    result = product
                else:
                    result.add_(product)
        return result

    @staticmethod
    def _install_selective_bfloat16(
        module: Any, scope: str, *, linear_implementation: str = "autocast",
        minimum_rows: int = 0,
    ) -> None:
        """Experiment with BF16 linear arithmetic, retaining FP32 geometry state."""
        actual = f"{type(module).__module__}.{type(module).__name__}"
        expected = "megalodon.models.denoising_models.MegaFNV3ConfWrapper"
        if actual != expected:
            raise RuntimeError(f"selective BF16 requires the pinned {expected}: {actual}")
        torch = importlib.import_module("torch")
        names = ("ffn", "ffn_edge")
        if scope in {"dit_features", "dit_egnn_features", "all_dynamics_linears"}:
            names += (
                "feature_embedder", "qkv_proj", "out_projection",
                "lin_edge0", "lin_edge1",
            )
        elif scope != "dit_ffn":
            raise ValueError(f"unsupported selective BF16 scope: {scope}")

        def forward(child, value):
            if value.dtype != torch.float32:
                raise RuntimeError("selective BF16 feature boundary requires FP32 input")
            with torch.autocast(device_type=value.device.type, dtype=torch.bfloat16):
                result = child._casf_fp32_forward(value)
            return result.float()

        targets = []
        for layer in module.dit_layers:
            layer_type = f"{type(layer).__module__}.{type(layer).__name__}"
            if layer_type != "megalodon.dynamics.fn_model.DiTeBlock":
                raise RuntimeError(f"selective BF16 found an unexpected layer: {layer_type}")
            for name in names:
                child = getattr(layer, name, None)
                if not isinstance(child, torch.nn.Module):
                    raise RuntimeError(f"selective BF16 missing feature module: {name}")
                if hasattr(child, "_casf_fp32_forward"):
                    raise RuntimeError("selective BF16 module was already patched")
                if any(p.dtype != torch.float32 for p in child.parameters()):
                    raise RuntimeError("selective BF16 requires original FP32 master weights")
                targets.append(child)
        if scope in {"dit_egnn_features", "all_dynamics_linears"}:
            for layer in module.egnn_layers:
                layer_type = f"{type(layer).__module__}.{type(layer).__name__}"
                if layer_type != "megalodon.dynamics.fn_model.XEGNNK":
                    raise RuntimeError(f"selective BF16 found an unexpected EGNN layer: {layer_type}")
                # These operate on invariant scalar features. coord_projection,
                # phi_x and phi_x_cross produce coordinate features and stay FP32.
                for name in ("h_projection", "phi_message"):
                    child = getattr(layer, name, None)
                    if not isinstance(child, torch.nn.Module):
                        raise RuntimeError(f"selective BF16 missing EGNN feature module: {name}")
                    if hasattr(child, "_casf_fp32_forward"):
                        raise RuntimeError("selective BF16 EGNN module was already patched")
                    if any(p.dtype != torch.float32 for p in child.parameters()):
                        raise RuntimeError("selective BF16 requires original FP32 master weights")
                    targets.append(child)
        if scope == "all_dynamics_linears":
            if linear_implementation == "autocast":
                raise ValueError("all_dynamics_linears requires FP32-output products")
            targets = [module]
        if not targets:
            raise RuntimeError("selective BF16 found no feature modules")
        if linear_implementation != "autocast":
            components_by_implementation = {
                "bf16_fp32_output": 1,
                "bf16x3_fp32_output": 2,
                "bf16x6_fp32_output": 3,
                "triton_bf16x3_fp32_output": 0,
            }
            if linear_implementation not in components_by_implementation:
                raise ValueError(f"unsupported BF16 linear implementation: {linear_implementation}")
            components = components_by_implementation[linear_implementation]
            fused = (
                importlib.import_module("casf_benchmark.pilot.loqi_matmul").fused_linear
                if components == 0 else None
            )
            linears = list(dict.fromkeys(
                child for target in targets for child in target.modules()
                if isinstance(child, torch.nn.Linear)
            ))
            if not linears:
                raise RuntimeError("selective BF16 found no Linear modules")

            def linear_forward(child, value):
                if value.dtype != torch.float32 or value.ndim < 1:
                    raise RuntimeError(
                        "BF16 FP32-output linear requires an FP32 input; "
                        f"received dtype={value.dtype}, ndim={value.ndim}"
                    )
                if scope != "all_dynamics_linears" and value.ndim != 2:
                    raise RuntimeError("feature-only BF16 linear requires a 2D FP32 input")
                output_shape = (*value.shape[:-1], child.out_features)
                matrix = value.reshape(-1, value.shape[-1])
                if matrix.shape[0] < minimum_rows:
                    return child._casf_fp32_forward(value)
                if fused is not None:
                    return fused(value, child.weight, child.bias, precision="bf16x3")
                left = LoqiGenerator._split_bfloat16(matrix, components)
                right = tuple(getattr(child, f"_casf_bf16_weight_{i}") for i in range(components))
                result = LoqiGenerator._bfloat16_product_fp32(left, right)
                if child.bias is not None:
                    result = result + child.bias
                return result.reshape(output_shape)

            for child in linears:
                if hasattr(child, "_casf_fp32_forward"):
                    raise RuntimeError("BF16 Linear module was already patched")
                if any(p.dtype != torch.float32 for p in child.parameters()):
                    raise RuntimeError("BF16 Linear requires original FP32 master weights")
                parts = LoqiGenerator._split_bfloat16(child.weight.detach(), components) if components else ()
                for i, part in enumerate(parts):
                    child.register_buffer(f"_casf_bf16_weight_{i}", part, persistent=False)
                child._casf_fp32_forward = child.forward
                child.forward = MethodType(linear_forward, child)
            module._casf_precision_scope = scope
            module._casf_precision_linear_implementation = linear_implementation
            module._casf_precision_linear_minimum_rows = minimum_rows
            return
        for child in targets:
            child._casf_fp32_forward = child.forward
            child.forward = MethodType(forward, child)
        module._casf_precision_scope = scope

    @staticmethod
    def _install_factored_dit_message_projection(module: Any, *, accumulate_fp32: bool = False) -> None:
        """Project the two repeated node fields before complete-edge gathering."""
        expected = "megalodon.models.denoising_models.MegaFNV3ConfWrapper"
        actual = f"{type(module).__module__}.{type(module).__name__}"
        if actual != expected:
            raise RuntimeError(f"factored DiT projection requires pinned {expected}: {actual}")
        torch = importlib.import_module("torch")
        functional = importlib.import_module("torch.nn.functional")

        def messages(layer, nodes, edges, distances, source, target):
            pair = functional.linear(nodes, layer._casf_dit_message_node_weight)
            edge_projection = functional.linear(
                torch.cat([edges, distances], dim=-1), layer._casf_dit_message_edge_weight
            )
            if accumulate_fp32:
                pair, edge_projection = pair.float(), edge_projection.float()
            source_features, target_features = pair.chunk(2, dim=-1)
            hidden = source_features[source] + target_features[target]
            hidden = hidden + edge_projection
            first, activation, last = layer.feature_embedder.layers
            if first.bias is not None:
                hidden = hidden + first.bias
            return last(activation(hidden))

        for layer in module.dit_layers:
            layer_type = f"{type(layer).__module__}.{type(layer).__name__}"
            if layer_type != "megalodon.dynamics.fn_model.DiTeBlock" or not getattr(
                layer, "_casf_homogeneous_attention", False
            ):
                raise RuntimeError("factored DiT projection requires its active homogeneous dispatch")
            layers = layer.feature_embedder.layers
            if (
                len(layers) != 3 or not isinstance(layers[0], torch.nn.Linear)
                or not isinstance(layers[1], torch.nn.SiLU)
                or not isinstance(layers[2], torch.nn.Linear)
            ):
                raise RuntimeError("factored DiT projection found an unexpected message MLP")
            first, width = layers[0], int(layer.hidden_size)
            if (
                first.in_features != 2 * width + layer.lin_edge1.in_features
                or first.out_features != width or layers[2].in_features != width
            ):
                raise RuntimeError("factored DiT projection found an unexpected feature layout")
            if any(p.dtype != torch.float32 for p in layer.feature_embedder.parameters()):
                raise RuntimeError("factored DiT projection requires unchanged FP32 weights")
            if hasattr(layer, "_casf_factored_dit_messages"):
                raise RuntimeError("factored DiT projection was already installed")
            weight = first.weight.detach()
            layer.register_buffer(
                "_casf_dit_message_node_weight",
                torch.cat((weight[:, :width], weight[:, width:2 * width]), dim=0),
                persistent=False,
            )
            layer.register_buffer(
                "_casf_dit_message_edge_weight", weight[:, 2 * width:].contiguous(),
                persistent=False,
            )
            layer._casf_factored_dit_messages = MethodType(messages, layer)

    @staticmethod
    def _install_factored_egnn_message_projection(module: Any, *, accumulate_fp32: bool = False) -> None:
        """Project repeated node/time fields before gathering complete-graph edges."""
        expected = "megalodon.models.denoising_models.MegaFNV3ConfWrapper"
        actual = f"{type(module).__module__}.{type(module).__name__}"
        if actual != expected:
            raise RuntimeError(f"factored EGNN projection requires pinned {expected}: {actual}")
        torch = importlib.import_module("torch")
        functional = importlib.import_module("torch.nn.functional")

        def messages(layer, node_features, edge_features, time_features, source, target, batch):
            pair = functional.linear(node_features, layer._casf_message_node_weight)
            time_projection = functional.linear(time_features, layer._casf_message_time_weight)
            edge_projection = functional.linear(edge_features, layer._casf_message_edge_weight)
            if accumulate_fp32:
                pair, time_projection, edge_projection = pair.float(), time_projection.float(), edge_projection.float()
            target_features, source_features = pair.chunk(2, dim=-1)
            hidden = target_features[target] + source_features[source]
            hidden = hidden + edge_projection
            hidden = hidden + time_projection[batch[source]]
            first, activation, last = layer.phi_message.layers
            if first.bias is not None:
                hidden = hidden + first.bias
            return last(activation(hidden))

        for layer in module.egnn_layers:
            layer_type = f"{type(layer).__module__}.{type(layer).__name__}"
            if layer_type != "megalodon.dynamics.fn_model.XEGNNK" or layer.prune_edges:
                raise RuntimeError("factored EGNN projection requires pinned unpruned XEGNNK")
            if getattr(layer, "_casf_egnn_dispatch", None) != "homogeneous_reductions":
                raise RuntimeError("factored EGNN projection requires its active homogeneous dispatch")
            layers = layer.phi_message.layers
            if (
                len(layers) != 3 or not isinstance(layers[0], torch.nn.Linear)
                or not isinstance(layers[1], torch.nn.SiLU)
                or not isinstance(layers[2], torch.nn.Linear)
            ):
                raise RuntimeError("factored EGNN projection found an unexpected message MLP")
            first = layers[0]
            width = int(layer.h_projection[0].out_features)
            distance_width = int(layer.coord_projection.out_features)
            if (
                first.in_features != 4 * width + distance_width
                or first.out_features != width or layers[2].in_features != width
            ):
                raise RuntimeError("factored EGNN projection found an unexpected feature layout")
            if any(p.dtype != torch.float32 for p in layer.phi_message.parameters()):
                raise RuntimeError("factored EGNN projection requires unchanged FP32 weights")
            if hasattr(layer, "_casf_factored_messages"):
                raise RuntimeError("factored EGNN projection was already installed")
            weight = first.weight.detach()
            edge_end = 3 * width + distance_width
            layer.register_buffer(
                "_casf_message_node_weight",
                torch.cat((weight[:, :width], weight[:, width:2 * width]), dim=0),
                persistent=False,
            )
            layer.register_buffer(
                "_casf_message_edge_weight", weight[:, 2 * width:edge_end].contiguous(),
                persistent=False,
            )
            layer.register_buffer(
                "_casf_message_time_weight", weight[:, edge_end:].contiguous(), persistent=False,
            )
            layer._casf_factored_messages = MethodType(messages, layer)

    @staticmethod
    def _install_fused_egnn_coordinate_heads(module: Any) -> None:
        """Fuse the shared-input first projections of the two EGNN heads."""
        expected = "megalodon.models.denoising_models.MegaFNV3ConfWrapper"
        actual = f"{type(module).__module__}.{type(module).__name__}"
        if actual != expected:
            raise RuntimeError(
                "fused EGNN coordinate heads are restricted to the pinned "
                f"{expected}; found {actual}"
            )
        torch = importlib.import_module("torch")
        functional = importlib.import_module("torch.nn.functional")

        def heads(layer, messages):
            hidden = functional.linear(
                messages,
                layer._casf_fused_head_first_weight,
                layer._casf_fused_head_first_bias,
            )
            coordinate_hidden, cross_hidden = hidden.split(
                layer._casf_fused_head_hidden_size, dim=-1
            )
            coordinate_hidden = functional.silu(coordinate_hidden)
            cross_hidden = functional.silu(cross_hidden)
            coordinate = functional.linear(
                coordinate_hidden,
                layer.phi_x.layers[2].weight,
                layer.phi_x.layers[2].bias,
            )
            cross = functional.linear(
                cross_hidden,
                layer.phi_x_cross.layers[2].weight,
                layer.phi_x_cross.layers[2].bias,
            )
            return coordinate, cross

        expected_layer = "megalodon.dynamics.fn_model.XEGNNK"
        expected_linear = "torch.nn.modules.linear.Linear"
        expected_silu = "torch.nn.modules.activation.SiLU"
        for layer in module.egnn_layers:
            actual_layer = f"{type(layer).__module__}.{type(layer).__name__}"
            if actual_layer != expected_layer or not layer.use_cross_product:
                raise RuntimeError(
                    "fused EGNN coordinate heads require pinned cross-product "
                    f"{expected_layer} layers; found {actual_layer}"
                )
            paths = (layer.phi_x.layers, layer.phi_x_cross.layers)
            if any(
                len(path) != 3
                or f"{type(path[0]).__module__}.{type(path[0]).__name__}"
                != expected_linear
                or f"{type(path[1]).__module__}.{type(path[1]).__name__}"
                != expected_silu
                or f"{type(path[2]).__module__}.{type(path[2]).__name__}"
                != expected_linear
                or path[0].bias is None
                for path in paths
            ):
                raise RuntimeError(
                    "fused EGNN coordinate heads found an unexpected MLP layout"
                )
            hidden_size = int(paths[0][0].out_features)
            if int(paths[1][0].out_features) != hidden_size:
                raise RuntimeError(
                    "fused EGNN coordinate heads require equal hidden sizes"
                )
            layer._casf_fused_head_hidden_size = hidden_size
            layer._casf_fused_head_first_weight = torch.cat(
                [paths[0][0].weight, paths[1][0].weight], dim=0
            ).detach()
            layer._casf_fused_head_first_bias = torch.cat(
                [paths[0][0].bias, paths[1][0].bias], dim=0
            ).detach()
            layer._casf_coordinate_heads = MethodType(heads, layer)

    @staticmethod
    def _install_homogeneous_dense_dynamics(module: Any) -> None:
        """Run the pinned complete graph as dense homogeneous tensors.

        Every production dynamics call contains repeated copies of one molecule.
        The upstream implementation flattens those copies, materializes global
        source/target indexes, and reconstructs graph reductions with atomics. This
        path retains the diagonal only as an inert padding slot and evaluates the
        same FP32 layer weights on ``[graph, target, source, feature]`` tensors.
        """
        expected = "megalodon.models.denoising_models.MegaFNV3ConfWrapper"
        actual = f"{type(module).__module__}.{type(module).__name__}"
        if actual != expected:
            raise RuntimeError(
                "homogeneous dense dynamics are restricted to the pinned "
                f"{expected}; found {actual}"
            )
        torch = importlib.import_module("torch")
        functional = importlib.import_module("torch.nn.functional")
        expected_dit = "megalodon.dynamics.fn_model.DiTeBlock"
        expected_egnn = "megalodon.dynamics.fn_model.XEGNNK"
        for layer in module.dit_layers:
            actual_layer = f"{type(layer).__module__}.{type(layer).__name__}"
            if actual_layer != expected_dit:
                raise RuntimeError(
                    "homogeneous dense dynamics found an unexpected DiT layer: "
                    f"{actual_layer}"
                )
        for layer in module.egnn_layers:
            actual_layer = f"{type(layer).__module__}.{type(layer).__name__}"
            if actual_layer != expected_egnn or layer.prune_edges:
                raise RuntimeError(
                    "homogeneous dense dynamics require pinned unpruned XEGNNK "
                    f"layers; found {actual_layer}, prune_edges={layer.prune_edges}"
                )

        def graph_norm(norm, values, off_diagonal_mask=None):
            if norm.mode != "graph":
                raise RuntimeError(
                    "homogeneous dense dynamics require graph-mode LayerNorm"
                )
            if off_diagonal_mask is None:
                reduce_dims = tuple(range(1, values.dim()))
                mean = values.mean(dim=reduce_dims, keepdim=True)
                centered = values - mean
                variance = (centered * centered).mean(
                    dim=reduce_dims, keepdim=True
                )
            else:
                mask = off_diagonal_mask.reshape(
                    1,
                    off_diagonal_mask.shape[0],
                    off_diagonal_mask.shape[1],
                    1,
                )
                feature_count = values.shape[-1]
                nodes_per_graph = int(off_diagonal_mask.shape[0])
                denominator = (
                    nodes_per_graph * (nodes_per_graph - 1) * feature_count
                )
                mean = (values * mask).sum(
                    dim=(1, 2, 3), keepdim=True
                ) / denominator
                centered = values - mean
                variance = ((centered * centered) * mask).sum(
                    dim=(1, 2, 3), keepdim=True
                ) / denominator
            output = centered / torch.sqrt(variance + norm.eps)
            if norm.weight is not None and norm.bias is not None:
                output = output * norm.weight + norm.bias
            return output

        def modulate(values, shift, scale):
            return values * (1 + scale) + shift

        def dense_distances(wrapped, positions):
            projected = wrapped.dist_projection(positions)
            source = projected.unsqueeze(1)
            target = projected.unsqueeze(2)
            difference = source - target
            radial = (difference * difference).sum(dim=3)
            if wrapped.scale_dist_features >= 2:
                dot = (source * target).sum(dim=3)
                radial = torch.cat(
                    [radial, dot.expand_as(radial)], dim=-1
                )
            if wrapped.scale_dist_features == 4:
                source_norm = (
                    (source * source)
                    .sum(dim=3)
                    .clamp(min=1e-6)
                    .sqrt()
                    .expand_as(radial[..., : projected.shape[-1]])
                )
                target_norm = (
                    (target * target)
                    .sum(dim=3)
                    .clamp(min=1e-6)
                    .sqrt()
                    .expand_as(radial[..., : projected.shape[-1]])
                )
                radial = torch.cat([radial, source_norm, target_norm], dim=-1)
            return radial

        def dit_forward(layer, nodes, edges, te_h, te_e, distances, mask):
            graph_count, nodes_per_graph, hidden_size = nodes.shape
            (
                shift_msa,
                scale_msa,
                gate_msa,
                shift_mlp,
                scale_mlp,
                gate_mlp,
            ) = layer.adaLN_modulation(te_h).chunk(6, dim=-1)
            shift_msa = shift_msa.unsqueeze(1)
            scale_msa = scale_msa.unsqueeze(1)
            gate_msa = gate_msa.unsqueeze(1)
            shift_mlp = shift_mlp.unsqueeze(1)
            scale_mlp = scale_mlp.unsqueeze(1)
            gate_mlp = gate_mlp.unsqueeze(1)
            (
                edge_shift_msa,
                edge_scale_msa,
                edge_gate_msa,
                edge_shift_mlp,
                edge_scale_mlp,
                edge_gate_mlp,
            ) = layer.adaLN_edge_modulation(te_e).chunk(6, dim=-1)
            edge_shift_msa = edge_shift_msa[:, None, None, :]
            edge_scale_msa = edge_scale_msa[:, None, None, :]
            edge_gate_msa = edge_gate_msa[:, None, None, :]
            edge_shift_mlp = edge_shift_mlp[:, None, None, :]
            edge_scale_mlp = edge_scale_mlp[:, None, None, :]
            edge_gate_mlp = edge_gate_mlp[:, None, None, :]

            node_norm = modulate(
                graph_norm(layer.norm1, nodes), shift_msa, scale_msa
            )
            edge_norm = modulate(
                graph_norm(layer.norm1_edge, edges, mask),
                edge_shift_msa,
                edge_scale_msa,
            )
            source_nodes = node_norm[:, None, :, :].expand(
                graph_count, nodes_per_graph, nodes_per_graph, hidden_size
            )
            target_nodes = node_norm[:, :, None, :].expand_as(source_nodes)
            messages = layer.feature_embedder(
                torch.cat(
                    [source_nodes, target_nodes, edge_norm, distances], dim=-1
                )
            )
            messages = messages * mask[None, :, :, None]
            node_messages = messages.sum(dim=1) / (nodes_per_graph - 1)

            query, key, value = layer.qkv_proj(node_messages).chunk(3, dim=-1)
            query = graph_norm(layer.norm_q, query)
            key = graph_norm(layer.norm_k, key)
            query = query.reshape(
                graph_count, nodes_per_graph, layer.num_heads, layer.d_head
            ).permute(0, 2, 1, 3)
            key = key.reshape(
                graph_count, nodes_per_graph, layer.num_heads, layer.d_head
            ).permute(0, 2, 1, 3)
            value = value.reshape(
                graph_count, nodes_per_graph, layer.num_heads, layer.d_head
            ).permute(0, 2, 1, 3)
            attention = functional.scaled_dot_product_attention(query, key, value)
            attention = attention.permute(0, 2, 1, 3).contiguous().reshape(
                graph_count, nodes_per_graph, hidden_size
            )
            projected = layer.out_projection(attention)

            nodes = nodes + gate_msa * projected
            projected_source = projected[:, None, :, :].expand(
                graph_count, nodes_per_graph, nodes_per_graph, hidden_size
            )
            projected_target = projected[:, :, None, :].expand_as(
                projected_source
            )
            edges = edges + edge_gate_msa * layer.lin_edge0(
                projected_source + projected_target
            )
            nodes = nodes + gate_mlp * layer.ffn(
                graph_norm(
                    layer.ffn_norm,
                    modulate(
                        graph_norm(layer.norm2, nodes), shift_mlp, scale_mlp
                    ),
                )
            )
            edge_input = layer.lin_edge1(torch.cat([edges, distances], dim=-1))
            edges = edges + edge_gate_mlp * layer.ffn_edge(
                graph_norm(
                    layer.ffn_norm_edge,
                    modulate(
                        graph_norm(layer.norm2_edge, edge_input, mask),
                        edge_shift_mlp,
                        edge_scale_mlp,
                    ),
                    mask,
                )
            )
            return nodes, edges

        def egnn_forward(layer, positions, nodes, edges, te_e):
            graph_count, nodes_per_graph = positions.shape[:2]
            positions = positions - positions.mean(dim=1, keepdim=True)
            norms = torch.norm(positions, dim=2, keepdim=True)
            positions = (
                layer.x_norm.weight
                * positions
                / (norms.mean(dim=1, keepdim=True) + layer.x_norm.eps)
            )
            nodes = graph_norm(layer.h_norm, layer.h_projection(nodes))
            source_positions = positions[:, None, :, :, :].expand(
                graph_count,
                nodes_per_graph,
                nodes_per_graph,
                *positions.shape[2:],
            )
            target_positions = positions[:, :, None, :, :].expand_as(
                source_positions
            )
            relative = source_positions - target_positions
            relative_distance = (relative * relative).sum(dim=-2)
            projected = layer.coord_projection(positions)
            projected_source = projected[:, None, :, :, :].expand(
                graph_count,
                nodes_per_graph,
                nodes_per_graph,
                *projected.shape[2:],
            )
            projected_target = projected[:, :, None, :, :].expand_as(
                projected_source
            )
            projected_delta = projected_source - projected_target
            projected_distance = (projected_delta * projected_delta).sum(dim=-2)
            edge_features = torch.cat([edges, projected_distance], dim=-1)
            source_nodes = nodes[:, None, :, :].expand(
                graph_count,
                nodes_per_graph,
                nodes_per_graph,
                nodes.shape[-1],
            )
            target_nodes = nodes[:, :, None, :].expand_as(source_nodes)
            time_features = te_e[:, None, None, :].expand(
                graph_count,
                nodes_per_graph,
                nodes_per_graph,
                te_e.shape[-1],
            )
            messages = layer.phi_message(
                torch.cat(
                    [target_nodes, source_nodes, edge_features, time_features],
                    dim=-1,
                )
            )
            fused_heads = getattr(layer, "_casf_coordinate_heads", None)
            if fused_heads is None:
                coordinate_weights = layer.phi_x(messages)
                cross_weights = None
            else:
                coordinate_weights, cross_weights = fused_heads(messages)
            if layer.coor_update_clamp_value:
                coordinate_weights.clamp_(
                    min=-layer.coor_update_clamp_value,
                    max=layer.coor_update_clamp_value,
                )
            normalized_relative = relative / (
                1 + torch.sqrt(relative_distance.unsqueeze(-2) + 1e-8)
            )
            update = (
                normalized_relative * coordinate_weights.unsqueeze(-2)
            ).sum(dim=2)
            output = positions + update
            if layer.use_cross_product:
                cross = torch.cross(
                    source_positions, target_positions, dim=-2
                )
                cross = cross / (
                    1 + torch.linalg.norm(cross, dim=-2, keepdim=True)
                )
                if cross_weights is None:
                    cross_weights = layer.phi_x_cross(messages)
                if layer.coor_update_clamp_value:
                    cross_weights.clamp_(
                        min=-layer.coor_update_clamp_value,
                        max=layer.coor_update_clamp_value,
                    )
                output = output + (
                    cross * cross_weights.unsqueeze(-2)
                ).sum(dim=2)
            return output

        def dense_forward(wrapped, batch, time, time_index):
            cache = getattr(wrapped, "_casf_static_embedding_cache", None)
            if cache is None or batch["batch"] is not cache["batch"]:
                raise RuntimeError("homogeneous dense dynamics cache is not prepared")
            positions = wrapped.coord_emb(batch["x_t"].unsqueeze(-1)).reshape(
                cache["graph_count"],
                cache["nodes_per_graph"],
                3,
                wrapped.n_vector_features,
            )
            nodes = cache["dense_atom_embeddings"]
            edges = cache["dense_edge_embeddings"]
            mask = cache["off_diagonal_mask"]
            te_h, te_e = _time_embeddings(wrapped, time, time_index)
            for dit_layer, egnn_layer in zip(
                wrapped.dit_layers, wrapped.egnn_layers
            ):
                distances = dense_distances(wrapped, positions)
                nodes, edges = dit_forward(
                    dit_layer, nodes, edges, te_h, te_e, distances, mask
                )
                positions = egnn_forward(
                    egnn_layer, positions, nodes, edges, te_e
                )
            coordinates = wrapped.coord_pred(positions).squeeze(-1)
            coordinates = coordinates - coordinates.mean(dim=1, keepdim=True)
            return coordinates.reshape(-1, coordinates.shape[-1])

        def forward(
            wrapped,
            batch,
            time,
            conditional_batch=None,
            timesteps=None,
            return_features=False,
        ):
            del conditional_batch
            if return_features:
                raise RuntimeError(
                    "homogeneous dense dynamics do not return discrete features"
                )
            resolved_steps = timesteps if timesteps is not None else wrapped.timesteps
            time_index = None
            if wrapped.time_type == "discrete" and resolved_steps is not None:
                time_index = time[0].to(dtype=torch.long)
                time = (resolved_steps - time.float()) / resolved_steps
            return {"x_hat": dense_forward(wrapped, batch, time, time_index)}

        module.forward = MethodType(forward, module)
        module._casf_static_embedding_cache = None
        module._casf_time_embedding_cache = None

    @staticmethod
    def _install_coordinate_only_megafn_forward(
        module: Any,
        *,
        cache_static_embeddings: bool = False,
        homogeneous_coordinates: bool = False,
    ) -> None:
        """Bypass generic discrete outputs unused by coordinate-only sampling."""
        expected = "megalodon.models.denoising_models.MegaFNV3ConfWrapper"
        actual = f"{type(module).__module__}.{type(module).__name__}"
        if actual != expected:
            raise RuntimeError(
                "coordinate_only dynamics wrapper is restricted to the pinned "
                f"{expected}; found {actual}"
            )
        fn_model = importlib.import_module("megalodon.dynamics.fn_model")
        torch = importlib.import_module("torch")
        base = fn_model.MegaFNV3Conf

        def coordinate_forward(
            wrapped,
            *,
            batch,
            X,
            E_idx,
            t,
            H,
            E,
            time_index,
        ):
            pos = wrapped.coord_emb(X.unsqueeze(-1))
            if cache_static_embeddings:
                cache = getattr(wrapped, "_casf_static_embedding_cache", None)
                if cache is None:
                    raise RuntimeError("LoQI static embedding cache is not prepared")
                if batch is not cache["batch"] or E_idx is not cache["edge_index"]:
                    raise RuntimeError(
                        "LoQI static embedding cache input identity changed"
                    )
                H = cache["atom_embeddings"]
                edge_attr = cache["edge_embeddings"]
                edge_batch = cache["edge_batch"]
            else:
                H = wrapped.atom_embedder(H)
                edge_attr = wrapped.edge_embedder(E)
                edge_batch = batch[E_idx[0]]
            te_h, te_e = _time_embeddings(wrapped, t, time_index)
            for layer_index in range(len(wrapped.dit_layers)):
                proj_pos = wrapped.dist_projection(pos)
                distances = fn_model.coord2distfn(
                    proj_pos,
                    E_idx,
                    wrapped.scale_dist_features,
                    batch,
                )
                H, edge_attr = wrapped.dit_layers[layer_index](
                    batch,
                    H,
                    te_h,
                    edge_attr,
                    E_idx,
                    te_e,
                    distances,
                    edge_batch,
                    casf_time_index=time_index,
                )
                pos = wrapped.egnn_layers[layer_index](
                    batch, pos, H, E_idx, edge_attr, te_e
                )
            coordinates = wrapped.coord_pred(pos).squeeze(-1)
            if homogeneous_coordinates:
                graph_count = getattr(
                    wrapped, "_casf_coordinate_graph_count", None
                )
                if graph_count is None or coordinates.shape[0] % graph_count:
                    raise RuntimeError(
                        "homogeneous coordinate output layout is not prepared"
                    )
                grouped = coordinates.reshape(graph_count, -1, coordinates.shape[-1])
                coordinates = (grouped - grouped.mean(dim=1, keepdim=True)).reshape_as(
                    coordinates
                )
            else:
                coordinates = coordinates - fn_model.scatter_mean(
                    coordinates, index=batch, dim=0
                )[batch]
            return {"x_hat": coordinates}

        def forward(
            wrapped,
            batch,
            time,
            conditional_batch=None,
            timesteps=None,
            return_features=False,
        ):
            del conditional_batch
            if return_features:
                raise RuntimeError(
                    "coordinate_only dynamics wrapper does not return features"
                )
            resolved_steps = timesteps if timesteps is not None else wrapped.timesteps
            time_index = None
            if wrapped.time_type == "discrete" and resolved_steps is not None:
                time_index = time[0].to(dtype=torch.long)
                time = (resolved_steps - time.float()) / resolved_steps
            if cache_static_embeddings or homogeneous_coordinates:
                output = coordinate_forward(
                    wrapped,
                    batch=batch["batch"],
                    X=batch["x_t"],
                    H=batch["h_t"],
                    E_idx=batch["edge_index"],
                    E=batch["edge_attr_t"],
                    t=time,
                    time_index=time_index,
                )
            else:
                output = base.forward(
                    wrapped,
                    batch=batch["batch"],
                    X=batch["x_t"],
                    H=batch["h_t"],
                    E_idx=batch["edge_index"],
                    E=batch["edge_attr_t"],
                    t=time,
                )
            return {"x_hat": output["x_hat"]}

        module.forward = MethodType(forward, module)
        module._casf_time_embedding_cache = None
        if homogeneous_coordinates:
            module._casf_coordinate_graph_count = None

    @staticmethod
    def _install_graph_count_egnn_reductions(module: Any) -> None:
        """Avoid zero-filled graph reductions sized to the flattened node count."""
        expected = "megalodon.models.denoising_models.MegaFNV3ConfWrapper"
        actual = f"{type(module).__module__}.{type(module).__name__}"
        if actual != expected:
            raise RuntimeError(
                "graph_count EGNN reductions are restricted to the pinned "
                f"{expected}; found {actual}"
            )
        fn_model = importlib.import_module("megalodon.dynamics.fn_model")
        torch = importlib.import_module("torch")

        def forward(layer, batch, X, H, edge_index, edge_attr=None, te=None):
            graph_count = int(batch.max()) + 1
            X = X - fn_model.scatter_mean(
                X, index=batch, dim=0, dim_size=graph_count
            )[batch]
            X = layer.x_norm(X, batch)
            H = layer.h_projection(H)
            H = layer.h_norm(H, batch)
            source, target = edge_index
            rel_coors = X[source] - X[target]
            rel_dist = (rel_coors.transpose(1, 2) ** 2).sum(
                dim=-1, keepdim=False
            )
            if layer.prune_edges:
                test = fn_model.scatter_mean(rel_dist.sum(-1), batch[source])
                edge_cut_mask = rel_dist.sum(-1) < test[batch[source]] / 2
                edge_index = edge_index[:, edge_cut_mask]
                source, target = edge_index
                rel_coors = X[source] - X[target]
                rel_dist = (rel_coors.transpose(1, 2) ** 2).sum(
                    dim=-1, keepdim=False
                )
                edge_attr = edge_attr[edge_cut_mask]
            dist_coord = layer.coord_projection(X)
            dist_rel_coords = dist_coord[source] - dist_coord[target]
            rel_dist_feat = (dist_rel_coords.transpose(1, 2) ** 2).sum(
                dim=-1, keepdim=False
            )
            if edge_attr is not None:
                edge_attr_feat = torch.cat(
                    [edge_attr, rel_dist_feat], dim=-1
                )
            else:
                edge_attr_feat = rel_dist_feat
            messages = layer.phi_message(
                torch.cat(
                    [H[target], H[source], edge_attr_feat, te[batch[source]]],
                    dim=-1,
                )
            )
            coordinate_weights = layer.phi_x(messages)
            if layer.coor_update_clamp_value:
                coordinate_weights.clamp_(
                    min=-layer.coor_update_clamp_value,
                    max=layer.coor_update_clamp_value,
                )
            normalized_rel_coors = rel_coors / (
                1 + torch.sqrt(rel_dist.unsqueeze(1) + 1e-8)
            )
            coordinate_update = fn_model.scatter(
                normalized_rel_coors * coordinate_weights.unsqueeze(1),
                index=target,
                dim=0,
                reduce="sum",
                dim_size=X.shape[0],
            )
            output = X + coordinate_update
            if layer.use_cross_product:
                mean = fn_model.scatter(
                    X,
                    index=batch,
                    dim=0,
                    reduce="mean",
                    dim_size=graph_count,
                )
                source_has_mean = (source < graph_count).reshape(-1, 1, 1)
                target_has_mean = (target < graph_count).reshape(-1, 1, 1)
                source_mean = torch.where(
                    source_has_mean,
                    mean[source.clamp(max=graph_count - 1)],
                    torch.zeros((), dtype=X.dtype, device=X.device),
                )
                target_mean = torch.where(
                    target_has_mean,
                    mean[target.clamp(max=graph_count - 1)],
                    torch.zeros((), dtype=X.dtype, device=X.device),
                )
                x_source = X[source] - source_mean
                x_target = X[target] - target_mean
                cross = torch.cross(x_source, x_target, dim=1)
                cross = cross / (
                    1 + torch.linalg.norm(cross, dim=1, keepdim=True)
                )
                cross_weights = layer.phi_x_cross(messages)
                if layer.coor_update_clamp_value:
                    cross_weights.clamp_(
                        min=-layer.coor_update_clamp_value,
                        max=layer.coor_update_clamp_value,
                    )
                cross_update = fn_model.scatter(
                    cross * cross_weights.unsqueeze(1),
                    index=target,
                    dim=0,
                    reduce="sum",
                    dim_size=X.shape[0],
                )
                output = output + cross_update
            return output

        expected_layer = "megalodon.dynamics.fn_model.XEGNNK"
        for layer in module.egnn_layers:
            actual_layer = f"{type(layer).__module__}.{type(layer).__name__}"
            if actual_layer != expected_layer:
                raise RuntimeError(
                    "graph_count EGNN reductions found an unexpected layer: "
                    f"{actual_layer}"
                )
            layer.forward = MethodType(forward, layer)

    @staticmethod
    def _install_homogeneous_egnn_reductions(
        module: Any, *, target_major: bool, homogeneous_coordinates: bool
    ) -> None:
        """Use validated homogeneous layouts for selected EGNN reductions."""
        expected = "megalodon.models.denoising_models.MegaFNV3ConfWrapper"
        actual = f"{type(module).__module__}.{type(module).__name__}"
        if actual != expected:
            raise RuntimeError(
                "homogeneous EGNN reductions are restricted to the pinned "
                f"{expected}; found {actual}"
            )
        fn_model = importlib.import_module("megalodon.dynamics.fn_model")
        torch = importlib.import_module("torch")

        def target_sum(layer, values, edge_index, total_nodes):
            layout = getattr(layer, "_casf_complete_graph_layout", None)
            if layout is None or edge_index is not layout["edge_index"]:
                raise RuntimeError(
                    "target-major EGNN aggregation layout is not prepared"
                )
            degree = int(layout["degree"])
            if total_nodes != int(layout["total_nodes"]):
                raise RuntimeError(
                    "target-major EGNN aggregation node count changed"
                )
            if values.shape[0] != total_nodes * degree:
                raise RuntimeError(
                    "target-major EGNN aggregation edge count changed"
                )
            return values.reshape(total_nodes, degree, *values.shape[1:]).sum(dim=1)

        def forward(layer, batch, X, H, edge_index, edge_attr=None, te=None):
            if layer.prune_edges:
                raise RuntimeError(
                    "target-major EGNN aggregation does not support edge pruning"
                )
            layout = getattr(layer, "_casf_complete_graph_layout", None)
            if layout is None or edge_index is not layout["edge_index"]:
                raise RuntimeError("homogeneous EGNN layout is not prepared")
            if homogeneous_coordinates:
                graph_count = int(layout["graph_count"])
                nodes_per_graph = int(layout["nodes_per_graph"])
                grouped = X.reshape(
                    graph_count, nodes_per_graph, *X.shape[1:]
                )
                grouped = grouped - grouped.mean(dim=1, keepdim=True)
                norms = torch.norm(grouped, dim=2, keepdim=True)
                mean_norm = norms.mean(dim=1, keepdim=True)
                X = (
                    layer.x_norm.weight
                    * grouped
                    / (mean_norm + layer.x_norm.eps)
                ).reshape_as(X)
            else:
                X = X - fn_model.scatter_mean(
                    X, index=batch, dim=0, dim_size=X.shape[0]
                )[batch]
                X = layer.x_norm(X, batch)
            H = layer.h_projection(H)
            H = layer.h_norm(H, batch)
            source, target = edge_index
            rel_coors = X[source] - X[target]
            rel_dist = (rel_coors.transpose(1, 2) ** 2).sum(
                dim=-1, keepdim=False
            )
            dist_coord = layer.coord_projection(X)
            dist_rel_coords = dist_coord[source] - dist_coord[target]
            rel_dist_feat = (dist_rel_coords.transpose(1, 2) ** 2).sum(
                dim=-1, keepdim=False
            )
            if edge_attr is not None:
                edge_attr_feat = torch.cat([edge_attr, rel_dist_feat], dim=-1)
            else:
                edge_attr_feat = rel_dist_feat
            factored = getattr(layer, "_casf_factored_messages", None)
            if factored is not None:
                messages = factored(H, edge_attr_feat, te, source, target, batch)
            else:
                messages = layer.phi_message(
                    torch.cat(
                        [H[target], H[source], edge_attr_feat, te[batch[source]]],
                        dim=-1,
                    )
                )
            fused_heads = getattr(layer, "_casf_coordinate_heads", None)
            if fused_heads is None:
                coordinate_weights = layer.phi_x(messages)
                cross_weights = None
            else:
                coordinate_weights, cross_weights = fused_heads(messages)
            if layer.coor_update_clamp_value:
                coordinate_weights.clamp_(
                    min=-layer.coor_update_clamp_value,
                    max=layer.coor_update_clamp_value,
                )
            normalized_rel_coors = rel_coors / (
                1 + torch.sqrt(rel_dist.unsqueeze(1) + 1e-8)
            )
            coordinate_messages = (
                normalized_rel_coors * coordinate_weights.unsqueeze(1)
            )
            if target_major:
                coordinate_update = target_sum(
                    layer, coordinate_messages, edge_index, X.shape[0]
                )
            else:
                coordinate_update = fn_model.scatter(
                    coordinate_messages,
                    index=target,
                    dim=0,
                    reduce="sum",
                    dim_size=X.shape[0],
                )
            output = X + coordinate_update
            if layer.use_cross_product:
                if homogeneous_coordinates:
                    x_source = X[source]
                    x_target = X[target]
                else:
                    mean = fn_model.scatter(
                        X,
                        index=batch,
                        dim=0,
                        reduce="mean",
                        dim_size=X.shape[0],
                    )
                    x_source = X[source] - mean[source]
                    x_target = X[target] - mean[target]
                cross = torch.cross(x_source, x_target, dim=1)
                cross = cross / (
                    1 + torch.linalg.norm(cross, dim=1, keepdim=True)
                )
                if cross_weights is None:
                    cross_weights = layer.phi_x_cross(messages)
                if layer.coor_update_clamp_value:
                    cross_weights.clamp_(
                        min=-layer.coor_update_clamp_value,
                        max=layer.coor_update_clamp_value,
                    )
                cross_messages = cross * cross_weights.unsqueeze(1)
                if target_major:
                    cross_update = target_sum(
                        layer, cross_messages, edge_index, X.shape[0]
                    )
                else:
                    cross_update = fn_model.scatter(
                        cross_messages,
                        index=target,
                        dim=0,
                        reduce="sum",
                        dim_size=X.shape[0],
                    )
                output = output + cross_update
            return output

        expected_layer = "megalodon.dynamics.fn_model.XEGNNK"
        for layer in module.egnn_layers:
            actual_layer = f"{type(layer).__module__}.{type(layer).__name__}"
            if actual_layer != expected_layer:
                raise RuntimeError(
                    "homogeneous EGNN reductions found an unexpected layer: "
                    f"{actual_layer}"
                )
            layer.forward = MethodType(forward, layer)
            layer._casf_complete_graph_layout = None
            layer._casf_egnn_dispatch = "homogeneous_reductions"

    @staticmethod
    def _install_homogeneous_graph_normalization(module: Any) -> None:
        """Replace graph scatter layer norms with equal-size reshape reductions."""
        expected = "megalodon.models.denoising_models.MegaFNV3ConfWrapper"
        actual = f"{type(module).__module__}.{type(module).__name__}"
        if actual != expected:
            raise RuntimeError(
                "homogeneous graph normalization is restricted to the pinned "
                f"{expected}; found {actual}"
            )
        torch = importlib.import_module("torch")
        expected_norm = "torch_geometric.nn.norm.layer_norm.LayerNorm"
        patched_norms = []

        def forward(norm, x, batch=None, batch_size=None):
            if norm.mode != "graph" or batch is None:
                raise RuntimeError(
                    "homogeneous graph normalization requires graph mode and a batch"
                )
            graph_count = getattr(norm, "_casf_graph_count", None)
            if graph_count is None:
                raise RuntimeError(
                    "homogeneous graph normalization graph count is not prepared"
                )
            if batch_size is not None and int(batch_size) != graph_count:
                raise RuntimeError(
                    "homogeneous graph normalization batch size changed"
                )
            if graph_count < 1 or x.shape[0] % graph_count:
                raise RuntimeError(
                    "homogeneous graph normalization received unequal graph sizes"
                )
            grouped = x.reshape(graph_count, -1, x.shape[-1])
            mean = grouped.mean(dim=(1, 2), keepdim=True)
            centered = grouped - mean
            variance = (centered * centered).mean(dim=(1, 2), keepdim=True)
            output = centered / torch.sqrt(variance + norm.eps)
            output = output.reshape_as(x)
            if norm.weight is not None and norm.bias is not None:
                output = output * norm.weight + norm.bias
            return output

        for norm in module.modules():
            actual_norm = f"{type(norm).__module__}.{type(norm).__name__}"
            if actual_norm != expected_norm:
                continue
            if norm.mode != "graph":
                raise RuntimeError(
                    "homogeneous graph normalization found a non-graph LayerNorm"
                )
            norm.forward = MethodType(forward, norm)
            norm._casf_graph_count = None
            patched_norms.append(norm)
        if not patched_norms:
            raise RuntimeError("homogeneous graph normalization found no LayerNorms")
        module._casf_homogeneous_norms = tuple(patched_norms)

    @staticmethod
    def _install_homogeneous_batched_attention(
        module: Any, *, message_aggregation: str = "upstream_scatter"
    ) -> None:
        """Replace a dense block mask with equivalent per-conformer attention.

        The production worker sends repeated copies of one molecular graph in each
        dynamics call. Nodes are contiguous and every graph therefore has the same
        number of nodes. Upstream flattens those graphs into one sequence and applies
        a dense block-diagonal mask. Reshaping Q/K/V to ``(graphs, heads, nodes,
        width)`` produces the same independent attention problems without allocating
        or evaluating the masked cross-graph blocks.
        """
        expected = "megalodon.models.denoising_models.MegaFNV3ConfWrapper"
        actual = f"{type(module).__module__}.{type(module).__name__}"
        if actual != expected:
            raise RuntimeError(
                "homogeneous_batched attention is restricted to the pinned "
                f"{expected}; found {actual}"
            )
        fn_model = importlib.import_module("megalodon.dynamics.fn_model")
        torch = importlib.import_module("torch")
        functional = importlib.import_module("torch.nn.functional")

        def forward(
            layer,
            batch,
            x,
            t_emb_h,
            edge_attr=None,
            edge_index=None,
            t_emb_e=None,
            dist=None,
            edge_batch=None,
            Z=None,
            casf_time_index=None,
        ):
            if x.dim() != 2 or Z is not None:
                raise RuntimeError(
                    "homogeneous_batched attention requires flat nodes and no pair embedding"
                )
            graph_count = int(t_emb_h.shape[0])
            if graph_count < 1 or x.shape[0] % graph_count:
                raise RuntimeError(
                    "homogeneous_batched attention received non-uniform graph sizes"
                )
            nodes_per_graph = x.shape[0] // graph_count
            source, target = edge_index
            modulation_cache = getattr(layer, "_casf_time_modulation_cache", None)
            if modulation_cache is None:
                node_modulation = layer.adaLN_modulation(t_emb_h)
                edge_modulation = layer.adaLN_edge_modulation(t_emb_e)
            else:
                if casf_time_index is None:
                    raise RuntimeError(
                        "LoQI time modulation cache has no active timestep"
                    )
                index = casf_time_index.reshape(1)
                node_modulation = modulation_cache["node"].index_select(
                    0, index
                ).squeeze(0)
                edge_modulation = modulation_cache["edge"].index_select(
                    0, index
                ).squeeze(0)
                if (
                    node_modulation.shape[0] != graph_count
                    or edge_modulation.shape[0] != graph_count
                ):
                    raise RuntimeError(
                        "LoQI time modulation cache does not match the active batch"
                    )
            (
                shift_msa,
                scale_msa,
                gate_msa,
                shift_mlp,
                scale_mlp,
                gate_mlp,
            ) = node_modulation[batch].chunk(6, dim=1)
            (
                edge_shift_msa,
                edge_scale_msa,
                edge_gate_msa,
                edge_shift_mlp,
                edge_scale_mlp,
                edge_gate_mlp,
            ) = edge_modulation[batch[source]].chunk(6, dim=1)
            x_norm = fn_model.modulate(
                layer.norm1(x, batch), shift_msa, scale_msa
            )
            edge_attr_norm = fn_model.modulate(
                layer.norm1_edge(edge_attr, edge_batch),
                edge_shift_msa,
                edge_scale_msa,
            )
            factored = getattr(layer, "_casf_factored_dit_messages", None)
            if factored is not None:
                messages = factored(x_norm, edge_attr_norm, dist, source, target)
            else:
                messages = layer.feature_embedder(
                    torch.cat(
                        [x_norm[source], x_norm[target], edge_attr_norm, dist], dim=-1
                    )
                )
            if layer._casf_message_aggregation == "source_sorted_reshape":
                layout = getattr(layer, "_casf_complete_graph_layout", None)
                if layout is None or edge_index is not layout["edge_index"]:
                    raise RuntimeError(
                        "source-sorted DiT aggregation layout is not prepared"
                    )
                degree = int(layout["degree"])
                total_nodes = int(layout["total_nodes"])
                source_order = layout["source_order"]
                if messages.shape[0] != total_nodes * degree:
                    raise RuntimeError(
                        "source-sorted DiT aggregation edge count changed"
                    )
                x_norm = messages[source_order].reshape(
                    total_nodes, degree, messages.shape[-1]
                ).mean(dim=1)
            else:
                x_norm = fn_model.scatter_mean(messages, source, dim=0)

            query, key, value = layer.qkv_proj(x_norm).chunk(3, dim=-1)
            query = layer.norm_q(query, batch)
            key = layer.norm_k(key, batch)
            query = query.reshape(
                graph_count, nodes_per_graph, layer.num_heads, layer.d_head
            ).permute(0, 2, 1, 3)
            key = key.reshape(
                graph_count, nodes_per_graph, layer.num_heads, layer.d_head
            ).permute(0, 2, 1, 3)
            value = value.reshape(
                graph_count, nodes_per_graph, layer.num_heads, layer.d_head
            ).permute(0, 2, 1, 3)
            layer.use_rotary = False
            attention = functional.scaled_dot_product_attention(query, key, value)
            attention = attention.permute(0, 2, 1, 3).contiguous().reshape(
                x.shape[0], layer.hidden_size
            )
            projected = layer.out_projection(attention)

            x = x + gate_msa * projected
            edge = edge_attr + edge_gate_msa * layer.lin_edge0(
                projected[source] + projected[target]
            )
            x = x + gate_mlp * layer.ffn(
                layer.ffn_norm(
                    fn_model.modulate(
                        layer.norm2(x, batch), shift_mlp, scale_mlp
                    ),
                    batch,
                )
            )
            edge_input = layer.lin_edge1(torch.cat([edge, dist], dim=-1))
            edge_attr = edge + edge_gate_mlp * layer.ffn_edge(
                layer.ffn_norm_edge(
                    fn_model.modulate(
                        layer.norm2_edge(edge_input, edge_batch),
                        edge_shift_mlp,
                        edge_scale_mlp,
                    ),
                    edge_batch,
                )
            )
            return x, edge_attr

        for layer in module.dit_layers:
            layer_actual = f"{type(layer).__module__}.{type(layer).__name__}"
            expected_layer = "megalodon.dynamics.fn_model.DiTeBlock"
            if layer_actual != expected_layer:
                raise RuntimeError(
                    "homogeneous_batched attention found an unexpected layer: "
                    f"{layer_actual}"
                )
            layer.forward = MethodType(forward, layer)
            layer._casf_message_aggregation = message_aggregation
            layer._casf_homogeneous_attention = True
            layer._casf_complete_graph_layout = None
            layer._casf_time_modulation_cache = None

    def _configure_execution(self) -> None:
        execution = str(self.config["execution"])
        if execution == "eager":
            return
        if "compile_recompile_limit" in self.config:
            self.torch._dynamo.config.recompile_limit = int(
                self.config["compile_recompile_limit"]
            )
        kwargs: dict[str, Any] = {
            "dynamic": bool(self.config.get("compile_dynamic", False)),
            "fullgraph": bool(self.config.get("compile_fullgraph", False)),
        }
        if execution == "cuda_graph":
            kwargs["mode"] = "reduce-overhead"
        elif self.config.get("compile_mode"):
            kwargs["mode"] = str(self.config["compile_mode"])
        try:
            if self.config["sampler_implementation"] == "upstream":
                self.model.dynamics = self.torch.compile(
                    self.model.dynamics, **kwargs
                )
                self._inference_dynamics = self.model.dynamics
                self._inference_state_dynamics = self.model.dynamics
            else:
                self._inference_dynamics = self.torch.compile(
                    self._inference_state_dynamics, **kwargs
                )
        except Exception as exc:
            raise RuntimeError(f"LoQI {execution} setup failed: {exc}") from exc

    def _sample_coordinate_only_cached(self, batch, *, timesteps: int = 25):
        """Run the pinned coordinate-only LoQI schedule with invariant tensors cached.

        The released checkpoint has one continuous coordinate interpolant and
        discrete-null atom, bond, and charge variables. The upstream generic loop
        rebuilds their one-hot representations and unused predictions at every
        diffusion step. This specialized path fails closed for any other model
        structure and otherwise preserves the same prior, dynamics calls, coordinate
        update, timestep sequence, and final coordinate output.
        """
        torch = self.torch
        model = self.model
        if timesteps != 25 or int(self.config["n_steps"]) != 25:
            raise RuntimeError("coordinate-only cached sampling requires 25 steps")
        if model.self_conditioning_module is not None:
            conditioning = model.self_conditioning_module
            if conditioning.training or not bool(getattr(conditioning, "ema", False)):
                raise RuntimeError(
                    "coordinate-only cached sampling requires eval-mode EMA self-conditioning"
                )
            conditioning_target = getattr(
                getattr(conditioning, "ema_model", None), "module", None
            )
            if conditioning_target is None or list(conditioning_target.keys) != ["x"]:
                raise RuntimeError(
                    "coordinate-only cached sampling supports only pinned x self-conditioning"
                )
        if model.global_variable != "x":
            raise RuntimeError("coordinate-only cached sampling requires global x")
        items = list(model.interpolants.items())
        names = [key for key, _ in items]
        if names != ["x", "h", "edge_attr", "charges"]:
            raise RuntimeError(
                "coordinate-only cached sampling requires pinned interpolant order"
            )
        if items[0][1] is None or any(value is not None for _, value in items[1:]):
            raise RuntimeError(
                "coordinate-only cached sampling requires x-only interpolation"
            )
        x_params = model.interpolant_param_variables["x"]
        if (
            x_params.interpolant_type != "continuous_diffusion"
            or getattr(x_params, "prediction_type", "data") == "velocity"
        ):
            raise RuntimeError(
                "coordinate-only cached sampling requires data-predicting continuous diffusion"
            )
        if model.interpolants["x"].time_type != "discrete":
            raise RuntimeError("coordinate-only cached sampling requires discrete time")

        batch_size = int(batch.batch.max()) + 1
        if model.batch_preprocessor is not None:
            batch = model.batch_preprocessor(batch)
        batch = model.pre_format_molecules(batch, batch_size=batch_size)
        batch_index = batch["batch"]
        edge_index = batch["edge_index"]
        total_num_atoms = batch_index.shape[0]
        if self.config["attention_implementation"] == "homogeneous_batched":
            counts = torch.bincount(batch_index, minlength=batch_size)
            if counts.numel() != batch_size or not bool(
                torch.all(counts == counts[0]).item()
            ):
                raise RuntimeError(
                    "homogeneous_batched attention requires equal node counts"
                )
            expected_batch = torch.arange(
                batch_size, device=batch_index.device, dtype=batch_index.dtype
            ).repeat_interleave(counts[0])
            if not torch.equal(batch_index, expected_batch):
                raise RuntimeError(
                    "homogeneous_batched attention requires contiguous graph-major nodes"
                )

        data: dict[str, Any] = {}
        prior: dict[str, Any] = {}
        for key, interpolant in items:
            if interpolant is None:
                prior[key] = batch[key]
                data[f"{key}_t"] = prior[key]
                continue
            shape = (total_num_atoms, interpolant.num_classes)
            data[f"{key}_t"] = prior[key] = interpolant.prior(
                batch_index, shape, self.device
            )

        data = model.one_hot(data)
        data = model.aggregate_discrete_variables(data)
        data["batch"] = batch_index
        data["edge_index"] = edge_index

        timeline = torch.arange(timesteps + 1)
        dt = 1 / timesteps
        times = [
            torch.tensor([timeline[index]] * batch_size).to(self.device)
            for index in range(timesteps)
        ]
        time_cache = None
        if self.config.get("time_embedding_cache", "upstream") == "batch_size":
            dynamics = self._inference_state_dynamics
            if getattr(dynamics, "_casf_time_embedding_cache", None) is not None:
                raise RuntimeError("LoQI time embedding cache leaked across batches")
            for layer in dynamics.dit_layers:
                if getattr(layer, "_casf_time_modulation_cache", None) is not None:
                    raise RuntimeError(
                        "LoQI time modulation cache leaked across batches"
                    )
            time_cache = self._time_embedding_caches.get(batch_size)
            if time_cache is None:
                conditioned_times = [
                    (timesteps - time_tensor.float()) / timesteps
                    for time_tensor in times
                ]
                time_cache = {
                    "batch_size": batch_size,
                    "node": torch.stack(
                        [
                            dynamics.node_time_embedding(time_tensor)
                            for time_tensor in conditioned_times
                        ]
                    ),
                    "edge": torch.stack(
                        [
                            dynamics.edge_time_embedding(time_tensor)
                            for time_tensor in conditioned_times
                        ]
                    ),
                }
                time_cache["dit"] = [
                    {
                        "node": torch.stack(
                            [
                                layer.adaLN_modulation(embedding)
                                for embedding in time_cache["node"]
                            ]
                        ),
                        "edge": torch.stack(
                            [
                                layer.adaLN_edge_modulation(embedding)
                                for embedding in time_cache["edge"]
                            ]
                        ),
                    }
                    for layer in dynamics.dit_layers
                ]
                self._time_embedding_caches[batch_size] = time_cache
                cache_limit = int(self.config.get("time_embedding_cache_entries", 4))
                while len(self._time_embedding_caches) > cache_limit:
                    self._time_embedding_caches.popitem(last=False)
            else:
                self._time_embedding_caches.move_to_end(batch_size)
            if len(time_cache["dit"]) != len(dynamics.dit_layers):
                raise RuntimeError("LoQI time modulation cache layer count changed")

        complete_layout_prepared = False
        needs_complete_layout = (
            self.config["dit_message_aggregation"] == "source_sorted_reshape"
            or self.config["egnn_coordinate_aggregation"]
            == "target_major_reshape"
            or self.config["coordinate_normalization_implementation"]
            == "homogeneous_reshape"
        )
        if needs_complete_layout:
            nodes_per_graph = int(counts[0].item())
            degree = nodes_per_graph - 1
            if degree < 1:
                raise RuntimeError(
                    "homogeneous complete-graph aggregation requires at least two nodes"
                )
            total_nodes = int(batch_index.shape[0])
            expected_edges = total_nodes * degree
            if edge_index.shape != (2, expected_edges):
                raise RuntimeError(
                    "homogeneous complete-graph aggregation received an unexpected "
                    "edge count"
                )
            source, target = edge_index
            expected_target = torch.arange(
                total_nodes, device=target.device, dtype=target.dtype
            ).repeat_interleave(degree)
            if not torch.equal(target, expected_target):
                raise RuntimeError(
                    "homogeneous complete-graph aggregation requires target-major edges"
                )
            local_nodes = torch.arange(
                nodes_per_graph, device=source.device, dtype=source.dtype
            )
            local_source_grid = local_nodes.repeat(nodes_per_graph, 1)
            local_off_diagonal = ~torch.eye(
                nodes_per_graph, device=source.device, dtype=torch.bool
            )
            expected_local_source = local_source_grid[local_off_diagonal]
            graph_offsets = (
                torch.arange(
                    batch_size, device=source.device, dtype=source.dtype
                )
                * nodes_per_graph
            ).repeat_interleave(nodes_per_graph * degree)
            expected_source_order = (
                expected_local_source.repeat(batch_size) + graph_offsets
            )
            if not torch.equal(source, expected_source_order):
                raise RuntimeError(
                    "homogeneous complete-graph aggregation requires sorted "
                    "source nodes within each target"
                )
            if not torch.equal(batch_index[source], batch_index[target]) or bool(
                torch.any(source == target).item()
            ):
                raise RuntimeError(
                    "homogeneous complete-graph aggregation received invalid edges"
                )
            source_order = torch.argsort(source, stable=True)
            expected_source = torch.arange(
                total_nodes, device=source.device, dtype=source.dtype
            ).repeat_interleave(degree)
            if not torch.equal(source[source_order], expected_source):
                raise RuntimeError(
                    "homogeneous complete-graph aggregation requires a complete graph"
                )
            layout = {
                "edge_index": edge_index,
                "graph_count": batch_size,
                "nodes_per_graph": nodes_per_graph,
                "total_nodes": total_nodes,
                "degree": degree,
                "source_order": source_order,
            }
            layers = []
            if self.config["dit_message_aggregation"] == "source_sorted_reshape":
                layers.extend(self._inference_state_dynamics.dit_layers)
            if (
                self.config["egnn_coordinate_aggregation"]
                == "target_major_reshape"
                or self.config["coordinate_normalization_implementation"]
                == "homogeneous_reshape"
            ):
                layers.extend(self._inference_state_dynamics.egnn_layers)
            if not layers or any(
                getattr(layer, "_casf_complete_graph_layout", None) is not None
                for layer in layers
            ):
                raise RuntimeError(
                    "homogeneous complete-graph aggregation state is invalid before "
                    "sampling"
                )
            for layer in layers:
                layer._casf_complete_graph_layout = layout
            if (
                self.config["coordinate_normalization_implementation"]
                == "homogeneous_reshape"
            ):
                if getattr(
                    self._inference_state_dynamics,
                    "_casf_coordinate_graph_count",
                    None,
                ) is not None:
                    raise RuntimeError(
                        "homogeneous coordinate output state leaked across batches"
                    )
                self._inference_state_dynamics._casf_coordinate_graph_count = batch_size
            complete_layout_prepared = True

        normalization_prepared = False
        if (
            self.config["normalization_implementation"] == "homogeneous_reshape"
            and self.config["dynamics_layout"] != "homogeneous_dense_complete"
        ):
            norms = getattr(
                self._inference_state_dynamics, "_casf_homogeneous_norms", ()
            )
            if not norms or any(
                getattr(norm, "_casf_graph_count", None) is not None
                for norm in norms
            ):
                raise RuntimeError(
                    "LoQI homogeneous normalization state is invalid before sampling"
                )
            for norm in norms:
                norm._casf_graph_count = batch_size
            normalization_prepared = True

        static_cache_prepared = False
        if self.config["static_embedding_cache"] == "atom_edge":
            dynamics = self._inference_state_dynamics
            if getattr(dynamics, "_casf_static_embedding_cache", None) is not None:
                raise RuntimeError("LoQI static embedding cache leaked across batches")
            atom_embeddings = dynamics.atom_embedder(data["h_t"])
            edge_embeddings = dynamics.edge_embedder(data["edge_attr_t"])
            static_cache = {
                "batch": batch_index,
                "edge_index": edge_index,
                "atom_embeddings": atom_embeddings,
                "edge_embeddings": edge_embeddings,
                "edge_batch": batch_index[edge_index[0]],
            }
            if self.config["dynamics_layout"] == "homogeneous_dense_complete":
                off_diagonal_mask = ~torch.eye(
                    nodes_per_graph,
                    dtype=torch.bool,
                    device=edge_embeddings.device,
                )
                dense_edges = edge_embeddings.new_zeros(
                    batch_size,
                    nodes_per_graph,
                    nodes_per_graph,
                    edge_embeddings.shape[-1],
                )
                dense_edges[:, off_diagonal_mask] = edge_embeddings.reshape(
                    batch_size,
                    nodes_per_graph * degree,
                    edge_embeddings.shape[-1],
                )
                static_cache.update(
                    {
                        "graph_count": batch_size,
                        "nodes_per_graph": nodes_per_graph,
                        "dense_atom_embeddings": atom_embeddings.reshape(
                            batch_size,
                            nodes_per_graph,
                            atom_embeddings.shape[-1],
                        ),
                        "dense_edge_embeddings": dense_edges,
                        "off_diagonal_mask": off_diagonal_mask,
                    }
                )
            dynamics._casf_static_embedding_cache = static_cache
            static_cache_prepared = True

        time_cache_prepared = False
        if time_cache is not None:
            dynamics = self._inference_state_dynamics
            for layer, layer_cache in zip(dynamics.dit_layers, time_cache["dit"]):
                layer._casf_time_modulation_cache = layer_cache
            dynamics._casf_time_embedding_cache = time_cache
            time_cache_prepared = True
        out: dict[str, Any] = {}
        x_interpolant = model.interpolants["x"]
        try:
            for time_tensor in times:
                pre_conditioning_variables: dict[str, Any] = {}
                if model.self_conditioning_module is not None and out:
                    if self.config["self_conditioning_dispatch"] == "direct_ema":
                        data, pre_conditioning_variables = (
                            self._inference_self_conditioning(data, out)
                        )
                    else:
                        data, pre_conditioning_variables = model.self_conditioning(
                            data,
                            time_tensor,
                            conditional_batch=out,
                        )
                out = self._inference_dynamics(
                    data,
                    time_tensor,
                    conditional_batch=out,
                    timesteps=timesteps,
                )
                for key, value in pre_conditioning_variables.items():
                    data[key] = value
                data["x_t"] = x_interpolant.step(
                    xt=data["x_t"],
                    x_hat=out["x_hat"],
                    x0=prior["x"],
                    batch=batch_index,
                    time=time_tensor,
                    dt=dt,
                )
        finally:
            if complete_layout_prepared:
                for layer in layers:
                    layer._casf_complete_graph_layout = None
                if (
                    self.config["coordinate_normalization_implementation"]
                    == "homogeneous_reshape"
                ):
                    self._inference_state_dynamics._casf_coordinate_graph_count = None
            if static_cache_prepared:
                self._inference_state_dynamics._casf_static_embedding_cache = None
            if time_cache_prepared:
                self._inference_state_dynamics._casf_time_embedding_cache = None
                for layer in self._inference_state_dynamics.dit_layers:
                    layer._casf_time_modulation_cache = None
            if normalization_prepared:
                for norm in self._inference_state_dynamics._casf_homogeneous_norms:
                    norm._casf_graph_count = None
        return {
            "x": out["x_hat"],
            "batch": batch_index,
            "edge_index": edge_index,
        }

    def _record(self, key: str, value: float) -> None:
        self._numeric_metrics[key] += float(value)

    def timing_snapshot(self) -> dict[str, Any]:
        try:
            import resource

            peak_host = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
        except Exception:
            peak_host = None
        peak_gpu = None
        if self.torch.cuda.is_available():
            peak_gpu = int(self.torch.cuda.max_memory_allocated())
        return {
            "load_seconds": self.load_seconds,
            "warmup_seconds": self.warmup_seconds,
            "model_generate_seconds": self.generate_seconds,
            "decode_seconds": self.decode_seconds,
            "peak_host_rss_bytes": peak_host,
            "peak_gpu_allocated_bytes": peak_gpu,
            "effective_batch_sizes": dict(self._effective_batches),
            "execution": self.config["execution"],
            "execution_fallback": self.config.get("execution_fallback"),
            "precision": self.config["precision"],
            "precision_scope": self.config.get("precision_scope", "full_model"),
            "precision_linear_implementation": self.config.get("precision_linear_implementation", "autocast"),
            "precision_linear_minimum_rows": self.config.get("precision_linear_minimum_rows", 0),
            "egnn_message_projection": self.config.get("egnn_message_projection", "upstream_concat"),
            "dit_message_projection": self.config.get("dit_message_projection", "upstream_concat"),
            "bf16_reduced_precision_reduction": self.config.get("bf16_reduced_precision_reduction"),
            **self._numeric_metrics,
            **self._latest_metrics,
        }

    def warmup(self, spec: AttemptSpec) -> AttemptResult:
        started = time.perf_counter()
        result = self._generate_molecule([spec], record_timing=False)[0]
        self.warmup_seconds += time.perf_counter() - started
        if result.status is not AttemptStatus.SUCCESS:
            raise RuntimeError(
                "LoQI resident validation failed: "
                f"status={result.status.name}, detail={result.detail.name}, "
                f"error={result.error}"
            )
        return result

    def generate(self, specs: list[AttemptSpec]) -> list[AttemptResult]:
        if not specs:
            return []
        results: dict[tuple[int, int], AttemptResult] = {}
        groups = _group_by_atom_bucket(
            specs, int(self.config.get("atom_bucket_width", 1))
        )
        for group in groups:
            for result in self._generate_molecule(group, record_timing=True):
                key = (result.spec.target_ordinal, result.spec.attempt_index)
                if key in results:
                    raise RuntimeError(f"Duplicate LoQI result identity {key}")
                results[key] = result
        return [results[(spec.target_ordinal, spec.attempt_index)] for spec in specs]

    @staticmethod
    def _failure(
        specs: list[AttemptSpec],
        status: AttemptStatus,
        detail: AttemptDetail,
        message: str,
    ) -> list[AttemptResult]:
        return [
            AttemptResult(spec, status, detail, None, message[:500]) for spec in specs
        ]

    def _generate_molecule(
        self, specs: list[AttemptSpec], *, record_timing: bool
    ) -> list[AttemptResult]:
        first = specs[0]
        if any(spec.topology_id != first.topology_id for spec in specs):
            raise ValueError("LoQI molecule batch contains multiple topology IDs")
        if any(spec.total_atom_count != first.total_atom_count for spec in specs):
            raise ValueError("LoQI molecule batch contains inconsistent total atom counts")
        prepared = prepare_molecule(first.smiles, add_hs=bool(self.config["add_hs"]))
        if record_timing:
            self._record("smiles_parsing_seconds", prepared.parse_seconds)
            self._record("add_hydrogens_seconds", prepared.add_hydrogens_seconds)
        if prepared.error or prepared.molecule is None:
            return self._failure(
                specs,
                AttemptStatus.GENERATOR_EXCEPTION,
                AttemptDetail.EXCEPTION,
                prepared.error or "LoQI molecule preparation failed",
            )
        actual_atoms = int(prepared.molecule.GetNumAtoms())
        if actual_atoms != first.total_atom_count:
            return self._failure(
                specs,
                AttemptStatus.ATOM_COUNT_MISMATCH,
                AttemptDetail.ATOM_COUNT,
                f"manifest total_atom_count={first.total_atom_count}, "
                f"RDKit explicit-H count={actual_atoms}",
            )
        batch_size = effective_batch_size(
            first.total_atom_count,
            int(self.config["reference_batch_size"]),
            int(self.config["reference_size"]),
            int(self.config["max_batch_size"]),
        )
        self._effective_batches[first.topology_id] = batch_size
        template = None
        if self.config["graph_preparation"] == "invariant_reuse":
            graph_started = time.perf_counter()
            template = molecule_to_graph(
                prepared.molecule,
                use_stereo_bonds=bool(self.config["use_stereo_bonds"]),
            )
            if record_timing:
                self._record(
                    "graph_preparation_seconds", time.perf_counter() - graph_started
                )

        ordered: dict[int, AttemptResult] = {}
        for start in range(0, len(specs), batch_size):
            chunk_specs = specs[start : start + batch_size]
            graph_started = time.perf_counter()
            if template is None:
                graphs = [
                    molecule_to_graph(
                        prepared.molecule,
                        use_stereo_bonds=bool(self.config["use_stereo_bonds"]),
                    )
                    for _ in chunk_specs
                ]
                batch = collate_graphs(graphs)
            else:
                batch = collate_repeated_graph(template, len(chunk_specs))
            if record_timing:
                self._record(
                    "graph_collation_seconds", time.perf_counter() - graph_started
                )
            chunk_results = self._sample_batch(
                batch, chunk_specs, record_timing=record_timing
            )
            for result in chunk_results:
                ordered[result.spec.attempt_index] = result
        if len(ordered) != len(specs):
            raise RuntimeError(
                f"LoQI accounted for {len(ordered)} of {len(specs)} attempts"
            )
        return [ordered[spec.attempt_index] for spec in specs]

    def _sample_batch(
        self, batch, specs: list[AttemptSpec], *, record_timing: bool
    ) -> list[AttemptResult]:
        torch = self.torch
        seed = batch_seed([spec.seed for spec in specs], len(specs)) % (2**63 - 1)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.synchronize()
        transfer_started = time.perf_counter()
        batch = batch.to(self.device)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        if record_timing:
            self._record(
                "host_to_device_seconds", time.perf_counter() - transfer_started
            )
        precision = str(self.config["precision"])
        autocast_enabled = (
            self.device.startswith("cuda")
            and precision != "float32"
            and self.config.get("precision_scope", "full_model") == "full_model"
        )
        autocast_dtype = getattr(torch, precision)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        sample_started = time.perf_counter()
        try:
            with torch.inference_mode(), torch.autocast(
                device_type="cuda",
                dtype=autocast_dtype,
                enabled=autocast_enabled,
            ):
                if self.config["sampler_implementation"] == "upstream":
                    sample = self.model.sample(
                        batch=batch,
                        timesteps=25,
                        pre_format=True,
                    )
                else:
                    sample = self._sample_coordinate_only_cached(
                        batch,
                        timesteps=25,
                    )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except RuntimeError as exc:
            message = str(exc)
            is_oom = "out of memory" in message.lower()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if not is_oom and self.config["execution"] != "eager":
                raise RuntimeError(
                    f"LoQI {self.config['execution']} sampling failed: {exc}"
                ) from exc
            status = (
                AttemptStatus.TIMEOUT_OR_RESOURCE
                if is_oom
                else AttemptStatus.GENERATOR_EXCEPTION
            )
            detail = AttemptDetail.RESOURCE if is_oom else AttemptDetail.EXCEPTION
            return self._failure(specs, status, detail, message)
        sample_seconds = time.perf_counter() - sample_started
        if record_timing:
            self.generate_seconds += sample_seconds
            self._record("sampling_25_steps_seconds", sample_seconds)
        extraction_started = time.perf_counter()
        coords_list = self._coords_by_slot(sample, len(specs))
        extraction_seconds = time.perf_counter() - extraction_started
        validation_started = time.perf_counter()
        results = []
        for spec, coords in zip(specs, coords_list):
            status, detail, stored = classify_coordinates(
                coords,
                expected_atoms=spec.total_atom_count,
                graph_ok=True,
            )
            results.append(AttemptResult(spec, status, detail, stored))
        validation_seconds = time.perf_counter() - validation_started
        if record_timing:
            self.decode_seconds += extraction_seconds + validation_seconds
            self._record("coordinate_extraction_seconds", extraction_seconds)
            self._record("coordinate_validation_seconds", validation_seconds)
        return results

    @staticmethod
    def _coords_by_slot(sample, expected_graphs: int) -> list[np.ndarray]:
        # NumPy has no bfloat16 dtype. Always convert the generator output to
        # the canonical raw float32 storage dtype before crossing to the host.
        x = sample["x"].detach().float().cpu().numpy()
        batch_index = sample["batch"].detach().cpu().numpy()
        slots = sorted(int(value) for value in set(batch_index.tolist()))
        expected = list(range(expected_graphs))
        if slots != expected:
            raise RuntimeError(
                f"LoQI PyG slots {slots} do not match attempt slots {expected}"
            )
        return [
            np.asarray(x[batch_index == slot], dtype=np.float32) for slot in slots
        ]
