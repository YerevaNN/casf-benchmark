from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from casf_benchmark.pilot.benchmark import (
    BenchmarkError,
    _delta_timing,
    _git_commit,
    _source_provenance,
    compare_loqi_scaling_reports,
    compare_qwen_layout_reports,
    run_benchmark,
)
from casf_benchmark.pilot.schema import (
    AttemptDetail,
    AttemptResult,
    AttemptStatus,
    expected_atoms,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_git_commit_accepts_explicit_sealed_release_commit(
    tmp_path: Path, monkeypatch
) -> None:
    commit = "a" * 40
    monkeypatch.setenv("CASF_SOURCE_COMMIT", commit)

    assert _git_commit(tmp_path) == commit


def test_git_commit_requires_provenance_outside_checkout(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.delenv("CASF_SOURCE_COMMIT", raising=False)

    with pytest.raises(BenchmarkError, match="sealed release commit"):
        _git_commit(tmp_path)


def _batch_sweep_selector_module():
    path = REPO_ROOT / "scripts/select_random_1k_batch_sweep.py"
    spec = importlib.util.spec_from_file_location("select_random_1k_batch_sweep", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FakeGenerator:
    load_seconds = 0.01

    def __init__(self):
        self.calls = 0
        self.warmup_seconds = 0.0
        self.warmup_target_ordinal = None

    def warmup(self, spec):
        self.warmup_seconds += 0.001
        self.warmup_target_ordinal = spec.target_ordinal

    def generate(self, specs, batch_size=None):
        assert batch_size == 2
        self.calls += 1
        return [
            AttemptResult(
                spec,
                AttemptStatus.SUCCESS,
                AttemptDetail.NONE,
                np.zeros((expected_atoms(spec, "qwen_1p7b_fsq"), 3), dtype=np.float32),
            )
            for spec in specs
        ]

    def timing_snapshot(self):
        return {
            "load_seconds": self.load_seconds,
            "warmup_seconds": self.warmup_seconds,
            "model_generate_seconds": self.calls * 0.1,
            "output_tokens": self.calls * 10,
            "peak_gpu_allocated_bytes": 123,
        }


class _FakeLoqiGenerator(_FakeGenerator):
    def __init__(self):
        super().__init__()
        self.request_sizes = []

    def generate(self, specs, batch_size=None):
        assert batch_size is None
        self.calls += 1
        self.request_sizes.append(len(specs))
        return [
            AttemptResult(
                spec,
                AttemptStatus.SUCCESS,
                AttemptDetail.NONE,
                np.zeros((expected_atoms(spec, "loqi"), 3), dtype=np.float32),
            )
            for spec in specs
        ]


def test_batch_sweep_selector_enforces_loqi_precision_gate():
    selector = _batch_sweep_selector_module()
    candidates = [
        {
            "method": "loqi",
            "config_id": "fp32-fast",
            "config": {"precision": "float32"},
            "observed_peak_hbm_bytes": 50,
            "total_hbm_bytes": 100,
            "valid_sets_per_node_second": 10.0,
        },
        {
            "method": "loqi",
            "config_id": "fp32-slow",
            "config": {"precision": "float32"},
            "observed_peak_hbm_bytes": 50,
            "total_hbm_bytes": 100,
            "valid_sets_per_node_second": 9.0,
        },
        {
            "method": "loqi",
            "config_id": "bf16-faster-but-unqualified",
            "config": {"precision": "bfloat16"},
            "observed_peak_hbm_bytes": 50,
            "total_hbm_bytes": 100,
            "valid_sets_per_node_second": 20.0,
        },
    ]

    selected = selector._select(
        candidates,
        "loqi",
        0.90,
        required_precision="float32",
    )

    assert selected["config_id"] == "fp32-fast"


def test_end_to_end_benchmark_records_identity_storage_and_node_rate(tmp_path):
    generator = _FakeGenerator()
    report = run_benchmark(
        method="qwen_1p7b_fsq",
        config={"batch_size": 2, "engine": "fake"},
        config_id="fake-qwen",
        workload_path=REPO_ROOT
        / "data/pilot/chembl34_v1/workload_smoke_tiered_v1.csv",
        target_indexes=[0],
        attempts=2,
        repetitions=2,
        output_root=tmp_path,
        artifact_manifest=REPO_ROOT
        / "deployment/artifact_manifests/chembl34_inference_artifacts_v1.json",
        environment_lock=REPO_ROOT / "envs/qwen-hf/uv.lock",
        repo_root=REPO_ROOT,
        gpus_used=1,
        generator_factory=lambda method, config: generator,
    )
    assert report["status"] == "complete"
    assert report["summary"]["attempts"] == 4
    assert report["summary"]["successes"] == 4
    assert report["summary"]["valid_sets_per_node_second"] > 0
    assert len(report["source_provenance"]["python_source_sha256"]) == 64
    assert len(report["results"]) == 2
    assert all(item["storage"]["n_attempts"] == 2 for item in report["results"])
    assert all(
        item["storage_throughput"]["reader_compatibility_validated"] is True
        for item in report["results"]
    )
    assert all(
        item["storage_throughput"]["decompression_bytes_per_second"] > 0
        for item in report["results"]
    )
    assert (tmp_path / "fake-qwen/benchmark.json").is_file()


def test_loqi_benchmark_chunks_requests_without_changing_attempt_accounting(tmp_path):
    generator = _FakeLoqiGenerator()
    report = run_benchmark(
        method="loqi",
        config={"benchmark_request_chunk_size": 2},
        config_id="chunked-loqi",
        workload_path=REPO_ROOT
        / "data/pilot/chembl34_v1/workload_smoke_tiered_v1.csv",
        target_indexes=[0],
        attempts=5,
        repetitions=1,
        output_root=tmp_path,
        artifact_manifest=REPO_ROOT
        / "deployment/artifact_manifests/chembl34_inference_artifacts_v1.json",
        environment_lock=REPO_ROOT / "envs/qwen-hf/uv.lock",
        repo_root=REPO_ROOT,
        gpus_used=1,
        generator_factory=lambda method, config: generator,
    )

    assert generator.request_sizes == [2, 2, 1]
    assert report["summary"]["attempts"] == 5
    assert report["summary"]["successes"] == 5


def test_benchmark_can_warm_up_on_a_known_good_target(tmp_path):
    generator = _FakeGenerator()
    report = run_benchmark(
        method="qwen_1p7b_fsq",
        config={"batch_size": 2, "engine": "fake"},
        config_id="warmup-separate-from-measurement",
        workload_path=REPO_ROOT
        / "data/pilot/chembl34_v1/workload_smoke_tiered_v1.csv",
        target_indexes=[1],
        warmup_target_index=0,
        attempts=2,
        repetitions=1,
        output_root=tmp_path,
        artifact_manifest=REPO_ROOT
        / "deployment/artifact_manifests/chembl34_inference_artifacts_v1.json",
        environment_lock=REPO_ROOT / "envs/qwen-hf/uv.lock",
        repo_root=REPO_ROOT,
        generator_factory=lambda method, config: generator,
    )
    assert generator.warmup_target_ordinal == 0
    assert report["warmup_target_index"] == 0
    assert report["warmup_workload_sha256"] == report["workload_sha256"]
    assert report["results"][0]["target_index"] == 1


def test_benchmark_records_a_separate_checksummed_warmup_workload(tmp_path):
    generator = _FakeGenerator()
    warmup_workload = (
        REPO_ROOT / "data/pilot/chembl34_v1/workload_primary_ceiling_v1.csv"
    )
    report = run_benchmark(
        method="qwen_1p7b_fsq",
        config={"batch_size": 2, "engine": "fake"},
        config_id="stress-with-known-good-warmup",
        workload_path=REPO_ROOT
        / "data/pilot/chembl34_v1/workload_stress_tiered_v1.csv",
        target_indexes=[24],
        warmup_workload_path=warmup_workload,
        warmup_target_index=532,
        attempts=2,
        repetitions=1,
        output_root=tmp_path,
        artifact_manifest=REPO_ROOT
        / "deployment/artifact_manifests/chembl34_inference_artifacts_v1.json",
        environment_lock=REPO_ROOT / "envs/qwen-hf/uv.lock",
        repo_root=REPO_ROOT,
        generator_factory=lambda method, config: generator,
    )
    assert generator.warmup_target_ordinal == 532
    assert report["warmup_workload"] == str(warmup_workload)
    assert report["warmup_workload_sha256"] != report["workload_sha256"]
    assert report["warmup_topology_id"] == "016|CHEMBL1224557_0|c1ccc(cc1)CS"
    assert report["results"][0]["target_index"] == 24


def test_benchmark_rejects_invalid_warmup_target(tmp_path):
    with np.testing.assert_raises_regex(BenchmarkError, "warmup_target_index"):
        run_benchmark(
            method="qwen_1p7b_fsq",
            config={"batch_size": 2, "engine": "fake"},
            config_id="bad-warmup",
            workload_path=REPO_ROOT
            / "data/pilot/chembl34_v1/workload_smoke_tiered_v1.csv",
            target_indexes=[0],
            warmup_target_index=999,
            attempts=2,
            repetitions=1,
            output_root=tmp_path,
            artifact_manifest=REPO_ROOT
            / "deployment/artifact_manifests/chembl34_inference_artifacts_v1.json",
            environment_lock=REPO_ROOT / "envs/qwen-hf/uv.lock",
            repo_root=REPO_ROOT,
            generator_factory=lambda method, config: _FakeGenerator(),
        )


def test_benchmark_rejects_stale_installed_source(monkeypatch, tmp_path):
    import casf_benchmark

    installed = tmp_path / "installed/casf_benchmark"
    installed.mkdir(parents=True)
    (installed / "__init__.py").write_text("stale = True\n")
    monkeypatch.setattr(casf_benchmark, "__file__", str(installed / "__init__.py"))
    with np.testing.assert_raises_regex(BenchmarkError, "do not match"):
        _source_provenance(REPO_ROOT)


def test_benchmark_preserves_capacity_and_effective_batch_state_metrics():
    before = {
        "output_tokens": 100,
        "double_buffer_chunks": 2,
        "kv_cache_capacity_tokens": 4096,
        "effective_batch_sizes": {"topology": 512},
        "fsq_transfer_bytes": 100,
        "peak_fsq_gpu_allocated_bytes": 1000,
    }
    after = {
        "output_tokens": 140,
        "double_buffer_chunks": 5,
        "kv_cache_capacity_tokens": 4096,
        "effective_batch_sizes": {"topology": 512},
        "fsq_transfer_bytes": 140,
        "peak_fsq_gpu_allocated_bytes": 1200,
    }
    assert _delta_timing(before, after) == {
        "output_tokens": 40,
        "double_buffer_chunks": 3,
        "kv_cache_capacity_tokens": 4096,
        "effective_batch_sizes": {"topology": 512},
        "fsq_transfer_bytes": 40,
        "peak_fsq_gpu_allocated_bytes": 1200,
    }


def test_qwen_layout_comparison_charges_two_gpu_node_seconds(tmp_path):
    def write(
        name: str,
        *,
        gpus: int,
        seconds: float,
        successes: int,
        mode: str,
        pipeline_mode: str = "sequential",
    ):
        payload = {
            "status": "complete",
            "method": "qwen_1p7b_fsq",
            "config_id": name,
            "config": {
                "engine": "vllm",
                "fsq_transfer_mode": mode,
                "pipeline_mode": pipeline_mode,
                "pipeline_chunk_size": 50,
            },
            "git_commit": "a" * 40,
            "environment_lock_sha256": "b" * 64,
            "artifact_manifest_sha256": "c" * 64,
            "workload_sha256": "d" * 64,
            "target_indexes": [11],
            "attempts_per_target": 100,
            "repetitions": 1,
            "gpus_used": gpus,
            "scheduler": {"slurm_job_id": "12345"},
            "results": [{"end_to_end_seconds": seconds}],
            "summary": {
                "attempts": 100,
                "successes": successes,
                "node_seconds": seconds * gpus,
            },
        }
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(payload))
        return path

    replica_0 = write("replica-0", gpus=1, seconds=10, successes=80, mode="legacy")
    replica_1 = write("replica-1", gpus=1, seconds=12, successes=80, mode="legacy")
    double_0 = write(
        "double-0",
        gpus=1,
        seconds=10,
        successes=80,
        mode="legacy",
        pipeline_mode="double_buffer",
    )
    double_1 = write(
        "double-1",
        gpus=1,
        seconds=11,
        successes=80,
        mode="legacy",
        pipeline_mode="double_buffer",
    )
    split = write("split-peer", gpus=2, seconds=5, successes=80, mode="peer")
    report = compare_qwen_layout_reports(
        [replica_0, replica_1], [split], [double_0, double_1]
    )
    replicated = report["candidates"][0]
    double_buffer = report["candidates"][1]
    split_result = report["candidates"][2]
    assert replicated["node_seconds"] == 24
    assert replicated["valid_sets_per_two_gpu_node_second"] == 160 / 24
    assert double_buffer["node_seconds"] == 22
    assert double_buffer["valid_sets_per_two_gpu_node_second"] == 160 / 22
    assert split_result["node_seconds"] == 10
    assert split_result["valid_sets_per_two_gpu_node_second"] == 8
    assert report["split_wins"] is True
    assert report["slurm_job_id"] == "12345"


def test_loqi_scaling_comparison_uses_concurrent_wall_and_node_seconds(tmp_path):
    def write(name: str, seconds: float, successes: int) -> Path:
        payload = {
            "status": "complete",
            "method": "loqi",
            "config_id": name,
            "config": {"reference_batch_size": 512, "precision": "float32"},
            "git_commit": "a" * 40,
            "environment_lock_sha256": "b" * 64,
            "artifact_manifest_sha256": "c" * 64,
            "workload_sha256": "d" * 64,
            "target_indexes": [532, 11, 31],
            "attempts_per_target": 250,
            "repetitions": 3,
            "gpus_used": 1,
            "scheduler": {"slurm_job_id": "23456"},
            "results": [{"end_to_end_seconds": seconds}],
            "summary": {
                "attempts": 750,
                "successes": successes,
                "node_seconds": seconds,
            },
        }
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(payload))
        return path

    standalone = write("standalone", 100.0, 700)
    replica_0 = write("replica-0", 110.0, 700)
    replica_1 = write("replica-1", 105.0, 700)
    report = compare_loqi_scaling_reports(
        standalone,
        [replica_0, replica_1],
        minimum_efficiency=0.9,
    )
    concurrent = report["two_concurrent_replicas"]
    assert concurrent["wall_seconds"] == 110.0
    assert concurrent["node_seconds"] == 220.0
    assert concurrent["aggregate_valid_sets_per_second"] == 1400 / 110
    assert concurrent["scaling_efficiency"] == (1400 / 220) / 7
    assert report["scaling_check_passed"] is True
