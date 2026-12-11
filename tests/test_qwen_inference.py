from __future__ import annotations

import json
import re
import sys
import threading
import types
from collections import defaultdict
from pathlib import Path

import numpy as np

from casf_benchmark.pilot.fsq_batch import decode_fsq_streams
from casf_benchmark.pilot.qwen_backends import TokenGeneration, _vllm_kv_cache_metrics
from casf_benchmark.pilot.qwen_contract import (
    TokenContractError,
    decode_token_stream,
    encode_prompt,
    validate_custom_tokenizer,
)
from casf_benchmark.pilot.schema import AttemptSpec, AttemptStatus
from casf_benchmark.pilot.token_replay import (
    TokenCaptureWriter,
    TokenReplayError,
    benchmark_fsq_replay,
    load_token_capture,
)


CONTRACT = json.loads(
    (Path(__file__).parent / "data" / "qwen_fsq_token_contract_v1.json").read_text()
)


class FrozenTokenizer:
    eos_token = "<|endoftext|>"
    pad_token = "<|endoftext|>"

    token_ids = {
        "[SMILES]": 151669,
        "[CONFORMER]": 151670,
        "[/SMILES]": 151671,
        "[/CONFORMER]": 151672,
    }

    def convert_tokens_to_ids(self, token):
        return self.token_ids[token]

    def encode(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        if text != CONTRACT["prompt_text"]:
            raise AssertionError(text)
        return list(CONTRACT["prompt_token_ids"])

    def decode(self, ids, *, skip_special_tokens):
        assert skip_special_tokens is False
        ids = list(ids)
        if ids == [CONTRACT["stop_token_id"]]:
            return CONTRACT["stop_token"]
        if ids == CONTRACT["prompt_token_ids"]:
            return CONTRACT["prompt_text"]
        if ids == CONTRACT["full_token_ids"]:
            return CONTRACT["full_text"]
        raise AssertionError(ids)


def _spec(index: int, *, smiles: str = "CCO") -> AttemptSpec:
    return AttemptSpec(
        target_ordinal=0,
        topology_id="mol-0",
        smiles=smiles,
        attempt_index=index,
        seed=100 + index,
        heavy_atom_count=3,
        total_atom_count=9,
        prompt_atom_count=3,
    )


class _Conformer:
    def __init__(self, coords):
        self._coords = coords

    def GetPositions(self):
        return self._coords


class _Molecule:
    def __init__(self, coords):
        self._conformer = _Conformer(coords)

    def GetConformer(self):
        return self._conformer


class ReplayFsq:
    @staticmethod
    def _enriched(tokens, codes):
        rows = [f"{token}:{float(code):.1f}" for token, code in zip(tokens, codes)]
        return ";".join(rows)

    def decode_text(self, text):
        tokens, codes = _parse_fsq_text(text)
        return self._enriched(tokens, codes)

    def decode_tokens_with_code_batch(self, tokens, code_batch, precision):
        assert precision == 4
        return [self._enriched(tokens, codes) for codes in code_batch]


def _parse_fsq_text(text):
    pairs = re.findall(r"(\[[A-Z]\])<(\d+)>", text)
    if not pairs:
        raise ValueError("no codes")
    return [item[0] for item in pairs], np.array([int(item[1]) for item in pairs])


def _decode_serialized(text, mode):
    assert mode == "cartesian"
    values = [float(item.rsplit(":", 1)[1]) for item in text.split(";")]
    coords = np.array([[value, value + 1, value + 2] for value in values])
    return _Molecule(coords)


def _modules(graph_ok=True):
    return {
        "extract_between": lambda text, start, end: text.split(start, 1)[1].split(end, 1)[0],
        "strip_smiles": lambda text: "CCO",
        "same_molecular_graph": lambda expected, generated: graph_ok,
        "parse_fsq_text": _parse_fsq_text,
        "decode_conformer_by_serialization": _decode_serialized,
    }


def test_saved_custom_tokenizer_contract():
    tokenizer = FrozenTokenizer()
    assert validate_custom_tokenizer(tokenizer) == CONTRACT["stop_token_id"]
    contract = encode_prompt(tokenizer, "CCO")
    assert contract.prompt_text == CONTRACT["prompt_text"]
    assert contract.prompt_ids == CONTRACT["prompt_token_ids"]
    continuation = CONTRACT["full_token_ids"][len(contract.prompt_ids) :]
    assert (
        decode_token_stream(tokenizer, contract.prompt_ids, continuation)
        == CONTRACT["full_text"]
    )


def test_stock_tokenizer_contract_is_rejected():
    tokenizer = FrozenTokenizer()
    tokenizer.token_ids = {**tokenizer.token_ids, "[/CONFORMER]": 42}
    with np.testing.assert_raises(TokenContractError):
        validate_custom_tokenizer(tokenizer)


def test_local_inference_helpers_match_frozen_graph_contract():
    from casf_benchmark.pilot.qwen import _extract_between, _same_molecular_graph

    assert _extract_between("x[A]payload[/A]y", "[A]", "[/A]") == "payload"
    assert _extract_between("missing", "[A]", "[/A]") == ""
    assert _same_molecular_graph("C[C@H](O)F", "C[C@@H](O)F")
    assert _same_molecular_graph("[H]OC([H])([H])C([H])([H])[H]", "CCO")
    assert not _same_molecular_graph("CCO", "CCN")
    assert not _same_molecular_graph("not a smiles", "CCO")


def test_scalar_and_batched_fsq_replay_are_identical():
    tokenizer = FrozenTokenizer()
    specs = [_spec(0), _spec(1)]
    texts = [
        "[SMILES]CCO[/SMILES][CONFORMER][C]<0>[C]<1>[O]<2>[/CONFORMER]",
        "[SMILES]CCO[/SMILES][CONFORMER][C]<3>[C]<4>[O]<5>[/CONFORMER]",
    ]
    scalar, scalar_metrics = decode_fsq_streams(
        specs,
        texts,
        tokenizer=tokenizer,
        fsq=ReplayFsq(),
        modules=_modules(),
        batch_size=1,
        scalar=True,
    )
    batched, batch_metrics = decode_fsq_streams(
        specs,
        texts,
        tokenizer=tokenizer,
        fsq=ReplayFsq(),
        modules=_modules(),
        batch_size=128,
    )
    assert scalar_metrics.fsq_batches == 2
    assert batch_metrics.fsq_batches == 1
    assert batch_metrics.fsq_transfer_mode == "legacy"
    assert batch_metrics.fsq_transfer_bytes == 0
    for expected, actual in zip(scalar, batched):
        assert expected.status is AttemptStatus.SUCCESS
        assert actual.status is AttemptStatus.SUCCESS
        np.testing.assert_array_equal(expected.coords, actual.coords)
        assert actual.coords.dtype == np.float32


def test_batched_fsq_preserves_graph_mismatch_and_attempt_index():
    result, _ = decode_fsq_streams(
        [_spec(7)],
        ["[CONFORMER][C]<0>[C]<1>[O]<2>[/CONFORMER]"],
        tokenizer=FrozenTokenizer(),
        fsq=ReplayFsq(),
        modules=_modules(graph_ok=False),
        batch_size=512,
    )
    assert result[0].spec.attempt_index == 7
    assert result[0].status is AttemptStatus.BOND_TOPOLOGY_MISMATCH
    assert result[0].coords.shape == (3, 3)


def test_checksummed_token_capture_replays_identical_streams(tmp_path):
    path = tmp_path / "tokens.jsonl"
    prompt = CONTRACT["prompt_token_ids"]
    continuation = CONTRACT["full_token_ids"][len(prompt) :]
    writer = TokenCaptureWriter(path, stop_token_id=CONTRACT["stop_token_id"])
    writer.append(
        prompt_ids=prompt,
        generated_ids=[continuation, continuation],
        specs=[_spec(0), _spec(1)],
    )
    writer.close()
    header, records = load_token_capture(path)
    assert header["stop_token_id"] == CONTRACT["stop_token_id"]
    assert [record["spec"]["attempt_index"] for record in records] == [0, 1]
    report = benchmark_fsq_replay(
        path,
        tokenizer=FrozenTokenizer(),
        fsq=ReplayFsq(),
        modules=_modules(),
        batch_sizes=[1, 2],
    )
    assert report["streams"] == 2
    assert report["scalar"]["successes"] == 2
    assert all(
        candidate["equivalence"]["bitwise_equal_attempts"] == 2
        for candidate in report["candidates"]
    )


def test_mixed_token_capture_preserves_each_prompt(tmp_path):
    path = tmp_path / "mixed-tokens.jsonl"
    continuation = CONTRACT["full_token_ids"][len(CONTRACT["prompt_token_ids"]) :]
    writer = TokenCaptureWriter(path, stop_token_id=CONTRACT["stop_token_id"])
    writer.append_mixed(
        prompt_ids=[[1, 2], [3, 4, 5]],
        generated_ids=[continuation, continuation],
        specs=[_spec(0), _spec(1)],
    )
    writer.close()
    _header, records = load_token_capture(path)
    assert [record["prompt_ids"] for record in records] == [[1, 2], [3, 4, 5]]


def test_token_capture_checksum_corruption_is_rejected(tmp_path):
    path = tmp_path / "tokens.jsonl"
    prompt = CONTRACT["prompt_token_ids"]
    continuation = CONTRACT["full_token_ids"][len(prompt) :]
    writer = TokenCaptureWriter(path, stop_token_id=CONTRACT["stop_token_id"])
    writer.append(
        prompt_ids=prompt,
        generated_ids=[continuation],
        specs=[_spec(0)],
    )
    writer.close()
    path.write_text(path.read_text().replace('"attempt_index":0', '"attempt_index":9'))
    with np.testing.assert_raises(TokenReplayError):
        load_token_capture(path)


def test_vllm_offline_engine_keeps_request_metrics_enabled(monkeypatch):
    import casf_benchmark.pilot.qwen_backends as backends

    captured = {}

    class FakeLlm:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            cache = types.SimpleNamespace(num_gpu_blocks=10, block_size=64)
            self.llm_engine = types.SimpleNamespace(
                vllm_config=types.SimpleNamespace(cache_config=cache)
            )
            self.model_config = types.SimpleNamespace(
                hf_config=types.SimpleNamespace(
                    num_hidden_layers=2,
                    num_key_value_heads=4,
                    num_attention_heads=8,
                    hidden_size=1024,
                    head_dim=128,
                )
            )

    fake_module = types.SimpleNamespace(LLM=FakeLlm, SamplingParams=object)
    monkeypatch.setitem(sys.modules, "vllm", fake_module)
    monkeypatch.setattr(backends, "version", lambda package: "0.34.0")
    monkeypatch.setattr(
        backends,
        "_NvmlMemorySampler",
        lambda: types.SimpleNamespace(start=lambda: None, stop=lambda: 123),
    )
    backends.VllmTokenEngine(
        {
            "model_path": "/model",
            "vllm_version": "0.34.0",
            "fsq_device": "cuda",
        },
        tokenizer=None,
        stop_token_id=151672,
    )
    assert captured["skip_tokenizer_init"] is True
    assert captured["enable_prefix_caching"] is True
    assert captured["disable_log_stats"] is False


def test_vllm_kv_cache_metrics_include_capacity_and_bytes():
    cache = types.SimpleNamespace(num_gpu_blocks=10, block_size=64)
    hf = types.SimpleNamespace(
        num_hidden_layers=2,
        num_key_value_heads=4,
        num_attention_heads=8,
        hidden_size=1024,
        head_dim=128,
    )
    llm = types.SimpleNamespace(
        llm_engine=types.SimpleNamespace(
            vllm_config=types.SimpleNamespace(cache_config=cache)
        ),
        model_config=types.SimpleNamespace(hf_config=hf),
    )
    metrics = _vllm_kv_cache_metrics(llm, "bfloat16")
    assert metrics["kv_cache_capacity_tokens"] == 640
    assert metrics["kv_cache_estimated_bytes"] == 640 * 2 * 2 * 4 * 128 * 2


def test_vllm_uses_pinned_request_timestamps_and_cache_counters(monkeypatch):
    import casf_benchmark.pilot.qwen_backends as backends

    class FakeParams:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    completion = types.SimpleNamespace(token_ids=[7, 151672], stop_reason=151672)
    metrics = types.SimpleNamespace(
        scheduled_ts=10.0,
        first_token_ts=10.25,
        last_token_ts=11.0,
    )
    output = types.SimpleNamespace(
        outputs=[completion],
        num_cached_tokens=4,
        num_cache_creation_tokens=2,
        metrics=metrics,
    )
    monkeypatch.setattr(
        backends,
        "_NvmlMemorySampler",
        lambda: types.SimpleNamespace(start=lambda: None, stop=lambda: 456),
    )
    engine = backends.VllmTokenEngine.__new__(backends.VllmTokenEngine)
    engine.config = {
        "request_shape": "repeated_prompts",
        "temperature": 1.0,
        "top_p": 1.0,
        "max_new_tokens": 1000,
    }
    engine.stop_token_id = 151672
    engine.vllm_version = "0.34.0"
    engine.SamplingParams = FakeParams
    engine.llm = types.SimpleNamespace(generate=lambda *args, **kwargs: [output])
    engine.cache_metrics = {"kv_cache_capacity_tokens": 640}
    generated = engine.generate([1, 2, 3], [_spec(0)], batch_seed=123)
    assert generated.generated_ids == [[7, 151672]]
    assert generated.metrics["cached_prompt_tokens"] == 4
    assert generated.metrics["cache_creation_tokens"] == 2
    assert generated.metrics["request_prefill_latency_seconds_sum"] == 0.25
    assert generated.metrics["request_autoregressive_latency_seconds_sum"] == 0.75
    assert generated.metrics["kv_cache_capacity_tokens"] == 640
    assert generated.metrics["peak_gpu_hbm_bytes"] == 456
    assert generated.metrics["seed_mode"] == "per_attempt_seed"


def test_vllm_mixed_requests_keep_per_attempt_prompts_and_seeds(monkeypatch):
    import casf_benchmark.pilot.qwen_backends as backends

    class FakeParams:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    def output(token):
        return types.SimpleNamespace(
            outputs=[types.SimpleNamespace(token_ids=[token], stop_reason=None)],
            num_cached_tokens=0,
            num_cache_creation_tokens=1,
            metrics=types.SimpleNamespace(
                scheduled_ts=10.0, first_token_ts=10.1, last_token_ts=10.2
            ),
        )

    captured = {}

    def generate(prompts, params, **kwargs):
        captured.update(prompts=prompts, params=params, kwargs=kwargs)
        return [output(7), output(8)]

    monkeypatch.setattr(
        backends,
        "_NvmlMemorySampler",
        lambda: types.SimpleNamespace(start=lambda: None, stop=lambda: 456),
    )
    engine = backends.VllmTokenEngine.__new__(backends.VllmTokenEngine)
    engine.config = {
        "request_shape": "repeated_prompts",
        "temperature": 1.0,
        "top_p": 1.0,
        "max_new_tokens": 1000,
    }
    engine.stop_token_id = 151672
    engine.vllm_version = "0.34.0"
    engine.SamplingParams = FakeParams
    engine.llm = types.SimpleNamespace(generate=generate)
    engine.cache_metrics = {}
    specs = [_spec(0), _spec(1)]
    result = engine.generate_mixed([[1, 2], [3]], specs)
    assert captured["prompts"] == [
        {"prompt_token_ids": [1, 2]},
        {"prompt_token_ids": [3]},
    ]
    assert [param.kwargs["seed"] for param in captured["params"]] == [100, 101]
    assert result.generated_ids == [[7], [8]]
    assert result.metrics["request_shape"] == "limited_mixed_ligands"
    assert result.metrics["logical_prompt_tokens"] == 3


class _TokenEngine:
    def generate(self, prompt_ids, specs, *, batch_seed):
        assert prompt_ids == CONTRACT["prompt_token_ids"]
        assert batch_seed == 123
        continuation = CONTRACT["full_token_ids"][len(prompt_ids) :]
        return TokenGeneration(
            [continuation for _ in specs],
            {
                "prefill_and_autoregressive_seconds": 2.5,
                "cached_prompt_tokens": 4,
                "output_tokens": len(continuation) * len(specs),
            },
        )


class _FailedTokenEngine:
    def generate(self, prompt_ids, specs, *, batch_seed):
        raise RuntimeError("request metrics unavailable")


class _PipelineTokenEngine:
    def __init__(self):
        self.calls = []
        self.second_started = threading.Event()

    def generate(self, prompt_ids, specs, *, batch_seed):
        del batch_seed
        self.calls.append([spec.attempt_index for spec in specs])
        if len(self.calls) == 2:
            self.second_started.set()
        continuation = CONTRACT["full_token_ids"][len(prompt_ids) :]
        return TokenGeneration(
            [continuation for _ in specs],
            {"prefill_and_autoregressive_seconds": 0.1},
        )


class _MixedTokenEngine:
    def __init__(self):
        self.calls = []

    def generate_mixed(self, prompt_ids, specs):
        self.calls.append([spec.topology_id for spec in specs])
        continuation = CONTRACT["full_token_ids"][len(prompt_ids[0]) :]
        return TokenGeneration(
            [continuation for _ in specs],
            {"prefill_and_autoregressive_seconds": 0.1},
        )


class _PipelineFsq(ReplayFsq):
    def __init__(self, second_started):
        self.second_started = second_started
        self.decode_calls = 0

    def decode_tokens_with_code_batch(self, tokens, code_batch, precision):
        self.decode_calls += 1
        if self.decode_calls == 1:
            assert self.second_started.wait(timeout=1.0)
        return super().decode_tokens_with_code_batch(tokens, code_batch, precision)


def test_resident_worker_maps_token_results_back_to_attempts():
    from casf_benchmark.pilot.qwen import QwenFsqGenerator

    generator = QwenFsqGenerator.__new__(QwenFsqGenerator)
    generator.config = {"fsq_batch_size": 128, "fsq_decode_mode": "batch"}
    generator.tokenizer = FrozenTokenizer()
    generator.engine = _TokenEngine()
    generator.fsq = ReplayFsq()
    generator.modules = _modules()
    generator.generate_seconds = 0.0
    generator.decode_seconds = 0.0
    generator._numeric_metrics = defaultdict(float)
    generator._latest_metrics = {}
    specs = [_spec(0), _spec(1)]
    results = generator._generate_batch(specs, 123, store_timing=True)
    assert [result.spec.attempt_index for result in results] == [0, 1]
    assert all(result.status is AttemptStatus.SUCCESS for result in results)
    assert generator.generate_seconds == 2.5
    assert generator._numeric_metrics["cached_prompt_tokens"] == 4.0


def test_resident_worker_records_engine_exception_in_shard_metrics():
    from casf_benchmark.pilot.qwen import QwenFsqGenerator

    generator = QwenFsqGenerator.__new__(QwenFsqGenerator)
    generator.config = {"fsq_batch_size": 128, "fsq_decode_mode": "batch"}
    generator.tokenizer = FrozenTokenizer()
    generator.engine = _FailedTokenEngine()
    generator.fsq = ReplayFsq()
    generator.modules = _modules()
    generator.generate_seconds = 0.0
    generator.decode_seconds = 0.0
    generator._numeric_metrics = defaultdict(float)
    generator._latest_metrics = {}
    results = generator._generate_batch([_spec(0)], 123, store_timing=True)
    assert results[0].status is AttemptStatus.GENERATOR_EXCEPTION
    assert results[0].error == "request metrics unavailable"
    assert generator._latest_metrics["generation_error"] == (
        "RuntimeError: request metrics unavailable"
    )


def test_qwen_resident_validation_rejects_failed_warmup():
    from casf_benchmark.pilot.qwen import QwenFsqGenerator

    generator = QwenFsqGenerator.__new__(QwenFsqGenerator)
    generator.config = {"fsq_batch_size": 128, "fsq_decode_mode": "batch"}
    generator.tokenizer = FrozenTokenizer()
    generator.engine = _FailedTokenEngine()
    generator.fsq = ReplayFsq()
    generator.modules = _modules()
    generator.generate_seconds = 0.0
    generator.decode_seconds = 0.0
    generator.warmup_seconds = 0.0
    generator._numeric_metrics = defaultdict(float)
    generator._latest_metrics = {}
    with np.testing.assert_raises_regex(RuntimeError, "resident validation failed"):
        generator.warmup(_spec(0))


def test_qwen_placement_requires_explicit_safe_split_transfer():
    from casf_benchmark.pilot.qwen import QwenFsqGenerator

    generator = QwenFsqGenerator.__new__(QwenFsqGenerator)
    generator.config = {
        "gpu_layout": "split",
        "device": "cuda:0",
        "fsq_device": "cuda:1",
        "fsq_transfer_mode": "peer",
    }
    generator._validate_placement()
    assert generator.config["gpu_layout"] == "split"

    for override, message in (
        ({"fsq_device": "cuda:0"}, "requires two GPUs"),
        ({"fsq_transfer_mode": "legacy"}, "requires pinned_host or peer"),
        ({"gpu_layout": "replicated"}, "must use one GPU"),
    ):
        generator.config = {
            "gpu_layout": "split",
            "device": "cuda:0",
            "fsq_device": "cuda:1",
            "fsq_transfer_mode": "peer",
            **override,
        }
        with np.testing.assert_raises_regex(ValueError, message):
            generator._validate_placement()


def test_double_buffer_starts_next_generation_while_decoding_in_attempt_order():
    from casf_benchmark.pilot.qwen import QwenFsqGenerator

    engine = _PipelineTokenEngine()
    generator = QwenFsqGenerator.__new__(QwenFsqGenerator)
    generator.config = {
        "engine": "vllm",
        "request_shape": "repeated_prompts",
        "gpu_layout": "replicated",
        "pipeline_mode": "double_buffer",
        "pipeline_chunk_size": 1,
        "batch_size": 1,
        "fsq_batch_size": 128,
        "fsq_decode_mode": "batch",
        "fsq_transfer_mode": "legacy",
    }
    generator._validate_pipeline()
    generator.tokenizer = FrozenTokenizer()
    generator.engine = engine
    generator.fsq = _PipelineFsq(engine.second_started)
    generator.modules = _modules()
    generator.generate_seconds = 0.0
    generator.decode_seconds = 0.0
    generator._numeric_metrics = defaultdict(float)
    generator._latest_metrics = {}
    generator._token_capture = None
    results = generator.generate([_spec(0), _spec(1)])
    assert engine.calls == [[0], [1]]
    assert [result.spec.attempt_index for result in results] == [0, 1]
    assert all(result.status is AttemptStatus.SUCCESS for result in results)
    assert generator._numeric_metrics["double_buffer_chunks"] == 2


def test_limited_mixed_qwen_restores_original_attempt_order():
    from casf_benchmark.pilot.qwen import QwenFsqGenerator

    engine = _MixedTokenEngine()
    generator = QwenFsqGenerator.__new__(QwenFsqGenerator)
    generator.config = {
        "engine": "vllm",
        "pipeline_mode": "sequential",
        "ligand_scheduling": "limited_mixed",
        "max_mixed_ligands": 2,
        "batch_size": 2,
        "fsq_batch_size": 128,
        "fsq_decode_mode": "batch",
        "fsq_transfer_mode": "legacy",
    }
    generator.tokenizer = FrozenTokenizer()
    generator.engine = engine
    generator.fsq = ReplayFsq()
    generator.modules = _modules()
    generator.generate_seconds = 0.0
    generator.decode_seconds = 0.0
    generator._numeric_metrics = defaultdict(float)
    generator._latest_metrics = {}
    generator._token_capture = None
    first = _spec(0)
    second = AttemptSpec(**{**first.__dict__, "topology_id": "mol-1", "attempt_index": 1})
    third = _spec(2)
    results = generator.generate([first, second, third])
    assert engine.calls[0] == ["mol-0", "mol-1"]
    assert [result.spec.topology_id for result in results] == [
        "mol-0",
        "mol-1",
        "mol-0",
    ]
