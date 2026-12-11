"""Token-only Qwen generation backends.

Every backend receives prompt IDs from the frozen custom tokenizer and returns
only token IDs.  Text decoding is deliberately outside the engine so vLLM can
never reinterpret the molecular vocabulary with a stock tokenizer.
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
from importlib.metadata import version
from typing import Any

from casf_benchmark.pilot.schema import AttemptSpec


@dataclass
class TokenGeneration:
    generated_ids: list[list[int]]
    metrics: dict[str, Any]


class _NvmlMemorySampler:
    """Sample total HBM use without initializing CUDA in the engine parent."""

    def __init__(
        self, interval_seconds: float = 0.02, *, visible_position: int = 0
    ):
        self.interval_seconds = interval_seconds
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._maximum: int | None = None
        self._pynvml = None
        self._handle = None
        try:
            import pynvml

            pynvml.nvmlInit()
            visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")
            if not 0 <= visible_position < len(visible_devices):
                raise ValueError(
                    f"CUDA_VISIBLE_DEVICES has no position {visible_position}"
                )
            visible = visible_devices[visible_position].strip()
            if visible.startswith(("GPU-", "MIG-")):
                handle = pynvml.nvmlDeviceGetHandleByUUID(visible)
            else:
                handle = pynvml.nvmlDeviceGetHandleByIndex(int(visible))
            self._pynvml = pynvml
            self._handle = handle
        except Exception:
            self._pynvml = None
            self._handle = None

    def _sample(self) -> None:
        if self._pynvml is None or self._handle is None:
            return
        try:
            used = int(self._pynvml.nvmlDeviceGetMemoryInfo(self._handle).used)
        except Exception:
            return
        self._maximum = used if self._maximum is None else max(self._maximum, used)

    def _run(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            self._sample()

    def start(self) -> None:
        self._sample()
        if self._handle is not None:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()

    def stop(self) -> int | None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, self.interval_seconds * 4))
        self._sample()
        return self._maximum


def _vllm_kv_cache_metrics(llm: Any, dtype_name: str) -> dict[str, int]:
    """Report the pinned engine's cache capacity and derived byte allocation."""
    cache = llm.llm_engine.vllm_config.cache_config
    blocks = int(cache.num_gpu_blocks or 0)
    block_size = int(cache.block_size)
    if blocks < 1 or block_size < 1:
        raise RuntimeError("Pinned vLLM did not expose initialized KV cache capacity")
    hf_config = llm.model_config.hf_config
    layers = int(hf_config.num_hidden_layers)
    kv_heads = int(hf_config.num_key_value_heads)
    attention_heads = int(hf_config.num_attention_heads)
    head_dim = int(
        getattr(hf_config, "head_dim", hf_config.hidden_size // attention_heads)
    )
    dtype_bytes = {"bfloat16": 2, "float16": 2, "float32": 4}[dtype_name]
    capacity_tokens = blocks * block_size
    # Two tensors (K and V) per layer and KV head.
    estimated_bytes = (
        capacity_tokens * 2 * layers * kv_heads * head_dim * dtype_bytes
    )
    return {
        "kv_cache_num_blocks": blocks,
        "kv_cache_block_size_tokens": block_size,
        "kv_cache_capacity_tokens": capacity_tokens,
        "kv_cache_estimated_bytes": estimated_bytes,
    }


def _sync_cuda(torch: Any) -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class _FirstTokenTimer:
    """Transformers streamer used only to separate prefill from decoding."""

    def __init__(self, torch: Any, started: float):
        self.torch = torch
        self.started = started
        self.put_calls = 0
        self.first_token_seconds: float | None = None

    def put(self, value: Any) -> None:
        del value
        self.put_calls += 1
        # Decoder-only generation first emits the input IDs, then generated
        # tokens. Synchronize only at the first generated token.
        if self.put_calls == 2:
            _sync_cuda(self.torch)
            self.first_token_seconds = time.perf_counter() - self.started

    def end(self) -> None:
        return None


class HuggingFaceTokenEngine:
    """Correctness baseline and static-cache/compiled HF candidate."""

    def __init__(self, config: dict[str, Any], tokenizer: Any, stop_token_id: int):
        import torch
        from transformers import AutoModelForCausalLM, GenerationConfig

        self.torch = torch
        self.config = config
        self.stop_token_id = int(stop_token_id)
        dtype = getattr(torch, str(config["torch_dtype"]))
        load_started = time.perf_counter()
        self.model = AutoModelForCausalLM.from_pretrained(
            str(config["model_path"]),
            dtype=dtype,
            attn_implementation=str(config.get("attention_implementation", "sdpa")),
            device_map=str(config.get("device", "cuda")),
            trust_remote_code=True,
            local_files_only=True,
        ).eval()
        tokenizer.pad_token = tokenizer.eos_token
        self.model.generation_config.pad_token_id = tokenizer.pad_token_id
        self.generation_config = GenerationConfig(
            do_sample=bool(config.get("do_sample", True)),
            temperature=float(config["temperature"]),
            top_p=float(config["top_p"]),
            pad_token_id=tokenizer.pad_token_id,
        )
        self.load_seconds = time.perf_counter() - load_started
        self.device = self.model.device

    def generate(
        self,
        prompt_ids: list[int],
        specs: list[AttemptSpec],
        *,
        batch_seed: int,
    ) -> TokenGeneration:
        torch = self.torch
        n = len(specs)
        shape = str(self.config.get("request_shape", "repeated_prompts"))
        if shape not in {"single_prompt_n", "repeated_prompts"}:
            raise ValueError(f"Unsupported HF request_shape {shape!r}")
        prompt_started = time.perf_counter()
        input_rows = 1 if shape == "single_prompt_n" else n
        input_ids = torch.tensor([prompt_ids] * input_rows, dtype=torch.long, device=self.device)
        attention_mask = torch.ones_like(input_ids)
        prompt_seconds = time.perf_counter() - prompt_started
        seed = int(batch_seed) % (2**63 - 1)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.cuda.reset_peak_memory_stats()
        kwargs: dict[str, Any] = {}
        engine = str(self.config["engine"])
        if engine == "hf_eager":
            kwargs["cache_implementation"] = "dynamic"
        elif engine == "hf_static_compile":
            from transformers import CompileConfig

            kwargs["cache_implementation"] = "static"
            kwargs["compile_config"] = CompileConfig(
                dynamic=False,
                fullgraph=bool(self.config.get("compile_fullgraph", False)),
                mode=str(self.config.get("compile_mode", "reduce-overhead")),
            )
        else:
            raise ValueError(f"Unsupported Hugging Face engine {engine!r}")
        if shape == "single_prompt_n":
            kwargs["num_return_sequences"] = n
        _sync_cuda(torch)
        started = time.perf_counter()
        timer = _FirstTokenTimer(torch, started)
        compile_fallback = None
        try:
            with torch.inference_mode():
                outputs = self.model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=int(self.config["max_new_tokens"]),
                    eos_token_id=self.stop_token_id,
                    generation_config=self.generation_config,
                    use_cache=True,
                    return_dict_in_generate=True,
                    streamer=timer,
                    **kwargs,
                )
        except Exception as exc:
            policy = str(self.config.get("compile_failure_policy", "fail"))
            if engine != "hf_static_compile" or policy != "eager":
                raise RuntimeError(f"HF {engine} generation failed: {exc}") from exc
            compile_fallback = f"{type(exc).__name__}: {str(exc)[:300]}"
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            timer = _FirstTokenTimer(torch, started)
            with torch.inference_mode():
                outputs = self.model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=int(self.config["max_new_tokens"]),
                    eos_token_id=self.stop_token_id,
                    generation_config=self.generation_config,
                    use_cache=True,
                    return_dict_in_generate=True,
                    cache_implementation="dynamic",
                    streamer=timer,
                )
        _sync_cuda(torch)
        generation_seconds = time.perf_counter() - started
        prefill_seconds = timer.first_token_seconds or generation_seconds
        sequences = outputs.sequences.detach().cpu().tolist()
        del outputs
        generated = [sequence[len(prompt_ids) :] for sequence in sequences]
        if len(generated) != n:
            raise RuntimeError(f"HF returned {len(generated)} continuations for {n} attempts")
        metrics = {
            "engine": engine,
            "request_shape": shape,
            "seed_mode": "batch_seed_rng_stream",
            "prompt_preparation_seconds": prompt_seconds,
            "prefill_and_autoregressive_seconds": generation_seconds,
            "prefill_seconds": prefill_seconds,
            "autoregressive_decode_seconds": max(
                0.0, generation_seconds - prefill_seconds
            ),
            "prompt_tokens_submitted": len(prompt_ids) * input_rows,
            "logical_prompt_tokens": len(prompt_ids) * n,
            "cached_prompt_tokens": 0,
            "output_tokens": sum(len(ids) for ids in generated),
            "compile_fallback": compile_fallback,
            "peak_gpu_allocated_bytes": (
                int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else None
            ),
        }
        return TokenGeneration(generated, metrics)


class VllmTokenEngine:
    """Pinned token-ID-only vLLM offline engine with prefix-cache metrics."""

    def __init__(self, config: dict[str, Any], tokenizer: Any, stop_token_id: int):
        del tokenizer
        from vllm import LLM, SamplingParams

        self.config = config
        self.stop_token_id = int(stop_token_id)
        self.SamplingParams = SamplingParams
        self.vllm_version = version("vllm")
        expected = str(config.get("vllm_version", ""))
        if expected and self.vllm_version != expected:
            raise RuntimeError(
                f"vLLM version {self.vllm_version} does not match locked {expected}"
            )
        load_started = time.perf_counter()
        load_memory = _NvmlMemorySampler()
        load_memory.start()
        try:
            self.llm = LLM(
                model=str(config["model_path"]),
                tokenizer=None,
                skip_tokenizer_init=True,
                dtype=str(config.get("torch_dtype", "bfloat16")),
                tensor_parallel_size=1,
                enable_prefix_caching=True,
                max_num_seqs=int(config.get("active_sequences", 512)),
                max_model_len=int(config.get("max_model_len", 4096)),
                gpu_memory_utilization=float(config.get("gpu_memory_utilization", 0.82)),
                trust_remote_code=True,
                enforce_eager=bool(config.get("vllm_enforce_eager", False)),
                # Offline LLM defaults this to True. Request timing metrics are
                # required by this pipeline's end-to-end instrumentation, so keep
                # collection enabled even when aggregate progress logs are quiet.
                disable_log_stats=False,
            )
        finally:
            self.load_peak_gpu_hbm_bytes = load_memory.stop()
        self.cache_metrics = _vllm_kv_cache_metrics(
            self.llm, str(config.get("torch_dtype", "bfloat16"))
        )
        self.load_seconds = time.perf_counter() - load_started
        self.device = str(config.get("fsq_device", "cuda"))

    def _params(self, seed: int, n: int = 1):
        return self.SamplingParams(
            n=n,
            temperature=float(self.config["temperature"]),
            top_p=float(self.config["top_p"]),
            seed=int(seed) % (2**63 - 1),
            stop_token_ids=[self.stop_token_id],
            max_tokens=int(self.config["max_new_tokens"]),
            detokenize=False,
            skip_special_tokens=False,
        )

    def _completion_ids(self, completion: Any) -> list[int]:
        ids = [int(value) for value in completion.token_ids]
        if completion.stop_reason == self.stop_token_id and (
            not ids or ids[-1] != self.stop_token_id
        ):
            ids.append(self.stop_token_id)
        return ids

    def generate(
        self,
        prompt_ids: list[int],
        specs: list[AttemptSpec],
        *,
        batch_seed: int,
    ) -> TokenGeneration:
        prompt_started = time.perf_counter()
        shape = str(self.config.get("request_shape", "repeated_prompts"))
        if shape == "single_prompt_n":
            prompts = [{"prompt_token_ids": list(prompt_ids)}]
            params: Any = self._params(batch_seed, n=len(specs))
        elif shape == "repeated_prompts":
            prompts = [{"prompt_token_ids": list(prompt_ids)} for _ in specs]
            params = [self._params(spec.seed) for spec in specs]
        else:
            raise ValueError(f"Unsupported vLLM request_shape {shape!r}")
        return self._generate_requests(
            prompts=prompts,
            params=params,
            specs=specs,
            prompt_seconds=time.perf_counter() - prompt_started,
            request_shape=shape,
            logical_prompt_tokens=len(prompt_ids) * len(specs),
        )

    def generate_mixed(
        self,
        prompt_ids: list[list[int]],
        specs: list[AttemptSpec],
    ) -> TokenGeneration:
        """Continuously batch a bounded set of distinct ligand prompts.

        Every request retains its own attempt seed.  This path is intentionally
        unavailable for ``single_prompt_n`` because one vLLM request cannot carry
        multiple prompt identities.
        """
        if len(prompt_ids) != len(specs) or not specs:
            raise ValueError("Mixed Qwen prompts must match a non-empty spec list")
        if str(self.config.get("request_shape", "repeated_prompts")) != "repeated_prompts":
            raise ValueError("Mixed-ligand batching requires repeated_prompts")
        prompt_started = time.perf_counter()
        prompts = [{"prompt_token_ids": list(ids)} for ids in prompt_ids]
        params = [self._params(spec.seed) for spec in specs]
        return self._generate_requests(
            prompts=prompts,
            params=params,
            specs=specs,
            prompt_seconds=time.perf_counter() - prompt_started,
            request_shape="limited_mixed_ligands",
            logical_prompt_tokens=sum(len(ids) for ids in prompt_ids),
        )

    def _generate_requests(
        self,
        *,
        prompts: list[dict[str, list[int]]],
        params: Any,
        specs: list[AttemptSpec],
        prompt_seconds: float,
        request_shape: str,
        logical_prompt_tokens: int,
    ) -> TokenGeneration:
        started = time.perf_counter()
        generation_memory = _NvmlMemorySampler()
        generation_memory.start()
        try:
            outputs = self.llm.generate(prompts, params, use_tqdm=False)
        finally:
            generation_peak_gpu_hbm_bytes = generation_memory.stop()
        generation_seconds = time.perf_counter() - started
        generated: list[list[int]] = []
        cached_tokens = 0
        cache_creation_tokens = 0
        request_prefill_seconds = 0.0
        request_autoregressive_seconds = 0.0
        for output in outputs:
            if output.num_cached_tokens is None:
                raise RuntimeError("Pinned vLLM did not expose num_cached_tokens")
            cached_tokens += int(output.num_cached_tokens)
            cache_creation_tokens += int(output.num_cache_creation_tokens or 0)
            request_metrics = getattr(output, "metrics", None)
            if request_metrics is None:
                raise RuntimeError("Pinned vLLM did not expose request timing metrics")
            scheduled = float(request_metrics.scheduled_ts)
            first_token = float(request_metrics.first_token_ts)
            last_token = float(request_metrics.last_token_ts)
            if scheduled <= 0 or first_token <= 0 or last_token <= 0:
                raise RuntimeError("Pinned vLLM returned incomplete request timestamps")
            request_prefill_seconds += first_token - scheduled
            request_autoregressive_seconds += last_token - first_token
            generated.extend(self._completion_ids(item) for item in output.outputs)
        if len(generated) != len(specs):
            raise RuntimeError(
                f"vLLM returned {len(generated)} continuations for {len(specs)} attempts"
            )
        hbm_samples = (
            value
            for value in (
                getattr(self, "load_peak_gpu_hbm_bytes", None),
                generation_peak_gpu_hbm_bytes,
            )
            if value is not None
        )
        metrics = {
            "engine": "vllm",
            "vllm_version": self.vllm_version,
            "request_shape": request_shape,
            "seed_mode": (
                "batch_seed_n_outputs"
                if request_shape == "single_prompt_n"
                else "per_attempt_seed"
            ),
            "prompt_preparation_seconds": prompt_seconds,
            "prefill_and_autoregressive_seconds": generation_seconds,
            "request_prefill_latency_seconds_sum": request_prefill_seconds,
            "request_autoregressive_latency_seconds_sum": request_autoregressive_seconds,
            "prompt_tokens_submitted": sum(
                len(prompt["prompt_token_ids"]) for prompt in prompts
            ),
            "logical_prompt_tokens": logical_prompt_tokens,
            "cached_prompt_tokens": cached_tokens,
            "cache_creation_tokens": cache_creation_tokens,
            "output_tokens": sum(len(ids) for ids in generated),
            "peak_gpu_hbm_bytes": max(hbm_samples, default=None),
            **self.cache_metrics,
        }
        return TokenGeneration(generated, metrics)


def build_token_engine(config: dict[str, Any], tokenizer: Any, stop_token_id: int):
    engine = str(config["engine"])
    if engine in {"hf_eager", "hf_static_compile"}:
        return HuggingFaceTokenEngine(config, tokenizer, stop_token_id)
    if engine == "vllm":
        return VllmTokenEngine(config, tokenizer, stop_token_id)
    raise ValueError(f"Unknown Qwen engine {engine!r}")
