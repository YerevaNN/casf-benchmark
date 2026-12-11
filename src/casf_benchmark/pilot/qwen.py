"""Qwen 1.7B FSQ generation that keeps every attempt index.

The model, tokenizer, and FSQ codec are loaded once per process. Decoding
uses the same FSQ-text path as the historical CASF inference script. No
MMFF, UFF, or AIMNet step runs after decoding.
"""

from __future__ import annotations

import importlib
import hashlib
import os
import time
from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from rdkit import Chem

from casf_benchmark.pilot.fsq_batch import decode_fsq_streams
from casf_benchmark.pilot.qwen_backends import (
    TokenGeneration,
    _NvmlMemorySampler,
    build_token_engine,
)
from casf_benchmark.pilot.qwen_contract import (
    decode_token_stream,
    encode_prompt,
    validate_custom_tokenizer,
)
from casf_benchmark.pilot.schema import (
    RAW_OUTPUT_STATEMENT,
    AttemptDetail,
    AttemptResult,
    AttemptSpec,
    AttemptStatus,
    iter_batches,
)
from casf_benchmark.pilot.token_replay import TokenCaptureWriter


def _group_by_topology(specs: list[AttemptSpec]) -> list[list[AttemptSpec]]:
    groups: list[list[AttemptSpec]] = []
    current: list[AttemptSpec] = []
    for spec in specs:
        if current and current[0].topology_id != spec.topology_id:
            groups.append(current)
            current = []
        current.append(spec)
    if current:
        groups.append(current)
    return groups


@dataclass(frozen=True)
class _GenerationFailure:
    results: list[AttemptResult]
    metric: str


def _extract_between(text: str, start_marker: str, end_marker: str) -> str:
    """Return the first marker-delimited span, matching 3DMolGen inference."""
    start = text.find(start_marker)
    if start < 0:
        return ""
    start += len(start_marker)
    end = text.find(end_marker, start)
    return text[start:end] if end >= 0 else ""


def _same_molecular_graph(expected: str, generated: str) -> bool:
    """Compare connectivity after removing H atoms and stereochemistry.

    This is the small inference-only behavior formerly imported from
    ``molgen3D.evaluation.utils``. Keeping it here avoids installing that
    module's pandas, Submitit, and plotting dependency tree.
    """
    try:
        expected_mol = Chem.MolFromSmiles(expected)
        generated_mol = Chem.MolFromSmiles(generated)
        if expected_mol is None or generated_mol is None:
            return False
        expected_key = Chem.MolToSmiles(
            Chem.RemoveHs(expected_mol), canonical=True, isomericSmiles=False
        )
        generated_key = Chem.MolToSmiles(
            Chem.RemoveHs(generated_mol), canonical=True, isomericSmiles=False
        )
        return expected_key == generated_key
    except Exception:
        return False


def generation_config() -> dict:
    artifact_root = os.environ.get("CASF_ARTIFACT_ROOT")

    def artifact(relative: str) -> str:
        return str(Path(artifact_root) / relative) if artifact_root else ""

    return {
        "method": "qwen_1p7b_fsq",
        "statement": RAW_OUTPUT_STATEMENT,
        "model_path": artifact("qwen/model"),
        "tokenizer_path": artifact("qwen/tokenizer"),
        "fsq_ckpt_path": artifact("qwen/fsq_decoder.ckpt"),
        "engine": "hf_eager",
        "request_shape": "repeated_prompts",
        "torch_dtype": "bfloat16",
        "device": "cuda",
        "fsq_device": "cuda",
        "gpu_layout": "replicated",
        "fsq_transfer_mode": "legacy",
        "pipeline_mode": "sequential",
        "pipeline_chunk_size": 256,
        "ligand_scheduling": "contiguous",
        "max_mixed_ligands": 4,
        "attention_implementation": "sdpa",
        "temperature": 1.0,
        "top_p": 1.0,
        "do_sample": True,
        "max_new_tokens": 1000,
        "batch_size": 512,
        "active_sequences": 512,
        "fsq_batch_size": 256,
        "fsq_decode_mode": "batch",
        "compile_failure_policy": "fail",
        "serialization_tag": "fsq",
        "post_generation_minimization": False,
    }


def _import_molgen():
    """Import the locked, installed inference dependency without path injection."""
    package = "mol" + "gen3D"
    smiles = importlib.import_module(f"{package}.data_processing.smiles_encoder_decoder")
    fsq = importlib.import_module(f"{package}.data_processing.smiles_encoder_decoder_fsq")
    return {
        "decode_conformer_by_serialization": smiles.decode_conformer_by_serialization,
        "strip_smiles": smiles.strip_smiles,
        "MolFSQModel": fsq.MolFSQModel,
        "resolve_fsq": fsq._resolve_fsq_ckpt_path,
        "parse_fsq_text": fsq.parse_fsq_text,
        "extract_between": _extract_between,
        "same_molecular_graph": _same_molecular_graph,
    }


class QwenFsqGenerator:
    """One resident Qwen worker. ``generate`` returns one result per spec."""

    def __init__(self, config: dict | None = None):
        self.config = generation_config()
        if config:
            self.config.update(config)
        self._load_started = time.perf_counter()
        self._resolve_artifacts()
        self.modules = _import_molgen()
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config["tokenizer_path"],
            trust_remote_code=True,
            local_files_only=True,
        )
        self.eos_token_id = validate_custom_tokenizer(self.tokenizer)
        self._validate_placement()
        self._validate_pipeline()
        self.engine = build_token_engine(self.config, self.tokenizer, self.eos_token_id)
        self.model = getattr(self.engine, "model", None)
        fsq_path = self.modules["resolve_fsq"](self.config["fsq_ckpt_path"])
        fsq_load_memory = _NvmlMemorySampler(
            visible_position=self._cuda_position(self.config["fsq_device"])
        )
        fsq_load_memory.start()
        try:
            self.fsq = self.modules["MolFSQModel"].load_from_checkpoint(
                str(fsq_path), map_location="cpu", device=self.config["fsq_device"]
            )
        finally:
            fsq_load_peak = fsq_load_memory.stop()
        self.fsq.eval()
        self.load_seconds = time.perf_counter() - self._load_started
        self.generate_seconds = 0.0  # compatibility name used by pilot analysis
        self.decode_seconds = 0.0
        self.warmup_seconds = 0.0
        self._numeric_metrics: dict[str, float] = defaultdict(float)
        self._latest_metrics: dict[str, object] = {
            "gpu_layout": self.config["gpu_layout"],
            "fsq_transfer_mode": self.config["fsq_transfer_mode"],
            "qwen_device": self.config["device"],
            "fsq_device": self.config["fsq_device"],
            "pipeline_mode": self.config["pipeline_mode"],
            "peak_fsq_load_gpu_hbm_bytes": fsq_load_peak,
        }
        self._token_capture: TokenCaptureWriter | None = None
        self._token_capture_all = False
        self._token_audit_percent = 1

    def begin_token_capture(
        self, path: Path, *, capture_all: bool, audit_percent: int = 1
    ) -> None:
        """Start one shard-local token capture with a deterministic audit policy."""
        if self._token_capture is not None:
            raise RuntimeError("A Qwen token capture is already active")
        if not 0 <= int(audit_percent) <= 100:
            raise ValueError("token audit percent must be between zero and 100")
        self._token_capture = TokenCaptureWriter(
            Path(path), stop_token_id=self.eos_token_id
        )
        self._token_capture_all = bool(capture_all)
        self._token_audit_percent = int(audit_percent)

    def end_token_capture(self) -> None:
        if self._token_capture is not None:
            self._token_capture.close()
            self._token_capture = None

    def _capture_selected_streams(
        self,
        *,
        prompt_ids: list[int] | list[list[int]],
        generated_ids: list[list[int]],
        specs: list[AttemptSpec],
        results: list[AttemptResult],
    ) -> None:
        capture_path = self.config.get("token_capture_path")
        if getattr(self, "_token_capture", None) is None and capture_path:
            self.begin_token_capture(Path(str(capture_path)), capture_all=True)
        if getattr(self, "_token_capture", None) is None:
            return
        indexes = []
        for index, (spec, result) in enumerate(zip(specs, results)):
            digest = hashlib.sha256(
                f"qwen-token-audit-v1|{spec.topology_id}|{spec.attempt_index}".encode()
            ).digest()
            audited = int.from_bytes(digest[:8], "big") % 100 < getattr(
                self, "_token_audit_percent", 1
            )
            if (
                getattr(self, "_token_capture_all", False)
                or result.status is not AttemptStatus.SUCCESS
                or audited
            ):
                indexes.append(index)
        if not indexes:
            return
        capture_started = time.perf_counter()
        selected_generated = [generated_ids[index] for index in indexes]
        selected_specs = [specs[index] for index in indexes]
        if prompt_ids and isinstance(prompt_ids[0], list):
            captured_bytes = self._token_capture.append_mixed(
                prompt_ids=[prompt_ids[index] for index in indexes],
                generated_ids=selected_generated,
                specs=selected_specs,
            )
        else:
            captured_bytes = self._token_capture.append(
                prompt_ids=prompt_ids,
                generated_ids=selected_generated,
                specs=selected_specs,
            )
        self._record_metrics(
            {
                "token_capture_seconds": time.perf_counter() - capture_started,
                "token_capture_bytes": captured_bytes,
                "token_capture_records": len(indexes),
            }
        )

    @staticmethod
    def _cuda_position(value: str) -> int:
        text = str(value).strip()
        if text == "cuda":
            return 0
        if text.startswith("cuda:") and text[5:].isdigit():
            return int(text[5:])
        raise ValueError(f"Inference placement must use CUDA, got {value!r}")

    def _validate_placement(self) -> None:
        layout = str(self.config.get("gpu_layout", "replicated"))
        transfer = str(self.config.get("fsq_transfer_mode", "legacy"))
        qwen_position = self._cuda_position(str(self.config["device"]))
        fsq_position = self._cuda_position(str(self.config["fsq_device"]))
        if layout == "replicated":
            if qwen_position != fsq_position:
                raise ValueError("Replicated Qwen/FSQ placement must use one GPU")
            if transfer == "peer":
                raise ValueError("Peer transfer requires split Qwen/FSQ placement")
        elif layout == "split":
            if qwen_position == fsq_position:
                raise ValueError("Split Qwen/FSQ placement requires two GPUs")
            if transfer not in {"pinned_host", "peer"}:
                raise ValueError(
                    "Split Qwen/FSQ placement requires pinned_host or peer transfer"
                )
        else:
            raise ValueError(f"Unsupported gpu_layout {layout!r}")
        if transfer not in {"legacy", "pageable_host", "pinned_host", "peer"}:
            raise ValueError(f"Unsupported fsq_transfer_mode {transfer!r}")
        self.config["gpu_layout"] = layout
        self.config["fsq_transfer_mode"] = transfer

    def _validate_pipeline(self) -> None:
        mode = str(self.config.get("pipeline_mode", "sequential"))
        chunk_size = int(self.config.get("pipeline_chunk_size", 256))
        if chunk_size < 1:
            raise ValueError("pipeline_chunk_size must be positive")
        if mode == "double_buffer":
            if self.config.get("engine") != "vllm":
                raise ValueError("Double buffering is supported only by the vLLM path")
            if self.config.get("request_shape") != "repeated_prompts":
                raise ValueError("Double buffering requires repeated prompt requests")
            if self.config.get("gpu_layout") != "replicated":
                raise ValueError("Co-resident double buffering requires replicated layout")
        elif mode != "sequential":
            raise ValueError(f"Unsupported pipeline_mode {mode!r}")
        self.config["pipeline_mode"] = mode
        self.config["pipeline_chunk_size"] = chunk_size

    def _resolve_artifacts(self) -> None:
        root_value = self.config.get("artifact_root") or os.environ.get(
            "CASF_ARTIFACT_ROOT"
        )
        for key in ("model_path", "tokenizer_path", "fsq_ckpt_path"):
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
            if not path.exists():
                raise FileNotFoundError(f"Required Qwen artifact is missing: {path}")
            self.config[key] = str(path.resolve())

    def _record_metrics(self, metrics: dict[str, object]) -> None:
        for key, value in metrics.items():
            if isinstance(value, bool):
                self._latest_metrics[key] = value
            elif isinstance(value, (int, float)) and value is not None:
                if key.startswith("kv_cache_"):
                    self._latest_metrics[key] = value
                elif key.startswith("peak_"):
                    self._numeric_metrics[key] = max(
                        self._numeric_metrics[key], float(value)
                    )
                else:
                    self._numeric_metrics[key] += float(value)
            else:
                self._latest_metrics[key] = value

    def timing_snapshot(self) -> dict[str, object]:
        try:
            import resource

            peak_host_bytes = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
        except Exception:
            peak_host_bytes = None
        return {
            "load_seconds": self.load_seconds,
            "warmup_seconds": self.warmup_seconds,
            "model_generate_seconds": self.generate_seconds,
            "decode_seconds": self.decode_seconds,
            "peak_host_rss_bytes": peak_host_bytes,
            **self._numeric_metrics,
            **self._latest_metrics,
        }

    def warmup(self, spec: AttemptSpec) -> AttemptResult:
        started = time.perf_counter()
        result = self._generate_batch(
            [spec], batch_seed_value=1, store_timing=False
        )[0]
        self.warmup_seconds += time.perf_counter() - started
        if result.status is not AttemptStatus.SUCCESS:
            raise RuntimeError(
                "Qwen resident validation failed: "
                f"status={result.status.name}, detail={result.detail.name}, "
                f"error={result.error}"
            )
        return result

    def generate(self, specs: list[AttemptSpec], batch_size: int | None = None) -> list[AttemptResult]:
        size = int(batch_size or self.config["batch_size"])
        scheduling = str(self.config.get("ligand_scheduling", "contiguous"))
        if scheduling == "limited_mixed":
            if self.config.get("engine") != "vllm":
                raise ValueError("Limited mixed-ligand scheduling requires vLLM")
            if self.config.get("pipeline_mode", "sequential") != "sequential":
                raise ValueError("Limited mixed-ligand scheduling requires sequential pipeline mode")
            return self._generate_limited_mixed(specs, size)
        if scheduling != "contiguous":
            raise ValueError(f"Unsupported ligand_scheduling {scheduling!r}")
        # Identical prompts have identical lengths, so group a molecule's
        # attempts together. The plan is already contiguous per molecule
        # when the caller uses plan_attempts.
        results: list[AttemptResult] = []
        for group in _group_by_topology(specs):
            if self.config.get("pipeline_mode", "sequential") == "double_buffer":
                results.extend(self._generate_double_buffered(group))
            else:
                for seed, chunk in iter_batches(group, size):
                    results.extend(self._generate_batch(chunk, seed, store_timing=True))
        return results

    def _generate_limited_mixed(
        self, specs: list[AttemptSpec], batch_size: int
    ) -> list[AttemptResult]:
        """Mix a small bounded set of ligands in each vLLM request.

        Results are restored to the caller's original attempt order before they
        reach storage.  This makes the scheduling comparison operationally safe
        without changing attempt identity or sampling seeds.
        """
        max_ligands = int(self.config.get("max_mixed_ligands", 4))
        if batch_size < 1 or max_ligands < 2:
            raise ValueError("Mixed scheduling needs positive batches and at least two ligands")
        pending: dict[str, list[AttemptSpec]] = {}
        for spec in specs:
            pending.setdefault(spec.topology_id, []).append(spec)
        generated_results: list[AttemptResult] = []
        while pending:
            active = list(pending)[:max_ligands]
            quota = max(1, batch_size // len(active))
            chunk: list[AttemptSpec] = []
            for topology_id in active:
                group = pending[topology_id]
                chunk.extend(group[:quota])
                del group[:quota]
                if not group:
                    del pending[topology_id]
            generated_results.extend(self._generate_mixed_batch(chunk, store_timing=True))
        by_identity = {
            (result.spec.topology_id, result.spec.attempt_index): result
            for result in generated_results
        }
        if len(by_identity) != len(specs):
            raise RuntimeError("Mixed Qwen scheduling dropped or duplicated attempts")
        return [by_identity[(spec.topology_id, spec.attempt_index)] for spec in specs]

    def _generate_mixed_batch(
        self, specs: list[AttemptSpec], *, store_timing: bool
    ) -> list[AttemptResult]:
        prompt_ids = [
            encode_prompt(self.tokenizer, spec.smiles).prompt_ids for spec in specs
        ]
        try:
            generated: TokenGeneration | _GenerationFailure = self.engine.generate_mixed(
                prompt_ids, specs
            )
        except Exception as exc:
            message = str(exc)
            is_oom = "out of memory" in message.lower()
            status = (
                AttemptStatus.TIMEOUT_OR_RESOURCE
                if is_oom
                else AttemptStatus.GENERATOR_EXCEPTION
            )
            detail = AttemptDetail.RESOURCE if is_oom else AttemptDetail.EXCEPTION
            generated = _GenerationFailure(
                [
                    AttemptResult(spec, status, detail, None, error=message[:500])
                    for spec in specs
                ],
                f"{type(exc).__name__}: {message[:500]}",
            )
        return self._consume_mixed_generation(
            prompt_ids, specs, generated, store_timing=store_timing
        )

    def _consume_mixed_generation(
        self,
        prompt_ids: list[list[int]],
        specs: list[AttemptSpec],
        generated: TokenGeneration | _GenerationFailure,
        *,
        store_timing: bool,
    ) -> list[AttemptResult]:
        if isinstance(generated, _GenerationFailure):
            if store_timing:
                self._latest_metrics["generation_error"] = generated.metric
                self._capture_selected_streams(
                    prompt_ids=prompt_ids,
                    generated_ids=[[] for _ in specs],
                    specs=specs,
                    results=generated.results,
                )
            return generated.results
        generate_elapsed = float(
            generated.metrics.get("prefill_and_autoregressive_seconds", 0.0)
        )
        if store_timing:
            self.generate_seconds += generate_elapsed
            self._record_metrics(generated.metrics)
        decode_started = time.perf_counter()
        texts = [
            decode_token_stream(self.tokenizer, prompt, token_ids)
            for prompt, token_ids in zip(prompt_ids, generated.generated_ids)
        ]
        results, decode_metrics = decode_fsq_streams(
            specs,
            texts,
            tokenizer=self.tokenizer,
            fsq=self.fsq,
            modules=self.modules,
            batch_size=int(self.config["fsq_batch_size"]),
            scalar=str(self.config.get("fsq_decode_mode", "batch")) == "scalar",
            transfer_mode=str(self.config.get("fsq_transfer_mode", "legacy")),
            source_device=str(self.config.get("device", "cuda")),
            target_device=str(self.config.get("fsq_device", "cuda")),
        )
        if store_timing:
            self.decode_seconds += time.perf_counter() - decode_started
            self._record_metrics(decode_metrics.as_dict())
            self._capture_selected_streams(
                prompt_ids=prompt_ids,
                generated_ids=generated.generated_ids,
                specs=specs,
                results=results,
            )
        return results

    def _generate_double_buffered(
        self, specs: list[AttemptSpec]
    ) -> list[AttemptResult]:
        contract = encode_prompt(self.tokenizer, specs[0].smiles)
        if any(spec.smiles != specs[0].smiles for spec in specs):
            raise ValueError("Qwen batches must contain one topology prompt")
        batches = iter_batches(specs, int(self.config["pipeline_chunk_size"]))
        results: list[AttemptResult] = []
        started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="qwen-prefetch") as pool:
            future: Future[TokenGeneration | _GenerationFailure] = pool.submit(
                self._run_engine, contract.prompt_ids, batches[0][1], batches[0][0]
            )
            for position, (seed, chunk) in enumerate(batches):
                del seed
                generated = future.result()
                if position + 1 < len(batches):
                    next_seed, next_chunk = batches[position + 1]
                    future = pool.submit(
                        self._run_engine,
                        contract.prompt_ids,
                        next_chunk,
                        next_seed,
                    )
                results.extend(
                    self._consume_generation(
                        contract.prompt_ids,
                        chunk,
                        generated,
                        store_timing=True,
                    )
                )
        self._record_metrics(
            {
                "double_buffer_pipeline_seconds": time.perf_counter() - started,
                "double_buffer_chunks": len(batches),
            }
        )
        return results

    def _run_engine(
        self,
        prompt_ids: list[int],
        specs: list[AttemptSpec],
        batch_seed_value: int,
    ) -> TokenGeneration | _GenerationFailure:
        try:
            return self.engine.generate(
                prompt_ids,
                specs,
                batch_seed=batch_seed_value,
            )
        except Exception as exc:
            message = str(exc)
            is_oom = "out of memory" in message.lower()
            status = (
                AttemptStatus.TIMEOUT_OR_RESOURCE
                if is_oom
                else AttemptStatus.GENERATOR_EXCEPTION
            )
            detail = (
                AttemptDetail.RESOURCE
                if status is AttemptStatus.TIMEOUT_OR_RESOURCE
                else AttemptDetail.EXCEPTION
            )
            if is_oom:
                try:
                    import torch

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass
            return _GenerationFailure(
                [
                    AttemptResult(spec, status, detail, None, error=message[:500])
                    for spec in specs
                ],
                f"{type(exc).__name__}: {message[:500]}",
            )

    def _generate_batch(
        self,
        specs: list[AttemptSpec],
        batch_seed_value: int,
        *,
        store_timing: bool,
    ) -> list[AttemptResult]:
        contract = encode_prompt(self.tokenizer, specs[0].smiles)
        if any(spec.smiles != specs[0].smiles for spec in specs):
            raise ValueError("Qwen batches must contain one topology prompt")
        generated = self._run_engine(contract.prompt_ids, specs, batch_seed_value)
        return self._consume_generation(
            contract.prompt_ids,
            specs,
            generated,
            store_timing=store_timing,
        )

    def _consume_generation(
        self,
        prompt_ids: list[int],
        specs: list[AttemptSpec],
        generated: TokenGeneration | _GenerationFailure,
        *,
        store_timing: bool,
    ) -> list[AttemptResult]:
        if isinstance(generated, _GenerationFailure):
            if store_timing:
                self._latest_metrics["generation_error"] = generated.metric
                self._capture_selected_streams(
                    prompt_ids=prompt_ids,
                    generated_ids=[[] for _ in specs],
                    specs=specs,
                    results=generated.results,
                )
            return generated.results
        generate_elapsed = float(
            generated.metrics.get("prefill_and_autoregressive_seconds", 0.0)
        )
        if store_timing:
            self.generate_seconds += generate_elapsed
            self._record_metrics(generated.metrics)
        decode_started = time.perf_counter()
        qwen_device = str(self.config.get("device", "cuda"))
        fsq_device = str(self.config.get("fsq_device", "cuda"))
        transfer_mode = str(self.config.get("fsq_transfer_mode", "legacy"))
        fsq_memory = _NvmlMemorySampler(
            visible_position=self._cuda_position(fsq_device)
        )
        fsq_memory.start()
        texts = [
            decode_token_stream(self.tokenizer, prompt_ids, token_ids)
            for token_ids in generated.generated_ids
        ]
        try:
            results, decode_metrics = decode_fsq_streams(
                specs,
                texts,
                tokenizer=self.tokenizer,
                fsq=self.fsq,
                modules=self.modules,
                batch_size=int(self.config["fsq_batch_size"]),
                scalar=str(self.config.get("fsq_decode_mode", "batch")) == "scalar",
                transfer_mode=transfer_mode,
                source_device=qwen_device,
                target_device=fsq_device,
            )
        finally:
            fsq_decode_peak = fsq_memory.stop()
        decode_elapsed = time.perf_counter() - decode_started
        if store_timing:
            self.decode_seconds += decode_elapsed
            self._record_metrics(decode_metrics.as_dict())
            self._record_metrics({"peak_fsq_decode_gpu_hbm_bytes": fsq_decode_peak})
            self._capture_selected_streams(
                prompt_ids=prompt_ids,
                generated_ids=generated.generated_ids,
                specs=specs,
                results=results,
            )
        return results
