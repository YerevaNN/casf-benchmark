"""Scalar and grouped batched replay of completed Qwen FSQ token streams."""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np

from casf_benchmark.pilot.schema import (
    AttemptDetail,
    AttemptResult,
    AttemptSpec,
    AttemptStatus,
    classify_coordinates,
    expected_atoms,
)


@dataclass
class FsqDecodeMetrics:
    tokenizer_and_parse_seconds: float = 0.0
    fsq_neural_decode_seconds: float = 0.0
    graph_validation_seconds: float = 0.0
    coordinate_decode_seconds: float = 0.0
    fsq_batches: int = 0
    fsq_transfer_seconds: float = 0.0
    fsq_transfer_bytes: int = 0
    fsq_transfer_mode: str = "legacy"
    fsq_peer_access: bool | None = None
    peak_fsq_gpu_allocated_bytes: int | None = None
    peak_fsq_transfer_source_gpu_allocated_bytes: int | None = None

    def as_dict(self) -> dict[str, float | int | str | bool | None]:
        return {
            "tokenizer_and_fsq_parse_seconds": self.tokenizer_and_parse_seconds,
            "fsq_neural_decode_seconds": self.fsq_neural_decode_seconds,
            "graph_validation_seconds": self.graph_validation_seconds,
            "coordinate_decode_seconds": self.coordinate_decode_seconds,
            "fsq_batches": self.fsq_batches,
            "fsq_transfer_seconds": self.fsq_transfer_seconds,
            "fsq_transfer_bytes": self.fsq_transfer_bytes,
            "fsq_transfer_mode": self.fsq_transfer_mode,
            "fsq_peer_access": self.fsq_peer_access,
            "peak_fsq_gpu_allocated_bytes": self.peak_fsq_gpu_allocated_bytes,
            "peak_fsq_transfer_source_gpu_allocated_bytes": (
                self.peak_fsq_transfer_source_gpu_allocated_bytes
            ),
        }


@dataclass(frozen=True)
class _Parsed:
    position: int
    spec: AttemptSpec
    conformer_text: str
    tokens: tuple[str, ...]
    codes: np.ndarray
    graph_ok: bool


def _cuda_device(torch: Any, value: str | None, *, label: str):
    device = torch.device(value or "cuda")
    if device.type != "cuda":
        raise ValueError(f"{label} must be a CUDA device, got {device}")
    index = torch.cuda.current_device() if device.index is None else int(device.index)
    if not 0 <= index < torch.cuda.device_count():
        raise ValueError(f"{label} index {index} is not visible")
    return torch.device("cuda", index)


def _decode_code_batch(
    fsq: Any,
    tokens: tuple[str, ...],
    code_batch: np.ndarray,
    *,
    transfer_mode: str,
    source_device: str | None,
    target_device: str | None,
    metrics: FsqDecodeMetrics,
) -> list[str]:
    if transfer_mode == "legacy":
        return fsq.decode_tokens_with_code_batch(
            list(tokens), code_batch, precision=4
        )
    if transfer_mode not in {"pageable_host", "pinned_host", "peer"}:
        raise ValueError(f"Unsupported FSQ transfer mode {transfer_mode!r}")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(f"FSQ {transfer_mode} transfer requires CUDA")
    target = _cuda_device(
        torch,
        target_device or str(getattr(fsq, "device", "cuda")),
        label="FSQ target",
    )
    fsq_device = _cuda_device(torch, str(fsq.device), label="resident FSQ device")
    if fsq_device != target:
        raise ValueError(
            f"FSQ target {target} does not match resident decoder {fsq_device}"
        )
    codes = np.ascontiguousarray(code_batch, dtype=np.int32)
    transfer_started = time.perf_counter()
    if transfer_mode == "pageable_host":
        indices = torch.from_numpy(codes).to(target, non_blocking=False)
    elif transfer_mode == "pinned_host":
        host = torch.empty(codes.shape, dtype=torch.int32, pin_memory=True)
        host.copy_(torch.from_numpy(codes))
        indices = host.to(target, non_blocking=True)
    else:
        source = _cuda_device(torch, source_device, label="FSQ peer source")
        if source == target:
            raise ValueError("FSQ peer transfer requires distinct source and target GPUs")
        peer_access = bool(torch.cuda.can_device_access_peer(source.index, target.index))
        metrics.fsq_peer_access = peer_access
        if not peer_access:
            raise RuntimeError(f"CUDA peer access is unavailable from {source} to {target}")
        source_codes = torch.as_tensor(codes, dtype=torch.int32, device=source)
        indices = source_codes.to(target, non_blocking=True)
    torch.cuda.synchronize(target)
    metrics.fsq_transfer_seconds += time.perf_counter() - transfer_started
    metrics.fsq_transfer_bytes += int(indices.numel() * indices.element_size())
    quantized = fsq.quant.indices_to_codes(indices).to(
        dtype=fsq.dtype, device=target
    )
    return fsq._decode_tokens_batch_with_quantized_input(
        list(tokens), quantized, precision=4
    )


def decode_fsq_streams(
    specs: list[AttemptSpec],
    texts: list[str],
    *,
    tokenizer: Any,
    fsq: Any,
    modules: dict[str, Any],
    batch_size: int,
    scalar: bool = False,
    transfer_mode: str = "legacy",
    source_device: str | None = None,
    target_device: str | None = None,
) -> tuple[list[AttemptResult], FsqDecodeMetrics]:
    """Decode identical streams in scalar or grouped-batch mode.

    Grouping is by the exact serialized graph-token sequence.  This preserves
    graph-mismatched attempts while preventing differently shaped decoder
    inputs from being stacked together.
    """
    if len(specs) != len(texts):
        raise ValueError("FSQ decode received a different number of specs and streams")
    if batch_size < 1:
        raise ValueError("FSQ batch_size must be positive")
    metrics = FsqDecodeMetrics(fsq_transfer_mode=transfer_mode)
    torch = None
    target = None
    source = None
    if transfer_mode != "legacy":
        try:
            import torch as imported_torch

            torch = imported_torch
            target = _cuda_device(
                torch,
                target_device or str(getattr(fsq, "device", "cuda")),
                label="FSQ target",
            )
            torch.cuda.reset_peak_memory_stats(target)
            if transfer_mode == "peer":
                source = _cuda_device(torch, source_device, label="FSQ peer source")
                torch.cuda.reset_peak_memory_stats(source)
        except Exception:
            # The per-attempt decoder path records the concrete transfer failure.
            torch = None
    results: list[AttemptResult | None] = [None] * len(specs)
    groups: dict[tuple[str, ...], list[_Parsed]] = defaultdict(list)
    extract_between = modules["extract_between"]
    strip_smiles = modules["strip_smiles"]
    same_graph = modules["same_molecular_graph"]
    parse_fsq_text = modules["parse_fsq_text"]
    eos_text = tokenizer.eos_token or ""
    pad_text = tokenizer.pad_token or ""

    for position, (spec, text) in enumerate(zip(specs, texts)):
        started = time.perf_counter()
        cleaned = text.replace(eos_text, "").replace(pad_text, "")
        conformer = extract_between(cleaned, "[CONFORMER]", "[/CONFORMER]")
        if not conformer:
            results[position] = AttemptResult(
                spec, AttemptStatus.OTHER, AttemptDetail.NO_CONFORMER_SPAN, None
            )
            metrics.tokenizer_and_parse_seconds += time.perf_counter() - started
            continue
        try:
            generated_smiles = strip_smiles(conformer)
            tokens, codes = parse_fsq_text(conformer)
        except Exception as exc:
            results[position] = AttemptResult(
                spec,
                AttemptStatus.GENERATOR_EXCEPTION,
                AttemptDetail.DECODE_EXCEPTION,
                None,
                error=str(exc)[:500],
            )
            metrics.tokenizer_and_parse_seconds += time.perf_counter() - started
            continue
        metrics.tokenizer_and_parse_seconds += time.perf_counter() - started
        graph_started = time.perf_counter()
        graph_ok = bool(same_graph(spec.smiles, generated_smiles))
        metrics.graph_validation_seconds += time.perf_counter() - graph_started
        parsed = _Parsed(
            position,
            spec,
            conformer,
            tuple(tokens),
            np.asarray(codes, dtype=np.int64),
            graph_ok,
        )
        groups[parsed.tokens].append(parsed)

    decode_serialized = modules["decode_conformer_by_serialization"]
    for tokens, items in groups.items():
        step = 1 if scalar else batch_size
        for start in range(0, len(items), step):
            chunk = items[start : start + step]
            try:
                fsq_started = time.perf_counter()
                if scalar:
                    enriched = [fsq.decode_text(chunk[0].conformer_text)]
                else:
                    code_batch = np.stack([item.codes for item in chunk], axis=0)
                    enriched = _decode_code_batch(
                        fsq,
                        tokens,
                        code_batch,
                        transfer_mode=transfer_mode,
                        source_device=source_device,
                        target_device=target_device,
                        metrics=metrics,
                    )
                metrics.fsq_neural_decode_seconds += time.perf_counter() - fsq_started
                metrics.fsq_batches += 1
            except Exception as exc:
                for item in chunk:
                    results[item.position] = AttemptResult(
                        item.spec,
                        AttemptStatus.GENERATOR_EXCEPTION,
                        AttemptDetail.DECODE_EXCEPTION,
                        None,
                        error=str(exc)[:500],
                    )
                continue
            for item, enriched_text in zip(chunk, enriched):
                try:
                    coord_started = time.perf_counter()
                    mol = decode_serialized(enriched_text, "cartesian")
                    coords = np.asarray(
                        mol.GetConformer().GetPositions(), dtype=np.float32
                    )
                    metrics.coordinate_decode_seconds += time.perf_counter() - coord_started
                except Exception as exc:
                    results[item.position] = AttemptResult(
                        item.spec,
                        AttemptStatus.GENERATOR_EXCEPTION,
                        AttemptDetail.DECODE_EXCEPTION,
                        None,
                        error=str(exc)[:500],
                    )
                    continue
                status, detail, stored = classify_coordinates(
                    coords,
                    expected_atoms=expected_atoms(item.spec, "qwen_1p7b_fsq"),
                    graph_ok=item.graph_ok,
                )
                results[item.position] = AttemptResult(item.spec, status, detail, stored)
    if any(result is None for result in results):
        raise RuntimeError("FSQ decoder failed to account for every attempt")
    if torch is not None and target is not None:
        metrics.peak_fsq_gpu_allocated_bytes = int(
            torch.cuda.max_memory_allocated(target)
        )
        if source is not None:
            metrics.peak_fsq_transfer_source_gpu_allocated_bytes = int(
                torch.cuda.max_memory_allocated(source)
            )
    return [result for result in results if result is not None], metrics
