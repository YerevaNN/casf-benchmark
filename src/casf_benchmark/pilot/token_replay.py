"""Checksummed Qwen token capture and identical-stream FSQ replay benchmarks."""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from casf_benchmark.pilot.fsq_batch import decode_fsq_streams
from casf_benchmark.pilot.identity import file_sha256
from casf_benchmark.pilot.qwen_contract import decode_token_stream, validate_custom_tokenizer
from casf_benchmark.pilot.schema import AttemptResult, AttemptSpec

TOKEN_CAPTURE_SCHEMA_VERSION = 1


class TokenReplayError(RuntimeError):
    """Captured streams are invalid or replay results are not equivalent."""


def _canonical(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()


class TokenCaptureWriter:
    """Append complete JSONL records while retaining at most one batch in memory."""

    def __init__(self, path: Path, *, stop_token_id: int):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open("x", encoding="utf-8")
        self._write(
            {
                "record_type": "header",
                "schema_version": TOKEN_CAPTURE_SCHEMA_VERSION,
                "stop_token_id": int(stop_token_id),
            }
        )
        self.records = 0

    def _write(self, payload: dict[str, Any]) -> None:
        self._handle.write(_canonical(payload).decode() + "\n")

    def append(
        self,
        *,
        prompt_ids: list[int],
        generated_ids: list[list[int]],
        specs: list[AttemptSpec],
    ) -> int:
        if len(generated_ids) != len(specs):
            raise TokenReplayError("Token capture result count does not match attempts")
        before = self._handle.tell()
        for spec, continuation in zip(specs, generated_ids):
            payload = {
                "record_type": "stream",
                "spec": asdict(spec),
                "prompt_ids": [int(value) for value in prompt_ids],
                "generated_ids": [int(value) for value in continuation],
            }
            payload["stream_sha256"] = hashlib.sha256(_canonical(payload)).hexdigest()
            self._write(payload)
            self.records += 1
        self._handle.flush()
        os.fsync(self._handle.fileno())
        return self._handle.tell() - before

    def append_mixed(
        self,
        *,
        prompt_ids: list[list[int]],
        generated_ids: list[list[int]],
        specs: list[AttemptSpec],
    ) -> int:
        """Append streams whose prompts differ while preserving per-attempt identity."""
        if not (len(prompt_ids) == len(generated_ids) == len(specs)):
            raise TokenReplayError("Mixed token capture counts do not match attempts")
        before = self._handle.tell()
        for prompt, continuation, spec in zip(prompt_ids, generated_ids, specs):
            payload = {
                "record_type": "stream",
                "spec": asdict(spec),
                "prompt_ids": [int(value) for value in prompt],
                "generated_ids": [int(value) for value in continuation],
            }
            payload["stream_sha256"] = hashlib.sha256(_canonical(payload)).hexdigest()
            self._write(payload)
            self.records += 1
        self._handle.flush()
        os.fsync(self._handle.fileno())
        return self._handle.tell() - before

    def close(self) -> None:
        if not self._handle.closed:
            self._handle.close()


def load_token_capture(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    path = Path(path)
    try:
        with path.open(encoding="utf-8") as handle:
            header = json.loads(next(handle))
            records = [json.loads(line) for line in handle if line.strip()]
    except (OSError, StopIteration, json.JSONDecodeError) as exc:
        raise TokenReplayError(f"Unreadable token capture: {path}") from exc
    if (
        header.get("record_type") != "header"
        or header.get("schema_version") != TOKEN_CAPTURE_SCHEMA_VERSION
        or not isinstance(header.get("stop_token_id"), int)
    ):
        raise TokenReplayError(f"Invalid token capture header: {path}")
    identities = set()
    for record in records:
        digest = record.pop("stream_sha256", None)
        expected = hashlib.sha256(_canonical(record)).hexdigest()
        record["stream_sha256"] = digest
        if record.get("record_type") != "stream" or digest != expected:
            raise TokenReplayError("Token stream checksum mismatch")
        spec = record.get("spec")
        if not isinstance(spec, dict):
            raise TokenReplayError("Token stream is missing its attempt specification")
        identity = (spec.get("topology_id"), spec.get("attempt_index"))
        if identity in identities:
            raise TokenReplayError(f"Duplicate captured attempt: {identity}")
        identities.add(identity)
    if not records:
        raise TokenReplayError("Token capture contains no streams")
    return header, records


def _result_equivalence(
    baseline: list[AttemptResult],
    candidate: list[AttemptResult],
    *,
    tolerance: float,
) -> dict[str, Any]:
    if len(baseline) != len(candidate):
        raise TokenReplayError("FSQ replay changed the attempt count")
    bitwise_equal = 0
    max_abs_difference = 0.0
    for expected, actual in zip(baseline, candidate):
        if expected.spec != actual.spec:
            raise TokenReplayError("FSQ replay changed attempt order or identity")
        if expected.status != actual.status or expected.detail != actual.detail:
            raise TokenReplayError("FSQ replay changed attempt status")
        if (expected.coords is None) != (actual.coords is None):
            raise TokenReplayError("FSQ replay changed coordinate presence")
        if expected.coords is None:
            bitwise_equal += 1
            continue
        if expected.coords.shape != actual.coords.shape:
            raise TokenReplayError("FSQ replay changed coordinate shape")
        difference = float(np.max(np.abs(expected.coords - actual.coords)))
        max_abs_difference = max(max_abs_difference, difference)
        if np.array_equal(expected.coords, actual.coords):
            bitwise_equal += 1
        elif not np.allclose(expected.coords, actual.coords, atol=tolerance, rtol=0):
            raise TokenReplayError(
                f"FSQ replay exceeded coordinate tolerance: {difference} > {tolerance}"
            )
    return {
        "attempts": len(candidate),
        "bitwise_equal_attempts": bitwise_equal,
        "max_abs_difference": max_abs_difference,
        "tolerance": tolerance,
    }


def benchmark_fsq_replay(
    capture_path: Path,
    *,
    tokenizer: Any,
    fsq: Any,
    modules: dict[str, Any],
    batch_sizes: list[int],
    tolerance: float = 0.0,
) -> dict[str, Any]:
    """Replay one saved stream set through scalar and batched FSQ decoding."""
    if not batch_sizes or any(value < 1 for value in batch_sizes):
        raise ValueError("FSQ replay batch sizes must be positive")
    header, records = load_token_capture(capture_path)
    stop_id = validate_custom_tokenizer(tokenizer)
    if stop_id != int(header["stop_token_id"]):
        raise TokenReplayError("Capture stop token differs from the custom tokenizer")
    specs = [AttemptSpec(**record["spec"]) for record in records]
    texts = [
        decode_token_stream(
            tokenizer,
            [int(value) for value in record["prompt_ids"]],
            [int(value) for value in record["generated_ids"]],
        )
        for record in records
    ]

    def run(batch_size: int, *, scalar: bool) -> tuple[list[AttemptResult], dict[str, Any]]:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
        except ImportError:
            torch = None
        started = time.perf_counter()
        results, metrics = decode_fsq_streams(
            specs,
            texts,
            tokenizer=tokenizer,
            fsq=fsq,
            modules=modules,
            batch_size=batch_size,
            scalar=scalar,
        )
        if torch is not None and torch.cuda.is_available():
            torch.cuda.synchronize()
            peak = int(torch.cuda.max_memory_allocated())
        else:
            peak = None
        report = {
            "mode": "scalar" if scalar else "batch",
            "batch_size": batch_size,
            "wall_seconds": time.perf_counter() - started,
            "peak_gpu_allocated_bytes": peak,
            "successes": sum(int(result.status) == 0 for result in results),
            "metrics": metrics.as_dict(),
        }
        return results, report

    baseline, baseline_report = run(1, scalar=True)
    candidates = []
    for batch_size in dict.fromkeys(batch_sizes):
        results, report = run(batch_size, scalar=False)
        report["equivalence"] = _result_equivalence(
            baseline, results, tolerance=tolerance
        )
        candidates.append(report)
    return {
        "format_version": 1,
        "capture": str(Path(capture_path).resolve()),
        "capture_sha256": file_sha256(str(capture_path)),
        "streams": len(records),
        "scalar": baseline_report,
        "candidates": candidates,
    }

