#!/usr/bin/env python3
"""Reject or qualify fused BF16-component GEMMs before LoQI integration."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
import triton
import triton.testing

from casf_benchmark.pilot.loqi_matmul import fused_linear


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("an assigned CUDA GPU is required")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(73)
    results = []
    # Boundary/masking checks plus LoQI-like node and complete-graph edge shapes.
    shapes = ((31, 23, 29), (10000, 128, 128), (490000, 64, 256),
              (490000, 256, 64), (2532600, 64, 128))
    with torch.inference_mode():
        for m, n, k in shapes:
            value = torch.randn((m, k), device="cuda")
            weight = torch.randn((n, k), device="cuda")
            bias = torch.randn(n, device="cuda")
            reference = torch.nn.functional.linear(value, weight, bias)
            native_ms = triton.testing.do_bench(
                lambda: torch.nn.functional.linear(value, weight, bias), warmup=20, rep=100
            )
            for precision in ("bf16x3", "bf16x6"):
                for block_m, block_n in ((64, 64), (128, 64)):
                    call = lambda: fused_linear(
                        value, weight, bias, precision=precision,
                        block_m=block_m, block_n=block_n,
                    )
                    output = call()
                    relative = float(torch.linalg.vector_norm(output - reference)
                                     / torch.linalg.vector_norm(reference))
                    finite = bool(torch.isfinite(output).all())
                    maximum = float((output - reference).abs().max())
                    threshold = 1e-5 if precision == "bf16x3" else 1e-6
                    passed = finite and relative < threshold
                    fused_ms = triton.testing.do_bench(call, warmup=20, rep=100)
                    record = dict(shape=[m, n, k], precision=precision,
                                  block_m=block_m, block_n=block_n,
                                  relative_l2_error=relative, maximum_absolute_error=maximum,
                                  finite=finite, numerical_gate_passed=passed,
                                  native_fp32_ms=native_ms, fused_ms=fused_ms,
                                  speedup=native_ms / fused_ms)
                    results.append(record)
                    print(json.dumps(record), flush=True)
            del value, weight, bias, reference, output
            torch.cuda.empty_cache()
    payload = dict(format_version=1, status="complete", results=results,
                   source_commit=os.environ["CASF_SOURCE_COMMIT"],
                   torch_version=torch.__version__, triton_version=triton.__version__,
                   device=torch.cuda.get_device_name(), conformer_quality_validated=False,
                   promotion_allowed=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".partial")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
