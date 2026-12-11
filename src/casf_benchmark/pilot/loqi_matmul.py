"""Opt-in compensated BF16 Linear kernels with FP32 activation state."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(
    X, W, Bias, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    SX: tl.constexpr, SK: tl.constexpr, WN: tl.constexpr, WK: tl.constexpr,
    HAS_BIAS: tl.constexpr, PRECISION: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    inner = tl.arange(0, BK)
    accumulator = tl.zeros((BM, BN), dtype=tl.float32)
    for start in range(tl.cdiv(K, BK)):
        kk = start * BK + inner
        left = tl.load(X + rows[:, None] * SX + kk[None, :] * SK,
                       (rows[:, None] < M) & (kk[None, :] < K), other=0)
        right = tl.load(W + cols[None, :] * WN + kk[:, None] * WK,
                        (cols[None, :] < N) & (kk[:, None] < K), other=0)
        accumulator = tl.dot(left, right, accumulator, input_precision=PRECISION)
    if HAS_BIAS:
        bias = tl.load(Bias + cols, cols < N, other=0)
        accumulator = accumulator + bias[None, :]
    tl.store(Y + rows[:, None] * N + cols[None, :], accumulator,
             (rows[:, None] < M) & (cols[None, :] < N))


def fused_linear(value, weight, bias, *, precision, block_m=128, block_n=64):
    if precision not in {"bf16x3", "bf16x6"}:
        raise ValueError("only explicit BF16 component arithmetic is allowed")
    if value.dtype != torch.float32 or weight.dtype != torch.float32:
        raise ValueError("fused BF16 products require original FP32 inputs/weights")
    if not value.is_cuda or value.device != weight.device:
        raise ValueError("fused BF16 products require tensors on the assigned CUDA GPU")
    if value.ndim < 1 or weight.ndim != 2 or value.shape[-1] != weight.shape[1]:
        raise ValueError("invalid Linear input/weight shapes")
    if bias is not None and (
        bias.dtype != torch.float32 or bias.device != value.device
        or bias.shape != (weight.shape[0],)
    ):
        raise ValueError("invalid FP32 bias")
    shape = (*value.shape[:-1], weight.shape[0])
    matrix = value.reshape(-1, value.shape[-1])
    m, k = matrix.shape
    n = weight.shape[0]
    if m == 0:
        raise ValueError("fused BF16 products require at least one input row")
    output = torch.empty((m, n), device=value.device, dtype=torch.float32)
    _linear_kernel[(triton.cdiv(m, block_m), triton.cdiv(n, block_n))](
        matrix, weight, bias if bias is not None else weight, output, m, n, k,
        matrix.stride(0), matrix.stride(1), weight.stride(0), weight.stride(1),
        bias is not None, precision, block_m, block_n, 32,
        num_warps=4, num_stages=3,
    )
    return output.reshape(shape)
