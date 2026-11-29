# SPDX-License-Identifier: Apache-2.0
# Derived from vLLM's v1/worker/gpu/sample/gumbel.py (pinned SHA below).
"""Exact empty-tile shortcut; leave the seeded sampler and reductions intact."""
import hashlib
from pathlib import Path

from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample import gumbel
from vllm.v1.worker.gpu.sample.gumbel import gumbel_block_argmax

PINNED_SOURCE_SHA256 = '820184641a0e4ea48bd837d66724a85f1f6fc2edc3bc1354577e2d635c0a68f1'


@triton.jit
def masked_gumbel_kernel(
    local_argmax_ptr, local_argmax_stride, local_max_ptr, local_max_stride,
    logits_cache_ptr, logits_cache_stride_0, logits_cache_stride_1,
    logits_cache_col_ptr, logits_cache_source_ptr, logits_cache_source_stride,
    logits_cache_row_mapping_ptr, logits_ptr, logits_stride, bias_ptr, bias_stride,
    expanded_idx_mapping_ptr, seeds_ptr, pos_ptr, temp_ptr, vocab_size,
    BLOCK_SIZE: tl.constexpr, IS_DRAFTING: tl.constexpr,
    APPLY_TEMPERATURE: tl.constexpr, USE_FP64: tl.constexpr,
    PER_TOKEN_COL: tl.constexpr, HAS_BIAS: tl.constexpr,
):
    token_idx = tl.program_id(0).to(tl.int64)
    block_idx = tl.program_id(1)
    block = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block < vocab_size
    logits = tl.load(logits_ptr + token_idx * logits_stride + block,
                     mask=mask, other=float('-inf'))
    if HAS_BIAS:
        bias = tl.load(bias_ptr + token_idx * bias_stride + block, mask=mask, other=0.0)
        logits = (logits.to(tl.float32) + bias.to(tl.float32)).to(logits.dtype)
    logits = logits.to(tl.float32)

    # Stateless seed/position/token-index noise has no advancing RNG state.
    # An all -inf tile contributes its first token and -inf, with no arithmetic
    # on live candidates. Keep the original path whenever a cache must be written.
    # NaNs and +inf also take the original path. SamplingParams forbids negative
    # temperatures; zero and every supported positive temperature preserve -inf.
    if logits_cache_ptr is None and tl.sum((logits != float('-inf')).to(tl.int32), axis=0) == 0:
        value = tl.full((), float('-inf'), tl.float64 if USE_FP64 else tl.float32)
        idx = tl.full((), 0, tl.int32)
    else:
        value, idx = gumbel_block_argmax(
            logits, block, mask, token_idx, expanded_idx_mapping_ptr, temp_ptr,
            seeds_ptr, pos_ptr, logits_cache_ptr, logits_cache_stride_0,
            logits_cache_stride_1, logits_cache_col_ptr, logits_cache_source_ptr,
            logits_cache_source_stride, logits_cache_row_mapping_ptr, vocab_size,
            IS_DRAFTING=IS_DRAFTING, APPLY_TEMPERATURE=APPLY_TEMPERATURE,
            USE_FP64=USE_FP64, PER_TOKEN_COL=PER_TOKEN_COL)
    tl.store(local_argmax_ptr + token_idx * local_argmax_stride + block_idx,
             block_idx * BLOCK_SIZE + idx)
    tl.store(local_max_ptr + token_idx * local_max_stride + block_idx, value)


def verify_source():
    actual = hashlib.sha256(Path(gumbel.__file__).read_bytes()).hexdigest()
    if actual != PINNED_SOURCE_SHA256:
        raise RuntimeError('Native sampler source changed; re-review the empty-tile shortcut')
    return actual


def install():
    digest = verify_source()
    gumbel._gumbel_sample_kernel = masked_gumbel_kernel
    return {'native_source_sha256': digest, 'kernel': 'masked_gumbel.masked_gumbel_kernel'}
