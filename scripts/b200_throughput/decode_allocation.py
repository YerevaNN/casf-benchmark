"""Skip a proven no-op allocation when ordinary decode fits its existing block."""
import hashlib
from pathlib import Path

PINNED_SOURCES = {
    'kv_cache_manager': 'ab6a4345311227a6ba86a19de74a7de7b8ec78a389762b02e2148ccc9e9a99bd',
    'kv_cache_coordinator': '6bf7583c5fd3fb85a99437eb3d7f3eddd319314ff93737e847d071fda59383e3',
    'single_type_kv_cache_manager': 'a1266bb386044c6b8d60930a549115448339e43ecba188e1d431eb1d535cfa53',
    'block_pool': 'f4cf43b3d84a701659a90a1f256343109d84a2f97484b6dfc956ecfdbaf5b5b8',
}
_native_allocate = None
_running = None
_enabled = True
_counts = {'fast_calls': 0, 'native_calls': 0, 'managers': 0}


def configure(manager):
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinatorNoPrefixCache, UnitaryKVCacheCoordinator
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import FullAttentionSpec
    parts = manager.coordinator.single_type_managers
    if (type(manager) is not KVCacheManager
            or manager.use_eagle or manager.enable_kv_cache_events
            or manager.log_stats or manager.metrics_collector is not None
            or manager.retained_hit_group_ids or len(parts) != 1
            or type(manager.coordinator) is not (UnitaryKVCacheCoordinator if manager.enable_caching else KVCacheCoordinatorNoPrefixCache)
            or type(parts[0]) is not FullAttentionManager
            or type(parts[0].kv_cache_spec) is not FullAttentionSpec
            or parts[0].kv_cache_spec.sliding_window is not None
            or parts[0].kv_cache_spec.attention_chunk_size is not None
            or parts[0].dcp_world_size != 1 or parts[0].pcp_world_size != 1
            or parts[0].enable_caching != manager.enable_caching
            or (manager.enable_caching and parts[0].block_size != manager.block_pool.hash_block_size)
            or parts[0]._partial_hit_reqs):
        raise ValueError('Prototype requires one non-sharded full-attention group and whole-block prefix hashes')
    manager._throughput_full_attention = parts[0]
    _counts['managers'] += 1
    return parts[0]



def prefix_state_unchanged(manager, request, part, computed, count):
    if not manager.enable_caching:
        return True
    block_size = part.block_size
    end = computed + count - 1
    # Keep cache publication and all boundary/partial-hit work native.
    if (computed // block_size != end // block_size
            or request.request_id in part._partial_hit_reqs
            or part.num_cached_block.get(request.request_id, 0) < min(
                computed + count, request.num_tokens) // block_size):
        return False
    return part.req_to_blocks[request.request_id][end // block_size].ref_cnt == 1


def allocate_slots(self, request, num_new_tokens, num_new_computed_tokens=0,
                   new_computed_blocks=None, num_lookahead_tokens=0,
                   num_external_computed_tokens=0, delay_cache_blocks=False,
                   num_encoder_tokens=0, full_sequence_must_fit=False,
                   reserved_blocks=0, has_scheduled_reqs=True, skip_zeroing_group_ids=()):
    if not _enabled:
        _counts['native_calls'] += 1
        return _native_allocate(self, request, num_new_tokens, num_new_computed_tokens,
                                new_computed_blocks, num_lookahead_tokens,
                                num_external_computed_tokens, delay_cache_blocks,
                                num_encoder_tokens, full_sequence_must_fit, reserved_blocks,
                                has_scheduled_reqs, skip_zeroing_group_ids)
    part = getattr(self, '_throughput_full_attention', None)
    if part is None:
        part = configure(self)
    computed = request.num_computed_tokens
    if (request.status == _running and num_new_tokens > 0
            and computed >= request.num_prompt_tokens and computed >= 0
            and not (num_new_computed_tokens or num_lookahead_tokens
                     or num_external_computed_tokens or delay_cache_blocks
                     or num_encoder_tokens or full_sequence_must_fit
                     or reserved_blocks or skip_zeroing_group_ids)
            and new_computed_blocks is None
            and computed + num_new_tokens <= self.max_model_len
            and computed + num_new_tokens <= part.block_size * len(
                part.req_to_blocks.get(request.request_id, ()))
            and prefix_state_unchanged(self, request, part, computed, num_new_tokens)):
        # Exact FullAttentionSpec never evicts sliding-window blocks. With
        # guarded whole-block prefix state and sufficient owned slots, native allocation
        # changes neither blocks, refcounts, hashes nor any request state.
        _counts['fast_calls'] += 1
        return self.empty_kv_cache_blocks
    _counts['native_calls'] += 1
    return _native_allocate(self, request, num_new_tokens, num_new_computed_tokens,
                            new_computed_blocks, num_lookahead_tokens,
                            num_external_computed_tokens, delay_cache_blocks,
                            num_encoder_tokens, full_sequence_must_fit, reserved_blocks,
                            has_scheduled_reqs, skip_zeroing_group_ids)


def info():
    return {'installed': _native_allocate is not None,
            'enabled': _enabled, 'native_sources_sha256': PINNED_SOURCES, **_counts}


def set_enabled(enabled):
    global _enabled
    if type(enabled) is not bool or _native_allocate is None:
        raise ValueError('Allocation mode requires an installed worker and an explicit boolean')
    _enabled = enabled
    return info()


def install():
    global _native_allocate, _running
    from vllm.v1.core import block_pool, kv_cache_coordinator, kv_cache_manager, single_type_kv_cache_manager
    from vllm.v1.request import RequestStatus
    if _native_allocate is not None:
        raise RuntimeError('Fast allocation was already installed in this worker')
    for module in (kv_cache_manager, kv_cache_coordinator, single_type_kv_cache_manager, block_pool):
        name = module.__name__.rsplit('.', 1)[-1]
        if hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() != PINNED_SOURCES[name]:
            raise RuntimeError('Native KV allocation changed; re-review the decode shortcut')
    _native_allocate = kv_cache_manager.KVCacheManager.allocate_slots
    _running = RequestStatus.RUNNING
    kv_cache_manager.KVCacheManager.allocate_slots = allocate_slots
    return info()
