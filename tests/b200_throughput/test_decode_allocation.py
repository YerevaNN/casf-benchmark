from types import SimpleNamespace

import pytest

import decode_allocation


def test_native_control_bypasses_the_shortcut_until_explicitly_enabled(monkeypatch):
    calls = []
    result = object()
    monkeypatch.setattr(decode_allocation, '_native_allocate', lambda *args: (calls.append(args), result)[1])
    monkeypatch.setattr(decode_allocation, '_enabled', True)
    monkeypatch.setattr(decode_allocation, '_counts', {'native_calls': 0, 'fast_calls': 0, 'managers': 0})
    assert decode_allocation.set_enabled(False)['enabled'] is False
    manager, request = object(), object()
    assert decode_allocation.allocate_slots(manager, request, 1, reserved_blocks=4) is result
    assert calls[0][:3] == (manager, request, 1) and calls[0][10] == 4
    assert decode_allocation.info()['fast_calls'] == 0
    assert decode_allocation.set_enabled(True)['enabled'] is True
    with pytest.raises(ValueError): decode_allocation.set_enabled(1)


@pytest.mark.parametrize('case', ['fits', 'exact_boundary', 'new_block', 'prefill',
                                'waiting', 'preempted', 'lookahead', 'prefix_hit',
                                'computed_blocks', 'external', 'delayed', 'encoder',
                                'full_sequence', 'reserved', 'zeroing', 'zero_tokens',
                                'over_context', 'missing_blocks'])
def test_only_owned_ordinary_decode_slots_can_bypass_native_allocation(monkeypatch, case):
    blocks = [object(), object()]
    part = SimpleNamespace(block_size=16, req_to_blocks={'r': blocks})
    empty = object()
    manager = SimpleNamespace(enable_caching=False, _throughput_full_attention=part, max_model_len=64,
                              empty_kv_cache_blocks=empty)
    request = SimpleNamespace(request_id='r', status='running',
                              num_computed_tokens=20, num_prompt_tokens=8)
    kwargs = {}
    count = 1
    if case == 'exact_boundary': request.num_computed_tokens = 31
    if case == 'new_block': request.num_computed_tokens = 32
    if case == 'prefill': request.num_computed_tokens = 7
    if case in ['waiting', 'preempted']: request.status = case
    for name, argument in [('lookahead', 'num_lookahead_tokens'),
                           ('prefix_hit', 'num_new_computed_tokens'),
                           ('external', 'num_external_computed_tokens'),
                           ('delayed', 'delay_cache_blocks'),
                           ('encoder', 'num_encoder_tokens'),
                           ('full_sequence', 'full_sequence_must_fit'),
                           ('reserved', 'reserved_blocks')]:
        if case == name: kwargs[argument] = 1
    if case == 'computed_blocks': kwargs['new_computed_blocks'] = empty
    if case == 'zeroing': kwargs['skip_zeroing_group_ids'] = (0,)
    if case == 'zero_tokens': count = 0
    if case == 'over_context':
        request.num_computed_tokens = 64
        part.req_to_blocks['r'] = blocks * 3
    if case == 'missing_blocks': part.req_to_blocks.clear()
    observed = []
    native_result = object()
    monkeypatch.setattr(decode_allocation, '_running', 'running')
    monkeypatch.setattr(decode_allocation, '_counts', {'fast_calls': 0, 'native_calls': 0, 'managers': 1})

    def native(*args):
        observed.append(args)
        return native_result

    monkeypatch.setattr(decode_allocation, '_native_allocate', native)
    result = decode_allocation.allocate_slots(manager, request, count, **kwargs)
    if case in ['fits', 'exact_boundary']:
        assert result is empty and not observed
        assert decode_allocation.info()['fast_calls'] == 1
        assert part.req_to_blocks['r'] is blocks and len(blocks) == 2
    else:
        assert result is native_result and len(observed) == 1
        args = observed[0]
        assert args[:3] == (manager, request, count)
        defaults = [0, None, 0, 0, False, 0, False, 0, True, ()]
        names = ['num_new_computed_tokens', 'new_computed_blocks', 'num_lookahead_tokens',
                 'num_external_computed_tokens', 'delay_cache_blocks', 'num_encoder_tokens',
                 'full_sequence_must_fit', 'reserved_blocks', 'has_scheduled_reqs', 'skip_zeroing_group_ids']
        assert args[3:] == tuple(kwargs.get(name, default) for name, default in zip(names, defaults))
        assert decode_allocation.info()['native_calls'] == 1


@pytest.mark.parametrize('case', ['owned', 'shared', 'publication', 'partial_hit',
                                  'multi_block', 'boundary_owned', 'boundary_publication'])
def test_prefix_cache_publication_and_shared_writes_use_native_allocation(monkeypatch, case):
    blocks = [SimpleNamespace(ref_cnt=1), SimpleNamespace(ref_cnt=1)]
    part = SimpleNamespace(block_size=16, req_to_blocks={'r': blocks},
                           num_cached_block={'r': 1}, _partial_hit_reqs={})
    empty, native_result = object(), object()
    manager = SimpleNamespace(enable_caching=True, _throughput_full_attention=part,
                              max_model_len=64, empty_kv_cache_blocks=empty)
    request = SimpleNamespace(request_id='r', status='running', num_tokens=21,
                              num_computed_tokens=20, num_prompt_tokens=8)
    count = 1
    if case == 'shared': blocks[1].ref_cnt = 2
    if case == 'publication': part.num_cached_block['r'] = 0
    if case == 'partial_hit': part._partial_hit_reqs['r'] = True
    if case in ['multi_block', 'boundary_owned', 'boundary_publication']:
        request.num_computed_tokens = 31
        request.num_tokens = 33
        part.num_cached_block['r'] = 2
    if case == 'multi_block': count = 2
    if case == 'boundary_publication': part.num_cached_block['r'] = 1
    observed = []
    monkeypatch.setattr(decode_allocation, '_running', 'running')
    monkeypatch.setattr(decode_allocation, '_enabled', True)
    monkeypatch.setattr(decode_allocation, '_counts', {'fast_calls': 0, 'native_calls': 0, 'managers': 1})
    monkeypatch.setattr(decode_allocation, '_native_allocate', lambda *args: (observed.append(args), native_result)[1])
    result = decode_allocation.allocate_slots(manager, request, count)
    if case in ['owned', 'boundary_owned']:
        assert result is empty and not observed
    else:
        assert result is native_result and len(observed) == 1
    assert part.req_to_blocks['r'] is blocks
