from copy import deepcopy
from types import SimpleNamespace as NS

import pytest

import batch_request_updates as batch


def request():
    r = NS(sampling_params=NS(eos_token_id=None, stop_token_ids=[151672],
        min_tokens=0, repetition_detection=None), pooling_params=None,
        _block_hasher=None, lora_request=None, prompt_embeds=None, spec_decode_metrics=None,
        status='running', num_stale_output_tokens=0, num_in_flight_tokens=2,
        num_output_placeholders=2, prefill_stats=None, events=[],
        _output_token_ids=[5], _all_token_ids=[1, 2, 5], max_tokens=1000)
    batch.certify(r)
    return r


def output():
    return NS(req_ids=['b', 'a'], sampled_token_ids=[[7], [6]], logprobs=None,
        prompt_logprobs_dict={}, prompt_token_id_logprobs_dict={}, pooler_output=None,
        kv_connector_output=None, ec_connector_output=None, num_nans_in_logits=None)


@pytest.fixture(autouse=True)
def reset(monkeypatch):
    monkeypatch.setattr(batch, '_enabled', True)
    monkeypatch.setattr(batch, '_counts', dict(fast_steps=0, fast_requests=0, fallback_requests=0))


def test_batch_respects_runner_order_and_keeps_original_scheduling_result():
    a, b = request(), request()
    scheduler = NS(requests={'a': a, 'b': b}, max_model_len=2048)
    scheduled = NS(num_scheduled_tokens={'a': 1, 'b': 1}, total_num_scheduled_tokens=2,
                   scheduled_spec_decode_tokens={})
    reduced = batch.continuing_updates(scheduler, scheduled, output(), 'running')
    assert reduced.num_scheduled_tokens == {} and reduced.total_num_scheduled_tokens == 0
    assert scheduled.num_scheduled_tokens == {'a': 1, 'b': 1}
    assert a._output_token_ids == [5, 6] and b._output_token_ids == [5, 7]
    assert a._all_token_ids == [1, 2, 5, 6]
    assert a.num_in_flight_tokens == a.num_output_placeholders == 1


@pytest.mark.parametrize('change', [dict(num_stale_output_tokens=1), dict(status='finished'),
    dict(prefill_stats=object()), dict(events=['scheduled']), dict(num_in_flight_tokens=0),
    dict(max_tokens=2), dict(_all_token_ids=[0] * 2047), dict(_throughput_batch_eligible=False)])
def test_exceptional_requests_are_untouched_and_retained_for_native(change):
    a, b = request(), request()
    a.__dict__.update(change)
    before = deepcopy(a.__dict__)
    scheduler = NS(requests={'a': a, 'b': b}, max_model_len=2048)
    scheduled = NS(num_scheduled_tokens={'a': 1, 'b': 1}, total_num_scheduled_tokens=2,
                   scheduled_spec_decode_tokens={})
    reduced = batch.continuing_updates(scheduler, scheduled, output(), 'running')
    assert reduced.num_scheduled_tokens == {'a': 1}
    assert a._output_token_ids == before['_output_token_ids']
    assert a.num_in_flight_tokens == before['num_in_flight_tokens']
    assert a.num_output_placeholders == before['num_output_placeholders']
    assert b._output_token_ids == [5, 7]


@pytest.mark.parametrize('tokens', [[151672], [], [6, 7]])
def test_stop_empty_and_multitoken_outputs_stay_native(tokens):
    a, b = request(), request()
    runner = output();runner.sampled_token_ids[1] = tokens
    scheduled = NS(num_scheduled_tokens={'a': 1, 'b': 1}, total_num_scheduled_tokens=2,
                   scheduled_spec_decode_tokens={})
    reduced = batch.continuing_updates(NS(requests={'a': a, 'b': b}, max_model_len=2048),
                                       scheduled, runner, 'running')
    assert reduced.num_scheduled_tokens == {'a': 1}
    assert a._output_token_ids == [5]


def test_hashing_and_nonstandard_stopping_are_not_certified():
    r = request();r._block_hasher = object();batch.certify(r)
    assert not r._throughput_batch_eligible
    r = request();r.sampling_params.stop_token_ids = [10];batch.certify(r)
    assert not r._throughput_batch_eligible


def test_disabled_mode_is_an_identity_operation():
    batch.configure(False)
    scheduled = object()
    assert batch.continuing_updates(None, scheduled, None, None) is scheduled


def test_aborted_request_can_be_absent_from_runner_output():
    a = request()
    runner = output();runner.req_ids = ['a'];runner.sampled_token_ids = [[6]]
    scheduled = NS(num_scheduled_tokens={'missing': 1, 'a': 1}, total_num_scheduled_tokens=2,
                   scheduled_spec_decode_tokens={})
    reduced = batch.continuing_updates(NS(requests={'a': a}, max_model_len=2048),
                                       scheduled, runner, 'running')
    assert reduced.num_scheduled_tokens == {'missing': 1}
    assert a._output_token_ids == [5, 6]
