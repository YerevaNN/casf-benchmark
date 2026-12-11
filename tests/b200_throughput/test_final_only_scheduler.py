import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import pytest


class Prefill:
    def finalize(self, cached): self.cached = cached


class Request:
    def __init__(self):
        self.request_id, self.output_token_ids, self.events = 'r', [], ['queued']
        self.prefill_stats, self.counter, self.resumable, self.mm_features = Prefill(), 0, False, []
        self.sampling_params = NS(n=1, output_kind=2, detokenize=False, logprobs=None,
                                  prompt_logprobs=None, stop=[], structured_outputs=None)
    def take_events(self):
        value, self.events = self.events, []
        return value or None
    def take_prefill_stats(self):
        value, self.prefill_stats = self.prefill_stats, None
        return value


class Native:
    def __init__(self):
        self.log_stats, self.num_spec_tokens, self.has_mamba_layers, self.return_sampling_mask = False, 0, False, False
        self.connector = self.ec_connector = self.aux_output_connector = None
        self.scheduler_config = NS(async_scheduling=True)
        self.kv_cache_manager = NS(cached=0)
        self.kv_cache_manager.estimate_cached_tokens = lambda req: self.kv_cache_manager.cached
    def add_request(self, request): self.accepted = request
    def _update_request_with_output(self, request, ids, is_stale=False):
        request.output_token_ids.extend(ids)
        if not is_stale:
            request.counter += len(ids)
        return ids, len(request.output_token_ids) >= 3
    def update_from_output(self, request, ids, is_stale=False):
        tokens, stopped = self._update_request_with_output(request, ids, is_stale=is_stale)
        self.kv_cache_manager.cached = 24  # Native publishes cache blocks after the helper.
        if not tokens and not stopped: return {}
        stats = request.take_prefill_stats()
        if stats is not None: stats.finalize(self.kv_cache_manager.cached)
        return {0: NS(outputs=[NS(request_id='r', new_token_ids=tokens,
            finish_reason=0 if stopped else None, prefill_stats=stats, events=request.take_events())],
            finished_requests={'r'} if stopped else None)}


def load(monkeypatch):
    monkeypatch.setitem(sys.modules, 'vllm.sampling_params', NS(RequestOutputKind=NS(FINAL_ONLY=2)))
    monkeypatch.setitem(sys.modules, 'vllm.v1.core.sched', NS(async_scheduler=NS(AsyncScheduler=Native, __file__=__file__),
                                                           scheduler=NS(__file__=__file__)))
    monkeypatch.setitem(sys.modules, 'vllm.v1', NS(request=NS(__file__=__file__)))
    p = Path(__file__).resolve().parents[2] / 'scripts/b200_throughput/final_only_scheduler.py'
    spec = importlib.util.spec_from_file_location('final_scheduler_test', p)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def test_completed_payload_preserves_native_history_counters_and_first_token_metadata(monkeypatch):
    module = load(monkeypatch)
    monkeypatch.setattr(module, 'verify_source', lambda: None)
    native, fast = Native(), module.FinalOnlyAsyncScheduler()
    a, b = Request(), Request()
    delivered, expected, expected_events = [], [], []
    for token in [11, 12, 13]:
        a.events.append(str(token)); b.events.append(str(token))
        reference = native.update_from_output(a, [token])[0].outputs[0]
        expected.extend(reference.new_token_ids); expected_events.extend(reference.events or [])
        result = fast.update_from_output(b, [token])
        assert a.output_token_ids == b.output_token_ids and a.counter == b.counter
        if token != 13: assert result == {}
        else:
            final = result[0].outputs[0]
            delivered.extend(final.new_token_ids)
            assert final.finish_reason == 0  # Zero-valued STOP must count as finished.
            assert final.prefill_stats.cached == 24
            assert final.events == expected_events
    assert delivered == expected == [11, 12, 13]
    assert not fast._deferred_prefill and not fast._deferred_events and not fast._prefill_to_collect


@pytest.mark.parametrize('field,value', [('logprobs', 1), ('detokenize', True), ('stop', ['x']),
                                        ('structured_outputs', object()), ('output_kind', 1)])
def test_unsupported_request_features_are_rejected_before_admission(monkeypatch, field, value):
    module = load(monkeypatch); monkeypatch.setattr(module, 'verify_source', lambda: None)
    fast = module.FinalOnlyAsyncScheduler(); req = Request()
    setattr(req.sampling_params, field, value)
    with pytest.raises(ValueError, match='cannot defer'): fast.add_request(req)


def test_changed_native_scheduler_source_is_rejected(monkeypatch):
    module = load(monkeypatch)
    with pytest.raises(RuntimeError, match='Native scheduler changed'): module.FinalOnlyAsyncScheduler()


def test_abort_control_packet_clears_deferred_metadata(monkeypatch):
    module = load(monkeypatch); monkeypatch.setattr(module, 'verify_source', lambda: None)
    fast = module.FinalOnlyAsyncScheduler()
    fast._deferred_prefill['r'] = Prefill(); fast._deferred_events['r'] = ['queued']
    control = {0: NS(outputs=[], finished_requests={'r'})}
    monkeypatch.setattr(Native, 'update_from_output', lambda *a, **kw: control)
    assert fast.update_from_output(None) is control
    assert not fast._deferred_events and not fast._deferred_prefill


@pytest.mark.parametrize('stale_step', [1, 2])
def test_preempted_inflight_output_preserves_native_tokens_and_reset_counters(monkeypatch, stale_step):
    module = load(monkeypatch)
    monkeypatch.setattr(module, 'verify_source', lambda: None)
    native, fast = Native(), module.FinalOnlyAsyncScheduler()
    reference_request, request = Request(), Request()
    expected = []
    for step, token in enumerate([11, 12, 13]):
        stale = step == stale_step
        reference = native.update_from_output(reference_request, [token], is_stale=stale)[0].outputs[0]
        expected.extend(reference.new_token_ids)
        actual = fast.update_from_output(request, [token], is_stale=stale)
        assert request.output_token_ids == reference_request.output_token_ids
        assert request.counter == reference_request.counter
        if step < 2:
            assert actual == {}
        else:
            output = actual[0].outputs[0]
            assert output.new_token_ids == expected == [11, 12, 13]
            assert output.finish_reason == 0
    assert request.counter == 2  # Stale tokens append to history, not reset counters.
    assert not fast._deferred_events and not fast._deferred_prefill and not fast._prefill_to_collect
