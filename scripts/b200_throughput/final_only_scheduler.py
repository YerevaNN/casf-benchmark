"""Keep native async request updates; send token-only completions once to the frontend."""
import hashlib
import json
from pathlib import Path

from vllm.sampling_params import RequestOutputKind
from vllm.v1.core.sched import async_scheduler, scheduler
from vllm.v1 import request as request_module

PINNED_SOURCES = {
    'scheduler': '8f5bd5d0a4ee344d23466fdb842716042673f6c9a081d5c80bae565a9d514b41',
    'async_scheduler': 'b797541a3f4eada0d3efaa5c143901f2e579c9d32a57fba22cefd6ee9a5733ee',
    'request': '8f98093de8e61138a444ab3dfdb1a1cc77bced2d11363cf144a054fdae89c204',
}


def verify_source():
    for name, module in [('scheduler', scheduler), ('async_scheduler', async_scheduler), ('request', request_module)]:
        if hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() != PINNED_SOURCES[name]:
            raise RuntimeError('Native scheduler changed; re-review final-only token delivery')


class FinalOnlyAsyncScheduler(async_scheduler.AsyncScheduler):
    def __init__(self, *args, **kwargs):
        verify_source()
        super().__init__(*args, **kwargs)
        if (self.log_stats or self.num_spec_tokens or self.has_mamba_layers or self.return_sampling_mask
                or self.connector is not None or self.ec_connector is not None
                or self.aux_output_connector is not None or not self.scheduler_config.async_scheduling):
            raise ValueError('Final-only delivery requires the pilot async token-only configuration')
        self._deferred_prefill = {}
        self._deferred_events = {}
        self._prefill_to_collect = {}
        print(json.dumps({'throughput_scheduler': type(self).__module__ + '.' + type(self).__qualname__,
                          'native_sources_sha256': PINNED_SOURCES, 'delivery': 'completed_token_sequence'}), flush=True)

    def add_request(self, request):
        params = request.sampling_params
        if (request.resumable or request.mm_features or params is None or params.n != 1
                or params.output_kind != RequestOutputKind.FINAL_ONLY or params.detokenize
                or params.logprobs is not None or params.prompt_logprobs is not None
                or params.stop or params.structured_outputs is not None):
            raise ValueError('Final-only delivery cannot defer streaming, text stops, logprobs or structured outputs')
        return super().add_request(request)

    def _update_request_with_output(self, request, new_token_ids, is_stale=False):
        # KV-cache preemption can leave valid in-flight tokens even for a
        # non-resumable request. Native stale handling appends those tokens but
        # does not mutate the reset scheduling counters; do not discard them.
        tokens, stopped = super()._update_request_with_output(request, new_token_ids, is_stale=is_stale)
        if stopped:
            # The native helper has already appended and trimmed at stop/length.
            # Its request history is the exact sequence the frontend would accumulate.
            return list(request.output_token_ids), True
        if tokens:
            if request.prefill_stats is not None:
                self._prefill_to_collect[request.request_id] = request
            if events := request.take_events():
                self._deferred_events.setdefault(request.request_id, []).extend(events)
        # Native counters, block hashes, stops, scheduling and GPU inputs remain
        # updated. An empty delivery suppresses EngineCoreOutput construction.
        return [], False

    def update_from_output(self, *args, **kwargs):
        outputs = super().update_from_output(*args, **kwargs)
        # Native update_from_output publishes cache blocks after its token-update
        # helper. Finalize first-token metadata after those updates, then retain
        # it until completion; later decode steps must not count as prefill.
        for request_id, request in self._prefill_to_collect.items():
            prefill = request.take_prefill_stats()
            if prefill is not None:
                prefill.finalize(self.kv_cache_manager.estimate_cached_tokens(request))
                self._deferred_prefill[request_id] = prefill
        self._prefill_to_collect.clear()
        for packet in outputs.values():
            for output in packet.outputs:
                if output.finish_reason is None:
                    raise RuntimeError('Unexpected intermediate output from the final-only scheduler')
                prefill = self._deferred_prefill.pop(output.request_id, None)
                if output.prefill_stats is None:
                    output.prefill_stats = prefill
                events = self._deferred_events.pop(output.request_id, [])
                if events:
                    output.events = events + (output.events or [])
            for request_id in packet.finished_requests or ():
                self._deferred_prefill.pop(request_id, None)
                self._deferred_events.pop(request_id, None)
        return outputs
