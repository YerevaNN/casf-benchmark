"""Batch ordinary continuing-token updates; leave lifecycle work to native vLLM."""
from copy import copy

from execution_overhead import fixed_policy

_enabled = False
_counts = {'fast_steps': 0, 'fast_requests': 0, 'fallback_requests': 0}


def certify(request):
    # FinalOnlyAsyncScheduler already rejects streaming, text stops, logprobs,
    # structured output and multimodal requests. These additional properties
    # cannot change during a non-resumable request's lifetime.
    request._throughput_batch_eligible = bool(
        fixed_policy(request) and request._block_hasher is None
        and request.lora_request is None and request.prompt_embeds is None
        and request.spec_decode_metrics is None)


def configure(enabled):
    global _enabled
    if type(enabled) is not bool:
        raise ValueError('Batch request updates require an explicit boolean')
    _enabled = enabled
    return info()


def info():
    return {'enabled': _enabled, **_counts}


def continuing_updates(scheduler, scheduled, output, running_status):
    if (not _enabled or scheduled.scheduled_spec_decode_tokens
            or output.logprobs is not None or output.prompt_logprobs_dict
            or output.prompt_token_id_logprobs_dict or output.pooler_output is not None
            or output.kv_connector_output is not None or output.ec_connector_output is not None
            or output.num_nans_in_logits
            or len(output.req_ids) != len(output.sampled_token_ids)):
        return scheduled
    indices = {rid: i for i, rid in enumerate(output.req_ids)}
    requests = scheduler.requests
    remaining = {}
    fast = 0
    for rid, count in scheduled.num_scheduled_tokens.items():
        request = requests.get(rid)
        if (count != 1 or request is None
                or not getattr(request, '_throughput_batch_eligible', False)
                or request.status != running_status or request.num_stale_output_tokens
                or request.num_in_flight_tokens < 1 or request.prefill_stats is not None
                or request.events or len(request._output_token_ids) + 1 >= request.max_tokens
                or len(request._all_token_ids) + 1 >= scheduler.max_model_len):
            remaining[rid] = count
            continue
        row = output.sampled_token_ids[indices[rid]]
        if len(row) != 1 or row[0] == 151672:
            remaining[rid] = count
            continue
        # No stop, metadata, hashing or cache publication can occur here. Keep
        # the exact native buffers; the async model runner consumes these states.
        request.num_in_flight_tokens -= 1
        request._output_token_ids.append(row[0])
        request._all_token_ids.append(row[0])
        if request.num_output_placeholders > 0:
            request.num_output_placeholders -= 1
        fast += 1
    _counts['fallback_requests'] += len(remaining)
    if not fast:
        return scheduled
    _counts['fast_steps'] += 1
    _counts['fast_requests'] += fast
    # The caller retains the original scheduling result for async execution.
    # Native update_from_output still handles all other requests and its entire
    # step epilogue (errors, frees, events, finished IDs and client packets).
    reduced = copy(scheduled)
    reduced.num_scheduled_tokens = remaining
    reduced.total_num_scheduled_tokens = sum(remaining.values())
    return reduced
