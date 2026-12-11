"""Optional, process-local CPU scheduling experiment for the fixed pilot policy."""
import gc
import hashlib
from pathlib import Path
import time

PINNED_STOP_SHA256 = 'b6583424b6da15000545cd926ec887ee591bae8a56e6734b8ddf8f9e8f90cc4b'
PINNED_REQUEST_SHA256 = '8f98093de8e61138a444ab3dfdb1a1cc77bced2d11363cf144a054fdae89c204'
_native_stop = None
_native_add = None
_status = None
_enabled = False
_gc_original = None
_counts = {'fast_stop_calls': 0, 'fallback_stop_calls': 0,
           'group_collections': 0, 'group_collection_seconds': 0.}


def fixed_policy(request):
    p = request.sampling_params
    return (not request.pooling_params and p is not None
            and p.eos_token_id is None and p.stop_token_ids == [151672]
            and p.min_tokens == 0 and p.repetition_detection is None)


def check_stop(request, max_model_len):
    if not getattr(request, '_throughput_fixed_stop', False):
        _counts['fallback_stop_calls'] += 1
        return _native_stop(request, max_model_len)
    _counts['fast_stop_calls'] += 1
    output = request._output_token_ids
    if output[-1] == 151672:
        request.status = _status.FINISHED_STOPPED
        request.stop_reason = 151672
        return True
    if len(request._all_token_ids) >= max_model_len or len(output) >= request.max_tokens:
        request.status = _status.FINISHED_LENGTH_CAPPED
        return True
    return False


def add_request(self, request):
    request._throughput_fixed_stop = fixed_policy(request)
    return _native_add(self, request)


def configure(enabled):
    global _native_stop, _native_add, _status, _enabled, _gc_original
    if type(enabled) is not bool:
        raise ValueError('Execution mode requires an explicit boolean')
    from vllm.v1.core.sched import scheduler, utils
    from vllm.v1 import request
    from final_only_scheduler import FinalOnlyAsyncScheduler
    if _native_stop is None:
        for module, digest in [(utils, PINNED_STOP_SHA256),
                               (request, PINNED_REQUEST_SHA256)]:
            if hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() != digest:
                raise RuntimeError('Native stop/request implementation changed')
        if scheduler.check_stop is not utils.check_stop:
            raise RuntimeError('Stop function was already replaced')
        _native_stop = scheduler.check_stop
        _native_add = FinalOnlyAsyncScheduler.add_request
        _status = request.RequestStatus
        _gc_original = gc.isenabled()
    if enabled:
        gc.collect()
        gc.disable()
    elif _gc_original:
        gc.enable()
    else:
        gc.disable()
    scheduler.check_stop = check_stop if enabled else _native_stop
    FinalOnlyAsyncScheduler.add_request = add_request if enabled else _native_add
    _enabled = enabled
    return info()


def after_group():
    if _enabled:
        began = time.perf_counter()
        gc.collect()
        _counts['group_collections'] += 1
        _counts['group_collection_seconds'] += time.perf_counter() - began
    return info()


def info():
    return {'enabled': _enabled, 'automatic_gc_enabled': gc.isenabled(),
            'native_stop_sha256': PINNED_STOP_SHA256, **_counts}
