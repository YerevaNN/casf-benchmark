"""Qualification-only observation of native asynchronous preemption output."""
import json
import os

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from final_only_scheduler_recovery import FinalOnlyAsyncScheduler


class StaleOutputProbe:
    def _update_request_with_output(self, request, new_token_ids, is_stale=False):
        if is_stale and not getattr(self, '_reported_preemption_output', False):
            self._reported_preemption_output = True
            print(json.dumps({'preemption_probe_stale_output_seen': True,
                              'scheduler': type(self).__name__, 'pid': os.getpid()}), flush=True)
        return super()._update_request_with_output(request, new_token_ids, is_stale=is_stale)


class NativeProbeScheduler(StaleOutputProbe, AsyncScheduler):
    pass


class FixedProbeScheduler(StaleOutputProbe, FinalOnlyAsyncScheduler):
    pass
