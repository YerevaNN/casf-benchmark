"""Optional fixed-workload batch update experiment, using the V22 scheduler."""
import hashlib
from pathlib import Path

import batch_request_updates as batch
from final_only_scheduler import FinalOnlyAsyncScheduler
from vllm.v1 import request as request_module
from vllm.v1.core import kv_cache_manager
from vllm.v1.core.sched import utils


class BatchRequestAsyncScheduler(FinalOnlyAsyncScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for module, digest in [
            (kv_cache_manager, 'ab6a4345311227a6ba86a19de74a7de7b8ec78a389762b02e2148ccc9e9a99bd'),
            (utils, 'b6583424b6da15000545cd926ec887ee591bae8a56e6734b8ddf8f9e8f90cc4b')]:
            if hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() != digest:
                raise RuntimeError('Native request update dependencies changed')
        if (self.kv_cache_manager.enable_caching or self.enable_kv_cache_events
                or self.defer_block_free or self.perf_metrics is not None
                or self.use_pp or self.num_sampled_tokens_per_step != 1):
            raise ValueError('Batch updates require the V22 single-GPU no-prefix-cache policy')

    def add_request(self, request):
        result = super().add_request(request)
        if type(request) is request_module.Request:
            batch.certify(request)
        return result

    def update_from_output(self, scheduler_output, model_runner_output):
        scheduler_output = batch.continuing_updates(
            self, scheduler_output, model_runner_output, request_module.RequestStatus.RUNNING)
        return super().update_from_output(scheduler_output, model_runner_output)
