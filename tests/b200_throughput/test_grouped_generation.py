import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


def model_module(monkeypatch):
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace())
    path = Path(__file__).resolve().parents[2] / 'scripts/b200_throughput/models.py'
    spec = importlib.util.spec_from_file_location('grouped_models', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('skip_clone', [False, True])
def test_grouped_generation_preserves_ligand_attempt_seeds_and_output_order(monkeypatch, skip_clone):
    from core import attempt_seed
    module = model_module(monkeypatch)
    engine = module.VLLM.__new__(module.VLLM)
    engine.config = {'seed_base': 123, 'temperature': 1., 'top_p': 1., 'top_k': 50,
        'suppress_tokens': [151929], 'max_new_tokens': 1000, 'max_model_len': 2048,
        'sampling_params_skip_clone': skip_clone}
    engine.tokenizer = SimpleNamespace(encode=lambda text, **kw: [len(text)])
    engine.params = lambda **kw: SimpleNamespace(**kw)
    observed = {}

    def generate(requests, params, use_tqdm):
        observed.update(requests=requests, params=params)
        return [SimpleNamespace(outputs=[SimpleNamespace(token_ids=[i], stop_reason=151672)])
                for i in range(len(requests))]

    engine.model = SimpleNamespace(generate=generate, llm_engine=SimpleNamespace(has_unfinished_requests=lambda: False))
    tops = [SimpleNamespace(row={'topology_id': name, 'generator_prompt_smiles': smiles})
            for name, smiles in [('first', 'C'), ('second', 'CC')]]
    result = engine.generate_many(tops, 3, 2)
    assert result == [[[0, 151672], [1, 151672]], [[2, 151672], [3, 151672]]]
    assert [p.seed for p in observed['params']] == [attempt_seed(123, name, i)
        for name in ['first', 'second'] for i in [3, 4]]
    assert all(p._bad_words_token_ids == [[151929]] and p.max_tokens == 1000 for p in observed['params'])
    assert all(p.skip_clone == skip_clone for p in observed['params'])
    assert len({id(p.stop_token_ids) for p in observed['params']}) == 4
    assert len({id(p._bad_words_token_ids[0]) for p in observed['params']}) == 4
    assert observed['requests'][0] == observed['requests'][1]
    assert observed['requests'][1] != observed['requests'][2]
    assert engine.generate(tops[0], 3, 2) == result[0]


def test_grouped_generation_rejects_context_truncation_before_model_call(monkeypatch):
    module = model_module(monkeypatch)
    engine = module.VLLM.__new__(module.VLLM)
    engine.config = {'max_new_tokens': 1000, 'max_model_len': 1024}
    engine.tokenizer = SimpleNamespace(encode=lambda *a, **kw: list(range(25)))
    top = SimpleNamespace(row={'generator_prompt_smiles': 'C'})
    with pytest.raises(ValueError, match='context limit'):
        engine.generate_many([top], 0, 1000)


@pytest.mark.parametrize('fault', [None, 'missing', 'source', 'not_installed', 'unused', 'no_native', 'two_managers', 'disabled'])
def test_fast_allocation_requires_matching_native_sources_and_actual_coverage(monkeypatch, fault):
    from decode_allocation import PINNED_SOURCES
    module = model_module(monkeypatch)
    engine = module.VLLM.__new__(module.VLLM)
    state = {'installed': True, 'enabled': fault != 'disabled', 'native_sources_sha256': PINNED_SOURCES,
             'managers': 1, 'fast_calls': 100, 'native_calls': 3}
    if fault == 'source': state['native_sources_sha256'] = {}
    if fault == 'not_installed': state['installed'] = False
    if fault == 'unused': state['fast_calls'] = 0
    if fault == 'no_native': state['native_calls'] = 0
    if fault == 'two_managers': state['managers'] = 2
    engine.model = SimpleNamespace(collective_rpc=lambda name: [] if fault == 'missing' else [state])
    if fault:
        with pytest.raises(RuntimeError, match='allocation coverage'):
            engine.allocation_info(require_exercised=True)
    else:
        assert engine.allocation_info(require_exercised=True) == state
        state.update(managers=0, fast_calls=0, native_calls=0)
        assert engine.allocation_info() == state


@pytest.mark.parametrize('fault', [None, 'unfinished', 'wrong_mode'])
def test_allocation_mode_changes_only_at_drained_request_boundaries(monkeypatch, fault):
    module = model_module(monkeypatch)
    engine = module.VLLM.__new__(module.VLLM)
    calls = []
    def rpc(method, args):
        calls.append((method, args))
        return [{'enabled': not args[0] if fault == 'wrong_mode' else args[0]}]
    engine.model = SimpleNamespace(collective_rpc=rpc,
        llm_engine=SimpleNamespace(has_unfinished_requests=lambda: fault == 'unfinished'))
    if fault:
        with pytest.raises(RuntimeError): engine.set_allocation_enabled(False)
    else:
        engine.set_allocation_enabled(False)
    assert bool(calls) == (fault != 'unfinished')


@pytest.mark.parametrize('fault', [None, 'duplicate_queue', 'missing_state', 'duplicate_external',
                                  'missing_result', 'duplicate_result'])
def test_paused_admission_restores_request_order_and_rejects_missing_outputs(monkeypatch, fault):
    module = model_module(monkeypatch)
    engine = module.VLLM.__new__(module.VLLM)
    engine.config = {'seed_base': 123, 'temperature': 1., 'top_p': 1., 'top_k': 50,
        'suppress_tokens': [151929], 'max_new_tokens': 1000, 'max_model_len': 2048,
        'pause_request_admission': True}
    engine.tokenizer = SimpleNamespace(encode=lambda *a, **kw: [1])
    engine.params = lambda **kw: SimpleNamespace(**kw)
    calls = []

    def sleep(**kw):
        assert kw == {'level': 0, 'mode': 'keep'}
        calls.append('pause')

    def enqueue(requests, params, use_tqdm):
        assert calls == ['pause'] and len(requests) == len(params) == 4
        calls.append('enqueue')
        return [f'r{i}-abcd1234' for i in [3, 2, 1, 0]] if fault != 'duplicate_queue' else ['r0-abcd1234'] * 4

    def wake_up(**kw):
        assert kw == {'tags': ['scheduling']} and calls == ['pause', 'enqueue']
        calls.append('resume')
        return True

    def wait_for_completion(use_tqdm):
        assert calls == ['pause', 'enqueue', 'resume']
        calls.append('drain')
        results = [SimpleNamespace(request_id=str(i), outputs=[SimpleNamespace(
            token_ids=[i], stop_reason=151672)]) for i in range(4)]
        if fault == 'missing_result':
            results.pop()
        if fault == 'duplicate_result':
            results[-1] = results[0]
        return results

    states = {f'r{i}-abcd1234': SimpleNamespace(external_req_id=str(i)) for i in range(4)}
    if fault == 'missing_state': del states['r2-abcd1234']
    if fault == 'duplicate_external': states['r2-abcd1234'].external_req_id = '0'
    engine.model = SimpleNamespace(sleep=sleep, enqueue=enqueue, wake_up=wake_up,
        wait_for_completion=wait_for_completion,
        llm_engine=SimpleNamespace(has_unfinished_requests=lambda: False,
            output_processor=SimpleNamespace(request_states=states)))
    tops = [SimpleNamespace(row={'topology_id': x, 'generator_prompt_smiles': 'C'})
            for x in ['first', 'second']]
    if fault:
        with pytest.raises(RuntimeError, match='state is missing' if fault == 'missing_state' else 'identities'):
            engine.generate_many(tops, 0, 2)
        if fault in ['duplicate_queue', 'missing_state', 'duplicate_external']:
            assert calls == ['pause', 'enqueue']
    else:
        assert engine.generate_many(tops, 0, 2) == [
            [[3, 151672], [2, 151672]], [[1, 151672], [0, 151672]]]
        assert calls == ['pause', 'enqueue', 'resume', 'drain']


@pytest.mark.parametrize('fault', [None, 'wrong_gpu', 'tf32_off', 'missing_worker'])
@pytest.mark.parametrize('prefix_caching', [True, False])
@pytest.mark.parametrize('environment_cache', [False, True])
def test_separate_engine_must_report_assigned_gpu_and_required_precision(monkeypatch, fault, prefix_caching, environment_cache):
    module = model_module(monkeypatch)
    dtype = 'torch.float32'
    module.torch = SimpleNamespace(set_float32_matmul_precision=lambda *a: None,
        get_float32_matmul_precision=lambda: 'high', get_default_dtype=lambda: dtype,
        float32=dtype, backends=SimpleNamespace(cuda=SimpleNamespace(
            matmul=SimpleNamespace(allow_tf32=True)), cudnn=SimpleNamespace()),
        cuda=SimpleNamespace(get_device_properties=lambda i: SimpleNamespace(uuid='GPU-owned'),
                             device_count=lambda: 1))
    observed = {}

    metadata_contexts = []
    from contextlib import contextmanager
    import package_distribution_cache
    @contextmanager
    def metadata_context(config):
        metadata_contexts.append(config['cache_package_distributions'])
        config['package_distribution_cache_hits'] = int(config['cache_package_distributions'])
        yield
    monkeypatch.setattr(package_distribution_cache, 'during_tokenizer_import', metadata_context)

    def collective_rpc(method):
        assert method == 'throughput_precision_state'
        state = module.ThroughputWorkerExtension().throughput_precision_state()
        if fault == 'wrong_gpu': state['gpu_uuid'] = 'GPU-other'
        if fault == 'tf32_off': state['tf32_enabled'] = False
        return [] if fault == 'missing_worker' else [state]

    def llm(**kwargs):
        observed.update(kwargs)
        return SimpleNamespace(collective_rpc=collective_rpc)

    cache_calls = []
    def enable_cache():
        assert observed, 'Cache only after the engine is initialized'
        assert module.os.environ['VLLM_FLOAT32_MATMUL_PRECISION'] == 'high'
        cache_calls.append(True)
    envs = SimpleNamespace(enable_envs_cache=enable_cache,
                           _is_envs_cache_enabled=lambda: bool(cache_calls))
    monkeypatch.setitem(sys.modules, 'vllm', SimpleNamespace(LLM=llm, SamplingParams=object, envs=envs))
    monkeypatch.setenv('VLLM_ENABLE_V1_MULTIPROCESSING', 'previous')
    monkeypatch.setenv('VLLM_FLOAT32_MATMUL_PRECISION', 'previous')
    config = {'vllm_multiprocessing': True, 'async_scheduling': False,
        'enable_prefix_caching': prefix_caching, 'max_num_batched_tokens': 4096,
        'precision': {'float32_matmul_precision': 'high'}, 'model_path': 'frozen-model',
        'active_sequences': 4096, 'max_model_len': 2048, 'gpu_memory_utilization': .7,
        'cache_vllm_environment': environment_cache,
        'cache_vllm_import_metadata': environment_cache}
    if fault:
        with pytest.raises(RuntimeError, match='GPU or FP32/TF32'):
            module.VLLM(config, None)
    else:
        engine = module.VLLM(config, None)
        assert engine.engine_precision[0]['gpu_uuid'] == 'GPU-owned'
        assert engine.environment_cache_enabled is environment_cache
        assert engine.vllm_metadata_cache_hits == {'import': int(environment_cache), 'initialization': int(environment_cache)}
    assert metadata_contexts == [environment_cache, environment_cache]
    assert len(cache_calls) == int(environment_cache and fault is None)
    assert observed['async_scheduling'] is False
    assert observed['enable_prefix_caching'] is prefix_caching
    assert observed['max_num_batched_tokens'] == 4096
    assert observed['worker_extension_cls'] == 'models.ThroughputWorkerExtension'


@pytest.mark.parametrize('fault', [None, 'initialized_cuda', 'import_initializes_cuda',
                                  'child_spawned', 'missing_monitor', 'nvml_mismatch', 'wrong_sampler'])
def test_fork_rejects_unsafe_parent_or_unverified_child(monkeypatch, fault):
    module = model_module(monkeypatch)
    initialized = [fault == 'initialized_cuda']
    owned = 'd2f3002e-15ce-7958-2502-c098f51d32be'
    other = 'b7b17fd3-ccea-a778-e3a0-9454cb18bf4f'
    dtype = 'torch.float32'
    module.torch = SimpleNamespace(set_float32_matmul_precision=lambda *a: None,
        get_float32_matmul_precision=lambda: 'high', get_default_dtype=lambda: dtype,
        float32=dtype, backends=SimpleNamespace(cuda=SimpleNamespace(
            matmul=SimpleNamespace(allow_tf32=True)), cudnn=SimpleNamespace()),
        cuda=SimpleNamespace(is_initialized=lambda: initialized[0],
            get_device_properties=lambda i: SimpleNamespace(uuid=owned), device_count=lambda: 1))
    observed = {}

    def rpc(method):
        if method == 'throughput_runtime_state':
            return [{'start_method': 'spawn' if fault == 'child_spawned' else 'fork',
                     'memory_monitor_active': fault != 'missing_monitor'}]
        if method == 'throughput_sampler_info':
            return [{'native_source_sha256': 'changed' if fault == 'wrong_sampler' else 'pinned',
                     'kernel': 'masked_gumbel.masked_gumbel_kernel'}]
        assert method == 'throughput_precision_state'
        return [module.engine_precision_state()]

    def llm(**kwargs):
        observed.update(kwargs)
        return SimpleNamespace(collective_rpc=rpc)

    class FakeVllm:
        def __getattr__(self, name):
            if fault == 'import_initializes_cuda': initialized[0] = True
            return llm if name == 'LLM' else object

    monkeypatch.setitem(sys.modules, 'vllm', FakeVllm())
    monkeypatch.setitem(sys.modules, 'masked_gumbel', SimpleNamespace(PINNED_SOURCE_SHA256='pinned'))
    config = {'vllm_multiprocessing': True, 'vllm_multiprocessing_method': 'fork',
        'defer_cuda_init': True, 'disable_engine_log_stats': True,
        'skip_empty_gumbel_tiles': True,
        'preflight_gpu_uuid': 'GPU-' + (other if fault == 'nvml_mismatch' else owned),
        'precision': {'float32_matmul_precision': 'high'}, 'model_path': 'frozen-model',
        'active_sequences': 2048, 'max_model_len': 2048, 'gpu_memory_utilization': .7}
    if fault:
        with pytest.raises(RuntimeError): module.VLLM(config, None)
        if fault in ['initialized_cuda', 'import_initializes_cuda']: assert not observed
    else:
        engine = module.VLLM(config, None)
        assert engine.engine_runtime == [{'start_method': 'fork', 'memory_monitor_active': True}]
        assert engine.engine_sampler[0]['native_source_sha256'] == 'pinned'
        assert observed['disable_log_stats'] is True
        assert module.os.environ['VLLM_WORKER_MULTIPROC_METHOD'] == 'fork'
        assert module.os.environ['THROUGHPUT_MONITOR_ENGINE_MEMORY'] == '1'
