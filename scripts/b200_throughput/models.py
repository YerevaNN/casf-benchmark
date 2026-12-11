"""Ordinary HF generation, token-only vLLM, and the exact FP32 decoder."""
from __future__ import annotations

import time
import threading
import os
import multiprocessing

import numpy as np
import torch

from core import attempt_seed, canonical_gpu_uuid


def precision_setup():
    torch.set_float32_matmul_precision('high')
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def engine_precision_state(worker=None):
    return {'tf32_enabled': bool(torch.backends.cuda.matmul.allow_tf32),
            'float32_matmul_precision': torch.get_float32_matmul_precision(),
            'default_dtype': str(torch.get_default_dtype()),
            'gpu_uuid': str(torch.cuda.get_device_properties(0).uuid),
            'cuda_device_count': torch.cuda.device_count()}


class ThroughputWorkerExtension:
    def init_worker_extension(self):
        self.throughput_sampler_identity = None
        if os.environ.get('THROUGHPUT_FAST_DECODE_ALLOCATION') == '1':
            from decode_allocation import install
            install()
        if os.environ.get('THROUGHPUT_SKIP_EMPTY_GUMBEL_TILES') == '1':
            from masked_gumbel import install
            self.throughput_sampler_identity = install()
        if os.environ.get('THROUGHPUT_MONITOR_ENGINE_MEMORY') == '1':
            self.throughput_memory = DeviceMemory(os.environ.get('THROUGHPUT_MEMORY_MONITOR_BACKEND', 'cuda'))
            self.throughput_memory.start()

    def destroy_worker_extension(self):
        if getattr(self, 'throughput_memory', None) is not None:
            self.throughput_memory.stop()
            self.throughput_memory = None

    def throughput_precision_state(self):
        return engine_precision_state()

    def throughput_runtime_state(self):
        return {'start_method': multiprocessing.get_start_method(),
                'memory_monitor_active': getattr(self, 'throughput_memory', None) is not None}

    def throughput_sampler_info(self):
        return self.throughput_sampler_identity

    def throughput_import_cache_state(self):
        import importlib._bootstrap_external as imports
        return {'lstat_cached': os.lstat.__module__ == 'immutable_import_cache',
                'import_path_stat_cached': imports._path_stat.__module__ == 'immutable_import_cache'}

    def throughput_memory_backend(self):
        return self.throughput_memory.backend

    def throughput_allocation_info(self):
        from decode_allocation import info
        return info()

    def throughput_allocation_set_enabled(self, enabled):
        from decode_allocation import set_enabled
        return set_enabled(enabled)

    def throughput_execution_mode(self, enabled):
        from execution_overhead import configure
        return configure(enabled)

    def throughput_group_cleanup(self):
        from execution_overhead import after_group
        return after_group()

    def throughput_execution_state(self):
        from execution_overhead import info
        return info()

    def throughput_batch_update_mode(self, enabled):
        from batch_request_updates import configure
        return configure(enabled)

    def throughput_batch_update_state(self):
        from batch_request_updates import info
        return info()

    def throughput_assert_memory_floor(self, fraction):
        return self.throughput_memory.assert_floor(fraction)

    def throughput_finish_memory(self):
        value = self.throughput_memory.stop()
        self.throughput_memory = None
        return value

    def throughput_profile_start(self):
        import cProfile
        self.throughput_profile = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA])
        self.throughput_profile.start()
        self.throughput_cpu_profile = cProfile.Profile()
        self.throughput_cpu_profile.enable()

    def throughput_profile_stop(self, directory):
        from pathlib import Path
        import pstats
        directory = Path(directory)
        if not str(directory).startswith('/mnt/fs2/casf-chembl34/experiments/'):
            raise ValueError('GPU profile escaped shared project storage')
        self.throughput_cpu_profile.disable()
        self.throughput_profile.stop()
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / 'engine-cumulative.txt').open('w') as stream:
            pstats.Stats(self.throughput_cpu_profile, stream=stream).strip_dirs().sort_stats('cumulative').print_stats(80)
        with (directory / 'engine-self.txt').open('w') as stream:
            pstats.Stats(self.throughput_cpu_profile, stream=stream).strip_dirs().sort_stats('tottime').print_stats(80)
        (directory / 'cuda-kernels.txt').write_text(self.throughput_profile.key_averages().table(
            sort_by='self_cuda_time_total', row_limit=80))
        self.throughput_profile.export_chrome_trace(str(directory / 'cuda-trace.json'))
        self.throughput_profile = None
        self.throughput_cpu_profile = None


class DeviceMemory:
    """Device-wide free memory includes the separate vLLM worker allocation."""
    def __init__(self, backend='cuda'):
        self.backend, self.error, self.close = backend, None, lambda: None
        if backend == 'cuda':
            self.read = lambda: torch.cuda.mem_get_info(0)
        elif backend == 'nvml':
            from vllm.third_party import pynvml
            pynvml.nvmlInit()
            self.close = pynvml.nvmlShutdown
            try:
                uuid = canonical_gpu_uuid(str(torch.cuda.get_device_properties(0).uuid))
                handle = pynvml.nvmlDeviceGetHandleByUUID('GPU-' + uuid)
                if canonical_gpu_uuid(pynvml.nvmlDeviceGetUUID(handle)) != uuid:
                    raise RuntimeError('NVML memory monitor resolved a different GPU')

                def read():
                    info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                    return info.free, info.total
                self.read = read
            except BaseException:
                self.close()
                raise
        else:
            raise ValueError('Unknown device-memory monitor backend: ' + backend)
        self.stop_event = threading.Event()
        try:
            self.minimum_free, self.total = self.read()
        except BaseException:
            self.close()
            raise
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self):
        while not self.stop_event.wait(.02):
            try:
                free, _ = self.read()
                self.minimum_free = min(self.minimum_free, free)
            except Exception as exc:
                self.error = exc
                return

    def start(self):
        self.thread.start()

    def assert_floor(self, fraction):
        if self.error is not None:
            raise RuntimeError('Device-memory monitoring failed') from self.error
        free, _ = self.read()
        self.minimum_free = min(self.minimum_free, free)
        observed = self.minimum_free / self.total
        if observed < fraction:
            raise RuntimeError(f'Device-wide free-VRAM floor failed: minimum {observed:.6f}, required {fraction:.6f}')
        return observed

    def stop(self):
        self.stop_event.set()
        self.thread.join()
        try:
            if self.error is not None:
                raise RuntimeError('Device-memory monitoring failed') from self.error
            free, _ = self.read()
            self.minimum_free = min(self.minimum_free, free)
            return self.minimum_free / self.total
        finally:
            self.close()


class HF:
    def __init__(self, config, tokenizer):
        from transformers import AutoModelForCausalLM, GenerationConfig
        self.config, self.tokenizer = config, tokenizer
        self.model = AutoModelForCausalLM.from_pretrained(config['model_path'], dtype=torch.bfloat16, attn_implementation='sdpa', local_files_only=True).eval().to('cuda:0')
        self.generation_config = GenerationConfig(do_sample=True, temperature=config['temperature'], top_p=config['top_p'], top_k=config['top_k'], suppress_tokens=config['suppress_tokens'], eos_token_id=151672, pad_token_id=tokenizer.pad_token_id, bos_token_id=tokenizer.bos_token_id, max_new_tokens=config['max_new_tokens'], use_cache=True)

    def generate(self, top, begin, count):
        seed = attempt_seed(self.config['seed_base'], top.row['topology_id'], begin)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        prompt = '[SMILES]' + top.row['generator_prompt_smiles'] + '[/SMILES]'
        inputs = self.tokenizer([prompt] * count, return_tensors='pt', padding=True, pad_to_multiple_of=8).to('cuda:0')
        with torch.inference_mode():
            out = self.model.generate(**inputs, generation_config=self.generation_config)
        rows = out[:, inputs.input_ids.shape[1]:].cpu().tolist()
        # Remove only batch padding after the first completed conformer marker.
        return [row[:row.index(151672) + 1] if 151672 in row else row for row in rows]


class VLLM:
    def __init__(self, config, tokenizer):
        # Offline in-process scheduling is deterministic. Set before importing
        # vLLM; its default FP32 precision is highest, so explicitly retain the
        # paper's high/TF32 setting when the engine shares this process.
        os.environ['VLLM_ENABLE_V1_MULTIPROCESSING'] = '1' if config.get('vllm_multiprocessing', False) else '0'
        os.environ['VLLM_FLOAT32_MATMUL_PRECISION'] = config['precision']['float32_matmul_precision']
        method = config.get('vllm_multiprocessing_method')
        if method is not None:
            if (method != 'fork' or not config.get('defer_cuda_init')
                    or not config.get('vllm_multiprocessing') or torch.cuda.is_initialized()):
                raise RuntimeError('Fork requires a separate engine and an uninitialized parent CUDA runtime')
            os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = method
        os.environ['THROUGHPUT_MONITOR_ENGINE_MEMORY'] = '1' if config.get('defer_cuda_init') else '0'
        os.environ['THROUGHPUT_MEMORY_MONITOR_BACKEND'] = config.get('memory_monitor_backend', 'cuda')
        os.environ['THROUGHPUT_SKIP_EMPTY_GUMBEL_TILES'] = '1' if config.get('skip_empty_gumbel_tiles') else '0'
        os.environ['THROUGHPUT_FAST_DECODE_ALLOCATION'] = '1' if config.get('fast_decode_allocation') else '0'
        if config.get('fast_decode_allocation') and not config.get('vllm_multiprocessing'):
            raise ValueError('Fast allocation requires a separately verified engine worker')
        if config.get('skip_empty_gumbel_tiles') and not config.get('vllm_multiprocessing'):
            raise RuntimeError('Empty-tile sampler requires a separately verified engine worker')
        from immutable_import_cache import during_engine_import
        from package_distribution_cache import during_tokenizer_import
        metadata_config = {**config, 'cache_package_distributions': config.get('cache_vllm_import_metadata', False)}
        with during_tokenizer_import(metadata_config), during_engine_import(config):
            from vllm import LLM, SamplingParams
        self.vllm_metadata_cache_hits = {'import': metadata_config.get('package_distribution_cache_hits', 0)}
        self.import_stat_cache = config.get('immutable_import_stat_cache')
        if config.get('cache_immutable_import_stats') and not self.import_stat_cache['hits']:
            raise RuntimeError('Immutable-environment import cache was not exercised')
        if method == 'fork' and torch.cuda.is_initialized():
            raise RuntimeError('vLLM import initialized CUDA before fork')
        self.config, self.tokenizer, self.params = config, tokenizer, SamplingParams
        options = {key: config[key] for key in ['max_num_batched_tokens', 'compilation_config',
                   'cudagraph_capture_sizes', 'max_cudagraph_capture_size', 'async_scheduling',
                   'scheduler_cls'] if key in config}
        if config.get('backend_final_only') and not (
                config.get('vllm_multiprocessing') and config.get('async_scheduling')
                and config.get('disable_engine_log_stats')
                and config.get('scheduler_cls') in (
                    'final_only_scheduler.FinalOnlyAsyncScheduler',
                    'batched_scheduler.BatchRequestAsyncScheduler')):
            raise ValueError('Backend final-only delivery requires the separate async pilot scheduler')
        if config.get('vllm_multiprocessing', False):
            options['worker_extension_cls'] = 'models.ThroughputWorkerExtension'
        # The forked engine inherits the cache for this immutable environment;
        # generated compiler/cache files live outside that prefix and bypass it.
        with during_tokenizer_import(metadata_config), during_engine_import(config):
            self.model = LLM(model=config['model_path'], skip_tokenizer_init=True, dtype='bfloat16', tensor_parallel_size=1, enable_prefix_caching=config.get('enable_prefix_caching', True), max_num_seqs=config['active_sequences'], max_model_len=config['max_model_len'], gpu_memory_utilization=config['gpu_memory_utilization'], generation_config='vllm', disable_log_stats=config.get('disable_engine_log_stats', False), **options)
        self.vllm_metadata_cache_hits['initialization'] = metadata_config.get('package_distribution_cache_hits', 0)
        self.engine_import_stat_cache = config.get('immutable_import_stat_cache')
        if config.get('cache_immutable_import_stats'):
            state = self.model.collective_rpc('throughput_import_cache_state')
            if state != [{'lstat_cached': True, 'import_path_stat_cached': True}]:
                raise RuntimeError('Forked engine did not inherit the immutable import cache')
        self.engine_runtime = None
        self.engine_sampler = None
        if method is not None:
            self.engine_runtime = self.model.collective_rpc('throughput_runtime_state')
            if self.engine_runtime != [{'start_method': method, 'memory_monitor_active': True}]:
                raise RuntimeError('Engine did not use the required fork method and startup memory monitor')
        if config.get('memory_monitor_backend') == 'nvml':
            if self.model.collective_rpc('throughput_memory_backend') != ['nvml']:
                raise RuntimeError('Engine did not use the required NVML memory monitor')
        if config.get('skip_empty_gumbel_tiles'):
            from masked_gumbel import PINNED_SOURCE_SHA256
            self.engine_sampler = self.model.collective_rpc('throughput_sampler_info')
            if self.engine_sampler != [{'native_source_sha256': PINNED_SOURCE_SHA256,
                                        'kernel': 'masked_gumbel.masked_gumbel_kernel'}]:
                raise RuntimeError('Engine did not install the verified empty-tile sampler')
        precision_setup()
        if not torch.backends.cuda.matmul.allow_tf32 or torch.get_default_dtype() != torch.float32:
            raise RuntimeError('vLLM changed the required FP32/TF32 decoder precision')
        self.engine_precision = (self.model.collective_rpc('throughput_precision_state')
            if config.get('vllm_multiprocessing', False) else [engine_precision_state()])
        expected = {'tf32_enabled': True, 'float32_matmul_precision': 'high',
                    'default_dtype': 'torch.float32',
                    'gpu_uuid': str(torch.cuda.get_device_properties(0).uuid), 'cuda_device_count': 1}
        if ('preflight_gpu_uuid' in config and
                canonical_gpu_uuid(config['preflight_gpu_uuid']) != canonical_gpu_uuid(expected['gpu_uuid'])):
            raise RuntimeError('Deferred NVML identity differs from the assigned CUDA GPU')
        if len(self.engine_precision) != 1 or self.engine_precision[0] != expected:
            raise RuntimeError('Engine worker changed required GPU or FP32/TF32 precision')
        if config.get('fast_decode_allocation'):
            self.allocation_info()
        self.environment_cache_enabled = False
        if config.get('cache_vllm_environment'):
            # vLLM's supported cache is intended for the initialized service.
            # All pilot environment settings are final before this boundary.
            from vllm import envs
            envs.enable_envs_cache()
            self.environment_cache_enabled = envs._is_envs_cache_enabled()
            if not self.environment_cache_enabled:
                raise RuntimeError('Native vLLM environment cache was not enabled')

    def allocation_info(self, require_exercised=False):
        from decode_allocation import PINNED_SOURCES
        states = self.model.collective_rpc('throughput_allocation_info')
        if (len(states) != 1 or not states[0]['installed']
                or not states[0]['enabled']
                or states[0]['native_sources_sha256'] != PINNED_SOURCES
                or (require_exercised and (states[0]['managers'] != 1
                    or states[0]['fast_calls'] <= 0 or states[0]['native_calls'] <= 0))):
            raise RuntimeError('Missing verified fast-allocation coverage')
        return states[0]

    def set_allocation_enabled(self, enabled):
        if self.model.llm_engine.has_unfinished_requests():
            raise RuntimeError('Cannot change allocation mode with unfinished requests')
        states = self.model.collective_rpc('throughput_allocation_set_enabled', args=(enabled,))
        if len(states) != 1 or states[0]['enabled'] is not enabled:
            raise RuntimeError('Worker did not apply the required allocation mode')

    def generate(self, top, begin, count):
        return self.generate_many([top], begin, count)[0]

    def generate_many(self, tops, begin, count):
        requests, params = [], []
        extra = {}
        if self.config.get('backend_final_only'):
            from vllm.sampling_params import RequestOutputKind
            extra['output_kind'] = RequestOutputKind.FINAL_ONLY
        for top in tops:
            prompt = '[SMILES]' + top.row['generator_prompt_smiles'] + '[/SMILES]'
            ids = self.tokenizer.encode(prompt, add_special_tokens=False)
            if len(ids) + self.config['max_new_tokens'] > self.config['max_model_len']:
                raise ValueError('Prompt plus generation budget exceeds context limit')
            for i in range(begin, begin + count):
                requests.append({'prompt_token_ids': ids})
                # Each attempt owns these fresh nested lists. The original
                # params are discarded after admission, so a native shallow
                # clone can safely replace recursive copying when requested.
                params.append(self.params(temperature=self.config['temperature'], top_p=self.config['top_p'], top_k=self.config['top_k'], _bad_words_token_ids=[[value] for value in self.config['suppress_tokens']], seed=attempt_seed(self.config['seed_base'], top.row['topology_id'], i), stop_token_ids=[151672], ignore_eos=True, max_tokens=self.config['max_new_tokens'], detokenize=False, skip_clone=self.config.get('sampling_params_skip_clone', False), **extra))
        if self.config.get('pause_request_admission', False):
            if self.model.llm_engine.has_unfinished_requests():
                raise RuntimeError('Cannot pause admission with unfinished requests')
            # Level zero pauses only scheduling: all weights and KV memory stay
            # resident. A separate engine process otherwise starts executing
            # while the front end is still admitting this request group.
            self.model.sleep(level=0, mode='keep')
            request_ids = self.model.enqueue(requests, params, use_tqdm=False)
            if len(request_ids) != len(requests) or len(set(request_ids)) != len(request_ids):
                raise RuntimeError('Queued request identities are incomplete or duplicated')
            # enqueue returns internal IDs; RequestOutput uses the external ID.
            # Read this mapping while scheduling is paused, before completion
            # removes the request states from the output processor.
            states = self.model.llm_engine.output_processor.request_states
            try:
                output_ids = [states[request_id].external_req_id for request_id in request_ids]
            except KeyError as exc:
                raise RuntimeError('Queued request state is missing before resume') from exc
            if len(set(output_ids)) != len(output_ids):
                raise RuntimeError('External request identities are duplicated')
            if not self.model.wake_up(tags=['scheduling']):
                raise RuntimeError('Engine scheduling did not resume')
            completed = self.model.wait_for_completion(use_tqdm=False)
            by_id = {r.request_id: r for r in completed}
            if len(by_id) != len(completed) or set(by_id) != set(output_ids):
                raise RuntimeError('Completed request identities differ from queued requests')
            results = [by_id[request_id] for request_id in output_ids]
        else:
            results = self.model.generate(requests, params, use_tqdm=False)
        if self.model.llm_engine.has_unfinished_requests():
            raise RuntimeError('vLLM returned before the generation boundary drained')
        generated = []
        for result in results:
            if len(result.outputs) != 1:
                raise RuntimeError('Unexpected vLLM attempt multiplicity')
            output = result.outputs[0]
            row = list(output.token_ids)
            if output.stop_reason == 151672 and (not row or row[-1] != 151672):
                row.append(151672)
            generated.append(row)
        if len(generated) != count * len(tops):
            raise RuntimeError('Missing vLLM attempts')
        return [generated[i * count:(i + 1) * count] for i in range(len(tops))]

    def reset_prefix_cache(self):
        if not self.model.reset_prefix_cache():
            raise RuntimeError('Cannot establish equivalent prefix-cache state')


class Decoder:
    def __init__(self, config):
        from molgen3D.data_processing.coordtoken import CoordTokenCodec
        self.config = config
        self.codec = CoordTokenCodec(config['decoder_path'], expected_sha256=config['decoder_sha256'], device='cuda:0', precision='fp32')
        self.cache = {}
        self.buffers = {}

    def _cached_topology(self, top):
        key = top.row['topology_id']
        if key not in self.cache:
            width = (len(top.tokens) + 7) // 8 * 8
            ids = torch.full((1, width), -1, dtype=torch.int64, device='cuda:0')
            ids[0, :len(top.tokens)] = torch.tensor([self.codec.vocab[t] for t in top.tokens], device='cuda:0')
            atoms = torch.zeros((1, width), dtype=torch.bool, device='cuda:0')
            atoms[0, list(top.positions)] = True
            self.cache[key] = ids, atoms, torch.tensor(top.positions, device='cuda:0')
        return self.cache[key]

    def _buffer(self, width, atoms):
        key = width, atoms
        n = self.config['decoder_chunk']
        if key not in self.buffers or self.buffers[key][0].shape[0] < n:
            self.buffers[key] = (
                torch.empty((n, width + 1), dtype=torch.int64, device='cpu', pin_memory=True),
                torch.empty((n, atoms, 3), dtype=torch.float32, device='cpu', pin_memory=True),
            )
        return self.buffers[key]

    def reference(self, top, parsed):
        statuses = [s for s, _ in parsed]
        coords = np.full((len(parsed), len(top.positions), 3), np.nan, dtype=np.float32)
        started = time.perf_counter()
        for i, (status, stream) in enumerate(parsed):
            if status != 'ok':
                continue
            # An exception is a failed attempt, not a batch-level molecular failure.
            try:
                mol = self.codec.decode_mol(stream.serialize())
                c = np.asarray(mol.GetConformer().GetPositions(), dtype=np.float32)
                if c.shape != coords[i].shape:
                    raise ValueError('Decoder atom count changed')
                if np.isfinite(c).all():
                    coords[i] = c
                else:
                    statuses[i] = 'nonfinite'
            except (ValueError, RuntimeError) as exc:
                if isinstance(exc, torch.cuda.OutOfMemoryError):
                    raise
                statuses[i] = 'nonfinite' if 'Nonfinite' in str(exc) else 'decode_error'
        return statuses, coords, {'decode_seconds': time.perf_counter() - started, 'decoder_chunks': [1] * statuses.count('ok'), 'h2d_seconds': None, 'd2h_seconds': None, 'decode_path': 'reference_decode_mol'}

    def batched(self, top, parsed):
        statuses = [s for s, _ in parsed]
        coords = np.full((len(parsed), len(top.positions), 3), np.nan, dtype=np.float32)
        valid = [i for i, (s, _) in enumerate(parsed) if s == 'ok']
        started = time.perf_counter()
        metrics = {'h2d_seconds': 0., 'neural_seconds': 0., 'd2h_seconds': 0., 'input_preparation_seconds': 0., 'coordinate_validation_seconds': 0., 'decoder_retries': 0, 'decoder_chunks': [], 'decode_path': 'direct_fp32_arrays'}
        ids, atoms, positions = self._cached_topology(top)
        width = ids.shape[1]
        host_codes, host_xyz = self._buffer(width, len(top.positions))

        def group(indices):
            prepare_started = time.perf_counter()
            n = len(indices)
            metrics['decoder_chunks'].append(n)
            codes = host_codes[:n]
            codes.fill_(-1)
            code_array = codes.numpy()
            code_array[:, list(top.positions)] = np.asarray([parsed[i][1].atom_codes for i in indices], dtype=np.int64)
            code_array[:, width] = [parsed[i][1].molecular_code for i in indices]
            metrics['input_preparation_seconds'] += time.perf_counter() - prepare_started
            events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
            try:
                with torch.inference_mode():
                    events[0].record()
                    device_codes = codes.to('cuda:0', non_blocking=True)
                    events[1].record()
                    xyz = self.codec.model.decode(ids.expand(n, -1), device_codes, atoms.expand(n, -1))
                    xyz = xyz.index_select(1, positions).contiguous()
                    events[2].record()
                    host_xyz[:n].copy_(xyz, non_blocking=True)
                    events[3].record()
                    # This buffer cannot be consumed/reused until its D2H event.
                    events[3].synchronize()
                for key, a, b in [('h2d_seconds', 0, 1), ('neural_seconds', 1, 2), ('d2h_seconds', 2, 3)]:
                    metrics[key] += events[a].elapsed_time(events[b]) / 1000
                result = host_xyz[:n].numpy()
                validate_started = time.perf_counter()
                for j, i in enumerate(indices):
                    if np.isfinite(result[j]).all():
                        coords[i] = result[j]
                    else:
                        statuses[i] = 'nonfinite'
                metrics['coordinate_validation_seconds'] += time.perf_counter() - validate_started
            except torch.cuda.OutOfMemoryError:
                raise
            except RuntimeError:
                if n == 1:
                    statuses[indices[0]] = 'decode_error'
                else:
                    metrics['decoder_retries'] += 1
                    group(indices[:n // 2])
                    group(indices[n // 2:])
        for begin in range(0, len(valid), self.config['decoder_chunk']):
            group(valid[begin:begin + self.config['decoder_chunk']])
        metrics['decode_seconds'] = time.perf_counter() - started
        return statuses, coords, metrics
