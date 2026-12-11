import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize('fault', [None, 'wrong_device', 'query_failure'])
def test_nvml_tracks_the_assigned_device_floor_without_cuda_memory_queries(monkeypatch, fault):
    assigned = 'd2f3002e-15ce-7958-2502-c098f51d32be'
    reads, closed = iter([80, 45, 70]), []

    def cuda_query(*args): raise AssertionError('NVML monitor called CUDA mem_get_info')
    fake_torch = SimpleNamespace(cuda=SimpleNamespace(mem_get_info=cuda_query,
        get_device_properties=lambda i: SimpleNamespace(uuid=assigned)))
    monkeypatch.setitem(sys.modules, 'torch', fake_torch)

    def get_handle(uuid):
        assert uuid == 'GPU-' + assigned
        return 'assigned-device'

    def get_memory(handle):
        assert handle == 'assigned-device'
        return SimpleNamespace(free=next(reads), total=100)

    nvml = SimpleNamespace(nvmlInit=lambda: None, nvmlShutdown=lambda: closed.append(True),
        nvmlDeviceGetHandleByUUID=get_handle, nvmlDeviceGetMemoryInfo=get_memory,
        nvmlDeviceGetUUID=lambda handle: 'GPU-' + ('00000000-0000-0000-0000-000000000000' if fault == 'wrong_device' else assigned))
    monkeypatch.setitem(sys.modules, 'vllm.third_party', SimpleNamespace(pynvml=nvml))
    path = Path(__file__).resolve().parents[2] / 'scripts/b200_throughput/models.py'
    spec = importlib.util.spec_from_file_location('nvml_test_models', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if fault == 'wrong_device':
        with pytest.raises(RuntimeError, match='different GPU'): module.DeviceMemory('nvml')
        assert closed == [True]
        return
    monitor = module.DeviceMemory('nvml')
    ticks = iter([False, True])
    monitor.stop_event = SimpleNamespace(wait=lambda seconds: next(ticks), set=lambda: None)
    monitor.thread = SimpleNamespace(join=lambda: None)
    if fault == 'query_failure':
        def failed_query(): raise RuntimeError('NVML unavailable')
        monitor.read = failed_query
    monitor._sample()
    if fault == 'query_failure':
        with pytest.raises(RuntimeError, match='monitoring failed'): monitor.stop()
    else:
        assert monitor.stop() == .45
        assert monitor.backend == 'nvml'
    assert closed == [True]


def test_admission_check_preserves_the_historical_minimum_and_does_not_stop_monitoring(monkeypatch):
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace())
    path = Path(__file__).resolve().parents[2] / 'scripts/b200_throughput/models.py'
    spec = importlib.util.spec_from_file_location('floor_models', path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    monitor = module.DeviceMemory.__new__(module.DeviceMemory)
    monitor.error, monitor.minimum_free, monitor.total = None, 9, 100
    monitor.read = lambda: (70, 100)
    assert monitor.assert_floor(.05) == .09
    monitor.read = lambda: (2, 100)
    with pytest.raises(RuntimeError, match='minimum 0.020000'):
        monitor.assert_floor(.05)
    monitor.read = lambda: (80, 100)
    with pytest.raises(RuntimeError): monitor.assert_floor(.05)
    assert monitor.minimum_free == 2
