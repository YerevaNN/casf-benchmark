import importlib.util
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest


path = Path(__file__).parents[2] / "scripts/b200_final_generation/benchmark_offload.py"
spec = importlib.util.spec_from_file_location("offload_benchmark", path)
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


def test_probe_checks_byte_count_and_keeps_only_digests(monkeypatch):
    commands = []
    def run(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(returncode=0, stdout=b"a" * 1024**2, stderr=b"")
    monkeypatch.setattr(benchmark.subprocess, "run", run)
    report = benchmark.probe(host="example.invalid", identity=Path("key"), source="/model with space",
                             streams=2, mebibytes=1, timeout=10, stagger=0)
    assert report["state"] == "complete" and report["complete_bytes"] == 2 * 1024**2
    assert all("if='/model with space'" in command[-1] for command in commands)
    assert len({row["sha256"] for row in report["downloads"]}) == 1
    assert all("stdout" not in row for row in report["downloads"])


@pytest.mark.parametrize("timeout", [False, True])
def test_failed_or_timed_out_streams_are_not_counted_as_complete(monkeypatch, timeout):
    def run(command, **kwargs):
        if timeout:
            raise subprocess.TimeoutExpired(command, 10)
        return SimpleNamespace(returncode=0, stdout=b"short", stderr=b"")
    monkeypatch.setattr(benchmark.subprocess, "run", run)
    report = benchmark.probe(host="example.invalid", identity=Path("key"), source="/model",
                             streams=1, mebibytes=1, timeout=10, stagger=0)
    assert report["state"] == "incomplete" and report["complete_bytes"] == 0
