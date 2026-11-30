import importlib.util
from pathlib import Path

import pytest


MODULE = Path(__file__).parents[2] / "scripts" / "b200_final_generation" / "worker.py"
SPEC = importlib.util.spec_from_file_location("final_worker", MODULE)
worker = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(worker)


@pytest.mark.parametrize(
    ("budget", "expected"),
    [(10, 200), (100, 20), (800, 2), (1000, 2)],
)
def test_dynamic_group_size_fills_v22_window(budget, expected):
    assert worker.group_size_for_budget(
        budget,
        target_requests=2000,
        maximum_ligands=200,
        active_sequences=2048,
    ) == expected


def test_dynamic_group_size_never_returns_zero():
    assert worker.group_size_for_budget(
        10_000,
        target_requests=2_000,
        maximum_ligands=200,
        active_sequences=2_048,
    ) == 1
