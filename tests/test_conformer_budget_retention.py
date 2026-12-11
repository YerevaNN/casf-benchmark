from __future__ import annotations

import numpy as np

from casf_benchmark.cli.analyze_conformer_budget_retention import (
    minimum_budget_for_retention,
)


def test_minimum_budget_is_relative_to_full_pool_recovery() -> None:
    expected_recovered = np.asarray([0.0, 4.0, 8.0, 10.0])

    assert minimum_budget_for_retention(expected_recovered, 0.80) == 2
    assert minimum_budget_for_retention(expected_recovered, 0.90) == 3


def test_minimum_budget_is_undefined_when_full_pool_recovers_nothing() -> None:
    assert minimum_budget_for_retention(np.zeros(6), 0.90) is None
