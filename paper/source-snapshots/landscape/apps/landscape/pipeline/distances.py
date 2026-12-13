#!/usr/bin/env python3
"""Quantise a conformer distance for storage without moving it across the
coverage threshold.

The page stores ~2.7 million nearest-neighbour distances inline, so they are
rounded to 3 decimals to keep the payload under the artifact size ceiling. Plain
``round`` is wrong here: a true distance of 0.7495 rounds to 0.750, and
``0.750 < 0.75`` is False, so a covered conformer is stored as uncovered.

That window is only 0.0005 A wide, which is why it went unnoticed -- but the
reference ensembles are heavily redundant, so near-duplicate conformers land in
it *together*. Pleconaril has 716 references that collapse to 8 distinct shapes;
for the v2 0.6B FSQ run, 88 of them sit in that window and flip as a block,
moving the molecule's cov-r from 0.383 to 0.260. The mean is unaffected to four
decimals, which is why AMR-R agreed while COV-R did not -- and why the
discrepancy showed up in exactly one cell out of 242.

Rounding here is therefore threshold-preserving: the stored value keeps the
coverage classification of the true value, and is otherwise the 3-decimal
rounding. Worst-case display error stays at 0.001 A.
"""
from __future__ import annotations

import math

THRESHOLD = 0.75
NDIGITS = 3


def store_distance(value: float, threshold: float = THRESHOLD,
                   ndigits: int = NDIGITS) -> float | None:
    """``value`` at ``ndigits`` decimals, never crossing ``threshold``."""
    if value is None or not math.isfinite(value):
        return None
    quantised = round(float(value), ndigits)
    if (value < threshold) == (quantised < threshold):
        return quantised
    step = 10.0 ** -ndigits
    # below the threshold but rounded onto/over it -> step back under it;
    # at or above it but rounded under it -> step up onto it.
    return round(threshold - step, ndigits) if value < threshold else threshold


def _self_test() -> None:
    cases = [
        (0.7495, 0.749),   # the Pleconaril case: covered, must stay covered
        (0.74999, 0.749),
        (0.7504, 0.75),    # uncovered, round() already keeps it uncovered
        (0.74949, 0.749),  # rounds to 0.749 on its own
        (0.7, 0.7),
        (1.2344, 1.234),
        (0.0, 0.0),
    ]
    for raw, want in cases:
        got = store_distance(raw)
        assert got == want, f"{raw}: got {got}, want {want}"
        assert (raw < THRESHOLD) == (got < THRESHOLD), raw
        assert abs(got - raw) <= 10.0 ** -NDIGITS, raw
    assert store_distance(float("inf")) is None
    assert store_distance(float("nan")) is None
    # exhaustive sweep across the threshold: classification must never flip
    for i in range(700000, 800000):
        raw = i / 1e6
        got = store_distance(raw)
        assert (raw < THRESHOLD) == (got < THRESHOLD), raw
        assert abs(got - raw) <= 10.0 ** -NDIGITS + 1e-12, raw
    print("distances.store_distance: all cases pass")


if __name__ == "__main__":
    _self_test()
