#!/usr/bin/env python3
"""Where a run's canonical COV/MAT CSV lives.

The v2 run directories belong to another user and are not writable, so their
eval outputs went to a local mirror keyed by catalog label rather than to an
``eval_*`` subdirectory beside the generation pickle. Every stage that
self-checks against ``cov_p_075`` / ``cov_r_075`` / ``mat_r`` has to look in
both places; this is the one copy of that rule.

Resolve BEFORE the heavy compute. A missing CSV found afterwards throws away
the whole run -- that is exactly how the 24-minute nearest_reference pass was
lost once already.
"""
from __future__ import annotations

import csv
from pathlib import Path

EVAL_MIRROR = Path("/mnt/weka/vtarasov/code/casf-benchmark/data/results/druglike_v2_evals")
MIRROR_LABEL = {
    "qwen_v2_b06": "qwen_0p6b_v2_binned_pm12_step66057",
    "qwen_v2_b17": "qwen_1p7b_v2_binned_pm12_step66057",
    "qwen_v2_f06": "qwen_0p6b_v2_fsq_step41054",
    "qwen_v2_c17": "qwen_1p7b_v2_coordtoken_step41054",
}


def eval_csv_path(key: str, run_dir) -> Path:
    """The run's COV/MAT CSV: its own eval directory, else the local mirror."""
    for candidate in reversed(sorted(Path(run_dir).glob("eval_*"))):
        path = candidate / "rmsd_matrix.csv"
        if path.exists():
            return path
    if key in MIRROR_LABEL:
        mirrored = EVAL_MIRROR / MIRROR_LABEL[key] / "rmsd_matrix.csv"
        if mirrored.exists():
            return mirrored
    raise FileNotFoundError(f"no COV/MAT CSV for {key} under {run_dir}")


def load_eval_csvs(methods: dict) -> dict:
    """{key: {geom_smiles: row}} for every run, resolved and read up front."""
    out = {}
    for key, run_dir in methods.items():
        path = eval_csv_path(key, run_dir)
        with path.open() as fh:
            out[key] = {row["geom_smiles"]: row for row in csv.DictReader(fh)}
    return out
