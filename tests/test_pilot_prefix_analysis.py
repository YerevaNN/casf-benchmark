from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from casf_benchmark.pilot.prefix_analysis import analyze_ceiling_prefixes
from casf_benchmark.pilot.schema import (
    AttemptDetail,
    AttemptResult,
    AttemptSpec,
    AttemptStatus,
)
from casf_benchmark.pilot.storage import ShardError, write_binary_shard


def _row(identity: str, *, tier: str, qwen: int = 3, loqi: int = 2) -> dict[str, str]:
    return {
        "topology_id": identity,
        "generator_prompt_smiles": "CCO",
        "heavy_atom_count": "3",
        "total_atom_count": "3",
        "rotatable_bond_count": "1",
        "macrocycle": "0",
        "torsion_atoms": "",
        "generation_tier": tier,
        "total_attempts": str(qwen + loqi),
        "qwen_attempts": str(qwen),
        "loqi_attempts": str(loqi),
    }


def _spec(method: str, attempt: int) -> AttemptSpec:
    return AttemptSpec(
        target_ordinal=0,
        topology_id="id-0",
        smiles="CCO",
        attempt_index=attempt,
        seed=1000 + attempt + (100 if method == "loqi" else 0),
        heavy_atom_count=3,
        total_atom_count=3,
    )


def _coords(offset: float) -> np.ndarray:
    return np.asarray(
        [[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [2.1, 1.0 + offset, 0.0]],
        dtype=np.float32,
    )


def _write_method(
    root: Path,
    method: str,
    count: int,
    *,
    failed_attempt: int | None = None,
    declared_count: int | None = None,
) -> None:
    results = []
    for attempt in range(count):
        spec = _spec(method, attempt)
        if attempt == failed_attempt:
            results.append(
                AttemptResult(
                    spec,
                    AttemptStatus.GENERATOR_EXCEPTION,
                    AttemptDetail.EXCEPTION,
                    None,
                )
            )
        else:
            results.append(
                AttemptResult(
                    spec,
                    AttemptStatus.SUCCESS,
                    AttemptDetail.NONE,
                    _coords(attempt * 0.2 + (0.1 if method == "loqi" else 0.0)),
                )
            )
    root.mkdir(parents=True)
    write_binary_shard(
        root / "shard_00000",
        results,
        run_id="ceiling-test",
        method=method,
        shard_id="shard_00000",
        targets=[
            {
                "topology_id": "id-0",
                "target_ordinal": 0,
                "method_attempts": declared_count if declared_count is not None else count,
            }
        ],
    )


def test_prefix_analysis_keeps_failures_and_reports_ceiling_coverage(tmp_path: Path):
    ceiling = [_row("id-0", tier="ceiling")]
    tiered = [_row("id-0", tier="small_simple")]
    qwen_root = tmp_path / "qwen"
    loqi_root = tmp_path / "loqi"
    _write_method(qwen_root, "qwen_1p7b_fsq", 3, failed_attempt=1)
    _write_method(loqi_root, "loqi", 2)

    summary, details = analyze_ceiling_prefixes(
        ceiling_rows=ceiling,
        tiered_rows=tiered,
        qwen_root=qwen_root,
        loqi_root=loqi_root,
        run_id="ceiling-test",
        budgets=((1, 0), (2, 1), (3, 2)),
        plateau_relative_cluster_gain=1.0,
    )
    prefixes = details[0]["prefixes"]
    assert [item["mixed"]["valid"] for item in prefixes] == [1, 2, 4]
    assert prefixes[1]["methods"]["qwen_1p7b_fsq"]["valid"] == 1
    assert prefixes[-1]["mixed"]["coverage_of_ceiling"]["valid_coordinates"] == 1.0
    assert prefixes[-1]["mixed"]["marginal_from_previous"]["valid_coordinates"] == 2
    stratum = summary["stratified"]["tier"]["small_simple"]["3/2"]
    assert stratum["mixed"]["validity"] == pytest.approx(0.8)
    assert stratum["mixed"]["median_marginal_valid_coordinates"] == 2
    assert (
        stratum["methods"]["qwen_1p7b_fsq"][
            "median_marginal_valid_coordinates"
        ]
        == 1
    )
    assert summary["plateau_assessment"]["calibration_required"] is False
    assert summary["stratified"]["overall"]["all"]["3/2"] == stratum


def test_prefix_analysis_rejects_shard_budget_mismatch(tmp_path: Path):
    ceiling = [_row("id-0", tier="ceiling")]
    tiered = [_row("id-0", tier="small_simple")]
    _write_method(
        tmp_path / "qwen", "qwen_1p7b_fsq", 3, declared_count=2
    )
    _write_method(tmp_path / "loqi", "loqi", 2)
    with pytest.raises(ShardError, match="count mismatch"):
        analyze_ceiling_prefixes(
            ceiling_rows=ceiling,
            tiered_rows=tiered,
            qwen_root=tmp_path / "qwen",
            loqi_root=tmp_path / "loqi",
            run_id="ceiling-test",
            budgets=((1, 0), (2, 1), (3, 2)),
        )


def test_prefix_analysis_rejects_nonuniform_ceiling_before_reading_shards(
    tmp_path: Path,
):
    ceiling = [_row("id-0", tier="ceiling"), _row("id-1", tier="ceiling", qwen=4)]
    tiered = [_row("id-0", tier="small_simple"), _row("id-1", tier="medium", qwen=4)]
    with pytest.raises(ValueError, match="uniform method budget"):
        analyze_ceiling_prefixes(
            ceiling_rows=ceiling,
            tiered_rows=tiered,
            qwen_root=tmp_path / "qwen",
            loqi_root=tmp_path / "loqi",
            run_id="ceiling-test",
            budgets=((1, 0), (2, 1), (3, 2)),
        )
