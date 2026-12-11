from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_selector():
    path = REPO_ROOT / "scripts/select_firebird_tuning.py"
    spec = importlib.util.spec_from_file_location("select_firebird_tuning", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_report(
    root: Path,
    slot: int,
    *,
    candidate: str = "qwen-reference",
    end_to_end_seconds: float = 1.0,
    target_rate: float = 1.0,
    temperature: float = 0.6,
    token_capture_path: str | None = None,
) -> Path:
    path = root / f"{candidate}-slot{slot}" / "benchmark.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {
                "status": "complete",
                "method": "qwen_1p7b_fsq",
                "git_commit": "a" * 40,
                "environment_lock_sha256": "b" * 64,
                "artifact_manifest_sha256": "c" * 64,
                "workload_sha256": "d" * 64,
                "attempts_per_target": 1,
                "config_id": f"{candidate}-slot{slot}",
                "config": {
                    "temperature": temperature,
                    **(
                        {"token_capture_path": token_capture_path}
                        if token_capture_path is not None
                        else {}
                    ),
                },
                "target_indexes": [slot],
                "summary": {"attempts": 1, "successes": 1},
                "hardware": {"gpus": [{"total_memory_bytes": 100}]},
                "results": [
                    {
                        "successes": 1,
                        "end_to_end_seconds": end_to_end_seconds,
                        "valid_sets_per_node_second": target_rate,
                        "unique_success_coordinate_fraction": 1.0,
                        "failure_classes": {},
                        "timings": {"peak_gpu_hbm_bytes": 25},
                    }
                ],
            }
        )
        + "\n"
    )
    return path


def test_aggregate_accepts_explicit_four_gpu_topology(tmp_path: Path) -> None:
    selector = _load_selector()
    reports = [_write_report(tmp_path, slot) for slot in range(4)]

    result = selector._aggregate(reports, expected_slots=4)

    assert result["gpu_count"] == 4
    assert result["attempts"] == result["successes"] == 4
    assert result["reports"] == [
        {"path": str(path.resolve()), "sha256": selector._sha256(path)}
        for path in reports
    ]


def test_aggregate_rejects_missing_four_gpu_report(tmp_path: Path) -> None:
    selector = _load_selector()
    reports = [_write_report(tmp_path, slot) for slot in range(3)]

    with pytest.raises(ValueError, match="needs 4 GPU reports, found 3"):
        selector._aggregate(reports, expected_slots=4)


def test_aggregate_ignores_slot_specific_token_capture_paths(tmp_path: Path) -> None:
    selector = _load_selector()
    reports = [
        _write_report(
            tmp_path,
            slot,
            token_capture_path=f"/evidence/qwen-reference-slot{slot}/tokens.jsonl",
        )
        for slot in range(4)
    ]

    result = selector._aggregate(reports, expected_slots=4)

    assert result["config"] == {"temperature": 0.6}
    assert result["config_file_sha256"] == selector.hashlib.sha256(
        b'{"temperature":0.6}'
    ).hexdigest()


def test_aggregate_still_rejects_scientific_config_disagreement(
    tmp_path: Path,
) -> None:
    selector = _load_selector()
    reports = [_write_report(tmp_path, slot) for slot in range(4)]
    payload = json.loads(reports[-1].read_text())
    payload["config"]["temperature"] = 0.7
    reports[-1].write_text(json.dumps(payload) + "\n")

    with pytest.raises(ValueError, match="disagree on generator config"):
        selector._aggregate(reports, expected_slots=4)


def test_selection_ranks_whole_node_throughput_before_incomparable_target_rates(
    tmp_path: Path,
) -> None:
    selector = _load_selector()
    for slot in range(4):
        _write_report(tmp_path, slot, candidate="qwen-reference")
        _write_report(
            tmp_path,
            slot,
            candidate="qwen-mixed",
            end_to_end_seconds=0.5,
            target_rate=0.5,
        )

    result = selector.select_stage(
        tmp_path,
        reference_contains="qwen-reference",
        promote=1,
        maximum_hbm_fraction=0.96,
        expected_slots=4,
    )

    assert result["selection_metric"] == (
        "structurally valid conformers per 4-GPU node-second"
    )
    assert result["selected"] == "qwen-mixed"
