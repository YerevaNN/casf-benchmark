import importlib.util
import csv
import gzip
import json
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


def test_load_job_enforces_frozen_index_and_campaign_contract(tmp_path):
    jobs = tmp_path / "jobs"
    jobs.mkdir()
    job_path = jobs / "job_0000_b10.csv.gz"
    with gzip.open(job_path, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["topology_id", "worker_rank", "rank_sequence", "generation_budget"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "topology_id": "ch34_example",
                "worker_rank": 0,
                "rank_sequence": 0,
                "generation_budget": 10,
            }
        )
    campaign = {
        "world_size": 8,
        "source_index_version": "v4",
        "source_index": "/index.smi",
        "source_index_sha256": "index-sha",
        "source_index_contract": {
            "legacy_stereo_perception": False,
            "remove_hs": False,
            "rdkit_version": "2026.09.2",
        },
        "required_id_prefix": "ch34_",
        "ligands": 1,
        "attempts": 10,
        "jobs": [
            {
                "job_id": 0,
                "budget": 10,
                "path": "jobs/job_0000_b10.csv.gz",
                "sha256": worker.file_sha256(job_path),
            }
        ],
    }
    campaign_path = tmp_path / "campaign.json"
    campaign_path.write_text(json.dumps(campaign), encoding="utf-8")
    deployment = {
        "index": {
            "version": "v4",
            "qwen_input": "/index.smi",
            "sha256": "index-sha",
            "molecules": 1,
            "resolved_id_prefix": "ch34_",
            "rdkit_version": "2026.09.2",
        },
        "campaign": {
            "sha256": worker.file_sha256(campaign_path),
            "jobs": 1,
            "attempts": 10,
        },
    }

    job, rows = worker._load_job(tmp_path, 0, 0, deployment)
    assert job["budget"] == 10
    assert [row["topology_id"] for row in rows] == ["ch34_example"]

    deployment["index"]["sha256"] = "wrong"
    with pytest.raises(ValueError, match="source_index_sha256"):
        worker._load_job(tmp_path, 0, 0, deployment)
