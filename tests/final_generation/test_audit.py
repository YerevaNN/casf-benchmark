import csv
import json
from pathlib import Path

import numpy as np
import pytest

from casf_benchmark.final_generation.audit import CompletionAuditError, audit_completion
from casf_benchmark.final_generation.campaign import materialize_campaign
from casf_benchmark.final_generation.storage import ShardWriter, SpoolPolicy, file_sha256


def test_completion_audit_matches_campaign_ensembles(tmp_path):
    index = tmp_path / "index.csv"
    with index.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["topology_id", "generator_prompt_smiles", "strict_rotatable_bonds"],
        )
        writer.writeheader()
        writer.writerows(
            [
                {"topology_id": "a", "generator_prompt_smiles": "C", "strict_rotatable_bonds": 0},
                {"topology_id": "b", "generator_prompt_smiles": "N", "strict_rotatable_bonds": 1},
            ]
        )
    campaign_root = tmp_path / "campaign"
    materialize_campaign(index, campaign_root, world_size=1, max_attempts_per_job=1_000)
    destination = tmp_path / "destination"
    policy = SpoolPolicy("ysu", destination, 0)
    shard_writer = ShardWriter(
        run_id="full-run",
        job_id=0,
        worker_rank=0,
        spool_policies=[policy],
        target_shard_bytes=1_000_000,
        maximum_shard_bytes=2_000_000,
        concurrent_writer_reserve=2_000_000,
        seed_base=3,
    )
    for ligand, smiles in (("a", "C"), ("b", "N")):
        shard_writer.add_ligand(
            ligand_id=ligand,
            smiles=smiles,
            strict_rotatable_bonds=0,
            token_ids=[[1, 2]] * 10,
            statuses=["ok"] * 10,
            coordinates=np.zeros((10, 1, 3), dtype=np.float32),
        )
    sealed = shard_writer.close()[0]
    shard = Path(sealed["path"])
    dataset = destination / "full-run" / "generated_dataset"
    campaign_sha = file_sha256(campaign_root / "campaign.json")
    (dataset / "run_manifest.json").write_text(json.dumps({"campaign_sha256": campaign_sha}))
    receipts = dataset / "offload_receipts"
    receipts.mkdir()
    (receipts / f"{shard.name}.json").write_text(
        json.dumps(
            {
                "state": "verified_at_destination",
                "shard_id": shard.name,
                "shard_json_sha256": sealed["shard_json_sha256"],
                "checksums_sha256": sealed["checksums_sha256"],
            }
        )
    )
    report = audit_completion(
        campaign_root=campaign_root,
        destination_root=destination,
        run_id="full-run",
        output=tmp_path / "audit.json",
    )
    assert report["state"] == "passed"
    assert report["ligands"] == 2
    assert report["attempts"] == 20


def _two_tier_run(tmp_path, generated_jobs=(0, 1), failure_jobs=()):
    index = tmp_path / "index.csv"
    index.write_text("topology_id,generator_prompt_smiles,strict_rotatable_bonds\na,C,0\nb,N,3\n")
    campaign = tmp_path / "campaign"
    materialize_campaign(index, campaign, world_size=1, max_attempts_per_job=1_000)
    destination = tmp_path / "destination"
    dataset = destination / "full-run" / "generated_dataset"
    receipts = dataset / "offload_receipts"
    receipts.mkdir(parents=True)
    (dataset / "run_manifest.json").write_text(json.dumps({"campaign_sha256": file_sha256(campaign / "campaign.json")}))
    for job, ligand, smiles, rotors, budget in ((0, "a", "C", 0, 10), (1, "b", "N", 3, 100)):
        if job not in generated_jobs:
            continue
        writer = ShardWriter(run_id="full-run", job_id=job, worker_rank=0,
                             spool_policies=[SpoolPolicy("ysu", destination, 0)],
                             target_shard_bytes=1_000_000, maximum_shard_bytes=2_000_000,
                             concurrent_writer_reserve=2_000_000, seed_base=3)
        writer.add_ligand(ligand_id=ligand, smiles=smiles, strict_rotatable_bonds=rotors,
                          token_ids=[[1, 2]] * budget,
                          statuses=["parse_error" if job in failure_jobs else "ok"] * budget,
                          coordinates=np.zeros((budget, 1, 3), dtype=np.float32))
        sealed = writer.close()[0]
        shard = Path(sealed["path"])
        (receipts / f"{shard.name}.json").write_text(json.dumps({
            "state": "verified_at_destination", "shard_id": shard.name,
            "shard_json_sha256": sealed["shard_json_sha256"],
            "checksums_sha256": sealed["checksums_sha256"],
        }))
    return dict(campaign_root=campaign, destination_root=destination, run_id="full-run",
                output=tmp_path / "audit.json")


def test_selected_job_audit_does_not_require_unstarted_jobs(tmp_path):
    args = _two_tier_run(tmp_path, generated_jobs=(0,))
    report = audit_completion(**args, job_ids=[0])
    assert (report["ligands"], report["attempts"], report["shards"]) == (1, 10, 1)
    assert report["audit_scope"] == "selected_jobs" and report["job_ids"] == [0]
    with pytest.raises(CompletionAuditError, match="Coverage differs: missing=1"):
        audit_completion(**args)


def test_selected_job_audit_counts_only_selected_shards(tmp_path):
    args = _two_tier_run(tmp_path)
    report = audit_completion(**args, job_ids=[0])
    assert (report["ligands"], report["attempts"], report["shards"]) == (1, 10, 1)
    full = audit_completion(**args)
    assert (full["ligands"], full["attempts"], full["shards"]) == (2, 110, 2)
    assert full["audit_scope"] == "campaign" and full["job_ids"] == [0, 1]


@pytest.mark.parametrize("job_ids", [[], [-1], [2], [0, 2]])
def test_selected_job_audit_rejects_unknown_or_empty_scope(tmp_path, job_ids):
    with pytest.raises(CompletionAuditError, match="Invalid selected campaign jobs"):
        audit_completion(**_two_tier_run(tmp_path), job_ids=job_ids)


@pytest.mark.parametrize("failure_jobs", [(), (0,), (0, 1)])
def test_standard_coordinate_audit_success_failure_and_empty_arrays(tmp_path, failure_jobs):
    pytest.importorskip("zarr")
    from casf_benchmark.final_generation.coordinate_audit import audit_coordinates

    args = _two_tier_run(tmp_path, failure_jobs=failure_jobs)
    report = audit_coordinates(**args)
    assert report["state"] == "passed"
    assert report["coordinate_joins_checked_attempts"] == 110
    assert report["coverage"]["job_ids"] == [0, 1]
    assert report["all_coordinates_finite"]
    assert json.loads(args["output"].read_text())["shards"] == 2


def test_standard_coordinate_audit_respects_selected_jobs(tmp_path):
    pytest.importorskip("zarr")
    from casf_benchmark.final_generation.coordinate_audit import audit_coordinates

    report = audit_coordinates(**_two_tier_run(tmp_path), job_ids=[0])
    assert report["coordinate_joins_checked_attempts"] == 10
    assert report["coverage"]["audit_scope"] == "selected_jobs"
    assert report["shards"] == 1


def test_standard_coordinate_joins_across_mixed_ligand_boundaries(tmp_path):
    zarr = pytest.importorskip("zarr")
    from casf_benchmark.final_generation.coordinate_audit import _check_coordinate_joins

    writer = ShardWriter(
        run_id="mixed", job_id=0, worker_rank=0,
        spool_policies=[SpoolPolicy("test", tmp_path / "spool", 0)],
        target_shard_bytes=1_000_000, maximum_shard_bytes=2_000_000,
        concurrent_writer_reserve=2_000_000, seed_base=1, token_audit_modulus=0,
    )
    for ligand, statuses in (("a", ["ok", "parse_error", "ok"]),
                             ("b", ["parse_error", "ok"])):
        writer.add_ligand(ligand_id=ligand, smiles="C", strict_rotatable_bonds=0,
                          token_ids=[[1]] * len(statuses), statuses=statuses,
                          coordinates=np.zeros((len(statuses), 1, 3), dtype=np.float32))
    shard = Path(writer.close()[0]["path"])
    assert _check_coordinate_joins(shard, zarr) == 5


@pytest.mark.parametrize("column,value,message", [
    ("coordinate_offset", 1, "offsets are not contiguous"),
    ("coordinate_count", 2, "counts disagree with atom counts"),
    ("coordinate_offset", None, "null mask"),
    ("ligand_id", "wrong-ligand", "ligand IDs disagree"),
    ("attempt_id", 2, "Attempt IDs are not contiguous"),
    ("status", "unknown", "Unknown attempt status"),
    ("valid_conformers", 9, "Ensemble success/failure counts disagree"),
    ("coordinate_start", 1, "Ensemble coordinate starts disagree"),
    ("coordinate_atom_rows", 9, "Ensemble coordinate row counts disagree"),
])
def test_standard_coordinate_audit_rejects_bad_joins(tmp_path, column, value, message):
    pytest.importorskip("zarr")
    import pyarrow as pa
    import pyarrow.parquet as pq
    from casf_benchmark.final_generation.coordinate_audit import audit_coordinates
    from casf_benchmark.final_generation.storage import _write_checksums

    args = _two_tier_run(tmp_path, generated_jobs=(0,))
    dataset = args["destination_root"] / "full-run/generated_dataset"
    shard = next((dataset / "shards").glob("shard_*"))
    table_name = "ensembles.parquet" if column in {
        "valid_conformers", "coordinate_start", "coordinate_atom_rows",
    } else "attempts.parquet"
    table = pq.read_table(shard / table_name)
    values = table[column].to_pylist()
    values[0] = value
    table = table.set_column(table.schema.get_field_index(column), column,
                             pa.array(values, type=table.schema.field(column).type))
    if column == "valid_conformers":
        table = table.set_column(table.schema.get_field_index("invalid_conformers"),
                                 "invalid_conformers", pa.array([1], type=pa.int32()))
    pq.write_table(table, shard / table_name)
    # Keep transport hashes valid so the independent join check is exercised.
    _write_checksums(shard)
    receipt_path = dataset / "offload_receipts" / (shard.name + ".json")
    receipt = json.loads(receipt_path.read_text())
    receipt["checksums_sha256"] = file_sha256(shard / "checksums.sha256")
    receipt_path.write_text(json.dumps(receipt))
    with pytest.raises(CompletionAuditError, match=message):
        audit_coordinates(**args, job_ids=[0])
    assert not args["output"].exists()
