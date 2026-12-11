"""Derive small four-rank qualification campaigns from the immutable final campaign."""

from __future__ import annotations

import argparse
import copy
import csv
import gzip
import hashlib
import json
from pathlib import Path

import yaml

from casf_benchmark.final_generation.campaign import _write_job
from casf_benchmark.final_generation.storage import file_sha256


PARENT_SHA256 = "abdd7f7e039db0896a474090c7f42e57b75c87184754c7a20cd1f4cb3fb90630"
PANEL = ((0, 200), (1, 20), (3, 2), (14, 2))
PROVENANCE_COLUMNS = (
    "qualification_source_job", "qualification_source_rank",
    "qualification_source_sequence", "qualification_source_row_sha256",
)


def row_sha256(row: dict[str, str]) -> str:
    return hashlib.sha256(json.dumps(row, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def validate_qualification(deployment: dict, campaign: dict) -> bool:
    qualification = deployment.get("qualification")
    if qualification is None:
        if campaign.get("world_size") != 8 or deployment.get("generation", {}).get("world_size", 8) != 8:
            raise ValueError("Production requires eight workers")
        return False
    if (qualification.get("parent_campaign_sha256") != PARENT_SHA256
            or campaign.get("parent_campaign_sha256") != PARENT_SHA256
            or qualification.get("production_outputs") is not False
            or campaign.get("world_size") != 4
            or deployment["generation"]["world_size"] != 4):
        raise ValueError("Invalid four-B200 qualification contract")
    parent = Path(qualification["parent_campaign_root"])
    if file_sha256(parent / "campaign.json") != PARENT_SHA256:
        raise ValueError("Qualification parent campaign changed")
    return True


def validate_rows(rows: list[dict[str, str]]) -> None:
    for row in rows:
        original = {k: v for k, v in row.items() if k not in PROVENANCE_COLUMNS}
        original["worker_rank"] = row["qualification_source_rank"]
        original["rank_sequence"] = row["qualification_source_sequence"]
        if row_sha256(original) != row["qualification_source_row_sha256"]:
            raise ValueError(f"Qualification source row changed: {row['topology_id']}")


def derive(parent_root: Path, production_config: Path, output: Path, *, fs2_first: bool = False,
           tail_panel: bool = False, full_job: int | None = None) -> dict:
    if file_sha256(parent_root / "campaign.json") != PARENT_SHA256:
        raise ValueError("Wrong frozen parent campaign")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Qualification destination must be empty")
    parent = json.loads((parent_root / "campaign.json").read_text())
    deployment = yaml.safe_load(production_config.read_text())
    if deployment["campaign"]["sha256"] != PARENT_SHA256 or deployment["generation"]["world_size"] != 8:
        raise ValueError("Expected unchanged eight-B200 production configuration")
    (output / "jobs").mkdir(parents=True)
    summaries = []
    if tail_panel and full_job is not None:
        raise ValueError("Choose either a tail panel or one complete job")
    panel = ((full_job, None),) if full_job is not None else ((65, 2),) if tail_panel else PANEL
    for new_job, (source_job, per_rank) in enumerate(panel):
        source = parent["jobs"][source_job]
        source_path = parent_root / source["path"]
        if file_sha256(source_path) != source["sha256"]:
            raise ValueError("Parent campaign job changed")
        with gzip.open(source_path, "rt", newline="") as handle:
            reader = csv.DictReader(handle)
            fields = list(reader.fieldnames)
            source_rows = list(reader)
        selected = []
        for rank in range(4):
            candidates = sorted((r for r in source_rows if int(r["worker_rank"]) == rank), key=lambda r: int(r["rank_sequence"]))
            # Cover the size range rather than only the smallest ligand prefix.
            indices = (range(len(candidates)) if per_rank is None else
                       [i * (len(candidates) - 1) // (per_rank - 1) for i in range(per_rank)])
            for sequence, index in enumerate(indices):
                original = candidates[index]
                selected.append({**original,
                    "qualification_source_job": str(source_job),
                    "qualification_source_rank": original["worker_rank"],
                    "qualification_source_sequence": original["rank_sequence"],
                    "qualification_source_row_sha256": row_sha256(original),
                    "worker_rank": str(rank), "rank_sequence": str(sequence)})
        path = output / "jobs" / f"job_{new_job:04d}_b{source['budget']}.csv.gz"
        digest = _write_job(path, fields + list(PROVENANCE_COLUMNS), selected)
        validate_rows(selected)
        summaries.append({"job_id": new_job, "budget": source["budget"], "path": str(path.relative_to(output)),
                          "sha256": digest, "ligands": len(selected), "attempts": len(selected) * source["budget"],
                          "source_job_id": source_job, "source_job_sha256": source["sha256"]})
    campaign = {**parent, "world_size": 4, "ligands": sum(j["ligands"] for j in summaries),
                "attempts": sum(j["attempts"] for j in summaries), "jobs": summaries,
                "parent_campaign_sha256": PARENT_SHA256, "qualification_only": True}
    # Aggregate summaries inherited from the full campaign would be misleading.
    for key in ("by_budget", "strict_rotatable_bond_distribution"):
        campaign.pop(key, None)
    (output / "campaign.json").write_text(json.dumps(campaign, indent=2, sort_keys=True) + "\n")
    deployment = copy.deepcopy(deployment)
    deployment["campaign_name"] += "-4gpu-qualification"
    deployment["generation"]["world_size"] = 4
    deployment["storage"]["token_audit_modulus"] = 1
    if fs2_first:
        deployment["storage"]["spools"].reverse()
    deployment["campaign"] = {"path": str(output), "sha256": file_sha256(output / "campaign.json"),
                              "jobs": len(summaries), "attempts": campaign["attempts"], "ligands": campaign["ligands"]}
    deployment["qualification"] = {"parent_campaign_root": str(parent_root), "parent_campaign_sha256": PARENT_SHA256,
                                   "production_outputs": False}
    validate_qualification(deployment, campaign)
    (output / "qwen_v22_4xb200_qualification.yaml").write_text(yaml.safe_dump(deployment, sort_keys=False))
    return {"ligands": campaign["ligands"], "attempts": campaign["attempts"],
            "campaign_sha256": file_sha256(output / "campaign.json"), "output": str(output)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-root", type=Path, required=True)
    parser.add_argument("--production-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fs2-first", action="store_true")
    parser.add_argument("--tail-panel", action="store_true", help="Eight ligands spanning the largest 1,000-attempt production job")
    parser.add_argument("--full-job", type=int, help="Copy ranks 0..3 of one whole job for a zero-generation decoder memory preflight")
    args = parser.parse_args()
    print(json.dumps(derive(args.parent_root.resolve(), args.production_config.resolve(), args.output.resolve(),
                           fs2_first=args.fs2_first, tail_panel=args.tail_panel, full_job=args.full_job), indent=2))


if __name__ == "__main__":
    main()
