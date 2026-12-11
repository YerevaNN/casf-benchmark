#!/usr/bin/env python3
"""Submit a disk-safe one-at-a-time Slurm array for all or selected campaign jobs."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--campaign-root", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--jobs", help="Slurm array expression; default is every planned job")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    repo = args.repo.resolve()
    campaign = json.loads((args.campaign_root / "campaign.json").read_text(encoding="utf-8"))
    job_ids = [int(job["job_id"]) for job in campaign["jobs"]]
    if job_ids != list(range(len(job_ids))):
        raise SystemExit("Campaign job IDs are not contiguous from zero")
    array = args.jobs or f"0-{job_ids[-1]}"
    if "%" not in array:
        array += "%1"
    exports = ",".join(
        [
            "ALL",
            f"CASF_REPO_ROOT={repo}",
            f"CASF_CAMPAIGN_ROOT={args.campaign_root.resolve()}",
            f"CASF_RUN_ID={args.run_id}",
        ]
    )
    command = [
        "sbatch",
        "--parsable",
        f"--array={array}",
        f"--export={exports}",
        str(repo / "scripts/b200_final_generation/final_generation_8xb200.sbatch"),
    ]
    print(" ".join(command))
    if not args.dry_run:
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
