#!/usr/bin/env python3
"""Verify all staged final-generation inputs without allocating a GPU."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from prepare import _matching_weight, _repo_root, atomic_json, load_deployment, sha256
from v22_replay import VERSIONS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    repo = _repo_root()
    deployment_path = repo / "deployment/final_generation/qwen_v22_8xb200.yaml"
    deployment = load_deployment(deployment_path)
    campaign_path = args.campaign_root / "campaign.json"
    if sha256(campaign_path) != deployment["campaign"]["sha256"]:
        raise ValueError("Wrong production campaign")
    campaign = json.loads(campaign_path.read_text())
    files = {}
    for job in campaign["jobs"]:
        digest = sha256(args.campaign_root / job["path"])
        if digest != job["sha256"]:
            raise ValueError(f"Campaign job changed: {job['job_id']}")
        files[job["path"]] = digest
    versions = {name: importlib.metadata.version(name) for name in VERSIONS}
    if versions != VERSIONS:
        raise ValueError(f"Wrong generation environment: {versions}")
    stage = Path(deployment["v22"]["runtime_stage"])
    stage_manifest = json.loads((stage / "v22/stage_manifest.json").read_text())
    if stage_manifest["source_commit"] != deployment["v22"]["source_commit"]:
        raise ValueError("Wrong V22 source")
    for name, digest in stage_manifest["files"].items():
        if sha256(stage / "v22" / name) != digest:
            raise ValueError(f"Staged V22 source changed: {name}")
    resolved_path = stage / "resolved-production.json"
    resolved = json.loads(resolved_path.read_text())
    if (resolved["production_v22_stage_manifest_sha256"] != sha256(stage / "v22/stage_manifest.json")
            or sha256(Path(resolved["package_distribution_cache_path"])) != resolved["package_distribution_cache_sha256"]):
        raise ValueError("Resolved runtime source/cache changed")
    weight = _matching_weight(Path(resolved["model_path"]), deployment["v22"]["model_weight_sha256"])
    if sha256(Path(resolved["decoder_path"])) != deployment["v22"]["decoder_sha256"]:
        raise ValueError("Wrong decoder")
    mounts = {}
    for spool in deployment["storage"]["spools"]:
        mount = Path(spool["mount_point"])
        if not os.path.ismount(mount):
            raise ValueError(f"Missing mount: {mount}")
        free = shutil.disk_usage(mount).free
        required = spool["minimum_free_bytes"] + deployment["storage"]["concurrent_writer_reserve_bytes"]
        if free < required:
            raise ValueError(f"Insufficient spool headroom: {mount}")
        mounts[str(mount)] = {"free_bytes": free, "required_free_bytes": required,
                              "findmnt": subprocess.check_output(["findmnt", "-n", "-o", "SOURCE,FSTYPE,TARGET", "--target", str(mount)], text=True).strip()}
    dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True)
    if dirty:
        raise ValueError(f"Generation checkout is dirty: {dirty}")
    receipt = {"state": "passed", "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(),
               "deployment_sha256": sha256(deployment_path), "campaign_sha256": sha256(campaign_path),
               "campaign_jobs": files, "ligands": campaign["ligands"], "attempts": campaign["attempts"],
               "resolved_config_sha256": sha256(resolved_path), "versions": versions,
               "model_weight": str(weight), "model_weight_sha256": sha256(weight),
               "decoder_sha256": deployment["v22"]["decoder_sha256"], "mounts": mounts,
               "verified_at_unix": time.time()}
    atomic_json(args.output, receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
