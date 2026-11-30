#!/usr/bin/env python3
"""Reproduce the frozen million-attempt V22 experiment on its original four B200s."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

from prepare import _repo_root, atomic_json, sha256


EXPECTED_GPUS = {
    "d2f3002e-15ce-7958-2502-c098f51d32be",
    "b7b17fd3-ccea-a778-e3a0-9454cb18bf4f",
    "a816ed4d-c8e7-0d98-1ed3-abd298489994",
    "d94ca9c8-abd4-dfb2-3c62-bcf6320f9bb9",
}
VERSIONS = {
    "torch": "2.14.0", "vllm": "0.34.0", "transformers": "5.22.0",
    "tokenizers": "0.23.3", "rdkit": "2026.9.2", "numpy": "2.3.5",
    "pyarrow": "26.0.1",
}


def check_config(snapshot: dict, candidate: dict, root: Path) -> None:
    """Only relocate output: seeds, scientific settings and source remain frozen."""
    expected = {**snapshot, "optimization_root": str(root)}
    if candidate != expected:
        changed = sorted(k for k in set(expected) | set(candidate) if expected.get(k) != candidate.get(k))
        raise ValueError(f"Replay changed frozen settings: {changed}")


def prepare_replay(reference: Path, root: Path) -> dict:
    repo = _repo_root()
    provenance = json.loads((repo / "docs/b200_v22/provenance.json").read_text())
    for name, digest in provenance["frozen_payload"]["file_sha256"].items():
        if sha256(reference / name) != digest:
            raise ValueError(f"Frozen V22 payload changed: {name}")
    if root.exists() and any(root.iterdir()):
        raise ValueError("Replay destination must be empty")
    root.mkdir(parents=True, exist_ok=True)
    shutil.copytree(reference / "code-engine", root / "code-engine")
    (root / "slurm").mkdir()
    snapshot_path = repo / "docs/b200_v22/resolved-config.json"
    if sha256(snapshot_path) != provenance["resolved_config"]["sha256"]:
        raise ValueError("Historical resolved config changed")
    snapshot = json.loads(snapshot_path.read_text())
    config = {**snapshot, "optimization_root": str(root)}
    check_config(snapshot, config, root)
    atomic_json(root / "resolved.json", config)
    manifest = {name: sha256(root / name) for name in
                ["resolved.json", *[f"code-engine/{p.name}" for p in (root / "code-engine").iterdir() if p.is_file()]]}
    atomic_json(root / "replay_manifest.json", manifest)
    receipt = {"state": "staged", "reference": str(reference), "root": str(root),
               "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(),
               "manifest_sha256": sha256(root / "replay_manifest.json"),
               "allowed_config_differences": ["optimization_root"],
               "staged_at_unix": time.time()}
    atomic_json(root / "STAGED.json", receipt)
    return receipt


def run_replay(root: Path) -> dict:
    if (root / "REPLAY_REPORT.json").exists():
        raise ValueError("Refusing to overwrite a completed replay report")
    staged = json.loads((root / "STAGED.json").read_text())
    if sha256(root / "replay_manifest.json") != staged["manifest_sha256"]:
        raise ValueError("Replay manifest changed")
    manifest = json.loads((root / "replay_manifest.json").read_text())
    for name, digest in manifest.items():
        if sha256(root / name) != digest:
            raise ValueError(f"Replay staged file changed: {name}")
    config = json.loads((root / "resolved.json").read_text())
    snapshot = json.loads((_repo_root() / "docs/b200_v22/resolved-config.json").read_text())
    check_config(snapshot, config, root)
    versions = {name: importlib.metadata.version(name) for name in VERSIONS}
    if versions != VERSIONS or int(os.environ.get("SLURM_NTASKS", "0")) != 4:
        raise ValueError(f"Wrong replay environment/tasks: {versions}")
    devices = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,name", "--format=csv,noheader"], text=True)
    identities = [line.split(", ", 1) for line in devices.strip().splitlines()]
    if {uuid.removeprefix("GPU-") for uuid, _ in identities} != EXPECTED_GPUS or any("B200" not in name for _, name in identities):
        raise ValueError(f"Replay requires the original four physical B200s: {devices}")
    if shutil.disk_usage(root).free < config["storage_floor_bytes"] + 12_000_000_000:
        raise ValueError("Insufficient replay output headroom above storage floor")

    # Verify the original input/model/runtime deployment for this current job.
    source = Path(config["source_root"])
    deployment_path = source / config["deployment_manifest"]
    deployment = json.loads(deployment_path.read_text())
    verified = {}
    for name, digest in deployment["files"].items():
        path = source / name
        if path.is_symlink() or sha256(path) != digest:
            raise ValueError(f"Source deployment changed: {name}")
        verified[name] = {"sha256": digest, "bytes": path.stat().st_size}
    if sha256(Path(config["package_distribution_cache_path"])) != config["package_distribution_cache_sha256"]:
        raise ValueError("Historical metadata cache changed")
    atomic_json(root / f"VERIFIED-{os.environ['SLURM_JOB_ID']}.json", {
        "job_id": os.environ["SLURM_JOB_ID"], "code": manifest,
        "source_deployment_sha256": sha256(deployment_path), "source_files": verified,
        "versions": versions, "gpu_identity": identities,
        "free_bytes": shutil.disk_usage(root).free, "verified_at_unix": time.time(),
    })
    env = dict(os.environ)
    env.pop("SLURM_TRES_PER_TASK", None)
    command = ["srun", "--ntasks=4", "--gpus-per-task=1", "--gpu-bind=single:1",
               "--distribution=block:block", "--cpu-bind=cores", "--cpus-per-task=16",
               "--kill-on-bad-exit=1", f"--output={root}/slurm/generate-%j-%t.out",
               f"--error={root}/slurm/generate-%j-%t.err",
               str(_repo_root() / "scripts/b200_final_generation/v22_replay_slot.sh"), str(root)]
    began = time.perf_counter()
    subprocess.run(command, env=env, check=True)
    generation_wall = time.perf_counter() - began

    sys.path.insert(0, str(root / "code-engine"))
    from optimization_full_campaign import full_receipts
    workers, assignment = full_receipts(root, config)
    reference = Path(staged["reference"])
    reference_report = json.loads((reference / "OPTIMIZATION_REPORT.json").read_text())
    reference_run = next(row for row in reference_report["experiments"]
                         if row["name"] == config["experiment"]["name"])
    comparison_config = {
        "primary_manifest": str(source / "inputs/primary_1k.csv"), "primary_hash": config["primary_hash"],
        "reference": {"root": str(reference), "phase": config["experiment"]["name"]},
        "candidates": [{"root": str(root), "phase": config["experiment"]["name"]}],
        "compare_coordinates_on_identical_tokens": True, "output": str(root / "COMPARISON.json"),
    }
    atomic_json(root / "comparison-config.json", comparison_config)
    subprocess.run([sys.executable, str(root / "code-engine/compare_generated_tokens.py"), str(root / "comparison-config.json")], check=True)
    comparison = json.loads((root / "COMPARISON.json").read_text())["comparisons"][0]
    coords = comparison["coordinates_on_identical_tokens"]
    passed = (comparison["attempts"] == comparison["identical_token_sequences"] == 1_000_000
              and comparison["status_mismatches"] == 0
              and coords["paired_valid_identical_token_streams"] == coords["bitwise_equal_coordinate_streams"] == 992_301)
    report = {"state": "passed" if passed else "failed", "job_id": os.environ["SLURM_JOB_ID"],
              "generation_cold_wall_seconds": generation_wall, "reference_cold_wall_seconds": 471.8139554479858,
              "generation_slurm_step_seconds": generation_wall,
              "reference_slurm_step_seconds": reference_run["slurm_step_seconds"],
              "timing_ratio": generation_wall / reference_run["slurm_step_seconds"],
              "timing_scope": "srun generation step; excludes separate cache build, deployment verification, controller receipt checks and paired comparison",
              "metadata_cache_reused": True, "comparison": comparison,
              "attempts": sum(w["attempts"] for w in workers), "successes": sum(w["successes"] for w in workers),
              "gpu_assignment": assignment, "minimum_free_vram_fraction": min(w["minimum_free_vram_fraction"] for w in workers),
              "workers": workers, "staging": staged}
    atomic_json(root / "REPLAY_REPORT.json", report)
    if not passed:
        raise ValueError("V22 replay differs; see COMPARISON.json")
    return report


def verify_backup(root: Path) -> dict:
    report = json.loads((root / "REPLAY_REPORT.json").read_text())
    if report["state"] != "passed":
        raise ValueError("Only a passed replay can be marked transferred")
    staged = json.loads((root / "STAGED.json").read_text())
    if sha256(root / "replay_manifest.json") != staged["manifest_sha256"]:
        raise ValueError("Transferred replay manifest changed")
    for name, digest in json.loads((root / "replay_manifest.json").read_text()).items():
        if sha256(root / name) != digest:
            raise ValueError(f"Transferred replay source changed: {name}")
    config = json.loads((root / "resolved.json").read_text())
    attempts = 0
    ligands = set()
    for rank in range(4):
        directory = root / "workers" / f"rank-{rank}" / "results" / config["experiment"]["name"]
        complete = json.loads((directory / "COMPLETE.json").read_text())
        if len(complete["ordered_ligand_ids"]) != 250:
            raise ValueError("Transferred worker coverage changed")
        for ligand_id in complete["ordered_ligand_ids"]:
            receipt = json.loads((directory / f"{ligand_id}.json").read_text())
            if (ligand_id in ligands or receipt["attempts"] != 1000
                    or sha256(directory / f"{ligand_id}.npz") != receipt["sha256"]):
                raise ValueError(f"Transferred replay output changed: {ligand_id}")
            ligands.add(ligand_id)
            attempts += receipt["attempts"]
    if len(ligands) != 1000 or attempts != 1_000_000:
        raise ValueError("Transferred replay coverage changed")
    receipt = {"state": "verified_at_destination", "destination": str(root),
               "source": staged["root"], "ligands": len(ligands), "attempts": attempts,
               "replay_report_sha256": sha256(root / "REPLAY_REPORT.json"),
               "verified_at_unix": time.time()}
    atomic_json(root / "TRANSFER_VERIFIED.json", receipt)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "run", "verify-backup"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            if args.reference is None:
                parser.error("prepare requires --reference")
            report = prepare_replay(args.reference.resolve(), args.root.resolve())
        elif args.command == "run":
            report = run_replay(args.root.resolve())
        else:
            report = verify_backup(args.root.resolve())
        print(json.dumps({k: v for k, v in report.items() if k != "workers"}, indent=2), flush=True)
    except Exception as exc:
        if args.command == "run":
            atomic_json(args.root / "FAILED.json", {"error": repr(exc), "traceback": traceback.format_exc(), "at_unix": time.time()})
        raise


if __name__ == "__main__":
    main()
