#!/usr/bin/env python3
"""Stage exact V22 sources and resolve a runtime config in the active environment."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml


V22_COMMIT = "b83a5137c8769c7d250f616da323a4f8fc3282f2"
CRITICAL_SETTINGS = (
    "active_sequences",
    "max_model_len",
    "max_num_batched_tokens",
    "gpu_memory_utilization",
    "enable_prefix_caching",
    "async_scheduling",
    "vllm_multiprocessing",
    "vllm_multiprocessing_method",
    "scheduler_cls",
    "metadata_cache_workers",
    "minimum_free_vram_fraction",
)
INDEX_CONTRACT = {
    "version": "chembl34-parent-isomeric-explicit-encodable-stereo-v4",
    "qwen_input": "/mnt/weka/mbedrosian/data/chembl_34/generation_index_v4_explicit_encodable_stereo/generation_smiles_qwen_compatible.smi",
    "molecules": 1_763_929,
    "line_format": "<canonical isomeric SMILES> <resolved_id>",
    "sha256": "dad7e67a62745b71065a9881614f860183be072d04b0ab54d80d90c11c54f91e",
    "resolved_id_prefix": "ch34_",
    "retain_resolved_id_with_every_conformer": True,
    "rdkit_version": "2026.09.2",
    "legacy_stereo_perception": False,
    "remove_explicit_hydrogens": False,
    "complete_master_structures": 1_769_245,
    "qwen_incompatible_omissions": 5_316,
    "assigned_stereo_note": (
        "Selected stereo is deterministic and reproducible; newly assigned stereo is not "
        "claimed to be experimentally confirmed."
    ),
    "compatibility_note": (
        "Omitted structures have stereochemistry that the current Qwen/FSQ vocabulary "
        "cannot represent; no stereochemistry was removed to force compatibility."
    ),
    "documentation": "/mnt/weka/mbedrosian/data/chembl_34/generation_index_v4_explicit_encodable_stereo/README.txt",
    "checksums_manifest": "/mnt/weka/mbedrosian/data/chembl_34/generation_index_v4_explicit_encodable_stereo/checksums.sha256",
}
CAMPAIGN_CONTRACT = {
    "path": "/mnt/weka/mbedrosian/data/chembl_34/final_generation_qwen_v22_campaign_v4_explicit_encodable_stereo",
    "sha256": "abdd7f7e039db0896a474090c7f42e57b75c87184754c7a20cd1f4cb3fb90630",
    "jobs": 66,
    "attempts": 1_272_210_150,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_deployment(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ValueError("Deployment config must have schema_version: 1")
    if payload.get("v22", {}).get("source_commit") != V22_COMMIT:
        raise ValueError("Deployment config does not pin the documented V22 source")
    index = payload.get("index", {})
    for key, expected in INDEX_CONTRACT.items():
        if index.get(key) != expected:
            raise ValueError(f"Final Qwen index contract changed for {key}")
    campaign = payload.get("campaign", {})
    for key, expected in CAMPAIGN_CONTRACT.items():
        if campaign.get(key) != expected:
            raise ValueError(f"Final Qwen campaign contract changed for {key}")
    generation = payload.get("generation", {})
    if generation.get("world_size") != 8:
        raise ValueError("Final deployment must use eight independent B200 workers")
    if generation.get("budgets_by_strict_rotatable_bonds") != {
        "0-2": 10,
        "3": 100,
        "4": 800,
        "5+": 1_000,
    }:
        raise ValueError("Final Qwen budget policy changed")
    return payload


def _git(repo: Path, *arguments: str) -> bytes:
    return subprocess.check_output(["git", *arguments], cwd=repo)


def stage_v22(repo: Path, destination: Path) -> dict[str, Any]:
    """Export Python sources from the exact V22 commit, never from branch HEAD."""
    provenance = json.loads((repo / "docs/b200_v22/provenance.json").read_text(encoding="utf-8"))
    expected = provenance["frozen_payload"]["file_sha256"]
    names = _git(repo, "ls-tree", "-r", "--name-only", V22_COMMIT, "scripts/b200_throughput").decode().splitlines()
    names = [name for name in names if name.endswith(".py")]
    if not names:
        raise ValueError("The exact V22 commit is unavailable; fetch full branch history first")
    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    files = {}
    for source_name in names:
        target = destination / Path(source_name).name
        content = _git(repo, "show", f"{V22_COMMIT}:{source_name}")
        digest = hashlib.sha256(content).hexdigest()
        documented = expected.get(f"code-engine/{target.name}")
        if documented is not None and digest != documented:
            raise ValueError(f"Documented V22 hash mismatch for {target.name}")
        if target.exists() and sha256(target) != digest:
            raise ValueError(f"Refusing to overwrite changed staged V22 source {target}")
        if not target.exists():
            target.write_bytes(content)
        files[target.name] = digest
    manifest = {
        "format_version": 1,
        "source_commit": V22_COMMIT,
        "files": files,
    }
    atomic_json(destination / "stage_manifest.json", manifest)
    return manifest


def _verify_effective_settings(deployment: dict[str, Any], resolved: dict[str, Any]) -> None:
    declared = deployment["v22"]["effective_settings"]
    for key in CRITICAL_SETTINGS:
        if resolved.get(key) != declared.get(key):
            raise ValueError(
                f"V22 effective setting {key} differs: snapshot={resolved.get(key)!r}, "
                f"deployment={declared.get(key)!r}"
            )
    if resolved.get("decoder_chunk") != declared.get("decoder_chunk"):
        raise ValueError("V22 decoder chunk differs")
    if resolved.get("decoder_graph") is not declared.get("decoder_graph"):
        raise ValueError("V22 decoder graph policy differs")


def _matching_weight(model_path: Path, expected: str) -> Path:
    candidates = sorted(model_path.glob("*.safetensors"))
    matches = [path for path in candidates if sha256(path) == expected]
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one V22 safetensors file with SHA256 {expected}, found {len(matches)}"
        )
    return matches[0]


def _prepare_metadata_cache(stage: Path, path: Path, workers: int) -> dict[str, Any]:
    if path.is_file():
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("python_prefix") == sys.prefix and payload.get("python_version") == sys.version:
            return {"path": str(path), "sha256": sha256(path), "reused": True}
    sys.path.insert(0, str(stage))
    try:
        module_path = stage / "package_distribution_cache.py"
        spec = importlib.util.spec_from_file_location("v22_package_distribution_cache", module_path)
        if spec is None or spec.loader is None:
            raise ValueError(f"Cannot load {module_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        result = module.prepare(path, workers=workers)
    finally:
        sys.path.remove(str(stage))
    result["reused"] = False
    return result


def resolve_runtime(
    *,
    repo: Path,
    deployment_path: Path,
    stage: Path,
    output: Path,
    model_path: Path | None = None,
    decoder_path: Path | None = None,
) -> dict[str, Any]:
    deployment = load_deployment(deployment_path)
    stage_manifest = json.loads((stage / "stage_manifest.json").read_text(encoding="utf-8"))
    if stage_manifest.get("source_commit") != V22_COMMIT:
        raise ValueError("Staged runtime is not exact V22")
    snapshot = repo / deployment["v22"]["resolved_config_snapshot"]
    resolved = json.loads(snapshot.read_text(encoding="utf-8"))
    _verify_effective_settings(deployment, resolved)
    model_path = Path(model_path or deployment["v22"]["model_path"]).resolve()
    decoder_path = Path(decoder_path or deployment["v22"]["decoder_path"]).resolve()
    weight = _matching_weight(model_path, deployment["v22"]["model_weight_sha256"])
    if sha256(decoder_path) != deployment["v22"]["decoder_sha256"]:
        raise ValueError("V22 CoordToken decoder checksum mismatch")
    cache_path = stage / "package-distributions.json"
    metadata = _prepare_metadata_cache(
        stage,
        cache_path,
        workers=int(deployment["v22"]["effective_settings"]["metadata_cache_workers"]),
    )
    resolved.update(
        {
            "model_path": str(model_path),
            "decoder_path": str(decoder_path),
            "package_distribution_cache_path": str(cache_path),
            "package_distribution_cache_sha256": metadata["sha256"],
            "optimization_root": str(stage.parent),
            "source_root": str(stage.parent),
            "storage_floor_bytes": 0,
            "production_v22_source_commit": V22_COMMIT,
            "production_v22_stage_manifest_sha256": sha256(stage / "stage_manifest.json"),
            "production_model_weight": str(weight),
        }
    )
    atomic_json(output, resolved)
    return {
        "resolved_config": str(output),
        "resolved_config_sha256": sha256(output),
        "metadata_cache": metadata,
        "model_weight": str(weight),
        "model_weight_sha256": sha256(weight),
        "decoder_sha256": sha256(decoder_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    stage_parser = subparsers.add_parser("stage")
    stage_parser.add_argument("--destination", type=Path, required=True)
    resolve = subparsers.add_parser("resolve")
    resolve.add_argument("--deployment", type=Path, required=True)
    resolve.add_argument("--stage", type=Path, required=True)
    resolve.add_argument("--output", type=Path, required=True)
    resolve.add_argument("--model-path", type=Path)
    resolve.add_argument("--decoder-path", type=Path)
    args = parser.parse_args()
    repo = _repo_root()
    if args.command == "stage":
        result = stage_v22(repo, args.destination)
    else:
        result = resolve_runtime(
            repo=repo,
            deployment_path=args.deployment,
            stage=args.stage,
            output=args.output,
            model_path=args.model_path,
            decoder_path=args.decoder_path,
        )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
