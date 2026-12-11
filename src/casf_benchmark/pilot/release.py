"""Immutable release-bundle assembly and clean source-clone rehearsal."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

from casf_benchmark.pilot.artifacts import (
    load_artifact_manifest,
    verify_artifact_root,
)
from casf_benchmark.pilot.identity import file_sha256
from casf_benchmark.pilot.workload import validate_workload


class ReleaseError(RuntimeError):
    """A release bundle is incomplete, mutable, or inconsistent."""


def _run(command: list[str], *, cwd: Path) -> str:
    completed = subprocess.run(command, cwd=cwd, capture_output=True, text=True)
    if completed.returncode != 0:
        message = completed.stderr.strip() or completed.stdout.strip()
        raise ReleaseError(f"Command failed ({' '.join(command)}): {message}")
    return completed.stdout.strip()


def _safe_relative(value: str) -> PurePosixPath:
    path = PurePosixPath(value)
    if (
        not value
        or "\\" in value
        or path.is_absolute()
        or any(part in {"", ".", ".."} for part in path.parts)
    ):
        raise ReleaseError(f"Unsafe release path: {value!r}")
    return path


def _inventory(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or int(payload.get("format_version", 0)) != 1:
        raise ReleaseError("Release inventory must have format_version: 1")
    files = payload.get("files")
    if not isinstance(files, list) or not files:
        raise ReleaseError("Release inventory must declare files")
    normalized = [str(_safe_relative(str(value))) for value in files]
    if len(normalized) != len(set(normalized)):
        raise ReleaseError("Release inventory paths must be unique")
    payload["files"] = normalized
    return payload


def _tracked_files(repo_root: Path, declarations: list[str]) -> list[str]:
    found: set[str] = set()
    for declaration in declarations:
        output = _run(
            ["git", "ls-files", "-z", "--", declaration], cwd=repo_root
        )
        matches = [value for value in output.split("\0") if value]
        if not matches:
            raise ReleaseError(f"Release inventory path is not tracked: {declaration}")
        found.update(matches)
    return sorted(found)


def _copy_file(source: Path, destination: Path, *, mode: str) -> None:
    if source.is_symlink() or not source.is_file():
        raise ReleaseError(f"Release source must be a regular file: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if mode == "hardlink":
        os.link(source, destination)
    elif mode == "copy":
        shutil.copy2(source, destination)
    else:
        raise ReleaseError(f"Unsupported release copy mode: {mode}")


def _release_files(root: Path) -> list[Path]:
    files = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ReleaseError(f"Release bundles must not contain symlinks: {path}")
        if path.is_file():
            files.append(path)
    return files


def _write_json(path: Path, payload: object) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def build_release_bundle(
    *,
    repo_root: Path,
    artifact_root: Path,
    artifact_manifest_path: Path,
    inventory_path: Path,
    output: Path,
    remote_name: str,
    release_ref: str,
    uv_version: str,
    artifact_mode: str = "copy",
    production_population_name: str | None = None,
    production_population_count: int | None = None,
    production_workload_path: Path | None = None,
) -> dict[str, Any]:
    """Build one atomically published release directory from committed inputs."""
    repo_root = repo_root.resolve()
    artifact_root = artifact_root.resolve()
    output = output.resolve()
    partial = output.with_name(output.name + ".partial")
    if output.exists() or partial.exists():
        raise ReleaseError(f"Release output or partial already exists: {output}")
    status = _run(["git", "status", "--porcelain"], cwd=repo_root)
    if status:
        raise ReleaseError("Release source worktree must be clean")
    commit = _run(["git", "rev-parse", "HEAD"], cwd=repo_root)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/-]*", release_ref):
        raise ReleaseError(f"Unsafe release ref: {release_ref!r}")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", remote_name):
        raise ReleaseError(f"Unsafe remote name: {remote_name!r}")
    ref_commit = _run(["git", "rev-parse", f"{release_ref}^{{commit}}"], cwd=repo_root)
    if commit != ref_commit:
        raise ReleaseError(f"Release ref {release_ref} does not resolve to HEAD")
    remote_url = _run(["git", "remote", "get-url", remote_name], cwd=repo_root)
    inventory = _inventory(inventory_path)
    tracked = _tracked_files(repo_root, inventory["files"])
    artifact_manifest = load_artifact_manifest(artifact_manifest_path)
    verify_artifact_root(artifact_manifest_path, artifact_root)
    production_inputs = (
        production_population_name,
        production_population_count,
        production_workload_path,
    )
    if any(value is not None for value in production_inputs) and not all(
        value is not None for value in production_inputs
    ):
        raise ReleaseError(
            "Production population name, count, and workload are all-or-none"
        )
    production_population = None
    production_workload = None
    production_summary = None
    if production_workload_path is not None:
        if not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_.-]*", str(production_population_name)
        ):
            raise ReleaseError("Unsafe production population name")
        if int(production_population_count) < 1:
            raise ReleaseError("Production population count must be positive")
        production_workload_path = Path(production_workload_path).resolve()
        if (
            production_workload_path.is_symlink()
            or not production_workload_path.is_file()
        ):
            raise ReleaseError("Production workload must be a regular file")
        production_summary = validate_workload(production_workload_path)
        observed_targets = sum(
            int(tier["targets"])
            for tier in production_summary.get("by_tier", {}).values()
        )
        if observed_targets != int(production_population_count):
            raise ReleaseError(
                "Production workload target count does not match the population: "
                f"{observed_targets} != {production_population_count}"
            )
        production_population = {
            "name": str(production_population_name),
            "count": int(production_population_count),
        }

    partial.mkdir(parents=True)
    release_files_root = partial / "release_files"
    for relative in tracked:
        _copy_file(repo_root / relative, release_files_root / relative, mode="copy")

    if production_workload_path is not None:
        bundled_workload = partial / "workloads" / "production.csv"
        _copy_file(production_workload_path, bundled_workload, mode="copy")
        bundled_summary = partial / "workloads" / "production.summary.json"
        _write_json(bundled_summary, production_summary)
        production_workload = {
            "path": "workloads/production.csv",
            "sha256": file_sha256(str(bundled_workload)),
            "size_bytes": bundled_workload.stat().st_size,
            "summary_path": "workloads/production.summary.json",
            "summary_sha256": file_sha256(str(bundled_summary)),
            "budget_policy_version": production_summary["budget_policy_version"],
            "budget_policy_sha256": production_summary["budget_policy_sha256"],
            "targets": int(production_population_count),
        }

    bundled_artifacts = partial / "artifacts"
    for artifact in artifact_manifest["artifacts"]:
        base = artifact_root / str(artifact["relative_path"])
        for record in artifact["files"]:
            source = base if not record["path"] else base / str(record["path"])
            destination_base = bundled_artifacts / str(artifact["relative_path"])
            destination = (
                destination_base
                if not record["path"]
                else destination_base / str(record["path"])
            )
            _copy_file(source, destination, mode=artifact_mode)
    shutil.copy2(artifact_manifest_path, bundled_artifacts / "artifact_manifest.json")
    verify_artifact_root(bundled_artifacts / "artifact_manifest.json", bundled_artifacts)

    bundle_path = partial / "source.bundle"
    _run(
        ["git", "bundle", "create", str(bundle_path), release_ref], cwd=repo_root
    )
    _run(["git", "bundle", "verify", str(bundle_path)], cwd=repo_root)

    payload_records = []
    for path in _release_files(partial):
        relative = path.relative_to(partial).as_posix()
        payload_records.append(
            {
                "path": relative,
                "size_bytes": path.stat().st_size,
                "sha256": file_sha256(str(path)),
            }
        )
    manifest = {
        "format_version": 1,
        "release_name": str(inventory["release_name"]),
        "release_version": int(inventory["release_version"]),
        "status": "draft_pending_required_runtime_evidence",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": {
            "remote_name": remote_name,
            "remote_url": remote_url,
            "release_ref": release_ref,
            "commit": commit,
            "bundle": "source.bundle",
        },
        "uv_version": uv_version,
        "artifact_manifest_sha256": artifact_manifest["manifest_sha256"],
        "artifact_size_bytes": int(artifact_manifest["total_size_bytes"]),
        "artifact_copy_mode": artifact_mode,
        "production_population": production_population,
        "production_workload": production_workload,
        "payload_files": payload_records,
        "sha256sums_excludes": ["SHA256SUMS"],
    }
    manifest_path = partial / "release_manifest.json"
    _write_json(manifest_path, manifest)

    checksum_records = []
    for path in _release_files(partial):
        relative = path.relative_to(partial).as_posix()
        checksum_records.append((relative, file_sha256(str(path))))
    (partial / "SHA256SUMS").write_text(
        "".join(f"{digest}  {relative}\n" for relative, digest in checksum_records)
    )
    partial.replace(output)
    return verify_release_bundle(output)


def verify_release_bundle(root: Path) -> dict[str, Any]:
    root = root.resolve()
    manifest_path = root / "release_manifest.json"
    sums_path = root / "SHA256SUMS"
    if not manifest_path.is_file() or not sums_path.is_file():
        raise ReleaseError("Release manifest or SHA256SUMS is missing")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if int(manifest.get("format_version", 0)) != 1:
        raise ReleaseError("Unsupported release manifest format")
    expected: dict[str, str] = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
        if not match:
            raise ReleaseError(f"Invalid SHA256SUMS line: {line!r}")
        relative = str(_safe_relative(match.group(2)))
        if relative in expected:
            raise ReleaseError(f"Duplicate SHA256SUMS path: {relative}")
        expected[relative] = match.group(1)
    actual_files = {
        path.relative_to(root).as_posix()
        for path in _release_files(root)
        if path.relative_to(root).as_posix() != "SHA256SUMS"
    }
    if actual_files != set(expected):
        raise ReleaseError("SHA256SUMS does not cover exactly every release file")
    for relative, digest in expected.items():
        if file_sha256(str(root / relative)) != digest:
            raise ReleaseError(f"Release checksum mismatch: {relative}")
    payload = manifest.get("payload_files")
    if not isinstance(payload, list):
        raise ReleaseError("Release manifest payload_files is invalid")
    payload_paths = [str(_safe_relative(str(item["path"]))) for item in payload]
    if len(payload_paths) != len(set(payload_paths)):
        raise ReleaseError("Release manifest contains duplicate payload paths")
    manifest_payload = {
        relative: (int(item["size_bytes"]), str(item["sha256"]))
        for relative, item in zip(payload_paths, payload)
    }
    expected_payload = set(expected) - {"release_manifest.json"}
    if set(manifest_payload) != expected_payload:
        raise ReleaseError("Release manifest does not describe the exact payload")
    for relative, (size, digest) in manifest_payload.items():
        if size != (root / relative).stat().st_size or digest != expected[relative]:
            raise ReleaseError(f"Release manifest payload mismatch: {relative}")
    bundle_relative = str(_safe_relative(str(manifest["source"]["bundle"])))
    heads = _run(
        ["git", "bundle", "list-heads", str(root / bundle_relative)], cwd=root
    )
    if not any(
        line.split(maxsplit=1)[0] == manifest["source"]["commit"]
        for line in heads.splitlines()
        if line.strip()
    ):
        raise ReleaseError("Source bundle does not advertise the release commit")
    artifact_summary = verify_artifact_root(
        root / "artifacts" / "artifact_manifest.json", root / "artifacts"
    )
    if artifact_summary["manifest_sha256"] != manifest["artifact_manifest_sha256"]:
        raise ReleaseError("Release and artifact manifests disagree")
    return {
        "status": "verified",
        "release_root": str(root),
        "release_commit": manifest["source"]["commit"],
        "release_ref": manifest["source"]["release_ref"],
        "remote_url": manifest["source"]["remote_url"],
        "file_count": len(expected),
        "artifact_size_bytes": artifact_summary["total_size_bytes"],
        "release_size_bytes": sum((root / path).stat().st_size for path in expected),
    }


def rehearse_source_clone(*, release_root: Path, destination: Path) -> dict[str, Any]:
    """Verify a release and clone its exact bundled commit without external access."""
    release_root = release_root.resolve()
    destination = destination.resolve()
    if destination.exists():
        raise ReleaseError(f"Rehearsal clone destination already exists: {destination}")
    verification = verify_release_bundle(release_root)
    manifest = json.loads(
        (release_root / "release_manifest.json").read_text(encoding="utf-8")
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    _run(
        ["git", "clone", str(release_root / "source.bundle"), str(destination)],
        cwd=destination.parent,
    )
    commit = str(manifest["source"]["commit"])
    _run(["git", "checkout", "--detach", commit], cwd=destination)
    observed = _run(["git", "rev-parse", "HEAD"], cwd=destination)
    status = _run(["git", "status", "--porcelain"], cwd=destination)
    if observed != commit or status:
        raise ReleaseError("Rehearsal clone is not the clean release commit")
    return {
        **verification,
        "status": "source_clone_rehearsed",
        "clone": str(destination),
        "clone_commit": observed,
    }
