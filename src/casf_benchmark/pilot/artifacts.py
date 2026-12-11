"""Content-addressed inference artifact inventory, staging, and verification."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Mapping

import yaml

from casf_benchmark.pilot.identity import file_sha256


class ArtifactError(RuntimeError):
    """An artifact manifest or staged artifact is invalid."""


def _canonical(payload: object) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _manifest_digest(payload: dict) -> str:
    unsigned = {key: value for key, value in payload.items() if key != "manifest_sha256"}
    return hashlib.sha256(_canonical(unsigned)).hexdigest()


def _safe_relative(value: str, label: str) -> PurePosixPath:
    path = PurePosixPath(value)
    if not value or path.is_absolute() or ".." in path.parts or "." in path.parts:
        raise ArtifactError(f"Unsafe {label}: {value!r}")
    return path


def _file_record(path: Path, relative: str) -> dict[str, object]:
    if path.is_symlink():
        raise ArtifactError(f"Artifact files must not be symlinks: {path}")
    if not path.is_file():
        raise ArtifactError(f"Artifact file is missing: {path}")
    return {
        "path": relative,
        "size_bytes": path.stat().st_size,
        "sha256": file_sha256(str(path)),
    }


def _inventory(path: Path, kind: str) -> list[dict[str, object]]:
    if kind == "file":
        return [_file_record(path, "")]
    if kind != "tree":
        raise ArtifactError(f"Artifact kind must be file or tree, got {kind!r}")
    if path.is_symlink() or not path.is_dir():
        raise ArtifactError(f"Artifact tree is missing or is a symlink: {path}")
    records = []
    for child in sorted(path.rglob("*")):
        if child.is_symlink():
            raise ArtifactError(f"Artifact trees must not contain symlinks: {child}")
        if child.is_file():
            records.append(_file_record(child, child.relative_to(path).as_posix()))
    if not records:
        raise ArtifactError(f"Artifact tree is empty: {path}")
    return records


def _artifact_digest(records: list[dict[str, object]]) -> str:
    return hashlib.sha256(_canonical(records)).hexdigest()


def materialize_artifact_manifest(
    spec_path: Path,
    output_path: Path,
    *,
    environment: Mapping[str, str] | None = None,
) -> dict:
    """Hash all declared source artifacts and write an immutable manifest."""
    environment = environment or os.environ
    spec = yaml.safe_load(Path(spec_path).read_text(encoding="utf-8"))
    if not isinstance(spec, dict) or int(spec.get("format_version", 0)) != 1:
        raise ArtifactError("Artifact inventory spec must have format_version: 1")
    artifacts = []
    seen_names: set[str] = set()
    seen_paths: set[str] = set()
    for declaration in spec.get("artifacts", []):
        name = str(declaration["logical_name"])
        relative_path = str(declaration["relative_path"])
        _safe_relative(relative_path, "artifact relative_path")
        if name in seen_names or relative_path in seen_paths:
            raise ArtifactError(f"Duplicate artifact declaration: {name} {relative_path}")
        seen_names.add(name)
        seen_paths.add(relative_path)
        source_env = str(declaration["source_env"])
        source_value = environment.get(source_env)
        if not source_value:
            raise ArtifactError(f"Set {source_env} to inventory {name}")
        source = Path(source_value).expanduser()
        records = _inventory(source, str(declaration["kind"]))
        artifacts.append(
            {
                "logical_name": name,
                "relative_path": relative_path,
                "kind": str(declaration["kind"]),
                "size_bytes": sum(int(item["size_bytes"]) for item in records),
                "sha256": _artifact_digest(records),
                "files": records,
                "source": {
                    "type": str(declaration["source_type"]),
                    "environment_variable": source_env,
                    "immutable_revision": str(declaration["immutable_revision"]),
                },
            }
        )
    if not artifacts:
        raise ArtifactError("Artifact inventory spec contains no artifacts")
    payload = {
        "format_version": 1,
        "bundle_name": str(spec["bundle_name"]),
        "bundle_version": str(spec["bundle_version"]),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "artifacts": artifacts,
        "total_size_bytes": sum(item["size_bytes"] for item in artifacts),
    }
    payload["manifest_sha256"] = _manifest_digest(payload)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".partial")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(output_path)
    return payload


def load_artifact_manifest(path: Path) -> dict:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if int(payload.get("format_version", 0)) != 1:
        raise ArtifactError("Unsupported artifact manifest format")
    expected = str(payload.get("manifest_sha256", ""))
    if not re.fullmatch(r"[0-9a-f]{64}", expected) or _manifest_digest(payload) != expected:
        raise ArtifactError("Artifact manifest checksum mismatch")
    names: set[str] = set()
    paths: set[str] = set()
    calculated_size = 0
    for artifact in payload.get("artifacts", []):
        name = str(artifact["logical_name"])
        relative = str(artifact["relative_path"])
        _safe_relative(relative, "artifact relative_path")
        if name in names or relative in paths:
            raise ArtifactError(f"Duplicate artifact in manifest: {name} {relative}")
        names.add(name)
        paths.add(relative)
        records = artifact.get("files", [])
        if not records or _artifact_digest(records) != artifact.get("sha256"):
            raise ArtifactError(f"Artifact record checksum mismatch: {name}")
        record_paths: set[str] = set()
        size = 0
        for record in records:
            record_path = str(record["path"])
            if record_path:
                _safe_relative(record_path, "artifact file path")
            if record_path in record_paths:
                raise ArtifactError(f"Duplicate file record in {name}: {record_path}")
            record_paths.add(record_path)
            if not re.fullmatch(r"[0-9a-f]{64}", str(record["sha256"])):
                raise ArtifactError(f"Invalid file checksum in {name}: {record_path}")
            size += int(record["size_bytes"])
        if size != int(artifact["size_bytes"]):
            raise ArtifactError(f"Artifact size summary mismatch: {name}")
        if artifact["kind"] == "file" and record_paths != {""}:
            raise ArtifactError(f"File artifact {name} must have one empty relative path")
        calculated_size += size
    if calculated_size != int(payload.get("total_size_bytes", -1)):
        raise ArtifactError("Artifact bundle total size mismatch")
    return payload


def _verify_one(base: Path, artifact: dict) -> None:
    if artifact["kind"] == "file":
        actual = _inventory(base, "file")
    else:
        actual = _inventory(base, "tree")
    if actual != artifact["files"]:
        raise ArtifactError(f"Artifact verification failed: {artifact['logical_name']}")


def verify_artifact_root(manifest_path: Path, artifact_root: Path) -> dict:
    manifest = load_artifact_manifest(manifest_path)
    artifact_root = Path(artifact_root)
    verified = []
    for artifact in manifest["artifacts"]:
        destination = artifact_root / str(artifact["relative_path"])
        _verify_one(destination, artifact)
        verified.append(str(artifact["logical_name"]))
    return {
        "status": "verified",
        "artifact_root": str(artifact_root.resolve()),
        "manifest_sha256": manifest["manifest_sha256"],
        "total_size_bytes": manifest["total_size_bytes"],
        "artifacts": verified,
    }


def _source_for(
    artifact: dict,
    *,
    source_root: str | None,
    environment: Mapping[str, str],
) -> str:
    if source_root:
        return f"{source_root.rstrip('/')}/{artifact['relative_path']}"
    env_name = str(artifact["source"]["environment_variable"])
    value = environment.get(env_name)
    if not value:
        raise ArtifactError(f"Set {env_name} to stage {artifact['logical_name']}")
    return value


def stage_artifacts(
    manifest_path: Path,
    artifact_root: Path,
    *,
    source_root: str | None = None,
    environment: Mapping[str, str] | None = None,
    rsync_binary: str = "rsync",
) -> dict:
    """Resumably rsync and atomically publish every verified artifact."""
    manifest = load_artifact_manifest(manifest_path)
    environment = environment or os.environ
    artifact_root = Path(artifact_root)
    artifact_root.mkdir(parents=True, exist_ok=True)
    partial_root = artifact_root / ".partial"
    staged = []
    reused = []
    for artifact in manifest["artifacts"]:
        relative = str(artifact["relative_path"])
        destination = artifact_root / relative
        if destination.exists():
            _verify_one(destination, artifact)
            reused.append(str(artifact["logical_name"]))
            continue
        partial = partial_root / relative
        partial.parent.mkdir(parents=True, exist_ok=True)
        source = _source_for(
            artifact, source_root=source_root, environment=environment
        )
        if artifact["kind"] == "tree":
            source = source.rstrip("/") + "/"
            partial.mkdir(parents=True, exist_ok=True)
            target = str(partial) + "/"
        else:
            target = str(partial)
        command = [
            rsync_binary,
            "-a",
            "--partial",
            "--append-verify",
            "--no-compress",
            source,
            target,
        ]
        completed = subprocess.run(command, capture_output=True, text=True)
        if completed.returncode != 0:
            raise ArtifactError(
                f"rsync failed for {artifact['logical_name']}: "
                f"{completed.stderr.strip()}"
            )
        _verify_one(partial, artifact)
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial.replace(destination)
        staged.append(str(artifact["logical_name"]))

    summary = verify_artifact_root(manifest_path, artifact_root)
    manifest_copy = artifact_root / "artifact_manifest.json"
    temporary = manifest_copy.with_suffix(".json.partial")
    temporary.write_bytes(Path(manifest_path).read_bytes())
    temporary.replace(manifest_copy)
    summary.update({"staged": staged, "reused": reused})
    return summary


def stage_registry_snapshot(
    manifest_path: Path,
    artifact_root: Path,
    *,
    repository: str,
    revision: str,
    token: str | None = None,
) -> dict:
    """Download an authorized immutable registry snapshot and verify it."""
    if not re.fullmatch(r"[0-9a-f]{40,64}", revision):
        raise ArtifactError("Registry revision must be an immutable commit hash")
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise ArtifactError("Registry mode requires huggingface-hub") from exc
    download_root = Path(artifact_root) / ".registry.partial"
    snapshot_download(
        repo_id=repository,
        revision=revision,
        local_dir=download_root,
        token=token,
    )
    result = stage_artifacts(
        manifest_path,
        artifact_root,
        source_root=str(download_root),
    )
    result.update({"registry_repository": repository, "registry_revision": revision})
    return result
