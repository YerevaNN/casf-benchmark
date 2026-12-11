from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import yaml

from casf_benchmark.inference.cli import main as inference_main
from casf_benchmark.pilot.artifacts import (
    ArtifactError,
    load_artifact_manifest,
    materialize_artifact_manifest,
    stage_artifacts,
    verify_artifact_root,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def _fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    source = tmp_path / "sources"
    model = source / "model"
    model.mkdir(parents=True)
    (model / "config.json").write_text("config")
    (model / "weights.bin").write_bytes(b"weights" * 100)
    checkpoint = source / "decoder.ckpt"
    checkpoint.write_bytes(b"decoder" * 100)
    monkeypatch.setenv("TEST_MODEL", str(model))
    monkeypatch.setenv("TEST_DECODER", str(checkpoint))
    spec = {
        "format_version": 1,
        "bundle_name": "test-bundle",
        "bundle_version": "v1",
        "artifacts": [
            {
                "logical_name": "model",
                "relative_path": "qwen/model",
                "kind": "tree",
                "source_type": "test",
                "source_env": "TEST_MODEL",
                "immutable_revision": "abc123",
            },
            {
                "logical_name": "decoder",
                "relative_path": "qwen/decoder.ckpt",
                "kind": "file",
                "source_type": "test",
                "source_env": "TEST_DECODER",
                "immutable_revision": "def456",
            },
        ],
    }
    spec_path = tmp_path / "spec.yaml"
    spec_path.write_text(yaml.safe_dump(spec, sort_keys=False))
    manifest_path = tmp_path / "manifest.json"
    materialize_artifact_manifest(spec_path, manifest_path)
    return manifest_path, model, checkpoint


def test_resumable_staging_verifies_and_is_idempotent(tmp_path, monkeypatch):
    if shutil.which("rsync") is None:
        pytest.skip("rsync is unavailable")
    manifest_path, _model, _checkpoint = _fixture(tmp_path, monkeypatch)
    root = tmp_path / "artifact-root"
    partial = root / ".partial/qwen/model"
    partial.mkdir(parents=True)
    (partial / "weights.bin").write_bytes(b"weights" * 20)

    first = stage_artifacts(manifest_path, root)
    assert first["staged"] == ["model", "decoder"]
    assert first["reused"] == []
    assert (root / "artifact_manifest.json").read_bytes() == manifest_path.read_bytes()
    assert verify_artifact_root(manifest_path, root)["status"] == "verified"

    second = stage_artifacts(manifest_path, root)
    assert second["staged"] == []
    assert second["reused"] == ["model", "decoder"]


def test_corruption_manifest_tamper_and_symlinks_are_rejected(tmp_path, monkeypatch):
    manifest_path, model, _checkpoint = _fixture(tmp_path, monkeypatch)
    root = tmp_path / "artifact-root"
    stage_artifacts(manifest_path, root)
    (root / "qwen/model/weights.bin").write_bytes(b"corrupt")
    with pytest.raises(ArtifactError, match="verification failed"):
        verify_artifact_root(manifest_path, root)

    payload = json.loads(manifest_path.read_text())
    payload["artifacts"][0]["size_bytes"] += 1
    manifest_path.write_text(json.dumps(payload))
    with pytest.raises(ArtifactError, match="manifest checksum"):
        load_artifact_manifest(manifest_path)

    symlink_spec = tmp_path / "symlink.yaml"
    target = tmp_path / "target"
    target.write_text("data")
    (model / "link").symlink_to(target)
    symlink_spec.write_text(
        yaml.safe_dump(
            {
                "format_version": 1,
                "bundle_name": "bad",
                "bundle_version": "v1",
                "artifacts": [
                    {
                        "logical_name": "bad",
                        "relative_path": "bad",
                        "kind": "tree",
                        "source_type": "test",
                        "source_env": "TEST_MODEL",
                        "immutable_revision": "x",
                    }
                ],
            }
        )
    )
    with pytest.raises(ArtifactError, match="symlink"):
        materialize_artifact_manifest(symlink_spec, tmp_path / "bad.json")


def test_artifact_cli_inventory_stage_and_verify(tmp_path, monkeypatch, capsys):
    if shutil.which("rsync") is None:
        pytest.skip("rsync is unavailable")
    manifest_path, _model, _checkpoint = _fixture(tmp_path, monkeypatch)
    # Exercise inventory through the installed command as a separate output.
    spec_path = tmp_path / "spec.yaml"
    rebuilt = tmp_path / "rebuilt.json"
    assert inference_main(
        ["inventory-artifacts", "--spec", str(spec_path), "--output", str(rebuilt)]
    ) == 0
    assert '"bundle_name": "test-bundle"' in capsys.readouterr().out
    root = tmp_path / "staged"
    assert inference_main(
        [
            "stage-artifacts",
            "--manifest",
            str(manifest_path),
            "--artifact-root",
            str(root),
        ]
    ) == 0
    assert '"status": "verified"' in capsys.readouterr().out
    assert inference_main(
        [
            "verify-artifacts",
            "--manifest",
            str(manifest_path),
            "--artifact-root",
            str(root),
        ]
    ) == 0
    assert '"status": "verified"' in capsys.readouterr().out


def test_committed_artifact_manifest_has_no_machine_specific_source_paths():
    path = (
        REPO_ROOT
        / "deployment/artifact_manifests/chembl34_inference_artifacts_v1.json"
    )
    manifest = load_artifact_manifest(path)
    assert manifest["total_size_bytes"] == 6_246_416_777
    assert manifest["manifest_sha256"] == (
        "db56e885b8367a1cfb4e6d2000292171e23756eedfd81212bb6c341d1cb2a72e"
    )
    text = path.read_text()
    assert "/mnt/weka" not in text
    assert "/auto/home" not in text
