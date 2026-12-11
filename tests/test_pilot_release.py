from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from casf_benchmark.pilot.artifacts import materialize_artifact_manifest
from casf_benchmark.pilot.release import (
    ReleaseError,
    build_release_bundle,
    rehearse_source_clone,
    verify_release_bundle,
)


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()


def _fixture(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "release")
    _git(repo, "config", "user.email", "release-test@example.invalid")
    _git(repo, "config", "user.name", "Release Test")
    (repo / "envs").mkdir()
    (repo / "envs" / "uv.lock").write_text("lock\n")
    inventory = repo / "release_inventory.yaml"
    inventory.write_text(
        "format_version: 1\n"
        "release_name: test-release\n"
        "release_version: 1\n"
        "files:\n"
        "  - envs\n"
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "release fixture")
    _git(repo, "remote", "add", "origin", "ssh://example.invalid/test.git")

    source = tmp_path / "source.bin"
    source.write_bytes(b"model-bytes")
    spec = tmp_path / "artifact_spec.yaml"
    spec.write_text(
        "format_version: 1\n"
        "bundle_name: test\n"
        "bundle_version: 1\n"
        "artifacts:\n"
        "  - logical_name: model\n"
        "    relative_path: models/model.bin\n"
        "    kind: file\n"
        "    source_env: TEST_MODEL\n"
        "    source_type: fixture\n"
        "    immutable_revision: fixture-v1\n"
    )
    manifest = tmp_path / "artifact_manifest.json"
    materialize_artifact_manifest(
        spec, manifest, environment={"TEST_MODEL": str(source)}
    )
    artifacts = tmp_path / "artifacts"
    model = artifacts / "models" / "model.bin"
    model.parent.mkdir(parents=True)
    model.write_bytes(source.read_bytes())
    return repo, inventory, manifest, artifacts


def test_release_bundle_is_exact_and_source_clone_is_rehearsable(tmp_path: Path):
    repo, inventory, manifest, artifacts = _fixture(tmp_path)
    release = tmp_path / "release"
    report = build_release_bundle(
        repo_root=repo,
        artifact_root=artifacts,
        artifact_manifest_path=manifest,
        inventory_path=inventory,
        output=release,
        remote_name="origin",
        release_ref="release",
        uv_version="0.11.3",
        artifact_mode="hardlink",
    )
    assert report["status"] == "verified"
    release_manifest = json.loads((release / "release_manifest.json").read_text())
    assert release_manifest["source"]["commit"] == _git(repo, "rev-parse", "HEAD")
    assert release_manifest["production_population"] is None
    assert not any(path.is_symlink() for path in release.rglob("*"))

    clone_report = rehearse_source_clone(
        release_root=release, destination=tmp_path / "isolated" / "repo"
    )
    assert clone_report["status"] == "source_clone_rehearsed"
    assert clone_report["clone_commit"] == release_manifest["source"]["commit"]


def test_release_verification_rejects_payload_corruption(tmp_path: Path):
    repo, inventory, manifest, artifacts = _fixture(tmp_path)
    release = tmp_path / "release"
    build_release_bundle(
        repo_root=repo,
        artifact_root=artifacts,
        artifact_manifest_path=manifest,
        inventory_path=inventory,
        output=release,
        remote_name="origin",
        release_ref="release",
        uv_version="0.11.3",
        artifact_mode="copy",
    )
    (release / "release_files" / "envs" / "uv.lock").write_text("corrupt\n")
    with pytest.raises(ReleaseError, match="checksum mismatch"):
        verify_release_bundle(release)


def test_release_embeds_only_an_exact_selected_production_workload(tmp_path: Path):
    repo, inventory, manifest, artifacts = _fixture(tmp_path)
    production = (
        Path(__file__).resolve().parents[1]
        / "data/pilot/chembl34_v1/workload_smoke_tiered_v1.csv"
    )
    release = tmp_path / "release"
    report = build_release_bundle(
        repo_root=repo,
        artifact_root=artifacts,
        artifact_manifest_path=manifest,
        inventory_path=inventory,
        output=release,
        remote_name="origin",
        release_ref="release",
        uv_version="0.11.3",
        artifact_mode="copy",
        production_population_name="smoke_topology_states",
        production_population_count=10,
        production_workload_path=production,
    )
    assert report["status"] == "verified"
    release_manifest = json.loads((release / "release_manifest.json").read_text())
    assert release_manifest["production_population"] == {
        "name": "smoke_topology_states",
        "count": 10,
    }
    workload = release_manifest["production_workload"]
    assert workload["path"] == "workloads/production.csv"
    assert workload["targets"] == 10
    assert len(workload["sha256"]) == 64
    assert (release / workload["path"]).read_bytes() == production.read_bytes()
    assert (release / workload["summary_path"]).is_file()


def test_release_rejects_a_population_workload_count_mismatch(tmp_path: Path):
    repo, inventory, manifest, artifacts = _fixture(tmp_path)
    production = (
        Path(__file__).resolve().parents[1]
        / "data/pilot/chembl34_v1/workload_smoke_tiered_v1.csv"
    )
    with pytest.raises(ReleaseError, match="target count"):
        build_release_bundle(
            repo_root=repo,
            artifact_root=artifacts,
            artifact_manifest_path=manifest,
            inventory_path=inventory,
            output=tmp_path / "release",
            remote_name="origin",
            release_ref="release",
            uv_version="0.11.3",
            production_population_name="wrong_count",
            production_population_count=11,
            production_workload_path=production,
        )


def test_release_rehearsal_audits_imports_and_verified_offload() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    script = (
        repo_root / "scripts/inference_release_rehearsal.sbatch"
    ).read_text(encoding="utf-8")
    assert 'export PYTHONPATH=""' in script
    assert "PYTHONNOUSERSITE=1" in script
    assert "/mnt/weka/vtarasov/code/3DMolGen" in script
    assert "/mnt/weka/mbedrosian/codex_dir/loqi" in script
    assert '"${qwen_command}" offload' in script
    assert '--local-destination "${received_root}" --drain' in script
    assert '"${qwen_command}" verify-receipt' in script
    assert 'find "${received_root}/batches" -name COMPLETE' in script
