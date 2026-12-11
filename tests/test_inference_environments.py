from __future__ import annotations

import hashlib
import json
import tomllib
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def _project(name: str) -> dict:
    return tomllib.loads((REPO_ROOT / f"envs/{name}/pyproject.toml").read_text())


def _lock(name: str) -> dict:
    return tomllib.loads((REPO_ROOT / f"envs/{name}/uv.lock").read_text())


def _packages(name: str) -> dict[str, dict]:
    return {package["name"]: package for package in _lock(name)["package"]}


def test_uv_projects_pin_python_uv_and_incompatible_torch_stacks():
    expected = {
        "qwen-hf": ("3.10.20", "2.13.0"),
        "qwen-vllm": ("3.12.3", "2.14.0"),
        "loqi": ("3.12.3", "2.12.0"),
    }
    for name, (python, torch) in expected.items():
        project = _project(name)
        lock = _lock(name)
        packages = _packages(name)
        assert (REPO_ROOT / f"envs/{name}/.python-version").read_text().strip() == python
        assert project["tool"]["uv"]["required-version"] == "==0.11.3"
        assert lock["requires-python"] == project["project"]["requires-python"]
        assert packages["torch"]["version"] == torch
        # PyPI's Linux PyTorch distributions are modular CUDA wheels. Requiring
        # these packages guards against accidentally resolving a CPU-only stack.
        assert packages["cuda-toolkit"]["version"].startswith("13.0.")
        assert "nvidia-cudnn-cu13" in packages
        assert "nvidia-nccl-cu13" in packages


def test_vllm_and_loqi_are_locked_to_engine_specific_versions():
    vllm = _packages("qwen-vllm")
    assert vllm["vllm"]["version"] == "0.34.0"
    assert vllm["transformers"]["version"] == "5.22.0"
    assert vllm["tokenizers"]["version"] == "0.23.3"

    loqi = _packages("loqi")
    assert loqi["megalodon"]["source"]["git"].endswith(
        "#3f1c3fe015ca07b0d7f907d8f6ebc4b5dea7ba83"
    )
    expected_pyg = {
        "pyg-lib": "0.7.0+pt212cu132",
        "torch-scatter": "2.1.2+pt212cu132",
        "torch-sparse": "0.6.18+pt212cu132",
    }
    for package, version in expected_pyg.items():
        assert loqi[package]["version"] == version
        assert loqi[package]["source"]["registry"] == (
            "https://data.pyg.org/whl/torch-2.12.0+cu132.html"
        )


def test_minimal_molgen_source_manifest_is_content_addressed():
    path = REPO_ROOT / "deployment/source_manifests/molgen3d_inference_v1.json"
    manifest = json.loads(path.read_text())
    assert manifest["upstream_commit"] == (
        "8c5bb57063c607354648ecc3b2565bab1b7fcbbe"
    )
    assert set(manifest["files"]) == {
        "src/molgen3D/data_processing/fsq.py",
        "src/molgen3D/data_processing/smiles_encoder_decoder.py",
        "src/molgen3D/data_processing/smiles_encoder_decoder_fsq.py",
    }
    assert all(len(value) == 64 for value in manifest["files"].values())
    assert all(int(value, 16) >= 0 for value in manifest["files"].values())
    assert not any("/mnt/weka" in value for value in manifest.values() if isinstance(value, str))


def test_lock_files_are_nonempty_content_addressable_inputs():
    hashes = set()
    for name in ("qwen-hf", "qwen-vllm", "loqi"):
        payload = (REPO_ROOT / f"envs/{name}/uv.lock").read_bytes()
        assert len(payload) > 10_000
        hashes.add(hashlib.sha256(payload).hexdigest())
    assert len(hashes) == 3
