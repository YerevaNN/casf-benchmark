from __future__ import annotations

import importlib.util
import os
import subprocess
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(("allocation", "expected_code"), [
    ("JobId=1 AllocTRES=cpu=64,mem=128G,node=1,gres/gpu=4,gres/gpu:b200=4 State=RUNNING", 0),
    ("JobId=1 AllocTRES=cpu=128,mem=128G,node=1,gres/gpu=8,gres/gpu:b200=8 State=RUNNING", 2),
    ("JobId=1 ReqTRES=cpu=64,gres/gpu=4 State=PENDING", 2),
])
def test_loqi_four_way_launcher_rejects_exclusive_eight_gpu_allocation(allocation, expected_code):
    text = (REPO_ROOT / "scripts/inference_firebird_loqi_million_benchmark.sbatch").read_text()
    assert "#SBATCH --nodelist=b200-4c" in text
    start = text.index("casf_require_four_gpu_allocation() {")
    end = text.index("\n}\n", start) + 3
    command = text[start:end] + '\ncasf_require_four_gpu_allocation "$ALLOCATION_FIXTURE"'
    result = subprocess.run(["bash", "-c", command], env=dict(os.environ, ALLOCATION_FIXTURE=allocation), capture_output=True, text=True)
    assert result.returncode == expected_code
    if expected_code:
        assert "exactly four allocated GPUs" in result.stderr
    assert text.index('casf_require_four_gpu_allocation "$(scontrol') < text.index("nvidia-smi")


def _release_builder_module():
    path = REPO_ROOT / "scripts/build_firebird_release.py"
    spec = importlib.util.spec_from_file_location("build_firebird_release", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_firebird_release_carries_all_locked_environments() -> None:
    module = _release_builder_module()
    assert module.LOCKED_ENVIRONMENTS == ("qwen-hf", "qwen-vllm", "loqi")
    assert module.PYTHON310_VERSION == "3.10.20"


def test_release_builder_reuses_immutable_bytes_with_hardlinks(tmp_path: Path) -> None:
    module = _release_builder_module()
    source = tmp_path / "source.tar.zst"
    destination = tmp_path / "release" / "source.tar.zst"
    source.write_bytes(b"sealed archive bytes")
    module._link_or_copy(source, destination)
    assert destination.read_bytes() == source.read_bytes()
    assert os.stat(destination).st_ino == os.stat(source).st_ino


def test_firebird_stage_runs_gpu_preflight_and_valid_smokes() -> None:
    script = REPO_ROOT / "scripts/inference_firebird_stage_release.sbatch"
    subprocess.run(["bash", "-n", str(script)], check=True)
    text = script.read_text()
    assert "for environment in qwen-hf qwen-vllm loqi" in text
    assert "cpython-3.10.20-linux-x86_64-gnu.tar.zst" in text
    assert "ubuntu-noble-gcc13.tar.zst" in text
    assert "cuda-13.0.88-toolchain.tar.zst" in text
    assert "CASF_CUDA_TOOLCHAIN_ROOT" in text
    assert "inference_firebird_toolchain_env.sh" in text
    assert "preflight_evidence=validated" in text
    assert "captured_json=" in text
    assert text.count(" smoke-generation ") == 2
    assert "--method qwen_1p7b_fsq" in text
    assert "--method loqi" in text
    assert "PREFLIGHT_COMPLETE" in text


def test_firebird_stage_refuses_unsafe_shared_storage_extractions() -> None:
    script = REPO_ROOT / "scripts/inference_firebird_stage_release.sbatch"
    text = script.read_text()
    assert "CASF_SHARED_STORAGE_FREE_FLOOR_BYTES:-34359738368" in text
    assert "require_extraction_space" in text
    assert "archive_payload_bytes" in text
    assert "Refusing %s extraction before writing" in text
    assert "stale partial installs exist" in text
    assert text.count("remove_replaced_install") == 6
    assert "assert_free_floor \"${install_root}\" before-environment-sync" in text
    assert "tree_access_issue" in text


def test_firebird_launchers_enforce_shared_project_storage() -> None:
    helper = REPO_ROOT / "scripts/inference_firebird_shared_storage_env.sh"
    subprocess.run(["bash", "-n", str(helper)], check=True)
    helper_text = helper.read_text()
    assert 'casf_project_root}" != "/mnt/fs2/casf-chembl34"' in helper_text
    assert "findmnt -n -o TARGET" in helper_text
    assert 'expected_install_root="${casf_project_root}/node-runtime/b200-4c"' in helper_text
    assert 'export HOME="${job_runtime_root}/home"' in helper_text
    assert 'export TMPDIR="${job_runtime_root}/tmp"' in helper_text
    assert "casf_verify_writable_directory" in helper_text

    launcher_names = (
        "inference_firebird_stage_release.sbatch",
        "inference_firebird_tuning_stage.sbatch",
        "inference_eight_gpu_production.sbatch",
        "inference_production_node.sh",
        "inference_worker_slot.sh",
        "inference_firebird_tuning_slot.sh",
    )
    for name in launcher_names:
        launcher = REPO_ROOT / "scripts" / name
        subprocess.run(["bash", "-n", str(launcher)], check=True)
        text = launcher.read_text()
        assert "inference_firebird_shared_storage_env.sh" in text
        assert "/home/hrant" not in text
    for name in (
        "inference_firebird_stage_release.sbatch",
        "inference_firebird_tuning_stage.sbatch",
        "inference_eight_gpu_production.sbatch",
    ):
        assert "#SBATCH --chdir=/mnt/fs2/casf-chembl34" in (
            REPO_ROOT / "scripts" / name
        ).read_text()


def test_firebird_runtime_launchers_source_locked_toolchain() -> None:
    helper = REPO_ROOT / "scripts/inference_firebird_toolchain_env.sh"
    subprocess.run(["bash", "-n", str(helper)], check=True)
    text = helper.read_text()
    assert 'export CC="${toolchain_root}/usr/bin/gcc-13"' in text
    assert 'export CUDA_HOME="${cuda_toolchain_root}/nvidia/cu13"' in text
    assert 'export CUDA_PATH="${CUDA_HOME}"' in text
    assert '"${cuda_toolchain_root}/nvidia/cu13/bin/nvcc"' in text
    assert "GCC_EXEC_PREFIX" in text
    assert "TRITON_CACHE_DIR" in text
    for name in (
        "inference_firebird_tuning_stage.sbatch",
        "inference_production_node.sh",
    ):
        launcher = (REPO_ROOT / "scripts" / name).read_text()
        assert 'source "${repo_root}/scripts/inference_firebird_toolchain_env.sh"' in launcher
        assert "env -u SLURM_TRES_PER_TASK" in launcher
