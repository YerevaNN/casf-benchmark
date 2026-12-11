"""Hardware, environment, artifact, workload, disk, and SSH preflight checks."""

from __future__ import annotations

import importlib.metadata
import json
import shutil
import subprocess
from pathlib import Path

from casf_benchmark.pilot.artifacts import verify_artifact_root
from casf_benchmark.pilot.identity import file_sha256
from casf_benchmark.pilot.workload import validate_workload


def run_preflight(
    *,
    method: str,
    artifact_manifest: Path,
    artifact_root: Path,
    workload: Path,
    lock_file: Path,
    spool: Path,
    minimum_free_bytes: int,
    require_cuda: bool,
    ssh_destination: str | None = None,
) -> dict:
    import torch

    artifact_summary = verify_artifact_root(artifact_manifest, artifact_root)
    workload_summary = validate_workload(workload)
    if not lock_file.is_file():
        raise FileNotFoundError(f"uv lock is missing: {lock_file}")
    if not spool.is_dir():
        raise FileNotFoundError(f"Spool directory is missing: {spool}")
    free_bytes = shutil.disk_usage(spool).free
    if free_bytes < minimum_free_bytes:
        raise RuntimeError(
            f"Spool has {free_bytes} free bytes, below required {minimum_free_bytes}"
        )
    cuda_available = torch.cuda.is_available()
    if require_cuda and not cuda_available:
        raise RuntimeError("CUDA is required but torch.cuda.is_available() is false")
    gpus = []
    if cuda_available:
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            gpus.append(
                {
                    "index": index,
                    "name": props.name,
                    "total_memory_bytes": props.total_memory,
                    "compute_capability": f"{props.major}.{props.minor}",
                }
            )

    versions = {
        "python": __import__("sys").version.split()[0],
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "casf-benchmark": importlib.metadata.version("casf-benchmark"),
    }
    method_checks: dict[str, object]
    if method == "qwen_1p7b_fsq":
        from transformers import AutoTokenizer

        from casf_benchmark.pilot.qwen import _import_molgen
        from casf_benchmark.pilot.qwen_contract import validate_custom_tokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            artifact_root / "qwen/tokenizer",
            trust_remote_code=True,
            local_files_only=True,
        )
        stop_id = validate_custom_tokenizer(tokenizer)
        modules = _import_molgen()
        versions.update(
            {
                "transformers": importlib.metadata.version("transformers"),
                "tokenizers": importlib.metadata.version("tokenizers"),
                "casf-molgen3d-inference": importlib.metadata.version(
                    "casf-molgen3d-inference"
                ),
            }
        )
        try:
            versions["vllm"] = importlib.metadata.version("vllm")
        except importlib.metadata.PackageNotFoundError:
            pass
        method_checks = {
            "custom_stop_token_id": stop_id,
            "fsq_decoder_import": modules["MolFSQModel"].__name__,
        }
    elif method == "loqi":
        import torch_scatter

        from casf_benchmark.pilot.loqi import _import_loqi

        device = torch.device("cuda" if cuda_available else "cpu")
        values = torch.tensor([1.0, 2.0, 3.0], device=device)
        indexes = torch.tensor([0, 0, 1], device=device)
        scattered = torch_scatter.scatter_add(values, indexes).cpu().tolist()
        if scattered != [3.0, 3.0]:
            raise RuntimeError(f"torch_scatter custom operator returned {scattered}")
        modules = _import_loqi()
        versions.update(
            {
                "megalodon": importlib.metadata.version("megalodon"),
                "torch-geometric": importlib.metadata.version("torch-geometric"),
                "pyg-lib": importlib.metadata.version("pyg-lib"),
                "torch-scatter": importlib.metadata.version("torch-scatter"),
                "torch-sparse": importlib.metadata.version("torch-sparse"),
            }
        )
        method_checks = {
            "torch_scatter_device": str(device),
            "torch_scatter_result": scattered,
            "loqi_model_import": modules["Graph3DInterpolantModel"].__name__,
        }
    else:
        raise ValueError(f"Unsupported preflight method: {method}")

    ssh = {"checked": False}
    if ssh_destination:
        completed = subprocess.run(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=10",
                ssh_destination,
                "true",
            ],
            capture_output=True,
            text=True,
            timeout=20,
        )
        if completed.returncode != 0:
            raise RuntimeError(f"SSH preflight failed: {completed.stderr.strip()}")
        ssh = {"checked": True, "destination": ssh_destination}

    return {
        "status": "ready",
        "method": method,
        "versions": versions,
        "cuda_available": cuda_available,
        "gpus": gpus,
        "artifact_manifest_sha256": artifact_summary["manifest_sha256"],
        "artifact_bytes": artifact_summary["total_size_bytes"],
        "workload": workload_summary,
        "workload_sha256": file_sha256(str(workload)),
        "uv_lock_sha256": file_sha256(str(lock_file)),
        "spool": str(spool.resolve()),
        "spool_free_bytes": free_bytes,
        "minimum_free_bytes": minimum_free_bytes,
        "method_checks": method_checks,
        "ssh": ssh,
    }
