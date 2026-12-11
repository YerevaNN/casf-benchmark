#!/usr/bin/env python3
"""Assemble the checksummed offline Firebird release from verified YSU inputs."""

from __future__ import annotations

import argparse
import errno
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path


LOCKED_ENVIRONMENTS = ("qwen-hf", "qwen-vllm", "loqi")
PYTHON310_VERSION = "3.10.20"


def _link_or_copy(source: Path, destination: Path) -> None:
    """Reuse immutable release bytes without duplicating them on one filesystem."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise
        shutil.copy2(source, destination)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _hardlink_tree(source: Path, destination: Path, *, relocate_links: bool = False) -> None:
    source = source.resolve()
    for root, directories, files in os.walk(source):
        relative = Path(root).relative_to(source)
        target_root = destination / relative
        target_root.mkdir(parents=True, exist_ok=True)
        traversable = []
        for directory in directories:
            original = Path(root) / directory
            target = target_root / directory
            if original.is_symlink():
                link = Path(os.readlink(original))
                if relocate_links and link.is_absolute():
                    try:
                        link_relative = link.relative_to(source)
                    except ValueError as exc:
                        raise RuntimeError(
                            f"cache link escapes source: {original} -> {link}"
                        ) from exc
                    link = Path(os.path.relpath(destination / link_relative, target.parent))
                target.symlink_to(link, target_is_directory=True)
            else:
                target.mkdir(exist_ok=True)
                traversable.append(directory)
        directories[:] = traversable
        for name in files:
            original = Path(root) / name
            target = target_root / name
            if original.is_symlink():
                link = Path(os.readlink(original))
                if relocate_links and link.is_absolute():
                    try:
                        link_relative = link.relative_to(source)
                    except ValueError as exc:
                        raise RuntimeError(f"cache link escapes source: {original} -> {link}") from exc
                    link = Path(os.path.relpath(destination / link_relative, target.parent))
                target.symlink_to(link)
            else:
                os.link(original, target)


def _write_tree_archive(source: Path, archive: Path, *, compression_level: int) -> None:
    """Write a deterministic, symlink-preserving tar.zst for a directory tree."""
    tar = subprocess.Popen(
        [
            "tar",
            "--sort=name",
            "--mtime=@0",
            "--owner=0",
            "--group=0",
            "--numeric-owner",
            "-C",
            str(source.parent),
            "-cf",
            "-",
            source.name,
        ],
        stdout=subprocess.PIPE,
    )
    try:
        subprocess.run(
            ["zstd", "-T0", f"-{compression_level}", "-o", str(archive)],
            stdin=tar.stdout,
            check=True,
        )
    finally:
        if tar.stdout is not None:
            tar.stdout.close()
    if tar.wait() != 0:
        raise RuntimeError(f"archive creation failed for {source}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--workloads", type=Path, required=True)
    parser.add_argument("--uv-cache", type=Path, required=True)
    parser.add_argument("--uv-binary", type=Path, required=True)
    parser.add_argument(
        "--python310-root",
        type=Path,
        required=True,
        help="relocatable CPython 3.10.20 root used by the qwen-hf lock",
    )
    parser.add_argument(
        "--toolchain-archive",
        type=Path,
        required=True,
        help="checksummed Ubuntu Noble GCC 13 toolchain tar.zst",
    )
    parser.add_argument(
        "--cuda-toolchain-archive",
        type=Path,
        required=True,
        help="checksummed CUDA 13.0.88 JIT toolchain tar.zst",
    )
    parser.add_argument(
        "--reuse-environment-archives-from",
        type=Path,
        help=(
            "sealed Firebird release whose uv binary and immutable cache, Python, "
            "and toolchain archives should be reused byte-for-byte"
        ),
    )
    parser.add_argument("--release-id", default="firebird_b200_v1")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    repo = args.repo.resolve()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite release: {output}")
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True).strip():
        raise RuntimeError("release source tree must be clean")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    reuse_release = (
        args.reuse_environment_archives_from.resolve()
        if args.reuse_environment_archives_from is not None
        else None
    )
    reuse_release_id = None
    if reuse_release is not None:
        subprocess.run(
            ["sha256sum", "-c", "checksums.sha256"],
            cwd=reuse_release,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        reuse_manifest = json.loads((reuse_release / "release_manifest.json").read_text())
        reuse_release_id = reuse_manifest["release_id"]
    python310_root = args.python310_root.resolve()
    python310 = python310_root / "bin" / "python3.10"
    python310_version = subprocess.check_output(
        [str(python310), "-c", "import platform; print(platform.python_version())"],
        text=True,
    ).strip()
    if python310_version != PYTHON310_VERSION:
        raise RuntimeError(
            f"qwen-hf requires CPython {PYTHON310_VERSION}, got {python310_version}"
        )
    output.mkdir(parents=True)
    source = output / "source"
    source.mkdir()
    archive = source / "casf-tiered-inference-next.tar.zst"
    git = subprocess.Popen(["git", "archive", "--format=tar", commit], cwd=repo, stdout=subprocess.PIPE)
    zstd = subprocess.run(
        ["zstd", "-T0", "-10", "-o", str(archive)],
        stdin=git.stdout,
        check=True,
    )
    del zstd
    if git.stdout is not None:
        git.stdout.close()
    if git.wait() != 0:
        raise RuntimeError("git archive failed")
    _hardlink_tree(args.artifacts, output / "artifacts" / "chembl34_inference_v1")
    _hardlink_tree(args.workloads / "primary_1k", output / "workloads" / "primary_1k")
    _hardlink_tree(
        args.workloads / "optimization_100", output / "workloads" / "optimization_100"
    )
    locks = output / "environments" / "locks"
    locks.mkdir(parents=True)
    for name in LOCKED_ENVIRONMENTS:
        shutil.copy2(repo / "envs" / name / "uv.lock", locks / f"{name}.uv.lock")
        shutil.copy2(repo / "envs" / name / "pyproject.toml", locks / f"{name}.pyproject.toml")
    wheelhouse = output / "environments" / "wheelhouse"
    cache_archive = wheelhouse / "uv-cache.tar.zst"
    if reuse_release is not None:
        _link_or_copy(
            reuse_release / "environments" / "wheelhouse" / "uv-cache.tar.zst",
            cache_archive,
        )
    else:
        cache_tree = wheelhouse / "uv-cache"
        _hardlink_tree(args.uv_cache, cache_tree, relocate_links=True)
        tar = subprocess.Popen(
            ["tar", "-C", str(wheelhouse), "-cf", "-", "uv-cache"],
            stdout=subprocess.PIPE,
        )
        subprocess.run(
            ["zstd", "-T0", "-6", "-o", str(cache_archive)],
            stdin=tar.stdout,
            check=True,
        )
        if tar.stdout is not None:
            tar.stdout.close()
        if tar.wait() != 0:
            raise RuntimeError("uv cache archive failed")
        shutil.rmtree(cache_tree)
    uv_dir = output / "environments" / "uv"
    uv_dir.mkdir(parents=True)
    if reuse_release is not None:
        _link_or_copy(reuse_release / "environments" / "uv" / "uv", uv_dir / "uv")
    else:
        shutil.copy2(args.uv_binary, uv_dir / "uv")
    (uv_dir / "uv").chmod(0o755)
    python_dir = output / "environments" / "python"
    python_dir.mkdir(parents=True)
    python_archive = python_dir / "cpython-3.10.20-linux-x86_64-gnu.tar.zst"
    if reuse_release is not None:
        _link_or_copy(
            reuse_release
            / "environments"
            / "python"
            / "cpython-3.10.20-linux-x86_64-gnu.tar.zst",
            python_archive,
        )
    else:
        _write_tree_archive(
            python310_root,
            python_archive,
            compression_level=10,
        )
    toolchain_dir = output / "environments" / "toolchain"
    toolchain_dir.mkdir(parents=True)
    if reuse_release is not None:
        for name in (
            "ubuntu-noble-gcc13.tar.zst",
            "cuda-13.0.88-toolchain.tar.zst",
        ):
            _link_or_copy(
                reuse_release / "environments" / "toolchain" / name,
                toolchain_dir / name,
            )
    else:
        shutil.copy2(
            args.toolchain_archive,
            toolchain_dir / "ubuntu-noble-gcc13.tar.zst",
        )
        shutil.copy2(
            args.cuda_toolchain_archive,
            toolchain_dir / "cuda-13.0.88-toolchain.tar.zst",
        )
    kernels = output / "environments" / "vllm-kernels"
    kernels.mkdir(parents=True)
    (kernels / "README.txt").write_text(
        "B200 runtime kernels are compiled and verified by compute-node preflight; "
        "the locked vLLM/FlashInfer/Triton inputs are in wheelhouse/uv-cache.tar.zst.\n"
    )
    launch = output / "launch"
    launch.mkdir()
    for name in (
        "inference_firebird_tuning_slot.sh",
        "inference_firebird_tuning_stage.sbatch",
        "inference_eight_gpu_production.sbatch",
        "inference_production_node.sh",
        "inference_worker_slot.sh",
        "inference_firebird_stage_release.sbatch",
        "inference_firebird_shared_storage_env.sh",
    ):
        shutil.copy2(repo / "scripts" / name, launch / name)
    entries = []
    for path in sorted(output.rglob("*")):
        if path.is_file() and path.name not in {"checksums.sha256", "release_manifest.json"}:
            entries.append(
                {
                    "path": path.relative_to(output).as_posix(),
                    "size": path.stat().st_size,
                    "sha256": _sha256(path),
                }
            )
    manifest = {
        "format_version": 1,
        "release_id": args.release_id,
        "source_commit": commit,
        "uv_version": "0.11.3",
        "python_versions": {
            "qwen-hf": PYTHON310_VERSION,
            "qwen-vllm": "3.12.3",
            "loqi": "3.12.3",
        },
        "artifact_identity": "db56e885b8367a1cfb4e6d2000292171e23756eedfd81212bb6c341d1cb2a72e",
        "primary_selection_sha256": "9e34ad8d700bdbc978cccc9299011a6299f150e2be486ccc21b92e3aa6d59d24",
        "optimization_selection_sha256": "d61e0ad9c9a4754faed4e815401a2793e643671714c2942b68049b596f93c741",
        "environment_archives_reused_from": reuse_release_id,
        "files": entries,
    }
    (output / "release_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    checksum_entries = [
        *entries,
        {
            "path": "release_manifest.json",
            "sha256": _sha256(output / "release_manifest.json"),
        },
    ]
    (output / "checksums.sha256").write_text(
        "".join(f"{item['sha256']}  {item['path']}\n" for item in checksum_entries)
    )


if __name__ == "__main__":
    main()
