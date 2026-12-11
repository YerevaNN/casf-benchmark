#!/usr/bin/env python3
"""Build the pinned minimal 3DMolGen inference wheel.

The full upstream project includes training, GRPO, visualization, and cluster
dependencies that are not part of conformer inference. This builder verifies
the exact three upstream files used at runtime and packages only that subset.
The resulting wheel is a checksummed deployment artifact, not a Git payload.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = (
    REPO_ROOT / "deployment/source_manifests/molgen3d_inference_v1.json"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_project(source_root: Path, build_root: Path, manifest: dict) -> None:
    package_root = build_root / "src/molgen3D"
    data_root = package_root / "data_processing"
    data_root.mkdir(parents=True)
    (package_root / "__init__.py").write_text(
        '"""Pinned minimal 3DMolGen inference subset."""\n', encoding="utf-8"
    )
    (data_root / "__init__.py").write_text("", encoding="utf-8")

    for relative, expected_hash in manifest["files"].items():
        source = source_root / relative
        if not source.is_file():
            raise FileNotFoundError(f"Required upstream source is missing: {source}")
        actual_hash = _sha256(source)
        if actual_hash != expected_hash:
            raise RuntimeError(
                f"Upstream source hash mismatch for {relative}: "
                f"expected {expected_hash}, got {actual_hash}"
            )
        text = source.read_text(encoding="utf-8")
        if relative.endswith("smiles_encoder_decoder_fsq.py"):
            text, replacements = re.subn(
                r"DEFAULT_FSQ_CKPT_CANDIDATES = \(.*?\n\)\n",
                "DEFAULT_FSQ_CKPT_CANDIDATES: tuple[str, ...] = ()\n",
                text,
                count=1,
                flags=re.DOTALL,
            )
            if replacements != 1:
                raise RuntimeError("Could not remove historical FSQ path fallbacks")
        (data_root / Path(relative).name).write_text(text, encoding="utf-8")

    provenance = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    (package_root / "CASF_INFERENCE_SOURCE.json").write_text(
        provenance, encoding="utf-8"
    )
    (build_root / "pyproject.toml").write_text(
        "\n".join(
            [
                "[project]",
                'name = "casf-molgen3d-inference"',
                f'version = "{manifest["wheel_version"]}"',
                'description = "Pinned minimal 3DMolGen FSQ inference subset"',
                'requires-python = ">=3.10"',
                'license = "MIT"',
                "dependencies = []",
                "",
                "[build-system]",
                'requires = ["setuptools>=77", "wheel"]',
                'build-backend = "setuptools.build_meta"',
                "",
                "[tool.setuptools.packages.find]",
                'where = ["src"]',
                "",
                "[tool.setuptools.package-data]",
                'molgen3D = ["CASF_INFERENCE_SOURCE.json"]',
                "",
            ]
        ),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-root",
        type=Path,
        required=True,
        help="Checkout of the pinned 3DMolGen upstream commit",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    source_root = args.source_root.resolve()
    commit = subprocess.run(
        [
            "git",
            "-c",
            f"safe.directory={source_root}",
            "-C",
            str(source_root),
            "rev-parse",
            "HEAD",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if commit != manifest["upstream_commit"]:
        raise RuntimeError(
            f"3DMolGen checkout is {commit}, expected {manifest['upstream_commit']}"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="casf-molgen3d-wheel-") as temp:
        build_root = Path(temp)
        _write_project(source_root, build_root, manifest)
        subprocess.run(
            [
                "uv",
                "build",
                "--wheel",
                "--out-dir",
                str(args.output_dir.resolve()),
                str(build_root),
            ],
            check=True,
        )

    wheels = sorted(args.output_dir.glob("casf_molgen3d_inference-*.whl"))
    if len(wheels) != 1:
        raise RuntimeError(f"Expected one inference wheel, found {len(wheels)}")
    print(json.dumps({"path": str(wheels[0]), "sha256": _sha256(wheels[0])}))


if __name__ == "__main__":
    main()
