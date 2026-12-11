"""Capture the retained external runtime copies; never read model weights or credentials."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile


ROOT = Path(__file__).resolve().parent
BASE_COMMIT = "2b4861c38c1a364fcd9045f2ca44e0d4c3bfa84d"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--identity", type=Path, required=True)
    parser.add_argument("--qwen-provenance", type=Path, required=True)
    args = parser.parse_args()
    snapshot = json.loads((ROOT.parent / "loqi_generation_evidence/observed_statistics_20261203.json").read_text())
    expected_files = json.loads((ROOT / "runtime_source_manifest.json").read_text())["files"]
    origins = {}
    payloads = {}

    def add(name: str, content: bytes, origin: str) -> None:
        if name in payloads:
            raise ValueError(f"Duplicate archive member {name}")
        digest = hashlib.sha256(content).hexdigest()
        if name != "SOURCE_MANIFEST.json":
            expected = expected_files.get(name)
            if expected is None or digest != expected["sha256"] or len(content) != expected["bytes"]:
                raise ValueError(f"Source differs from published manifest: {name}")
        payloads[name] = content
        origins[name] = {"origin": origin, "bytes": len(content),
                         "sha256": digest}

    # Only names whose retained source hashes were recorded in the reporting snapshot.
    requests = []
    for campaign in snapshot["population_campaigns"]:
        for relative, record in campaign["files"].items():
            if relative == "plans/tasks.json":
                continue  # Large population input plan is identified by hash, not bundled here.
            requests.append({"path": campaign["root"] + "/" + relative,
                             "name": "loqi/" + campaign["name"] + "/" + relative,
                             "sha256": record["sha256"]})
    remote_program = (
        "import json,hashlib,base64\nfrom pathlib import Path\n"
        f"requests={requests!r}\n"
        "result=[]\n"
        "for r in requests:\n"
        " b=Path(r['path']).read_bytes()\n"
        " assert hashlib.sha256(b).hexdigest()==r['sha256'],r['path']\n"
        " result.append({**r,'data':base64.b64encode(b).decode('ascii')})\n"
        "print(json.dumps(result))\n"
    )
    command = ["ssh", "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes", "-o", "ConnectTimeout=15",
               "-i", str(args.identity), args.host, "python3", "-"]
    response = subprocess.check_output(command, input=remote_program.encode(), timeout=120)
    import base64
    for row in json.loads(response):
        content = base64.b64decode(row["data"])
        if hashlib.sha256(content).hexdigest() != row["sha256"]:
            raise ValueError(f"Transferred source hash differs: {row['path']}")
        add(row["name"], content, "Firebird:" + row["path"])

    # The common pilot package and LoQI lock come from the exact local Git object.
    paths = ["src/casf_benchmark/__init__.py", "src/casf_benchmark/pilot", "envs/loqi",
             "pyproject.toml", "scripts/inference_firebird_toolchain_env.sh"]
    archive = subprocess.check_output(["git", "archive", BASE_COMMIT, *paths], cwd=ROOT.parents[1])
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as source:
        for member in source.getmembers():
            if member.isfile():
                add("loqi/base/" + member.name, source.extractfile(member).read(),
                    f"git:{BASE_COMMIT}:{member.name}")

    # Published small source/tokenizer archives only; no safetensors or decoder.pt.
    for directory in ["molgen-runtime", "model-metadata"]:
        for path in sorted((args.qwen_provenance / directory).rglob("*")):
            if path.is_file() and path.suffix in {".py", ".json", ".txt"}:
                name = "qwen/" + str(path.relative_to(args.qwen_provenance))
                add(name, path.read_bytes(), str(path))

    if set(payloads) != set(expected_files):
        raise ValueError(f"Source member set differs; missing: {sorted(set(expected_files) - set(payloads))}")
    manifest = {"scope": "Retained source/tokenizer copies; not historical per-process execution attestation. "
                         "No model or decoder weights, SSH keys, environments or molecular coordinate payloads.",
                "files": origins}
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    add("SOURCE_MANIFEST.json", manifest_bytes, "Generated from archive members")
    target = ROOT / "generation_runtime_sources.tar.gz"
    with target.open("wb") as output, gzip.GzipFile(filename="", fileobj=output, mode="wb", mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w|", format=tarfile.PAX_FORMAT) as archive:
            for name, content in sorted(payloads.items()):
                info = tarfile.TarInfo(name)
                info.size, info.mode, info.mtime = len(content), 0o644, 0
                archive.addfile(info, io.BytesIO(content))
    (ROOT / "runtime_source_manifest.json").write_bytes(manifest_bytes)
    print(json.dumps({"archive": str(target), "files_including_manifest": len(payloads),
                      "bytes": target.stat().st_size, "sha256": hashlib.sha256(target.read_bytes()).hexdigest()}))


if __name__ == "__main__":
    main()
