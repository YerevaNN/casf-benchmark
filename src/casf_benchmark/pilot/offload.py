"""Verified resumable shard offload with disk-backpressure state."""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from casf_benchmark.pilot.identity import file_sha256
from casf_benchmark.pilot.storage import validate_binary_shard

OFFLOAD_SCHEMA_VERSION = 1
COPY_CHUNK_BYTES = 8 * 1024 * 1024


class OffloadError(RuntimeError):
    """Transfer, receipt, or spool invariants were violated."""


def _canonical_json(payload: Any) -> bytes:
    return (json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n").encode()


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        handle.write(payload)
        temporary = Path(handle.name)
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@dataclass(frozen=True)
class OffloadConfig:
    local_spool: Path
    spool_capacity_bytes: int
    transfer_start_watermark_bytes: int
    generation_pause_watermark_bytes: int
    generation_resume_watermark_bytes: int
    minimum_free_bytes: int
    target_batch_min_bytes: int = 1_000_000_000
    target_batch_max_bytes: int = 5_000_000_000

    def validate(self) -> None:
        values = (
            self.spool_capacity_bytes,
            self.transfer_start_watermark_bytes,
            self.generation_pause_watermark_bytes,
            self.generation_resume_watermark_bytes,
            self.minimum_free_bytes,
            self.target_batch_min_bytes,
            self.target_batch_max_bytes,
        )
        if any(value < 0 for value in values):
            raise OffloadError("Offload byte thresholds must be nonnegative")
        if not (
            self.generation_resume_watermark_bytes
            < self.generation_pause_watermark_bytes
            <= self.spool_capacity_bytes
        ):
            raise OffloadError("Backpressure watermarks are not ordered")
        if self.transfer_start_watermark_bytes > self.generation_pause_watermark_bytes:
            raise OffloadError("Transfer must start no later than generation pauses")
        if self.target_batch_min_bytes > self.target_batch_max_bytes:
            raise OffloadError("Offload batch byte bounds are reversed")


def _tree_bytes(path: Path) -> int:
    return sum(
        child.stat().st_size
        for child in path.rglob("*")
        if child.is_file() and not child.is_symlink()
    )


def completed_shards(spool: Path) -> list[Path]:
    """Find independently valid immutable shards and ignore every partial."""
    spool = Path(spool).resolve()
    found = []
    for metadata in sorted(spool.rglob("shard.json")):
        shard = metadata.parent
        relative = shard.relative_to(spool)
        if any(part.startswith(".") or part.endswith(".partial") for part in relative.parts):
            continue
        if shard.is_symlink():
            raise OffloadError(f"Refusing symlinked shard {shard}")
        validate_binary_shard(shard)
        found.append(shard)
    return found


def spool_status(
    config: OffloadConfig, *, free_bytes_override: int | None = None
) -> dict[str, Any]:
    config.validate()
    spool = Path(config.local_spool)
    spool.mkdir(parents=True, exist_ok=True)
    shards = completed_shards(spool)
    completed_bytes = sum(_tree_bytes(shard) for shard in shards)
    partial_bytes = sum(
        _tree_bytes(path)
        for path in spool.rglob("*.partial")
        if path.is_dir() and ".offload" not in path.parts
    )
    free_bytes = (
        int(free_bytes_override)
        if free_bytes_override is not None
        else int(shutil.disk_usage(spool).free)
    )
    state_path = spool / ".offload" / "backpressure.json"
    previous_paused = False
    if state_path.is_file():
        try:
            previous_paused = bool(json.loads(state_path.read_text())["paused"])
        except (OSError, KeyError, json.JSONDecodeError) as exc:
            raise OffloadError(f"Unreadable backpressure state {state_path}") from exc
    used = completed_bytes + partial_bytes
    pause_condition = (
        used >= config.generation_pause_watermark_bytes
        or free_bytes <= config.minimum_free_bytes
    )
    resume_condition = (
        used <= config.generation_resume_watermark_bytes
        and free_bytes > config.minimum_free_bytes
    )
    paused = pause_condition or (previous_paused and not resume_condition)
    status = {
        "schema_version": OFFLOAD_SCHEMA_VERSION,
        "paused": paused,
        "completed_shards": len(shards),
        "completed_bytes": completed_bytes,
        "active_partial_bytes": partial_bytes,
        "spool_used_bytes": used,
        "disk_free_bytes": free_bytes,
        "minimum_free_bytes": config.minimum_free_bytes,
        "observed_at": time.time(),
    }
    _atomic_write(state_path, _canonical_json(status))
    return status


def _receipt_payload(manifest: dict[str, Any]) -> dict[str, Any]:
    payload = {
        "schema_version": OFFLOAD_SCHEMA_VERSION,
        "batch_id": manifest["batch_id"],
        "manifest_sha256": manifest["manifest_sha256"],
        "n_files": len(manifest["files"]),
        "n_bytes": sum(int(item["size"]) for item in manifest["files"]),
        "verified": True,
    }
    payload["receipt_sha256"] = hashlib.sha256(_canonical_json(payload)).hexdigest()
    return payload


def validate_receipt(receipt_bytes: bytes, manifest: dict[str, Any]) -> dict[str, Any]:
    try:
        receipt = json.loads(receipt_bytes)
    except json.JSONDecodeError as exc:
        raise OffloadError("Remote receipt is not valid JSON") from exc
    digest = receipt.pop("receipt_sha256", None)
    expected = hashlib.sha256(_canonical_json(receipt)).hexdigest()
    receipt["receipt_sha256"] = digest
    if digest != expected:
        raise OffloadError("Remote receipt checksum mismatch")
    reference = _receipt_payload(manifest)
    for key in ("batch_id", "manifest_sha256", "n_files", "n_bytes", "verified"):
        if receipt.get(key) != reference[key]:
            raise OffloadError(f"Remote receipt field mismatch: {key}")
    return receipt


def _manifest_digest(payload: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(payload)).hexdigest()


def freeze_transfer_batch(
    config: OffloadConfig,
    *,
    force: bool = False,
) -> Path | None:
    """Freeze an immutable file list without modifying any completed shard."""
    config.validate()
    spool = Path(config.local_spool).resolve()
    shards = completed_shards(spool)
    completed_bytes = sum(_tree_bytes(shard) for shard in shards)
    if not shards or (
        not force and completed_bytes < config.transfer_start_watermark_bytes
    ):
        return None
    selected = []
    selected_bytes = 0
    for shard in shards:
        size = _tree_bytes(shard)
        if selected and selected_bytes + size > config.target_batch_max_bytes:
            break
        selected.append(shard)
        selected_bytes += size
        if selected_bytes >= config.target_batch_min_bytes:
            break
    entries = []
    for shard in selected:
        for path in sorted(shard.rglob("*")):
            if not path.is_file():
                continue
            if path.is_symlink():
                raise OffloadError(f"Refusing symlinked payload {path}")
            entries.append(
                {
                    "path": path.relative_to(spool).as_posix(),
                    "size": path.stat().st_size,
                    "sha256": file_sha256(str(path)),
                }
            )
    base = {
        "schema_version": OFFLOAD_SCHEMA_VERSION,
        "spool_root_recorded": str(spool),
        "shard_directories": [
            shard.relative_to(spool).as_posix() for shard in selected
        ],
        "files": entries,
    }
    manifest_sha = _manifest_digest(base)
    batch_id = f"offload-{manifest_sha[:20]}"
    manifest = {**base, "batch_id": batch_id, "manifest_sha256": manifest_sha}
    control = spool / ".offload" / "batches" / batch_id
    control.mkdir(parents=True, exist_ok=True)
    manifest_path = control / "manifest.json"
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text())
        if existing != manifest:
            raise OffloadError(f"Frozen offload batch conflict at {control}")
        return control
    _atomic_write(manifest_path, _canonical_json(manifest))
    _atomic_write(
        control / "SHA256SUMS",
        "".join(f"{item['sha256']}  {item['path']}\n" for item in entries).encode(),
    )
    _atomic_write(
        control / "files.txt",
        "".join(f"{item['path']}\n" for item in entries).encode(),
    )
    _atomic_write(
        control / "RECEIPT.pending.json",
        _canonical_json(_receipt_payload(manifest)),
    )
    return control


def load_transfer_manifest(control: Path) -> dict[str, Any]:
    try:
        manifest = json.loads((Path(control) / "manifest.json").read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise OffloadError(f"Unreadable frozen transfer batch {control}") from exc
    base = {
        key: value
        for key, value in manifest.items()
        if key not in {"batch_id", "manifest_sha256"}
    }
    digest = _manifest_digest(base)
    if manifest.get("manifest_sha256") != digest:
        raise OffloadError(f"Frozen transfer manifest checksum mismatch in {control}")
    if manifest.get("batch_id") != f"offload-{digest[:20]}":
        raise OffloadError(f"Frozen transfer batch id mismatch in {control}")
    return manifest


class TransferTransport(Protocol):
    def transfer(self, spool: Path, control: Path, manifest: dict[str, Any]) -> bytes: ...


def _verify_files(root: Path, manifest: dict[str, Any]) -> None:
    for item in manifest["files"]:
        path = root / item["path"]
        if not path.is_file() or path.stat().st_size != int(item["size"]):
            raise OffloadError(f"Transferred size mismatch for {item['path']}")
        if file_sha256(str(path)) != item["sha256"]:
            raise OffloadError(f"Transferred checksum mismatch for {item['path']}")


class LocalTransferTransport:
    """Filesystem rehearsal transport with optional one-shot interruption."""

    def __init__(self, remote_root: Path, *, interrupt_after_files: int | None = None):
        self.remote_root = Path(remote_root)
        self.interrupt_after_files = interrupt_after_files

    def transfer(self, spool: Path, control: Path, manifest: dict[str, Any]) -> bytes:
        batch_id = manifest["batch_id"]
        final = self.remote_root / "batches" / batch_id
        partial = self.remote_root / ".partial" / batch_id
        if final.is_dir() and (final / "COMPLETE").is_file():
            _verify_files(final, manifest)
            receipt = (final / "RECEIPT.json").read_bytes()
            validate_receipt(receipt, manifest)
            return receipt
        partial.mkdir(parents=True, exist_ok=True)
        copied = 0
        for item in manifest["files"]:
            source = spool / item["path"]
            destination = partial / item["path"]
            if not (
                destination.is_file()
                and destination.stat().st_size == int(item["size"])
                and file_sha256(str(destination)) == item["sha256"]
            ):
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination)
            copied += 1
            if self.interrupt_after_files is not None and copied >= self.interrupt_after_files:
                self.interrupt_after_files = None
                raise ConnectionError("simulated interrupted transfer")
        for name in ("manifest.json", "SHA256SUMS", "RECEIPT.pending.json"):
            shutil.copy2(control / name, partial / name)
        _verify_files(partial, manifest)
        receipt = (partial / "RECEIPT.pending.json").read_bytes()
        validate_receipt(receipt, manifest)
        os.replace(partial / "RECEIPT.pending.json", partial / "RECEIPT.json")
        _atomic_write(partial / "COMPLETE", manifest["manifest_sha256"].encode() + b"\n")
        final.parent.mkdir(parents=True, exist_ok=True)
        if final.exists():
            raise OffloadError(f"Remote batch conflict at {final}")
        os.replace(partial, final)
        return (final / "RECEIPT.json").read_bytes()


class RsyncSshTransport:
    """Resumable no-compression rsync transport with remote SHA-256 verification."""

    def __init__(self, ssh_destination: str, remote_run_root: str):
        if not ssh_destination or not remote_run_root:
            raise OffloadError("SSH destination and remote run root are required")
        self.ssh_destination = ssh_destination
        self.remote_run_root = remote_run_root.rstrip("/")

    def _run(self, command: list[str], *, capture: bool = False) -> subprocess.CompletedProcess:
        return subprocess.run(
            command,
            check=True,
            capture_output=capture,
            text=False,
        )

    def transfer(self, spool: Path, control: Path, manifest: dict[str, Any]) -> bytes:
        batch_id = manifest["batch_id"]
        partial = f"{self.remote_run_root}/.partial/{batch_id}"
        final = f"{self.remote_run_root}/batches/{batch_id}"
        exists = subprocess.run(
            ["ssh", self.ssh_destination, f"test -f {shlex.quote(final + '/COMPLETE')}"],
            check=False,
        ).returncode == 0
        local_receipt = control / "returned_receipt.json"
        if not exists:
            self._run(
                ["ssh", self.ssh_destination, f"mkdir -p {shlex.quote(partial)}"]
            )
            self._run(
                [
                    "rsync",
                    "-a",
                    "--partial",
                    "--append-verify",
                    f"--files-from={control / 'files.txt'}",
                    f"{Path(spool).resolve()}/",
                    f"{self.ssh_destination}:{partial}/",
                ]
            )
            self._run(
                [
                    "rsync",
                    "-a",
                    str(control / "manifest.json"),
                    str(control / "SHA256SUMS"),
                    str(control / "RECEIPT.pending.json"),
                    f"{self.ssh_destination}:{partial}/",
                ]
            )
            remote_command = " && ".join(
                [
                    f"cd {shlex.quote(partial)}",
                    "sha256sum -c SHA256SUMS",
                    "mv RECEIPT.pending.json RECEIPT.json",
                    f"printf '%s\\n' {shlex.quote(manifest['manifest_sha256'])} > COMPLETE.tmp",
                    "mv COMPLETE.tmp COMPLETE",
                    f"mkdir -p {shlex.quote(self.remote_run_root + '/batches')}",
                    f"test ! -e {shlex.quote(final)}",
                    f"mv {shlex.quote(partial)} {shlex.quote(final)}",
                ]
            )
            self._run(["ssh", self.ssh_destination, remote_command])
        self._run(
            [
                "rsync",
                "-a",
                f"{self.ssh_destination}:{final}/RECEIPT.json",
                str(local_receipt),
            ]
        )
        return local_receipt.read_bytes()


class OffloadManager:
    def __init__(self, config: OffloadConfig, transport: TransferTransport):
        config.validate()
        self.config = config
        self.transport = transport
        self.spool = Path(config.local_spool).resolve()

    def admission_status(
        self, *, free_bytes_override: int | None = None
    ) -> dict[str, Any]:
        return spool_status(self.config, free_bytes_override=free_bytes_override)

    def _pending_control(self) -> Path | None:
        root = self.spool / ".offload" / "batches"
        if not root.is_dir():
            return None
        for control in sorted(path for path in root.iterdir() if path.is_dir()):
            if not (control / "deleted.json").is_file():
                return control
        return None

    def run_once(self, *, force: bool = False) -> dict[str, Any] | None:
        run_started = time.perf_counter()
        control = self._pending_control()
        if control is None:
            control = freeze_transfer_batch(self.config, force=force)
        if control is None:
            return None
        manifest = load_transfer_manifest(control)
        transfer_started = time.perf_counter()
        receipt_bytes = self.transport.transfer(self.spool, control, manifest)
        transfer_seconds = time.perf_counter() - transfer_started
        receipt_started = time.perf_counter()
        receipt = validate_receipt(receipt_bytes, manifest)
        receipt_validation_seconds = time.perf_counter() - receipt_started
        receipt_existed = (control / "receipt.json").is_file()
        local_verification_seconds = 0.0
        if not receipt_existed:
            # This is the last full local verification before deletion begins.
            verification_started = time.perf_counter()
            _verify_files(self.spool, manifest)
            local_verification_seconds = time.perf_counter() - verification_started
        _atomic_write(control / "receipt.json", _canonical_json(receipt))
        deleted = []
        for relative in manifest["shard_directories"]:
            if not relative or relative == ".":
                raise OffloadError("Refusing to delete the spool root")
            shard = (self.spool / relative).resolve()
            try:
                shard.relative_to(self.spool)
            except ValueError as exc:
                raise OffloadError(f"Shard escapes local spool: {relative}") from exc
            if shard.is_symlink():
                raise OffloadError(f"Refusing symlinked local shard: {shard}")
            if not shard.exists() and receipt_existed:
                # A previous invocation may have stopped after rmtree but before
                # recording deleted.json. The verified receipt makes this safe.
                deleted.append(relative)
                continue
            if not shard.is_dir():
                raise OffloadError(f"Expected local shard is missing: {shard}")
            shutil.rmtree(shard)
            deleted.append(relative)
        result = {
            "batch_id": manifest["batch_id"],
            "manifest_sha256": manifest["manifest_sha256"],
            "receipt_sha256": receipt["receipt_sha256"],
            "deleted_shards": deleted,
            "deleted_after_verified_receipt": True,
            "transferred_bytes": sum(
                int(item["size"]) for item in manifest["files"]
            ),
            "transfer_seconds": transfer_seconds,
            "receipt_validation_seconds": receipt_validation_seconds,
            "local_verification_seconds": local_verification_seconds,
            "wall_seconds": time.perf_counter() - run_started,
            "completed_at": time.time(),
        }
        _atomic_write(control / "deleted.json", _canonical_json(result))
        return result
