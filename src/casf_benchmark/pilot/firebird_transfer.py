"""YSU-side pull and verification of immutable Firebird production shards."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import subprocess
import time
from pathlib import Path
from typing import Any

from casf_benchmark.pilot.production_storage import validate_production_layout
from casf_benchmark.pilot.storage import validate_binary_shard
from casf_benchmark.pilot.worker import shard_tree_sha256


class FirebirdTransferError(RuntimeError):
    """A remote shard could not be pulled, verified, or receipted safely."""


_SHARD_NAME = re.compile(r"shard_[A-Za-z0-9_.-]+$")


def _imports():
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise FirebirdTransferError("Firebird transfer receipts require pyarrow") from exc
    return pa, pq


def _ssh_base(host: str, identity_file: Path | None) -> list[str]:
    command = ["ssh", "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes"]
    if identity_file is not None:
        command.extend(["-i", str(Path(identity_file).resolve())])
    command.append(host)
    return command


def _remote_shards(
    *, host: str, remote_run_root: str, identity_file: Path | None
) -> list[str]:
    shard_root = f"{remote_run_root.rstrip('/')}/generated_dataset/shards"
    command = (
        f"test -d {shlex.quote(shard_root)} || exit 0; "
        f"find {shlex.quote(shard_root)} -mindepth 1 -maxdepth 1 -type d "
        "-name 'shard_*' -exec test -f '{}/shard.json' ';' -print"
    )
    completed = subprocess.run(
        [*_ssh_base(host, identity_file), command],
        check=True,
        capture_output=True,
        text=True,
    )
    names = []
    for line in completed.stdout.splitlines():
        name = Path(line.strip()).name
        if not _SHARD_NAME.fullmatch(name):
            raise FirebirdTransferError(f"Unsafe remote shard name {name!r}")
        names.append(name)
    return sorted(set(names))


def _read_receipts(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    _pa, pq = _imports()
    return pq.read_table(path).to_pylist()


def _write_receipts(path: Path, rows: list[dict[str, Any]]) -> None:
    pa, pq = _imports()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    pq.write_table(pa.Table.from_pylist(rows), temporary, compression="zstd")
    os.replace(temporary, path)


def _publish_remote_receipt(
    *,
    host: str,
    identity_file: Path | None,
    remote_run_root: str,
    name: str,
    row: dict[str, Any],
    prune_verified_remote: bool,
) -> None:
    receipt_digest = hashlib.sha256(
        json.dumps(row, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    receipt = {**row, "receipt_sha256": receipt_digest}
    receipt_text = json.dumps(receipt, sort_keys=True, separators=(",", ":")) + "\n"
    remote_receipt = f"{remote_run_root.rstrip('/')}/.transfer_receipts/{name}.json"
    upload_command = (
        f"mkdir -p {shlex.quote(str(Path(remote_receipt).parent))} && "
        f"cat > {shlex.quote(remote_receipt + '.partial')} && "
        f"mv {shlex.quote(remote_receipt + '.partial')} {shlex.quote(remote_receipt)}"
    )
    subprocess.run(
        [*_ssh_base(host, identity_file), upload_command],
        input=receipt_text,
        text=True,
        check=True,
    )
    if prune_verified_remote:
        remote_shard_path = (
            f"{remote_run_root.rstrip('/')}/generated_dataset/shards/{name}"
        )
        delete_command = (
            f"test -f {shlex.quote(remote_receipt)} && "
            f"rm -rf -- {shlex.quote(remote_shard_path)}"
        )
        subprocess.run([*_ssh_base(host, identity_file), delete_command], check=True)


def pull_firebird_shards(
    *,
    host: str,
    remote_run_root: str,
    destination_run_root: Path,
    identity_file: Path | None = None,
    prune_verified_remote: bool = True,
    maximum_shards: int = 0,
) -> dict[str, Any]:
    """Pull sealed shards from Firebird and prune only after a verified receipt."""
    if not remote_run_root.startswith("/mnt/fs2/casf-chembl34/runs/"):
        raise FirebirdTransferError("Remote run root is outside the authorized Firebird tree")
    destination_run_root = Path(destination_run_root).resolve()
    shard_root = destination_run_root / "generated_dataset" / "shards"
    partial_root = destination_run_root / ".transfer-partial"
    receipts_path = destination_run_root / "generated_dataset" / "transfer_manifest.parquet"
    shard_root.mkdir(parents=True, exist_ok=True)
    partial_root.mkdir(parents=True, exist_ok=True)
    receipts = _read_receipts(receipts_path)
    receipt_by_shard = {str(row["shard_id"]): row for row in receipts}
    remote_names = _remote_shards(
        host=host, remote_run_root=remote_run_root, identity_file=identity_file
    )
    if maximum_shards > 0:
        remote_names = remote_names[:maximum_shards]
    transferred = []
    for name in remote_names:
        final = shard_root / name
        existing = receipt_by_shard.get(name)
        if existing is not None and final.is_dir():
            layout = validate_production_layout(final)
            validate_binary_shard(final)
            if shard_tree_sha256(final) != existing["shard_tree_sha256"]:
                raise FirebirdTransferError(f"Existing YSU shard checksum changed: {name}")
            _publish_remote_receipt(
                host=host,
                identity_file=identity_file,
                remote_run_root=remote_run_root,
                name=name,
                row=existing,
                prune_verified_remote=prune_verified_remote,
            )
            continue
        if final.is_dir():
            # Recovery after the atomic local move but before receipt persistence.
            transfer_source = final
        else:
            partial = partial_root / name
            partial.mkdir(parents=True, exist_ok=True)
            remote_shard = (
                f"{host}:{remote_run_root.rstrip('/')}/generated_dataset/shards/{name}/"
            )
            rsync = ["rsync", "-a", "--partial", "--append-verify"]
            if identity_file is not None:
                rsync.extend(
                    ["-e", f"ssh -o BatchMode=yes -o IdentitiesOnly=yes -i {identity_file}"]
                )
            subprocess.run([*rsync, remote_shard, f"{partial}/"], check=True)
            transfer_source = partial
        meta, _records = validate_binary_shard(transfer_source)
        layout = validate_production_layout(transfer_source)
        tree_sha = shard_tree_sha256(transfer_source)
        bytes_transferred = sum(
            path.stat().st_size for path in transfer_source.rglob("*") if path.is_file()
        )
        if transfer_source != final:
            if final.exists():
                raise FirebirdTransferError(f"Destination shard conflict: {final}")
            os.replace(transfer_source, final)
        row = {
            "run_id": str(meta["run_id"]),
            "shard_id": name,
            "method": str(meta["method"]),
            "attempts": int(layout["attempts"]),
            "successes": int(layout["successes"]),
            "failures": int(layout["failures"]),
            "bytes": int(bytes_transferred),
            "shard_tree_sha256": tree_sha,
            "firebird_path": (
                f"{remote_run_root.rstrip('/')}/generated_dataset/shards/{name}"
            ),
            "ysu_path": str(final),
            "verified_at_unix": time.time(),
            "verified": True,
        }
        receipts.append(row)
        receipts.sort(key=lambda item: str(item["shard_id"]))
        _write_receipts(receipts_path, receipts)
        _publish_remote_receipt(
            host=host,
            identity_file=identity_file,
            remote_run_root=remote_run_root,
            name=name,
            row=row,
            prune_verified_remote=prune_verified_remote,
        )
        transferred.append(row)
    if partial_root.is_dir() and not any(partial_root.iterdir()):
        partial_root.rmdir()
    return {
        "status": "complete",
        "remote_shards_seen": len(remote_names),
        "transferred_shards": len(transferred),
        "transferred_attempts": sum(int(row["attempts"]) for row in transferred),
        "transferred_bytes": sum(int(row["bytes"]) for row in transferred),
        "receipted_shards": len(receipts),
        "transfer_manifest": str(receipts_path),
        "remote_pruning_enabled": prune_verified_remote,
    }

