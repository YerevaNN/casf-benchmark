"""Rsync sealed shards to YSU, return receipts, then safely reclaim Firebird copies."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import shlex
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

from casf_benchmark.final_generation.storage import (
    SpoolPolicy,
    StorageError,
    file_sha256,
    tree_bytes,
    validate_shard,
)


class TransferError(StorageError):
    """A transfer was incomplete or did not produce matching evidence."""


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.name}.", suffix=".partial", delete=False
    ) as handle:
        handle.write((json.dumps(payload, indent=2, sort_keys=True) + "\n").encode())
        handle.flush()
        os.fsync(handle.fileno())
        temporary = Path(handle.name)
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _ssh_base(identity_file: Path) -> list[str]:
    return [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "IdentitiesOnly=yes",
        "-i",
        str(identity_file),
    ]


def _rsync_shell(identity_file: Path) -> str:
    return " ".join(shlex.quote(part) for part in _ssh_base(identity_file))


def _remote_shards(
    *, host: str, remote_spool: str, run_id: str, identity_file: Path
) -> list[str]:
    run_root = Path(remote_spool) / run_id / "generated_dataset"
    command = (
        f"root={shlex.quote(str(run_root / 'shards'))}; "
        "test -d \"$root\" || exit 0; "
        "find \"$root\" -mindepth 1 -maxdepth 1 -type d "
        "-name 'shard_*' -exec test -f '{}/shard.json' ';' -print"
    )
    result = subprocess.run(
        [*_ssh_base(identity_file), host, command],
        text=True,
        capture_output=True,
        check=True,
    )
    paths = [line for line in result.stdout.splitlines() if line]
    expected = str(run_root / "shards") + "/"
    if any(not path.startswith(expected) or "\n" in path for path in paths):
        raise TransferError("Remote shard listing escaped the configured run root")
    return sorted(paths)


def _publish_remote_receipt(
    *, host: str, receipt: Path, remote_run_root: Path, identity_file: Path
) -> None:
    directory = remote_run_root / "generated_dataset" / "offload_receipts"
    temporary = directory / f".{receipt.name}.partial"
    final = directory / receipt.name
    subprocess.run(
        [*_ssh_base(identity_file), host, f"mkdir -p -- {shlex.quote(str(directory))}"],
        check=True,
    )
    subprocess.run(
        [
            "rsync",
            "-a",
            "--partial",
            "-e",
            _rsync_shell(identity_file),
            str(receipt),
            f"{host}:{temporary}",
        ],
        check=True,
    )
    subprocess.run(
        [
            *_ssh_base(identity_file),
            host,
            f"test -f {shlex.quote(str(temporary))} && mv -- "
            f"{shlex.quote(str(temporary))} {shlex.quote(str(final))}",
        ],
        check=True,
    )


def _pull_run_manifest(
    *,
    host: str,
    remote_run_root: Path,
    dataset: Path,
    identity_file: Path,
) -> None:
    remote = remote_run_root / "generated_dataset" / "run_manifest.json"
    exists = subprocess.run(
        [*_ssh_base(identity_file), host, f"test -f {shlex.quote(str(remote))}"],
        check=False,
    )
    if exists.returncode != 0:
        return
    temporary = dataset / ".run_manifest.json.partial"
    subprocess.run(
        [
            "rsync",
            "-a",
            "--partial",
            "-e",
            _rsync_shell(identity_file),
            f"{host}:{remote}",
            str(temporary),
        ],
        check=True,
    )
    final = dataset / "run_manifest.json"
    if final.is_file() and file_sha256(final) != file_sha256(temporary):
        raise TransferError("Run manifests differ between Firebird spools or transfer passes")
    os.replace(temporary, final)


def pull_once(
    *,
    host: str,
    remote_spools: Sequence[str],
    run_id: str,
    destination_root: Path,
    identity_file: Path,
    parallel_transfers: int = 4,
    minimum_destination_free_bytes: int = 0,
) -> dict[str, Any]:
    """Copy every currently sealed shard and return durable source receipts."""
    if not host or not run_id or not remote_spools:
        raise TransferError("Host, run ID, and at least one remote spool are required")
    if parallel_transfers < 1:
        raise TransferError("Parallel transfer count must be positive")
    if minimum_destination_free_bytes < 0:
        raise TransferError("Destination free-space floor must be nonnegative")
    if not identity_file.is_file():
        raise TransferError(f"SSH identity is missing: {identity_file}")
    destination_root = Path(destination_root).resolve()
    dataset = destination_root / run_id / "generated_dataset"
    shards_root = dataset / "shards"
    local_receipts = dataset / "offload_receipts"
    shards_root.mkdir(parents=True, exist_ok=True)
    local_receipts.mkdir(parents=True, exist_ok=True)

    def check_destination_space() -> None:
        free = shutil.disk_usage(dataset).free
        if free < minimum_destination_free_bytes:
            raise TransferError(
                f"Destination has {free} free bytes; requires "
                f"{minimum_destination_free_bytes}. Copy deferred; source shards retained."
            )

    check_destination_space()
    began = time.monotonic()
    pending = []
    for remote_spool in remote_spools:
        remote_run_root = Path(remote_spool) / run_id
        _pull_run_manifest(
            host=host,
            remote_run_root=remote_run_root,
            dataset=dataset,
            identity_file=identity_file,
        )
        for remote in _remote_shards(
            host=host,
            remote_spool=remote_spool,
            run_id=run_id,
            identity_file=identity_file,
        ):
            pending.append((remote_run_root, remote))
    if len({Path(remote).name for _, remote in pending}) != len(pending):
        raise TransferError("The same shard ID appears in multiple source spools")

    def copy_shard(item: tuple[Path, str]) -> tuple[int, int]:
        remote_run_root, remote = item
        shard_id = Path(remote).name
        final = shards_root / shard_id
        partial = shards_root / f".{shard_id}.partial"
        copied = not final.exists()
        if copied:
            # Recheck between shards: other users can fill the shared destination
            # during a long transfer pass. The configured floor must also cover
            # all concurrent in-flight shards (at most 1.5 GB each in production).
            check_destination_space()
            partial.mkdir(exist_ok=True)
            command = [
                "rsync", "-a", "--compress", "--compress-choice=zstd",
                "--partial", "--append-verify", "-e", _rsync_shell(identity_file),
                f"{host}:{remote}/", str(partial) + "/",
            ]
            subprocess.run(command, check=True)
            try:
                metadata = validate_shard(partial)
            except StorageError:
                # Append mode cannot repair already full-sized corrupt files.
                # Retry once with content checksums, without append mode, while
                # retaining the guard and withholding publication until valid.
                check_destination_space()
                repair_command = [
                    "--checksum" if part == "--append-verify" else part
                    for part in command
                ]
                subprocess.run(repair_command, check=True)
                metadata = validate_shard(partial)
            if metadata["shard_id"] != shard_id:
                raise TransferError(f"Remote directory and shard identity disagree: {remote}")
            os.replace(partial, final)
        else:
            metadata = validate_shard(final)
        size = tree_bytes(final)
        receipt_payload = {
                "format_version": 1,
                "state": "verified_at_destination",
                "run_id": run_id,
                "shard_id": shard_id,
                "ligand_ids": metadata["ligand_ids"],
                "source": f"{host}:{remote}",
                "destination": str(final),
                "tree_bytes": size,
                "shard_json_sha256": file_sha256(final / "shard.json"),
                "checksums_sha256": file_sha256(final / "checksums.sha256"),
                "verified_at_unix": time.time(),
        }
        receipt = local_receipts / f"{shard_id}.json"
        _atomic_json(receipt, receipt_payload)
        _publish_remote_receipt(host=host, receipt=receipt, remote_run_root=remote_run_root, identity_file=identity_file)
        return int(copied), size if copied else 0

    with ThreadPoolExecutor(max_workers=parallel_transfers) as executor:
        results = list(executor.map(copy_shard, pending))
    copied = sum(count for count, _ in results)
    copied_bytes = sum(size for _, size in results)
    return {
        "state": "complete",
        "run_id": run_id,
        "new_shards": copied,
        "existing_shards": len(results) - copied,
        "new_bytes": copied_bytes,
        "wall_seconds": time.monotonic() - began,
        "parallel_transfers": parallel_transfers,
        "wire_compression": "zstd",
        "minimum_destination_free_bytes": minimum_destination_free_bytes,
        "destination_free_bytes": shutil.disk_usage(dataset).free,
    }


def reclaim_verified(policies: Sequence[SpoolPolicy], *, run_id: str) -> dict[str, Any]:
    """Delete only source shards backed by a matching destination receipt."""
    reclaimed = reclaimed_bytes = 0
    for policy in policies:
        dataset = policy.path / run_id / "generated_dataset"
        shards = dataset / "shards"
        receipts = dataset / "offload_receipts"
        tombstones = dataset / "reclaimed"
        if not shards.is_dir() or not receipts.is_dir():
            continue
        resolved_shards = shards.resolve()
        for shard in sorted(shards.glob("shard_*")):
            if not shard.is_dir() or shard.parent.resolve() != resolved_shards:
                raise TransferError(f"Unsafe reclaim target {shard}")
            receipt_path = receipts / f"{shard.name}.json"
            if not receipt_path.is_file():
                continue
            metadata = validate_shard(shard)
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            expected = {
                "state": "verified_at_destination",
                "run_id": run_id,
                "shard_id": metadata["shard_id"],
                "shard_json_sha256": file_sha256(shard / "shard.json"),
                "checksums_sha256": file_sha256(shard / "checksums.sha256"),
            }
            if any(receipt.get(key) != value for key, value in expected.items()):
                raise TransferError(f"Offload receipt does not match {shard}")
            if receipt.get("ligand_ids") != metadata["ligand_ids"]:
                raise TransferError(f"Offload receipt ligand inventory does not match {shard}")
            size = tree_bytes(shard)
            tombstone = {
                **receipt,
                "source_reclaimed_at_unix": time.time(),
                "source_tree_bytes": size,
                "source_spool": policy.name,
            }
            _atomic_json(tombstones / receipt_path.name, tombstone)
            reclaiming = shards / f".{shard.name}.reclaiming"
            os.replace(shard, reclaiming)
            shutil.rmtree(reclaiming)
            reclaimed += 1
            reclaimed_bytes += size
    return {"state": "complete", "reclaimed_shards": reclaimed, "reclaimed_bytes": reclaimed_bytes}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    pull = subparsers.add_parser("pull")
    pull.add_argument("--host", required=True)
    pull.add_argument("--remote-spool", action="append", required=True)
    pull.add_argument("--run-id", required=True)
    pull.add_argument("--destination-root", type=Path, required=True)
    pull.add_argument("--identity-file", type=Path, required=True)
    pull.add_argument("--parallel-transfers", type=int, default=4)
    pull.add_argument("--minimum-destination-free-bytes", type=int, default=32_000_000_000)
    reclaim = subparsers.add_parser("reclaim")
    reclaim.add_argument("--run-id", required=True)
    reclaim.add_argument("--spool", action="append", required=True, help="NAME:ABSOLUTE_PATH")
    args = parser.parse_args()
    if args.command == "pull":
        report = pull_once(
            host=args.host,
            remote_spools=args.remote_spool,
            run_id=args.run_id,
            destination_root=args.destination_root,
            identity_file=args.identity_file,
            parallel_transfers=args.parallel_transfers,
            minimum_destination_free_bytes=args.minimum_destination_free_bytes,
        )
    else:
        policies = []
        for value in args.spool:
            try:
                name, path = value.split(":", 1)
            except ValueError as exc:
                raise SystemExit("--spool must be NAME:ABSOLUTE_PATH") from exc
            policies.append(SpoolPolicy(name, Path(path), 0))
        report = reclaim_verified(policies, run_id=args.run_id)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
