import json
import os
import shutil
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from casf_benchmark.final_generation import transfer
from casf_benchmark.final_generation.storage import ShardWriter, SpoolPolicy


def test_parallel_pull_checks_every_shard_before_publishing_receipts(tmp_path, monkeypatch):
    spool = tmp_path / "spool"
    paths = []
    for job in range(4):
        writer = ShardWriter(run_id="parallel", job_id=job, worker_rank=0,
                             spool_policies=[SpoolPolicy("fs1", spool, 0)],
                             target_shard_bytes=100_000, maximum_shard_bytes=200_000,
                             concurrent_writer_reserve=200_000, seed_base=1)
        writer.add_ligand(ligand_id=f"lig-{job}", smiles="C", strict_rotatable_bonds=0,
                          token_ids=[[1]], statuses=["ok"], coordinates=np.zeros((1, 1, 3), np.float32))
        paths.append(writer.close()[0]["path"])
    key = tmp_path / "identity"
    key.touch()
    published = []
    barrier = threading.Barrier(4)
    monkeypatch.setattr(transfer, "_pull_run_manifest", lambda **kwargs: None)
    monkeypatch.setattr(transfer, "_remote_shards", lambda **kwargs: paths)
    monkeypatch.setattr(transfer, "_publish_remote_receipt", lambda **kwargs: published.append(kwargs["receipt"]))

    def copy(command, **kwargs):
        assert "--compress-choice=zstd" in command
        barrier.wait(timeout=5)
        source = Path(command[-2].split(":", 1)[1])
        shutil.copytree(source, command[-1], dirs_exist_ok=True)

    monkeypatch.setattr(transfer.subprocess, "run", copy)
    report = transfer.pull_once(host="example.invalid", remote_spools=[str(spool)],
                                run_id="parallel", destination_root=tmp_path / "destination",
                                identity_file=key, parallel_transfers=4)
    assert report["new_shards"] == len(published) == 4
    assert report["parallel_transfers"] == 4
    assert all(path.is_file() for path in published)


def test_low_destination_space_defers_without_contacting_source(tmp_path, monkeypatch):
    key = tmp_path / "identity"
    key.touch()
    monkeypatch.setattr(transfer.shutil, "disk_usage", lambda path: SimpleNamespace(free=31))
    monkeypatch.setattr(transfer, "_pull_run_manifest", lambda **kwargs: pytest.fail("Source contacted"))
    with pytest.raises(transfer.TransferError, match="Copy deferred; source shards retained"):
        transfer.pull_once(host="example.invalid", remote_spools=["/spool"], run_id="low-space",
                           destination_root=tmp_path / "destination", identity_file=key,
                           minimum_destination_free_bytes=32)


def test_destination_space_is_rechecked_before_copying_each_shard(tmp_path, monkeypatch):
    key = tmp_path / "identity"
    key.touch()
    free = iter([33, 31])
    monkeypatch.setattr(transfer.shutil, "disk_usage", lambda path: SimpleNamespace(free=next(free)))
    monkeypatch.setattr(transfer, "_pull_run_manifest", lambda **kwargs: None)
    monkeypatch.setattr(transfer, "_remote_shards", lambda **kwargs: ["/spool/shard_test"])
    monkeypatch.setattr(transfer.subprocess, "run", lambda *args, **kwargs: pytest.fail("Copy started"))
    monkeypatch.setattr(transfer, "_publish_remote_receipt", lambda **kwargs: pytest.fail("Receipt published"))
    with pytest.raises(transfer.TransferError, match="Copy deferred"):
        transfer.pull_once(host="example.invalid", remote_spools=["/spool"], run_id="low-space",
                           destination_root=tmp_path / "destination", identity_file=key,
                           minimum_destination_free_bytes=32)


def test_destination_space_floor_cannot_be_negative(tmp_path):
    with pytest.raises(transfer.TransferError, match="nonnegative"):
        transfer.pull_once(host="example.invalid", remote_spools=["/spool"], run_id="low-space",
                           destination_root=tmp_path / "destination", identity_file=tmp_path / "key",
                           minimum_destination_free_bytes=-1)


@pytest.mark.parametrize("repair_outcome", ["repaired", "still-corrupt", "low-space"])
def test_full_sized_corrupt_partial_gets_one_guarded_checksum_retry(
    tmp_path, monkeypatch, repair_outcome
):
    spool = tmp_path / "spool"
    writer = ShardWriter(
        run_id="repair", job_id=0, worker_rank=0,
        spool_policies=[SpoolPolicy("fs1", spool, 0)],
        target_shard_bytes=100_000, maximum_shard_bytes=200_000,
        concurrent_writer_reserve=200_000, seed_base=1,
    )
    writer.add_ligand(
        ligand_id="lig", smiles="C", strict_rotatable_bonds=0,
        token_ids=[[1]], statuses=["ok"], coordinates=np.zeros((1, 1, 3), np.float32),
    )
    source = Path(writer.close()[0]["path"])
    destination = tmp_path / "destination"
    shards = destination / "repair/generated_dataset/shards"
    partial = shards / f".{source.name}.partial"
    shutil.copytree(source, partial)
    chunk = partial / "coordinates.zarr/0.0"
    before = chunk.stat()
    damaged = bytearray(chunk.read_bytes())
    damaged[0] ^= 1
    chunk.write_bytes(damaged)
    os.utime(chunk, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert chunk.stat().st_size == (source / "coordinates.zarr/0.0").stat().st_size
    key = tmp_path / "identity"
    key.touch()
    commands, published = [], []
    monkeypatch.setattr(transfer, "_pull_run_manifest", lambda **kwargs: None)
    monkeypatch.setattr(transfer, "_remote_shards", lambda **kwargs: [str(source)])
    monkeypatch.setattr(
        transfer, "_publish_remote_receipt",
        lambda **kwargs: published.append(kwargs["receipt"]),
    )

    def copy(command, **kwargs):
        commands.append(command)
        if "--checksum" in command:
            # Append mode skips existing full-sized files even on a retry.
            assert "--append-verify" not in command
            if repair_outcome == "repaired":
                shutil.copytree(source, command[-1], dirs_exist_ok=True)
        else:
            assert "--append-verify" in command
            # Emulate the normal size/mtime check leaving existing bad bytes.

    monkeypatch.setattr(transfer.subprocess, "run", copy)
    if repair_outcome == "low-space":
        free = iter([33, 33, 31])
        monkeypatch.setattr(
            transfer.shutil, "disk_usage", lambda path: SimpleNamespace(free=next(free))
        )
    kwargs = dict(
        host="example.invalid", remote_spools=[str(spool)], run_id="repair",
        destination_root=destination, identity_file=key, minimum_destination_free_bytes=32,
    )
    if repair_outcome == "repaired":
        report = transfer.pull_once(**kwargs)
        assert report["new_shards"] == 1 and len(commands) == 2
        assert transfer.validate_shard(shards / source.name)["shard_id"] == source.name
        assert len(published) == 1
        assert json.loads(published[0].read_text())["state"] == "verified_at_destination"
        assert not partial.exists()
    else:
        error = transfer.TransferError if repair_outcome == "low-space" else transfer.StorageError
        message = "Copy deferred" if repair_outcome == "low-space" else "Checksum mismatch"
        with pytest.raises(error, match=message):
            transfer.pull_once(**kwargs)
        assert len(commands) == (1 if repair_outcome == "low-space" else 2)
        assert not published and not (shards / source.name).exists()
        assert partial.is_dir()
    assert transfer.validate_shard(source)["shard_id"] == source.name
