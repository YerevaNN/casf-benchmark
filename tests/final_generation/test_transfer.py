import shutil
import threading
from pathlib import Path

import numpy as np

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
