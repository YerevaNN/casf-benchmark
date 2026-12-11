from __future__ import annotations

import os
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from casf_benchmark.pilot import offload as offload_module
from casf_benchmark.inference.cli import main as inference_main
from casf_benchmark.pilot.execute import run_shard
from casf_benchmark.pilot.offload import (
    LocalTransferTransport,
    OffloadConfig,
    OffloadError,
    OffloadManager,
    completed_shards,
)
from casf_benchmark.pilot.scheduler import (
    QueueError,
    QueueState,
    load_work_items,
    materialize_work_queues,
    open_queue,
    validate_queue_manifest,
)
from casf_benchmark.pilot.identity import attempt_seed
from casf_benchmark.pilot.production_storage import validate_production_layout
from casf_benchmark.pilot.schema import AttemptDetail, AttemptResult, AttemptStatus
from casf_benchmark.pilot.shard_sizing import load_shard_sizing
from casf_benchmark.pilot.worker import run_claimed_shard, validate_work_item_shard


REPO_ROOT = Path(__file__).resolve().parents[1]
SMOKE_WORKLOAD = REPO_ROOT / "data/pilot/chembl34_v1/workload_smoke_tiered_v1.csv"
SHARD_SIZING = REPO_ROOT / "deployment/configs/shard_sizing_1gb_v1.yaml"


def test_atomic_offload_state_writes_use_unique_temporary_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    destination = tmp_path / ".offload" / "backpressure.json"
    barrier = threading.Barrier(2)
    sources: list[Path] = []
    real_replace = os.replace

    def synchronized_replace(source: Path, target: Path) -> None:
        sources.append(Path(source))
        barrier.wait(timeout=5)
        real_replace(source, target)

    monkeypatch.setattr(offload_module.os, "replace", synchronized_replace)
    payloads = (b'{"worker":0}\n', b'{"worker":1}\n')
    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(lambda payload: offload_module._atomic_write(destination, payload), payloads))

    assert len(set(sources)) == 2
    assert destination.read_bytes() in payloads


def test_production_launchers_seal_before_controlled_shutdown() -> None:
    driver = (REPO_ROOT / "scripts/inference_production_node.sh").read_text()
    finalize = driver[driver.index("finalize() {") : driver.index("trap 'finalize 0 1'")]
    stop_claims = finalize.index('touch "${stop_claims_file}"')
    wait_worker = finalize.index('wait "${worker_step_pid}"')
    release_items = finalize.index('"${control_command}" release-worker-items')
    stop_coordinator = finalize.index('kill -TERM "${coordinator_pid}"')
    assert stop_claims < wait_worker < release_items < stop_coordinator
    assert "trap 'finalize 0 1' USR1" in driver
    assert "--require-method-complete qwen_1p7b_fsq" in driver
    assert "queue-coordinator" in driver
    assert 'worker_prefix="${CASF_WORKER_PREFIX:-firebird}-${method}"' in driver
    assert '--worker-id "${worker_prefix}-slot-${slot}"' in driver
    assert 'export CASF_WORKER_PREFIX="${worker_prefix}"' in driver
    assert 'CASF_QUEUE_COORDINATOR_SOCKET="${coordinator_socket}"' in driver
    assert "coordinator_ready=1" in driver
    assert "write-run-manifest" in driver
    assert '"${control_command}" offload' not in driver
    assert "--gpu-bind=single:1" in driver

    launcher = (REPO_ROOT / "scripts/inference_eight_gpu_production.sbatch").read_text()
    for contract in (
        "#SBATCH --account=firebird",
        "#SBATCH --partition=gpu",
        "#SBATCH --nodes=1",
        "#SBATCH --ntasks=8",
        "#SBATCH --gres=gpu:b200:8",
        "#SBATCH --cpus-per-task=16",
        "#SBATCH --mem=1400G",
        "#SBATCH --exclusive",
        "#SBATCH --time=19:30:00",
        "#SBATCH --signal=B:USR1@600",
        'export CASF_GPU_COUNT="${CASF_GPU_COUNT:-8}"',
        'scripts/inference_production_node.sh"',
    ):
        assert contract in launcher
    assert "requires exactly eight" not in driver


def test_production_shard_sizing_targets_one_gb_from_measured_rates() -> None:
    qwen = load_shard_sizing(SHARD_SIZING, "qwen_1p7b_fsq")
    loqi = load_shard_sizing(SHARD_SIZING, "loqi")
    assert qwen["max_attempts_per_shard"] == 3_333_334
    assert loqi["max_attempts_per_shard"] == 588_236
    for sizing in (qwen, loqi):
        assert sizing["minimum_shard_bytes"] == 1_000_000_000
        assert sizing["maximum_shard_bytes"] == 5_000_000_000
        assert sizing["estimated_bytes_at_attempt_cap"] >= 1_000_000_000
        assert sizing["policy_sha256"] == (
            "14a7abc223767444c8f539f883a6578418af4b379cfda14a5e66ea97e71adf87"
        )


def test_checksumped_method_queues_claim_disjoint_ranges_and_drain(tmp_path: Path):
    queue_root = tmp_path / "queue"
    manifest = materialize_work_queues(SMOKE_WORKLOAD, queue_root)
    assert manifest["n_targets"] == 10
    assert manifest["n_items"] == 20
    items = load_work_items(queue_root)
    assert all(item.attempt_start == 0 for item in items)
    assert all(item.attempt_stop == item.n_attempts for item in items)
    assert {
        (item.method, item.topology_id, index)
        for item in items
        for index in range(item.attempt_start, item.attempt_stop)
    } == {
        (item.method, item.topology_id, index)
        for item in items
        for index in range(item.n_attempts)
    }

    state = QueueState(queue_root)
    state.set_worker_role(
        "gpu-0",
        "qwen_1p7b_fsq",
        previous_model_unloaded=False,
        next_model_validated=True,
    )
    state.set_worker_role(
        "gpu-1",
        "qwen_1p7b_fsq",
        previous_model_unloaded=False,
        next_model_validated=True,
    )
    first = state.claim("qwen_1p7b_fsq", "gpu-0")[0]
    second = state.claim("qwen_1p7b_fsq", "gpu-1")[0]
    assert first.item_id != second.item_id
    with pytest.raises(QueueError, match="still owns"):
        state.set_worker_role(
            "gpu-0",
            "loqi",
            previous_model_unloaded=True,
            next_model_validated=True,
        )
    state.complete(
        [first.item_id],
        "gpu-0",
        shard_path="qwen/shard-0",
        shard_sha256="a" * 64,
    )
    assert state.release_worker("gpu-1", "simulated worker restart") == [
        second.item_id
    ]
    assert state.release_worker("gpu-1", "idempotent shutdown retry") == []
    remaining = state.claim("qwen_1p7b_fsq", "gpu-0", limit=100)
    state.complete(
        [item.item_id for item in remaining],
        "gpu-0",
        shard_path="qwen/shard-rest",
        shard_sha256="b" * 64,
    )
    assert state.method_with_pending("qwen_1p7b_fsq") == "loqi"
    with pytest.raises(QueueError, match="unload and validation"):
        state.set_worker_role(
            "gpu-0",
            "loqi",
            previous_model_unloaded=False,
            next_model_validated=True,
        )
    state.set_worker_role(
        "gpu-0",
        "loqi",
        previous_model_unloaded=True,
        next_model_validated=True,
    )
    loqi = state.claim("loqi", "gpu-0", limit=100)
    state.complete(
        [item.item_id for item in loqi],
        "gpu-0",
        shard_path="loqi/shard-all",
        shard_sha256="c" * 64,
    )
    summary = QueueState(queue_root).summary()
    assert summary["complete"] is True
    assert summary["counts"]["qwen_1p7b_fsq"]["complete"] == 10
    assert summary["counts"]["loqi"]["complete"] == 10


def test_firebird_queue_chunks_exact_ranges_groups_and_config_hashes(tmp_path: Path):
    first_id = next(iter(__import__("csv").DictReader(SMOKE_WORKLOAD.open())))[
        "topology_id"
    ]
    hashes = {"qwen_1p7b_fsq": "a" * 64, "loqi": "b" * 64}
    manifest = materialize_work_queues(
        SMOKE_WORKLOAD,
        tmp_path / "queue",
        config_hashes=hashes,
        optimization_ligand_ids={first_id},
        attempts_per_item=128,
    )
    items = load_work_items(tmp_path / "queue")
    assert manifest["config_hashes"] == hashes
    assert {item.batch_group for item in items} == {"optimization", "production"}
    for method in ("qwen_1p7b_fsq", "loqi"):
        method_items = [item for item in items if item.method == method]
        assert all(item.config_hash == hashes[method] for item in method_items)
        by_ligand = {}
        for item in method_items:
            by_ligand.setdefault(item.topology_id, []).append(
                (item.attempt_start, item.attempt_stop)
            )
        for spans in by_ligand.values():
            assert sorted(spans)[0][0] == 0
            assert all(left[1] == right[0] for left, right in zip(sorted(spans), sorted(spans)[1:]))


def test_node_local_coordinator_is_the_queue_writer(tmp_path: Path, monkeypatch) -> None:
    queue = tmp_path / "queue"
    socket_path = tmp_path / "coordinator.sock"
    materialize_work_queues(SMOKE_WORKLOAD, queue)
    process = subprocess.Popen(
        [
            "casf-inference",
            "queue-coordinator",
            "--queue",
            str(queue),
            "--socket",
            str(socket_path),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.time() + 5
        while not socket_path.exists() and time.time() < deadline:
            time.sleep(0.02)
        assert socket_path.exists()
        monkeypatch.setenv("CASF_QUEUE_COORDINATOR_SOCKET", str(socket_path))
        state = open_queue(queue)
        state.set_worker_role(
            "gpu-0",
            "qwen_1p7b_fsq",
            previous_model_unloaded=False,
            next_model_validated=True,
        )
        claimed = state.claim("qwen_1p7b_fsq", "gpu-0", limit=1)
        assert len(claimed) == 1
        assert state.summary()["counts"]["qwen_1p7b_fsq"]["running"] == 1
    finally:
        process.terminate()
        process.wait(timeout=5)


def test_production_parquet_zarr_layout_omits_failed_coordinates(tmp_path: Path):
    queue = tmp_path / "queue"
    config_hash = "a" * 64
    materialize_work_queues(
        SMOKE_WORKLOAD,
        queue,
        config_hashes={"qwen_1p7b_fsq": config_hash, "loqi": "b" * 64},
        attempts_per_item=2,
    )
    state = QueueState(queue)
    state.set_worker_role(
        "gpu-0",
        "qwen_1p7b_fsq",
        previous_model_unloaded=False,
        next_model_validated=True,
    )
    items = state.claim("qwen_1p7b_fsq", "gpu-0", limit=1)

    class Generator:
        def generate(self, specs):
            return [
                AttemptResult(
                    specs[0],
                    AttemptStatus.SUCCESS,
                    AttemptDetail.NONE,
                    np.ones((specs[0].prompt_atom_count, 3), dtype=np.float32),
                ),
                AttemptResult(
                    specs[1],
                    AttemptStatus.BOND_TOPOLOGY_MISMATCH,
                    AttemptDetail.GRAPH_MISMATCH,
                    np.ones((specs[1].prompt_atom_count, 3), dtype=np.float32),
                ),
            ]

    result = run_claimed_shard(
        state,
        items,
        worker_id="gpu-0",
        generator=Generator(),
        spool_root=tmp_path / "spool",
        run_id="firebird-run-v1",
        config={
            "config_hash": config_hash,
            "production_storage": "parquet_zarr_v1",
        },
    )
    shard = tmp_path / "spool" / result["shard"]
    audit = validate_production_layout(shard)
    assert audit["attempts"] == 2
    assert audit["successes"] == 1
    assert audit["failures"] == 1
    records = np.load(shard / "attempts.npy")
    assert int(records["coord_atoms"][1]) == 0
    assert int(records["seed"][0]) == attempt_seed(
        "qwen_1p7b_fsq",
        items[0].topology_id,
        0,
        global_seed="firebird-run-v1",
    )


def test_queue_manifest_corruption_is_rejected(tmp_path: Path):
    queue_root = tmp_path / "queue"
    materialize_work_queues(SMOKE_WORKLOAD, queue_root)
    with (queue_root / "items.jsonl").open("ab") as handle:
        handle.write(b"corrupt\n")
    with pytest.raises(QueueError, match="checksum"):
        validate_queue_manifest(queue_root)


def test_installed_cli_materializes_and_reports_queue(tmp_path: Path, capsys):
    queue_root = tmp_path / "queue"
    assert inference_main(
        [
            "materialize-queues",
            "--workload",
            str(SMOKE_WORKLOAD),
            "--output",
            str(queue_root),
        ]
    ) == 0
    assert '"n_items": 20' in capsys.readouterr().out
    assert inference_main(["queue-status", "--queue", str(queue_root)]) == 0
    assert '"complete": false' in capsys.readouterr().out
    assert inference_main(
        [
            "queue-next-method",
            "--queue",
            str(queue_root),
            "--current-method",
            "qwen_1p7b_fsq",
            "--plain",
        ]
    ) == 0
    assert capsys.readouterr().out.strip() == "qwen_1p7b_fsq"
    with pytest.raises(RuntimeError, match="not complete"):
        inference_main(
            ["queue-status", "--queue", str(queue_root), "--require-complete"]
        )


def test_installed_cli_releases_all_stopped_worker_items(tmp_path: Path, capsys):
    queue_root = tmp_path / "queue"
    materialize_work_queues(SMOKE_WORKLOAD, queue_root)
    state = QueueState(queue_root)
    state.set_worker_role(
        "gb200-slot-0",
        "qwen_1p7b_fsq",
        previous_model_unloaded=False,
        next_model_validated=True,
    )
    claimed = state.claim("qwen_1p7b_fsq", "gb200-slot-0", limit=3)
    assert len(claimed) == 3

    assert inference_main(
        [
            "release-worker-items",
            "--queue",
            str(queue_root),
            "--worker-id",
            "gb200-slot-0",
            "--reason",
            "controlled Slurm shutdown",
        ]
    ) == 0
    output = capsys.readouterr().out
    assert '"released_count": 3' in output
    summary = QueueState(queue_root).summary()
    assert summary["counts"]["qwen_1p7b_fsq"]["running"] == 0
    assert summary["counts"]["qwen_1p7b_fsq"]["pending"] == 10


class _FakeGenerator:
    def __init__(self):
        self.calls = 0
        self.generate_seconds = 0.0
        self.decode_seconds = 0.0

    def generate(self, specs):
        self.calls += 1
        return [
            AttemptResult(
                spec,
                AttemptStatus.SUCCESS,
                AttemptDetail.NONE,
                np.full((3, 3), spec.attempt_index, dtype=np.float32),
            )
            for spec in specs
        ]


def test_worker_validates_multiple_chunks_for_one_ligand(tmp_path: Path):
    queue_root = tmp_path / "queue"
    materialize_work_queues(
        SMOKE_WORKLOAD,
        queue_root,
        attempts_per_item=128,
    )
    state = QueueState(queue_root)
    state.set_worker_role(
        "gpu-0",
        "qwen_1p7b_fsq",
        previous_model_unloaded=False,
        next_model_validated=True,
    )
    claimed = state.claim(
        "qwen_1p7b_fsq", "gpu-0", limit=2, max_attempts=192
    )
    assert len(claimed) == 2
    assert len({item.target_ordinal for item in claimed}) == 1
    assert [(item.attempt_start, item.attempt_stop) for item in claimed] == [
        (0, 128),
        (128, 192),
    ]

    result = run_claimed_shard(
        state,
        claimed,
        worker_id="gpu-0",
        generator=_FakeGenerator(),
        spool_root=tmp_path / "spool",
        run_id="multi-chunk-test",
        config={"engine": "fake", "ligand_scheduling": "limited_mixed"},
    )

    assert result["attempts"] == 192
    assert state.summary()["counts"]["qwen_1p7b_fsq"]["complete"] == 2


class _FailFirstCompletion:
    def __init__(self, state):
        self.state = state
        self.failed = False
        self.heartbeats = 0

    def __getattr__(self, name):
        return getattr(self.state, name)

    def complete(self, *args, **kwargs):
        if not self.failed:
            self.failed = True
            raise RuntimeError("simulated crash after shard finalization")
        return self.state.complete(*args, **kwargs)

    def heartbeat(self, *args, **kwargs):
        self.heartbeats += 1
        return self.state.heartbeat(*args, **kwargs)


def test_resident_worker_recovers_finalized_unacknowledged_shard(tmp_path: Path):
    queue_root = tmp_path / "queue"
    materialize_work_queues(SMOKE_WORKLOAD, queue_root)
    state = QueueState(queue_root)
    state.set_worker_role(
        "gpu-0",
        "qwen_1p7b_fsq",
        previous_model_unloaded=False,
        next_model_validated=True,
    )
    claimed = state.claim(
        "qwen_1p7b_fsq", "gpu-0", limit=10, max_attempts=200
    )
    assert len(claimed) == 1
    generator = _FakeGenerator()
    flaky = _FailFirstCompletion(state)
    with pytest.raises(RuntimeError, match="after shard finalization"):
        run_claimed_shard(
            flaky,
            claimed,
            worker_id="gpu-0",
            generator=generator,
            spool_root=tmp_path / "spool",
            run_id="mixed-test",
            config={"engine": "fake"},
        )
    assert generator.calls == 1
    assert flaky.heartbeats == 1
    reclaimed = state.claim(
        "qwen_1p7b_fsq", "gpu-0", limit=10, max_attempts=200
    )
    assert [item.item_id for item in reclaimed] == [item.item_id for item in claimed]
    result = run_claimed_shard(
        state,
        reclaimed,
        worker_id="gpu-0",
        generator=generator,
        spool_root=tmp_path / "spool",
        run_id="mixed-test",
        config={"engine": "fake"},
    )
    assert result["status"] == "recovered_complete"
    assert generator.calls == 1
    shard = tmp_path / "spool" / result["shard"]
    validate_work_item_shard(
        shard,
        items=reclaimed,
        method="qwen_1p7b_fsq",
        run_id="mixed-test",
    )


def _write_shard(root: Path, shard_id: str, ordinal: int) -> Path:
    row = {
        "topology_id": f"mol-{ordinal}",
        "generator_prompt_smiles": "CCO",
        "heavy_atom_count": "3",
        "total_atom_count": "9",
        "rotatable_bond_count": "1",
        "torsion_atoms": "",
        "qwen_attempts": "2",
        "loqi_attempts": "0",
        "total_attempts": "2",
    }

    def generate(specs):
        return [
            AttemptResult(
                spec,
                AttemptStatus.SUCCESS,
                AttemptDetail.NONE,
                np.full((3, 3), spec.attempt_index + ordinal, dtype=np.float32),
            )
            for spec in specs
        ]

    return run_shard(
        [row],
        method="qwen_1p7b_fsq",
        generate=generate,
        output_dir=root / "worker-0" / "qwen_1p7b_fsq",
        shard_id=shard_id,
        run_id="offload-test",
        config={},
        ordinal_offset=ordinal,
    )


def _offload_config(spool: Path) -> OffloadConfig:
    return OffloadConfig(
        local_spool=spool,
        spool_capacity_bytes=10_000_000,
        transfer_start_watermark_bytes=1,
        generation_pause_watermark_bytes=8_000_000,
        generation_resume_watermark_bytes=4_000_000,
        minimum_free_bytes=1,
        target_batch_min_bytes=0,
        target_batch_max_bytes=10_000_000,
    )


def test_interrupted_transfer_resumes_and_deletes_only_after_receipt(tmp_path: Path):
    spool = tmp_path / "spool"
    _write_shard(spool, "shard_00000", 0)
    _write_shard(spool, "shard_00001", 1)
    originals = completed_shards(spool)
    remote = tmp_path / "remote"
    transport = LocalTransferTransport(remote, interrupt_after_files=1)
    manager = OffloadManager(_offload_config(spool), transport)
    with pytest.raises(ConnectionError, match="interrupted"):
        manager.run_once(force=True)
    assert all(path.is_dir() for path in originals)

    result = manager.run_once(force=True)
    assert result["deleted_after_verified_receipt"] is True
    assert len(result["deleted_shards"]) == 1
    assert not originals[0].exists()
    assert originals[1].exists()
    second = manager.run_once(force=True)
    assert second["deleted_after_verified_receipt"] is True
    assert not originals[1].exists()
    assert manager.run_once(force=True) is None
    remote_batches = list((remote / "batches").iterdir())
    assert len(remote_batches) == 2
    assert all((batch / "COMPLETE").is_file() for batch in remote_batches)


def test_offload_cli_fault_injection_is_local_only_and_resumable(
    tmp_path: Path,
) -> None:
    spool = tmp_path / "spool"
    shard = _write_shard(spool, "shard_00000", 0)
    remote = tmp_path / "remote"
    config = tmp_path / "offload.yaml"
    config.write_text(
        """\
schema_version: 1
spool_capacity_bytes: 10000000
transfer_start_watermark_bytes: 1
generation_pause_watermark_bytes: 8000000
generation_resume_watermark_bytes: 4000000
minimum_free_bytes: 1
target_batch_min_bytes: 0
target_batch_max_bytes: 10000000
"""
    )
    interrupted = [
        "offload",
        "--config",
        str(config),
        "--spool",
        str(spool),
        "--local-destination",
        str(remote),
        "--force",
        "--test-interrupt-after-files",
        "1",
    ]
    with pytest.raises(ConnectionError, match="interrupted"):
        inference_main(interrupted)
    assert shard.is_dir()
    assert inference_main(interrupted[:-2]) == 0
    assert not shard.exists()

    with pytest.raises(ValueError, match="local rehearsal"):
        inference_main(
            [
                "offload",
                "--config",
                str(config),
                "--spool",
                str(spool),
                "--force",
                "--test-interrupt-after-files",
                "1",
            ]
        )


class _CorruptReceiptTransport:
    def __init__(self, wrapped):
        self.wrapped = wrapped

    def transfer(self, spool, control, manifest):
        receipt = self.wrapped.transfer(spool, control, manifest)
        return receipt.replace(b'"verified":true', b'"verified":false')


def test_corrupt_receipt_never_deletes_local_output(tmp_path: Path):
    spool = tmp_path / "spool"
    shard = _write_shard(spool, "shard_00000", 0)
    remote = tmp_path / "remote"
    local = LocalTransferTransport(remote)
    manager = OffloadManager(_offload_config(spool), _CorruptReceiptTransport(local))
    with pytest.raises(OffloadError, match="checksum"):
        manager.run_once(force=True)
    assert shard.is_dir()
    recovered = OffloadManager(_offload_config(spool), local).run_once(force=True)
    assert recovered["deleted_after_verified_receipt"] is True
    assert not shard.exists()


def test_backpressure_pauses_before_capacity_and_resumes_after_offload(tmp_path: Path):
    spool = tmp_path / "spool"
    _write_shard(spool, "shard_00000", 0)
    config = OffloadConfig(
        local_spool=spool,
        spool_capacity_bytes=100_000,
        transfer_start_watermark_bytes=1,
        generation_pause_watermark_bytes=1,
        generation_resume_watermark_bytes=0,
        minimum_free_bytes=10,
        target_batch_min_bytes=0,
        target_batch_max_bytes=100_000,
    )
    manager = OffloadManager(config, LocalTransferTransport(tmp_path / "remote"))
    assert manager.admission_status(free_bytes_override=100_000)["paused"] is True
    manager.run_once(force=True)
    status = manager.admission_status(free_bytes_override=100_000)
    assert status["paused"] is False
    assert status["spool_used_bytes"] == 0
