"""Seeds, failure retention, storage recovery, QC, diversity, and cost projection."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from casf_benchmark.pilot.execute import (
    apply_batch_overrides,
    pending_shards,
    run_shard,
    shard_rows_by_attempts,
)
from casf_benchmark.pilot.loqi import effective_batch_size
from casf_benchmark.pilot.projection import (
    ShardTiming,
    project_materialized_workload,
    project_scale,
)
from casf_benchmark.pilot.qc import flag_conformer, reference_geometry
from casf_benchmark.pilot.schema import (
    AttemptDetail,
    AttemptResult,
    AttemptSpec,
    AttemptStatus,
    plan_attempts,
)
from casf_benchmark.pilot.storage import (
    ShardError,
    discard_partial,
    read_binary_shard,
    shard_storage_report,
    validate_binary_shard,
    write_binary_shard,
    write_columnar_npz,
)
from casf_benchmark.pilot.storage_benchmark import benchmark_storage_formats
from casf_benchmark.pilot.diversity import MIXTURES, mixture_pool, summarize_pool


def _row(identity: str, smiles: str = "CCO") -> dict[str, str]:
    return {
        "topology_id": identity,
        "generator_prompt_smiles": smiles,
        "heavy_atom_count": "3",
        "total_atom_count": "9",
        "rotatable_bond_count": "1",
        "torsion_atoms": "0-1-2-0",
    }


def _budget_row(identity: str, tier: str, qwen: int, loqi: int) -> dict[str, str]:
    row = _row(identity)
    row.update(
        {
            "generation_tier": tier,
            "total_attempts": str(qwen + loqi),
            "qwen_attempts": str(qwen),
            "loqi_attempts": str(loqi),
        }
    )
    return row


def _spec(ordinal: int, attempt: int) -> AttemptSpec:
    return AttemptSpec(
        target_ordinal=ordinal,
        topology_id=f"id-{ordinal}",
        smiles="CCO",
        attempt_index=attempt,
        seed=1000 + attempt,
        heavy_atom_count=3,
        total_atom_count=9,
    )


def _coords(scale: float = 1.0) -> np.ndarray:
    return np.array(
        [[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [2.2, 1.2, 0.0]],
        dtype=np.float32,
    ) * scale


def test_plan_keeps_every_attempt_index_without_refill() -> None:
    specs = plan_attempts([_row("mol-a"), _row("mol-b")], method="qwen_1p7b_fsq", n_attempts=4)
    assert [spec.attempt_index for spec in specs] == [0, 1, 2, 3, 0, 1, 2, 3]
    assert len({spec.seed for spec in specs}) == 8


def test_run_shard_uses_each_rows_materialized_method_count(tmp_path: Path) -> None:
    rows = [_row("mol-a"), _row("mol-b")]
    rows[0].update({"qwen_attempts": "2", "loqi_attempts": "1", "total_attempts": "3"})
    rows[1].update({"qwen_attempts": "4", "loqi_attempts": "2", "total_attempts": "6"})

    call_sizes = []

    def generate(specs):
        call_sizes.append(len(specs))
        return [
            AttemptResult(spec, AttemptStatus.SUCCESS, AttemptDetail.NONE, _coords())
            for spec in specs
        ]

    path = run_shard(
        rows,
        method="qwen_1p7b_fsq",
        generate=generate,
        output_dir=tmp_path,
        shard_id="shard_00000",
        run_id="variable",
        config={},
    )
    meta, records, _coords_array = read_binary_shard(path)
    assert list(records["attempt_index"]) == [0, 1, 0, 1, 2, 3]
    assert [target["method_attempts"] for target in meta["targets"]] == [2, 4]
    assert call_sizes == [2, 4]
    assert "storage_compression_seconds" in meta["timings"]
    validate_binary_shard(path)


def test_attempt_bounded_shard_plan_keeps_targets_whole() -> None:
    rows = [_row("mol-a"), _row("mol-b"), _row("mol-c")]
    for row, count in zip(rows, (192, 192, 375)):
        row["qwen_attempts"] = str(count)
    planned = shard_rows_by_attempts(
        rows,
        method="qwen_1p7b_fsq",
        max_attempts_per_shard=500,
    )
    assert [[row["topology_id"] for row in shard] for shard in planned] == [
        ["mol-a", "mol-b"],
        ["mol-c"],
    ]


def test_interrupted_incremental_write_is_restarted_from_partial(tmp_path: Path) -> None:
    rows = [_row("mol-a"), _row("mol-b")]
    for row in rows:
        row["qwen_attempts"] = "2"
    calls = 0

    def interrupted(specs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("simulated interruption")
        return [
            AttemptResult(spec, AttemptStatus.SUCCESS, AttemptDetail.NONE, _coords())
            for spec in specs
        ]

    with pytest.raises(RuntimeError, match="simulated interruption"):
        run_shard(
            rows,
            method="qwen_1p7b_fsq",
            generate=interrupted,
            output_dir=tmp_path,
            shard_id="shard_00000",
            run_id="resume",
            config={},
        )
    partial = tmp_path / "shard_00000.partial"
    assert partial.is_dir()
    assert not (tmp_path / "shard_00000").exists()
    assert not (partial / "shard.json").exists()

    def complete(specs):
        return [
            AttemptResult(spec, AttemptStatus.SUCCESS, AttemptDetail.NONE, _coords())
            for spec in specs
        ]

    completed = run_shard(
        rows,
        method="qwen_1p7b_fsq",
        generate=complete,
        output_dir=tmp_path,
        shard_id="shard_00000",
        run_id="resume",
        config={},
    )
    assert completed is not None and not partial.exists()
    _meta, records, _coords_array = read_binary_shard(completed)
    assert len(records) == 4


def test_resume_validates_exact_manifest_method_count(tmp_path: Path) -> None:
    rows = [_row("mol-a"), _row("mol-b")]
    for row in rows:
        row["qwen_attempts"] = "2"

    def generate(specs):
        return [
            AttemptResult(spec, AttemptStatus.SUCCESS, AttemptDetail.NONE, _coords())
            for spec in specs
        ]

    run_shard(
        rows[:1],
        method="qwen_1p7b_fsq",
        generate=generate,
        output_dir=tmp_path,
        shard_id="shard_00000",
        run_id="strict-resume",
        config={},
    )
    pending = pending_shards(
        rows,
        tmp_path,
        1,
        method="qwen_1p7b_fsq",
        run_id="strict-resume",
    )
    assert [item[0] for item in pending] == ["shard_00001"]
    changed = [dict(row) for row in rows]
    changed[0]["qwen_attempts"] = "3"
    with pytest.raises(ShardError, match="count mismatch|attempt indexes"):
        pending_shards(
            changed,
            tmp_path,
            1,
            method="qwen_1p7b_fsq",
            run_id="strict-resume",
        )


@pytest.mark.parametrize("failure_mode", ["missing", "duplicate"])
def test_generation_cannot_drop_or_duplicate_attempts(
    tmp_path: Path, failure_mode: str
) -> None:
    row = _row("mol-a")
    row["qwen_attempts"] = "3"

    def broken(specs):
        chosen = specs[:-1] if failure_mode == "missing" else [specs[0], specs[0], specs[2]]
        return [
            AttemptResult(spec, AttemptStatus.SUCCESS, AttemptDetail.NONE, _coords())
            for spec in chosen
        ]

    with pytest.raises(RuntimeError, match="dropped, duplicated, or reordered"):
        run_shard(
            [row],
            method="qwen_1p7b_fsq",
            generate=broken,
            output_dir=tmp_path,
            shard_id="shard_00000",
            run_id="bad-attempts",
            config={},
        )
    assert (tmp_path / "shard_00000.partial").is_dir()
    assert not (tmp_path / "shard_00000").exists()


def test_fake_generator_failure_is_stored_and_not_refilled(tmp_path: Path) -> None:
    rows = [_row("mol-a"), _row("mol-b")]

    def generate(specs):
        results = []
        for spec in specs:
            if spec.attempt_index == 1:
                results.append(
                    AttemptResult(spec, AttemptStatus.GENERATOR_EXCEPTION, AttemptDetail.EXCEPTION, None, "boom")
                )
            else:
                results.append(
                    AttemptResult(spec, AttemptStatus.SUCCESS, AttemptDetail.NONE, _coords(1 + spec.attempt_index))
                )
        return results

    path = run_shard(
        rows,
        method="qwen_1p7b_fsq",
        n_attempts=3,
        generate=generate,
        output_dir=tmp_path,
        shard_id="shard_00000",
        run_id="test",
        config={"post_generation_minimization": False},
        also_write_npz=True,
    )
    assert path is not None
    meta, records, coords = read_binary_shard(path)
    assert meta["statement"].startswith("raw generator output")
    assert list(records["attempt_index"]) == [0, 1, 2, 0, 1, 2]
    assert list(records["status"]) == [0, 1, 0, 0, 1, 0]
    assert int(records["coord_atoms"][1]) == 0
    assert coords.shape[1] == 3
    frozen_meta = (path / "shard.json").read_bytes()
    assert run_shard(
        rows,
        method="qwen_1p7b_fsq",
        n_attempts=3,
        generate=generate,
        output_dir=tmp_path,
        shard_id="shard_00000",
        run_id="test",
        config={},
    ) is None
    assert (path / "shard.json").read_bytes() == frozen_meta
    pending = pending_shards(rows, tmp_path, molecules_per_shard=2)
    assert pending == []


def test_interrupted_partial_is_invisible_and_corruption_is_shard_local(tmp_path: Path) -> None:
    partial = tmp_path / "shard_00001.partial"
    partial.mkdir()
    (partial / "coords.f32.zlib").write_bytes(b"not finished")
    assert discard_partial(partial)
    assert not partial.exists()
    results = [
        AttemptResult(_spec(0, 0), AttemptStatus.SUCCESS, AttemptDetail.NONE, _coords()),
        AttemptResult(_spec(0, 1), AttemptStatus.NON_FINITE_COORDINATES, AttemptDetail.NON_FINITE, np.array([[1.0, np.nan, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)),
    ]
    destination = tmp_path / "shard_00002"
    write_binary_shard(
        destination,
        results,
        run_id="test",
        method="loqi",
        shard_id="shard_00002",
        targets=[{"topology_id": "id-0"}],
    )
    blob = destination / "coords.f32.zlib"
    payload = bytearray(blob.read_bytes())
    payload[-1] ^= 0xFF
    blob.write_bytes(payload)
    with pytest.raises(Exception, match="checksum"):
        read_binary_shard(destination)
    other = tmp_path / "shard_00003"
    write_binary_shard(
        other,
        results[:1],
        run_id="test",
        method="loqi",
        shard_id="shard_00003",
        targets=[{"topology_id": "id-1"}],
    )
    read_binary_shard(other)


def test_binary_and_npz_round_trip_and_byte_report(tmp_path: Path) -> None:
    results = [
        AttemptResult(_spec(0, attempt), AttemptStatus.SUCCESS, AttemptDetail.NONE, _coords(0.5 + attempt))
        for attempt in range(5)
    ]
    binary = tmp_path / "shard_00000"
    write_binary_shard(
        binary,
        results,
        run_id="test",
        method="qwen_1p7b_fsq",
        shard_id="shard_00000",
        targets=[{"topology_id": "id-0", "heavy_atom_count": 3}],
    )
    npz = write_columnar_npz(tmp_path / "columnar.npz", results)
    report = shard_storage_report(binary)
    assert report["n_success"] == 5
    assert report["bytes_per_success"] > 0
    assert npz.is_file() and npz.stat().st_size > 0
    _meta, records, coords = read_binary_shard(binary)
    assert records.shape[0] == 5
    assert coords.shape == (15, 3)


def test_storage_benchmark_replays_identical_arrays_and_retains_zlib(tmp_path: Path) -> None:
    results = [
        AttemptResult(
            _spec(0, attempt),
            AttemptStatus.SUCCESS,
            AttemptDetail.NONE,
            _coords(0.5 + attempt),
        )
        for attempt in range(5)
    ]
    binary = tmp_path / "shard_00000"
    write_binary_shard(
        binary,
        results,
        run_id="storage-benchmark",
        method="qwen_1p7b_fsq",
        shard_id="shard_00000",
        targets=[{"topology_id": "id-0", "heavy_atom_count": 3}],
    )
    report = benchmark_storage_formats(
        binary,
        tmp_path / "comparison.npz",
        repetitions=2,
    )
    assert report["attempts"] == 5
    assert report["formats"]["binary_v1"]["bounded_incremental_writer"] is True
    alternative = report["formats"]["columnar_npz_v1"]
    assert alternative["bounded_incremental_writer"] is False
    assert alternative["attempt_records_bitwise_equal"] is True
    assert alternative["coordinates_bitwise_equal"] is True
    assert alternative["bytes_per_attempt"] > 0
    assert alternative["median_checksum_seconds"] > 0
    assert report["selection"]["selected_format"] == "binary_v1"


def test_qc_flags_do_not_mutate_coordinates() -> None:
    smiles = "CCO"
    heavy, bonds, angles = reference_geometry(smiles)
    coords = np.array(
        [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [2.2, 1.3, 0.1]],
        dtype=np.float64,
    )
    original = coords.copy()
    flags = flag_conformer(coords, heavy_atom_count=heavy, bonds=bonds, angles=angles)
    assert flags & 1 == 0
    np.testing.assert_array_equal(coords, original)
    exploded = coords.copy()
    exploded[2] = [80.0, 0.0, 0.0]
    assert flag_conformer(exploded, heavy_atom_count=heavy, bonds=bonds, angles=angles) != 0


def test_mixture_prefixes_do_not_regenerate_or_refill() -> None:
    qwen = {index: _coords(index + 1) for index in range(4)}
    qwen[2] = None
    loqi = {index: _coords(10 + index) for index in range(4)}
    pool = mixture_pool(qwen, loqi, 3, 1, 3)
    assert len(pool) == 3  # qwen 0, qwen 1, loqi 0; qwen 2 failed
    summary = summarize_pool(pool, torsions=[])
    assert summary["n_conformers"] == 3
    assert MIXTURES[0] == (1000, 0)


def test_effective_batch_matches_loqi_quadratic_rule() -> None:
    assert effective_batch_size(50, 768, 50, 4096) == 768
    assert effective_batch_size(25, 768, 50, 4096) == math_floor(768 * 4)
    assert effective_batch_size(10, 1024, 50, 2048) == 2048


def math_floor(value: float) -> int:
    return int(value)


def test_projection_uses_eligible_population_and_allocation() -> None:
    timings = [
        ShardTiming("qwen_1p7b_fsq", 1000, 900, 10.0, 20.0, 500_000),
        ShardTiming("qwen_1p7b_fsq", 1000, 800, 20.0, 40.0, 700_000),
        ShardTiming("loqi", 1000, 950, 40.0, 20.0, 800_000),
        ShardTiming("loqi", 1000, 900, 50.0, 40.0, 900_000),
    ]
    projected = project_scale(
        timings,
        n_eligible=100,
        attempts_per_target=1000,
        qwen_fraction=0.75,
        bytes_per_success=650,
        success_rate=0.9,
        molecules_per_shard=25,
        gpu_counts=(8,),
        upper_bound_compounds=200,
    )
    assert projected["total_attempts"] == 100_000
    assert projected["gpu_hours_median"] > 0
    assert projected["upper_bound_gpu_hours_median"] == pytest.approx(
        projected["gpu_hours_median"] * 2
    )
    assert projected["wall_clock_hours"]["8"]["slow_hours"] >= projected["wall_clock_hours"]["8"]["fast_hours"]


def test_materialized_projection_preserves_tier_budgets_and_population_total() -> None:
    rows = [
        _budget_row("small-a", "small", 192, 64),
        _budget_row("small-b", "small", 192, 64),
        _budget_row("large-a", "large", 750, 250),
    ]

    def report(method: str, config_id: str, seconds: float, successes: int) -> dict:
        return {
            "status": "complete",
            "config_id": config_id,
            "method": method,
            "git_commit": "a" * 40,
            "environment_lock_sha256": "b" * 64,
            "artifact_manifest_sha256": "c" * 64,
            "results": [
                {
                    "target_index": index,
                    "topology_id": row["topology_id"],
                    "attempts": 100,
                    "successes": successes,
                    "node_seconds": seconds,
                    "storage": {"bytes_per_attempt": 200.0 + index},
                }
                for index, row in enumerate(rows)
            ],
        }

    projected = project_materialized_workload(
        rows,
        [
            report("qwen_1p7b_fsq", "qwen-final", 2.0, 80),
            report("loqi", "loqi-final", 5.0, 90),
        ],
        populations={"parents": 10, "topologies": 13},
        gpu_count=8,
        offload_batch_bytes=1_000_000_000,
    )
    parents = projected["projections"]["parents"]
    assert sum(parents["tier_target_allocation"].values()) == 10
    assert parents["tier_target_allocation"] == {"small": 7, "large": 3}
    assert parents["by_tier"]["small"]["methods"]["qwen_1p7b_fsq"][
        "attempts"
    ] == 7 * 192
    assert parents["by_tier"]["large"]["methods"]["loqi"]["attempts"] == 3 * 250
    assert parents["total_attempts"] == 7 * 256 + 3 * 1000
    split = parents["recommended_starting_gpu_split"]
    assert split["qwen_gpus"] + split["loqi_gpus"] == 8
    assert parents["projected_offload_cadence_seconds"] > 0
    assert projected["population_decision_required"] is True


def test_materialized_projection_requires_both_method_measurements() -> None:
    rows = [_budget_row("small-a", "small", 192, 64)]
    qwen_only = {
        "status": "complete",
        "config_id": "qwen-only",
        "method": "qwen_1p7b_fsq",
        "results": [
            {
                "target_index": 0,
                "topology_id": "small-a",
                "attempts": 100,
                "successes": 80,
                "node_seconds": 2.0,
                "storage": {"bytes_per_attempt": 200.0},
            }
        ],
    }
    with pytest.raises(ValueError, match="No benchmark evidence.*loqi"):
        project_materialized_workload(
            rows,
            [qwen_only],
            populations={"parents": 10},
        )


def test_batch_overrides_do_not_edit_the_source_mapping() -> None:
    frozen = {"batch_size": 512, "reference_batch_size": 768, "run_id": "pilot-v1"}
    tuned = apply_batch_overrides(frozen, batch_size=256, reference_batch_size=1024)
    assert tuned["batch_size"] == 256
    assert tuned["reference_batch_size"] == 1024
    assert frozen["batch_size"] == 512
    assert apply_batch_overrides(frozen) == frozen
