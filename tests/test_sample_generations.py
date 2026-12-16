import json
import zlib

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from casf_benchmark.validation import sample_generations as sample
from casf_benchmark.validation.complete_sample_coverage import _extract, _plan_missing


def test_coverage_supplement_uses_only_absent_eligible_ligands():
    molecules = pa.table(
        {
            "ligand_id": ["covered", "neither", "only_q", "only_l", "both"],
            "qwen_valid": [1, 0, 3, 0, 3],
            "loqi_valid": [1, 0, 0, 1, 2],
            "qwen_shard_id": ["Q"] * 5,
            "loqi_shard_id": ["L"] * 5,
        }
    )
    seen = pa.array(["covered"])
    missing, groups = _plan_missing(molecules, seen, seed=19)
    assert missing.to_pylist() == ["both", "only_l", "only_q"]
    assert len(groups["Q"]) + len(groups["L"]) == 3
    assert ("only_l", 0, 1) in groups["L"]
    assert any(key == "only_q" for key, _, _ in groups["Q"])
    assert all(
        0 <= rank < count for entries in groups.values() for _, rank, count in entries
    )
    assert _plan_missing(molecules.take([4, 0, 3, 2, 1]), seen, seed=19)[1] == groups
    with pytest.raises(ValueError, match="ineligible"):
        _plan_missing(molecules, pa.array(["neither"]), seed=19)


@pytest.mark.parametrize(("generator", "atoms"), [(sample.QWEN, 2), ("loqi", 3)])
def test_coverage_rank_skips_failed_rows_preserves_xyz(tmp_path, generator, atoms):
    source = _source(tmp_path, generator, 8, atoms)
    t = _extract((tmp_path, source, [("a", 3, 6)]))
    assert t["attempt_id"].to_pylist() == [5]
    assert t["structural_valid"][0].as_py()
    np.testing.assert_array_equal(
        t["xyz"][0].as_py(), np.arange(15 * atoms, 18 * atoms).reshape(-1, 3)
    )
    with pytest.raises(ValueError, match="Invalid source ranks"):
        _extract((tmp_path, source, [("a", 6, 6)]))


def test_uniform_allocation_large_pool_and_reproducibility():
    sizes = [150_000_001, 330_000_000, 120_000_000, 360_000_000, 165_474_048]
    target = 112_547_405
    counts = sample._allocate(sizes, target, np.random.default_rng(144))
    assert sum(counts) == target
    assert all(0 <= k <= n for k, n in zip(counts, sizes))
    assert counts == sample._allocate(sizes, target, np.random.default_rng(144))
    assert counts != sample._allocate(sizes, target, np.random.default_rng(145))


def _source(root, generator, n, atoms):
    folder = root / generator
    coords = folder / "coordinates.zarr"
    coords.mkdir(parents=True)
    codec = {"id": "zlib"} if generator == "loqi" else None
    spec = {
        "zarr_format": 2,
        "shape": [n * atoms, 3],
        "chunks": [4, 3],
        "dtype": "<f4",
        "order": "C",
        "filters": None,
        "compressor": codec,
    }
    (coords / ".zarray").write_text(json.dumps(spec))
    for i in range(0, n * atoms, 4):
        chunk = np.arange(3 * i, 3 * i + 12, dtype="<f4").tobytes()
        (coords / f"{i // 4}.0").write_bytes(zlib.compress(chunk) if codec else chunk)
    topology = folder / "topologies.sdf"
    topology.write_bytes(b"sample\nM  END\n>  <LIGAND_ID>  (1)\na\n\n$$$$\n")
    (folder / "checksums.sha256").write_text(
        "".join(
            f"{sample.sha256_file(p)}  {p.relative_to(folder)}\n"
            for p in [topology, *coords.iterdir()]
        )
    )
    passed = [False] * 2 + [True] * (n - 2)
    table = pa.table(
        {
            "generator": [generator] * n,
            "run_id": [generator] * n,
            "shard_id": [generator] * n,
            "ligand_id": ["a"] * n,
            "attempt_id": list(range(n)),
            "seed": list(range(n)),
            "total_atom_count": [3] * n,
            "coordinate_count": pa.array([atoms] * n, type=pa.int32()),
            "coordinate_offset": np.arange(n) * atoms,
            "structural_valid": passed,
            "generation_succeeded": [True] * n,
            "structural_validity_complete": [True] * n,
            **{key: [True] * n for key in sample.CHECKS},
            "tetrahedral_chirality": passed,
        }
    )
    path = root / (generator + ".parquet")
    pq.write_table(table, path, row_group_size=5)
    return {
        "shard_id": generator,
        "generator": generator,
        "valid": n - 2,
        "run_id": generator,
        "coordinates": str(coords),
        "topologies": str(topology),
        "attempts_file": path.name,
        "sha256": sample.sha256_file(path),
    }


def test_portable_sample_uses_valid_attempts_and_original_coordinates(tmp_path):
    sources = [_source(tmp_path, sample.QWEN, 47, 2), _source(tmp_path, "loqi", 18, 3)]
    pq.write_table(pa.Table.from_pylist(sources), tmp_path / "shards.parquet")
    info = {
        "state": "complete",
        "shards": 2,
        "checks": sample.CHECKS,
        "validation_profile_sha256": sample.PROFILE_HASH,
        "by_generator": {r["generator"]: {"valid": r["valid"]} for r in sources},
    }
    (tmp_path / "dataset.json").write_text(json.dumps(info))
    (tmp_path / "COMPLETE").touch()
    (tmp_path / "checksums.sha256").write_text(
        "".join(
            f"{sample.sha256_file(tmp_path / name)}  {name}\n"
            for name in ("shards.parquet", "dataset.json")
        )
    )
    dest = tmp_path / "sample"
    sample.build(tmp_path, dest, parts=1, seed=19, workers=1)
    assert (dest / "COMPLETE").exists()
    result = json.loads((dest / "dataset.json").read_text())
    assert result["by_generator"] == {sample.QWEN: 5, "loqi": 2}
    rows = pq.read_table(dest / "conformers").to_pylist()
    assert len(rows) == len({(r["generator"], r["attempt_id"]) for r in rows}) == 7
    for r in rows:
        assert r["attempt_id"] >= 2 and r["structural_valid"]
        assert all(r[key] for key in sample.CHECKS)
        assert r["mol_block"] == "sample\nM  END\n"
        size = (3 if r["generator"] == "loqi" else 2) * 3
        start = r["attempt_id"] * size
        np.testing.assert_array_equal(
            r["xyz"], np.arange(start, start + size).reshape(-1, 3)
        )
    (tmp_path / sources[0]["attempts_file"]).write_bytes(b"modified")
    with pytest.raises(ValueError, match="Checksum"):
        sample._sample_shard(tmp_path, sources[0])
