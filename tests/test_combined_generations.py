import json
import zlib

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from casf_benchmark.validation.combine_generations import (
    CHECKS,
    PROFILE_HASH,
    QWEN,
    _merge_rows,
    _pair,
)
from casf_benchmark.validation.combined_dataset import load_conformers


def _example(method, atoms, n):
    row = {
        "method": method,
        "run_id": method,
        "shard_id": f"shard_{method}",
        "attempts": n,
        "successes": n - 1,
        "failures": 1,
    }
    keys = {
        "generator": [method] * n,
        "ligand_id": ["a"] * n,
        "attempt_id": list(range(n)),
        "seed": list(range(n)),
    }
    ok = [False] + [True] * (n - 1)
    valid = [False, False] + [True] * (n - 2)
    a = pa.table(
        {
            **keys,
            "status": ["failure"] + ["success"] * (n - 1),
            "coordinate_count": [None] + [atoms] * (n - 1),
            "coordinate_offset": [None] + [i * atoms for i in range(n - 1)],
            "expected_atom_count": [atoms] * n,
            "failure_category": ["parse_error"] + [""] * (n - 1),
        }
    )
    v = pa.table(
        {
            **keys,
            "run_id": [method] * n,
            "shard_id": [row["shard_id"]] * n,
            "validation_profile_sha256": [PROFILE_HASH] * n,
            "total_atom_count": [3] * n,
            "generation_succeeded": ok,
            "structural_valid": valid,
            "validator_error": [""] * n,
            "structural_validity_complete": ok,
            **{check: ok for check in CHECKS},
            "tetrahedral_chirality": [None, False] + [True] * (n - 2),
        }
    )
    return a, v, row, atoms * (n - 1)


def test_merge_rejects_misaligned_attempts_and_coordinates():
    a, v, row, size = _example(QWEN, 2, 3)
    with pytest.raises(ValueError, match="attempt_id"):
        _merge_rows(a, v.take([0, 2, 1]), row, size)
    with pytest.raises(ValueError, match="Coordinate spans"):
        _merge_rows(a, v, row, size + 1)
    with pytest.raises(ValueError, match="validity"):
        _merge_rows(
            a,
            v.set_column(
                v.schema.get_field_index("structural_valid"),
                "structural_valid",
                pa.array([False, True, True]),
            ),
            row,
            size,
        )


def test_combined_lookup_keeps_separate_atom_layouts_and_original_ids(tmp_path):
    summaries, sources = [], []
    for method, atoms, n in [(QWEN, 2, 30), ("loqi", 3, 3)]:
        table, summary = _merge_rows(*_example(method, atoms, n))
        summaries.append(summary.append_column("topology_index", pa.array([0])))
        pq.write_table(table, tmp_path / f"{method}.parquet", row_group_size=7)
        path = tmp_path / method
        path.mkdir()
        length = atoms * (n - 1)
        codec = {"id": "zlib"} if method == "loqi" else None
        (path / ".zarray").write_text(
            json.dumps(
                {
                    "shape": [length, 3],
                    "chunks": [4, 3],
                    "compressor": codec,
                }
            )
        )
        for start in range(0, length, 4):
            raw = np.arange(3 * start, 3 * (start + 4), dtype="<f4").tobytes()
            (path / f"{start // 4}.0").write_bytes(zlib.compress(raw) if codec else raw)
        sources.append(
            {
                "shard_id": f"shard_{method}",
                "generator": method,
                "coordinates": str(path),
                "topologies": "topologies.sdf",
                "attempts_file": f"{method}.parquet",
            }
        )
    paired = _pair(*summaries)
    pq.write_table(paired, tmp_path / "molecules.parquet")
    pq.write_table(pa.Table.from_pylist(sources), tmp_path / "shards.parquet")
    (tmp_path / "COMPLETE").touch()
    all_saved = load_conformers(tmp_path, "a")
    assert all_saved["loqi"].attempts["attempt_id"].to_pylist() == [1, 2]
    strict = load_conformers(tmp_path, "a", valid_only=True)
    assert strict[QWEN].coordinates.shape == (28, 2, 3)
    assert strict["loqi"].attempts["attempt_id"].to_pylist() == [2]
    np.testing.assert_array_equal(
        strict["loqi"].coordinates, np.arange(9, 18).reshape(1, 3, 3)
    )
    with pytest.raises(KeyError):
        load_conformers(tmp_path, "unknown")
    with pytest.raises(ValueError, match="populations"):
        _pair(summaries[0], summaries[1].slice(0, 0))
