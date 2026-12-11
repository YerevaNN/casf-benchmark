from __future__ import annotations

import csv
import importlib.util
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "build_chembl34_parent_random_sample.py"
SPEC = importlib.util.spec_from_file_location("build_parent_sample", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_parent_sample_is_unique_and_independent_of_state_count(tmp_path: Path) -> None:
    index = tmp_path / "index.csv"
    rows = [
        ["001", "CHEMBL1_0", "CC", "CC", "2", "0", "1"],
        ["001", "CHEMBL1_1", "CO", "CO", "2", "0", "1"],
        ["001", "CHEMBL2_0", "CN", "CN", "2", "0", "1"],
        ["001", "CHEMBL3_0", "CCC", "CCC", "3", "0", "1"],
        ["001", "CHEMBL4_0", "CCO", "CCO", "3", "0", "1"],
        ["001", "CHEMBL5_0", "CCN", "CCN", "3", "0", "1"],
    ]
    with index.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(MODULE.INDEX_COLUMNS)
        writer.writerows(rows)
        writer.writerow(["wide"] * 18)

    selected, counts = MODULE.select_parent_rows(
        index, sample_size=3, progress_every=0
    )
    expected_parents = sorted(
        (MODULE._score(MODULE.PARENT_SELECTION_VERSION, f"CHEMBL{index}"), f"CHEMBL{index}")
        for index in range(1, 6)
    )[:3]

    assert [(score, parent) for score, parent, _state, _row in selected] == expected_parents
    assert len({parent for _score, parent, _state, _row in selected}) == 3
    assert counts == {
        "index_rows": 7,
        "seven_column_rows": 6,
        "non_seven_column_rows": 1,
        "unique_parents": 5,
    }

    chembl1 = next((item for item in selected if item[1] == "CHEMBL1"), None)
    if chembl1 is not None:
        candidate_rows = rows[:2]
        expected_state = min(
            candidate_rows,
            key=lambda row: MODULE._score(
                MODULE.STATE_SELECTION_VERSION,
                MODULE.topology_id(row[0], row[1], row[2]),
            ),
        )
        assert chembl1[3]["mol_id"] == expected_state[1]
