from __future__ import annotations

import csv
import sqlite3
from pathlib import Path

from casf_benchmark.pilot.firebird_selection import (
    DATABASE_COLUMNS,
    OPTIMIZATION_SELECTION_ID,
    PRIMARY_SELECTION_ID,
    SOURCE_FILES,
    build_firebird_workloads,
    selection_score,
    validate_firebird_workloads,
)


def _index(root: Path, *, reverse: bool) -> None:
    root.mkdir()
    for name in SOURCE_FILES:
        if name != "chembl34_generation_index.sqlite":
            (root / name).write_text(f"fixture {name}\n")
    connection = sqlite3.connect(root / "chembl34_generation_index.sqlite")
    connection.execute(
        """CREATE TABLE ligands (
        ligand_id TEXT PRIMARY KEY, canonical_isomeric_smiles TEXT,
        smiles_sha256 TEXT, representative_chembl_id TEXT, formal_charge INTEGER,
        heavy_atom_count INTEGER, total_atom_count_with_hydrogen INTEGER,
        rotatable_bond_count INTEGER, ring_count INTEGER, max_ring_size INTEGER,
        molecular_weight REAL, qwen_fsq_token_count INTEGER,
        specified_atom_stereo INTEGER, unspecified_atom_stereo INTEGER,
        specified_double_bond_stereo INTEGER,
        unspecified_double_bond_stereo INTEGER, stereo_status TEXT)"""
    )
    rows = []
    statuses = ("none", "fully_specified", "unspecified", "partially_specified")
    for index in range(30):
        ligand_id = f"lig-{index:03d}"
        rows.append(
            (
                ligand_id,
                "C" * (index % 5 + 1),
                f"{index:064x}",
                f"CHEMBL{index}",
                index % 3 - 1,
                index % 10 + 2,
                index % 10 + 6,
                index % 8,
                index % 4,
                6 if index % 7 else 12,
                100.0 + index,
                20 + index,
                index % 2,
                0,
                0,
                0,
                statuses[index % len(statuses)],
            )
        )
    if reverse:
        rows.reverse()
    connection.executemany(
        f"INSERT INTO ligands ({','.join(DATABASE_COLUMNS)}) VALUES ({','.join('?' for _ in DATABASE_COLUMNS)})",
        rows,
    )
    connection.commit()
    connection.close()


def _ids(path: Path) -> list[str]:
    with path.open(newline="") as handle:
        return [row["ligand_id"] for row in csv.DictReader(handle)]


def test_firebird_selection_is_order_independent_nested_and_fixed_budget(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[1]
    outputs = []
    for reverse in (False, True):
        index = tmp_path / f"index-{reverse}"
        output = tmp_path / f"output-{reverse}"
        _index(index, reverse=reverse)
        build_firebird_workloads(
            index_root=index,
            output_root=output,
            repo_root=repo,
            selection_timestamp="2026-11-25T00:00:00+00:00",
            primary_count=12,
            optimization_count=4,
        )
        outputs.append(output)
        audit = validate_firebird_workloads(
            output, primary_count=12, optimization_count=4
        )
        assert audit["status"] == "passed"
        primary = _ids(output / "primary_1k" / "selection.csv")
        optimization = _ids(output / "optimization_100" / "selection.csv")
        assert set(optimization) < set(primary)
        with (output / "primary_1k" / "workload.csv").open(newline="") as handle:
            workloads = list(csv.DictReader(handle))
        assert {row["qwen_attempts"] for row in workloads} == {"1000"}
        assert {row["loqi_attempts"] for row in workloads} == {"1000"}
        assert all(row["topology_id"] == row["mol_id"] for row in workloads)
        metadata = (output / "primary_1k" / "selection_metadata.json").read_text()
        assert ".partial" not in metadata
    assert _ids(outputs[0] / "primary_1k" / "selection.csv") == _ids(
        outputs[1] / "primary_1k" / "selection.csv"
    )


def test_selection_score_binds_the_selection_identifier() -> None:
    assert selection_score(PRIMARY_SELECTION_ID, "lig-1") != selection_score(
        OPTIMIZATION_SELECTION_ID, "lig-1"
    )
