"""Parent resolution, chemistry filtering, and exports for the ChEMBL index."""

from __future__ import annotations

import csv
import gzip
import sqlite3
from pathlib import Path

from casf_benchmark.chembl_index import (
    build_chembl34_index,
    load_index_policy,
    load_python_list_constant,
)


def _create_source(path: Path) -> None:
    connection = sqlite3.connect(path)
    connection.executescript(
        """
        CREATE TABLE molecule_dictionary (
            molregno INTEGER PRIMARY KEY,
            pref_name TEXT,
            chembl_id TEXT NOT NULL UNIQUE,
            max_phase REAL,
            therapeutic_flag INTEGER NOT NULL,
            dosed_ingredient INTEGER NOT NULL,
            structure_type TEXT NOT NULL,
            molecule_type TEXT,
            first_approval INTEGER,
            natural_product INTEGER NOT NULL
        );
        CREATE TABLE molecule_hierarchy (
            molregno INTEGER PRIMARY KEY,
            parent_molregno INTEGER,
            active_molregno INTEGER
        );
        CREATE TABLE compound_structures (
            molregno INTEGER PRIMARY KEY,
            standard_inchi_key TEXT NOT NULL,
            canonical_smiles TEXT
        );
        CREATE TABLE compound_properties (
            molregno INTEGER PRIMARY KEY,
            mw_freebase REAL,
            alogp REAL,
            hba INTEGER,
            hbd INTEGER,
            psa REAL,
            rtb INTEGER,
            num_ro5_violations INTEGER,
            qed_weighted REAL,
            molecular_species TEXT
        );
        CREATE TABLE compound_records (
            record_id INTEGER PRIMARY KEY,
            molregno INTEGER
        );
        CREATE TABLE activities (
            activity_id INTEGER PRIMARY KEY,
            molregno INTEGER
        );
        """
    )
    molecules = [
        (1, "hexane", "CHEMBL1", 2, 1, 1, "MOL", "Small molecule", 2001, 0),
        (2, "hexane salt", "CHEMBL2", None, 0, 0, "MOL", "Small molecule", None, 0),
        (3, "duplicate hexane", "CHEMBL3", None, 0, 0, "MOL", "Small molecule", None, 0),
        (4, "protein", "CHEMBL4", None, 0, 0, "MOL", "Protein", None, 0),
        (5, "mixture", "CHEMBL5", None, 0, 0, "MOL", "Small molecule", None, 0),
        (6, "sodium", "CHEMBL6", None, 0, 0, "MOL", "Small molecule", None, 0),
        (7, "ethane", "CHEMBL7", None, 0, 0, "MOL", "Small molecule", None, 0),
        (8, "stereo", "CHEMBL8", None, 0, 0, "MOL", "Small molecule", None, 0),
        (9, "isotope", "CHEMBL9", None, 0, 0, "MOL", "Small molecule", None, 0),
    ]
    connection.executemany(
        "INSERT INTO molecule_dictionary VALUES (?,?,?,?,?,?,?,?,?,?)", molecules
    )
    connection.executemany(
        "INSERT INTO molecule_hierarchy VALUES (?,?,NULL)",
        [(1, 1), (2, 1), (3, 3), (4, 4), (5, 5), (6, 6), (7, 7), (8, 8), (9, 9)],
    )
    structures = [
        (1, "KEY1", "CCCCCC"),
        (2, "KEY2", "CCCCCC.[Cl-]"),
        (3, "KEY3", "CCCCCC"),
        (4, "KEY4", "CCCCCC"),
        (5, "KEY5", "CCC.CCC"),
        (6, "KEY6", "CCCC[Na]"),
        (7, "KEY7", "CC"),
        (8, "KEY8", "CC[C@H](F)CC"),
        (9, "KEY9", "[13CH3]CCCCC"),
    ]
    connection.executemany("INSERT INTO compound_structures VALUES (?,?,?)", structures)
    connection.executemany(
        "INSERT INTO compound_properties VALUES (?,?,?,?,?,?,?,?,?,?)",
        [(index, 86.18, 2.0, 0, 0, 0.0, 3, 0, 0.5, "NEUTRAL") for index in range(1, 10)],
    )
    connection.executemany(
        "INSERT INTO compound_records VALUES (?,?)", [(1, 1), (2, 2), (3, 2), (4, 3)]
    )
    connection.executemany(
        "INSERT INTO activities VALUES (?,?)", [(1, 1), (2, 2), (3, 2), (4, 3)]
    )
    connection.commit()
    connection.close()


def _test_vocab() -> tuple[str, ...]:
    return (
        "#",
        "(",
        ")",
        "-",
        ".",
        "/",
        "\\",
        "1",
        "2",
        "3",
        "4",
        "5",
        "6",
        "7",
        "8",
        "9",
        "=",
        "[C]",
        "[C@H]",
        "[C@@H]",
        "[F]",
    )


def test_build_resolves_parents_deduplicates_and_exports(tmp_path: Path) -> None:
    source = tmp_path / "chembl.db"
    output = tmp_path / "index"
    _create_source(source)
    summary = build_chembl34_index(
        source,
        output,
        policy=load_index_policy(),
        qwen_vocab=_test_vocab(),
        workers=2,
        include_activity_counts=True,
        progress_every=0,
    )

    assert summary["candidate_parent_count"] == 7
    assert summary["eligible_parent_count"] == 3
    assert summary["unique_ligand_count"] == 2
    assert summary["deduplicated_parent_count"] == 1
    assert summary["exclusion_counts"] == {
        "below_min_heavy_atoms": 1,
        "disconnected_parent": 1,
        "qwen_fsq_unsupported_token": 1,
        "unsupported_element": 1,
    }

    database = sqlite3.connect(output / "chembl34_generation_index.sqlite")
    ligand_id = database.execute(
        "SELECT ligand_id FROM parent_aliases WHERE parent_chembl_id='CHEMBL1'"
    ).fetchone()[0]
    duplicate_id = database.execute(
        "SELECT ligand_id FROM parent_aliases WHERE parent_chembl_id='CHEMBL3'"
    ).fetchone()[0]
    assert duplicate_id == ligand_id
    assert database.execute(
        "SELECT source_form_count, compound_record_count, activity_count "
        "FROM parent_aliases WHERE parent_chembl_id='CHEMBL1'"
    ).fetchone() == (2, 3, 3)
    assert database.execute("SELECT count(*) FROM exclusions").fetchone()[0] == 4
    database.close()

    with gzip.open(output / "generation_index.csv.gz", "rt", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert [int(row["generation_index"]) for row in rows] == [0, 1]
    smiles_lines = (output / "generation_smiles.smi").read_text(encoding="utf-8").splitlines()
    assert len(smiles_lines) == 2
    assert all(len(line.split("\t")) == 2 for line in smiles_lines)


def test_load_python_list_constant_without_importing(tmp_path: Path) -> None:
    source = tmp_path / "vocab.py"
    source.write_text("raise RuntimeError('must not import')\nVOCAB = ['a', 'b']\n", encoding="utf-8")
    assert load_python_list_constant(source) == ("a", "b")
