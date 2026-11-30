import csv
import gzip
import json
from pathlib import Path

import pytest

from casf_benchmark.final_generation.campaign import (
    CampaignPlanError,
    generation_budget,
    materialize_campaign,
)


@pytest.mark.parametrize(
    ("rotors", "expected"),
    [(0, 10), (1, 10), (2, 10), (3, 100), (4, 800), (5, 1_000), (17, 1_000)],
)
def test_generation_budget(rotors, expected):
    assert generation_budget(rotors) == expected


def _index(path: Path, rotor_counts: list[int]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["topology_id", "generator_prompt_smiles", "strict_rotatable_bond_count", "heavy_atom_count"],
        )
        writer.writeheader()
        for ordinal, rotors in enumerate(rotor_counts):
            writer.writerow(
                {
                    "topology_id": f"lig-{ordinal:03d}",
                    "generator_prompt_smiles": "C" * (ordinal % 7 + 1),
                    "strict_rotatable_bond_count": rotors,
                    "heavy_atom_count": ordinal % 7 + 1,
                }
            )


def test_materialize_campaign_is_bounded_balanced_and_reproducible(tmp_path):
    source = tmp_path / "index.csv"
    _index(source, [0] * 17 + [3] * 17 + [4] * 17 + [5] * 17)
    first = materialize_campaign(source, tmp_path / "first", world_size=2, max_attempts_per_job=4_000)
    second = materialize_campaign(source, tmp_path / "second", world_size=2, max_attempts_per_job=4_000)

    assert first["ligands"] == 68
    assert first["attempts"] == 17 * (10 + 100 + 800 + 1_000)
    assert all(job["attempts"] <= 4_000 for job in first["jobs"])
    assert [job["sha256"] for job in first["jobs"]] == [job["sha256"] for job in second["jobs"]]
    for job in first["jobs"]:
        loads = list(job["per_rank_attempts"].values())
        assert max(loads) - min(loads) <= job["budget"]
        with gzip.open(tmp_path / "first" / job["path"], "rt") as handle:
            rows = list(csv.DictReader(handle))
        assert {int(row["generation_budget"]) for row in rows} == {job["budget"]}
        assert {row["budget_policy_version"] for row in rows} == {
            "chembl34-strict-rotors-qwen-v1"
        }


def test_refuses_duplicate_identity_and_nonempty_destination(tmp_path):
    source = tmp_path / "index.csv"
    _index(source, [0, 1])
    rows = source.read_text().splitlines()
    source.write_text("\n".join(rows + [rows[-1]]) + "\n")
    with pytest.raises(CampaignPlanError, match="Duplicate"):
        materialize_campaign(source, tmp_path / "out")

    clean = tmp_path / "clean.csv"
    _index(clean, [0])
    destination = tmp_path / "existing"
    destination.mkdir()
    (destination / "keep").write_text("user data")
    with pytest.raises(CampaignPlanError, match="Refusing to overwrite"):
        materialize_campaign(clean, destination)
