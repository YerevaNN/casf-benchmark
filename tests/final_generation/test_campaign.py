import csv
import gzip
import hashlib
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


def test_materialize_two_column_smi_preserves_explicit_h_and_derives_strict_rotors(tmp_path):
    from rdkit import Chem

    source = tmp_path / "generation_smiles_qwen_compatible.smi"
    source.write_text(
        "CCNCC ch34_first\n"
        "[H][C@](F)(Cl)Br ch34_explicit_h\n",
        encoding="utf-8",
    )
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    report = materialize_campaign(
        source,
        tmp_path / "campaign",
        world_size=1,
        max_attempts_per_job=1_000,
        index_version="test-v4",
        expected_sha256=digest,
        expected_ligands=2,
        required_id_prefix="ch34_",
        required_rdkit_version=Chem.rdBase.rdkitVersion,
    )

    assert report["source_index_version"] == "test-v4"
    assert report["source_index_contract"]["legacy_stereo_perception"] is False
    assert report["source_index_contract"]["remove_hs"] is False
    assert report["strict_rotatable_bond_distribution"] == {"0": 1, "2": 1}
    job_path = tmp_path / "campaign" / report["jobs"][0]["path"]
    with gzip.open(job_path, "rt", encoding="utf-8", newline="") as handle:
        rows = {row["topology_id"]: row for row in csv.DictReader(handle)}
    assert rows["ch34_explicit_h"]["generator_prompt_smiles"] == "[H][C@](F)(Cl)Br"
    assert rows["ch34_explicit_h"]["prompt_atom_count"] == "5"


def test_smi_contract_rejects_wrong_hash_count_prefix_and_rdkit(tmp_path):
    source = tmp_path / "index.smi"
    source.write_text("CC ch34_ok\n", encoding="utf-8")
    with pytest.raises(CampaignPlanError, match="SHA256 differs"):
        materialize_campaign(source, tmp_path / "bad-hash", expected_sha256="0" * 64)
    with pytest.raises(CampaignPlanError, match="expected 2"):
        materialize_campaign(source, tmp_path / "bad-count", expected_ligands=2)
    with pytest.raises(CampaignPlanError, match="does not start"):
        materialize_campaign(source, tmp_path / "bad-prefix", required_id_prefix="other_")
    with pytest.raises(CampaignPlanError, match="is required"):
        materialize_campaign(source, tmp_path / "bad-rdkit", required_rdkit_version="9999.1.1")
