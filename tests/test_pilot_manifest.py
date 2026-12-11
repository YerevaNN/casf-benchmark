"""Selection, identity, and exclusion tests for the ChEMBL3D pilot manifest."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from casf_benchmark.pilot.identity import (
    SELECTION_VERSION,
    IdentifierError,
    attempt_seed,
    batch_seed,
    selection_score,
    topology_id,
)
import numpy as np

from casf_benchmark.pilot.execute import run_shard
from casf_benchmark.pilot.manifest import (
    ManifestBuildError,
    load_manifest,
    scan_index,
    select_smoke_rows,
    validate_manifest,
    write_manifests,
)
from casf_benchmark.pilot.schema import (
    AttemptDetail,
    AttemptResult,
    AttemptStatus,
    plan_attempts,
)
from casf_benchmark.pilot.storage import read_binary_shard
from casf_benchmark.pilot.workload import (
    BudgetPolicyError,
    load_budget_policy,
    load_workload,
    materialize_workload,
    validate_workload,
)

HEADER = (
    "group,mol_id,original_topology_smiles,isomeric_canonical_smiles,"
    "heavy_atom_count,rotatable_bond_count,conformer_count\n"
)


def _write_index(path: Path, rows: list[tuple]) -> None:
    lines = [HEADER]
    for row in rows:
        lines.append(",".join(str(value) for value in row) + "\n")
    path.write_text("".join(lines), encoding="utf-8")


def _row(group: str, mol_id: str, smiles: str, heavy: int, rotors: int = 0, conformers: int = 1):
    return (group, mol_id, smiles, smiles, heavy, rotors, conformers)


def test_selection_score_is_explicit_sha256() -> None:
    stable = topology_id("007", "CHEMBL1_0", "CCO")
    payload = f"{SELECTION_VERSION}|{stable}".encode("utf-8")
    assert selection_score(stable) == hashlib.sha256(payload).hexdigest()
    assert selection_score(stable) == selection_score(stable)


def test_attempt_seeds_depend_on_method_and_index_not_process_hash() -> None:
    stable = topology_id("007", "CHEMBL1_0", "CCO")
    first = attempt_seed("qwen_1p7b_fsq", stable, 0)
    second = attempt_seed("qwen_1p7b_fsq", stable, 1)
    other = attempt_seed("loqi", stable, 0)
    assert first != second
    assert first != other
    assert first == attempt_seed("qwen_1p7b_fsq", stable, 0)
    assert 0 <= first < 2**64
    assert batch_seed([first, second], 2) != batch_seed([second, first], 2)
    assert batch_seed([first, second], 2) != batch_seed([first, second], 1)


def test_blank_and_delimiter_ids_fail() -> None:
    with pytest.raises(IdentifierError):
        topology_id("", "CHEMBL1_0", "C")
    with pytest.raises(IdentifierError):
        topology_id("007", "CHEMBL|1", "C")


def test_smallest_scores_are_selected_and_exclusions_are_counted(tmp_path: Path) -> None:
    smiles = {
        "a": "C",
        "b": "CCO",
        "c": "c1ccccc1",
        "d": "CC(=O)[O-]",
        "e": "C1CCCCCCCCCCC1",
        "bad_element": "[Na+].[Cl-]",
        "disconnected": "C.C",
        "unparsed": "not_a_smiles",
    }
    rows = [
        _row("001", "CHEMBL10_0", smiles["a"], 1, 0),
        _row("001", "CHEMBL11_0", smiles["b"], 3, 1),
        _row("001", "CHEMBL12_0", smiles["c"], 6, 0),
        _row("002", "CHEMBL13_1", smiles["d"], 4, 1),
        _row("002", "CHEMBL14_0", smiles["e"], 12, 0),
        _row("003", "CHEMBL15_0", "C[Na]", 2, 0),
        _row("003", "CHEMBL16_0", smiles["disconnected"], 2, 0),
        _row("003", "CHEMBL17_0", smiles["unparsed"], 1, 0),
        _row("004", "CHEMBL18_0", "CC", 1, 0),  # index heavy count disagrees
    ]
    index = tmp_path / "index.csv"
    _write_index(index, rows)
    scan = scan_index(index, n_primary=3, stress_per_bucket=1, extreme_pool=5)
    assert scan["n_rows"] == len(rows)
    assert scan["n_eligible"] == 5
    assert scan["exclusion_counts"]["unsupported_element"] == 1
    assert scan["exclusion_counts"]["disconnected"] == 1
    assert scan["exclusion_counts"]["unparseable_smiles"] == 1
    assert scan["exclusion_counts"]["heavy_atom_count_mismatch"] == 1
    scores = [score for score, _record in scan["primary"]]
    assert scores == sorted(scores)
    all_eligible_scores = sorted(
        selection_score(topology_id(group, mol_id, smi))
        for group, mol_id, smi, heavy in (
            ("001", "CHEMBL10_0", smiles["a"], 1),
            ("001", "CHEMBL11_0", smiles["b"], 3),
            ("001", "CHEMBL12_0", smiles["c"], 6),
            ("002", "CHEMBL13_1", smiles["d"], 4),
            ("002", "CHEMBL14_0", smiles["e"], 12),
        )
    )
    assert scores == all_eligible_scores[:3]
    output = tmp_path / "out"
    summary = write_manifests(scan, output, topology_root=None)
    validation = validate_manifest(output / "manifest_primary.csv", expect_n=3)
    assert validation["sha256"] == summary["manifest_primary_sha256"]
    stress = (output / "manifest_stress.csv").read_text(encoding="utf-8")
    assert "stress:" in stress
    primary_ids = {row["topology_id"] for row in __import__("csv").DictReader((output / "manifest_primary.csv").open())}
    for line in (output / "manifest_stress.csv").read_text(encoding="utf-8").splitlines()[1:]:
        assert line.split(",")[4] not in primary_ids or line == ""
    smoke = select_smoke_rows(
        list(__import__("csv").DictReader((output / "manifest_primary.csv").open()))
        if False
        else __import__("casf_benchmark.pilot.manifest", fromlist=["load_manifest"]).load_manifest(
            output / "manifest_primary.csv"
        ),
        n_smoke=3,
    )
    assert len(smoke) == 3
    assert len({row["topology_id"] for row in smoke}) == 3


def test_duplicate_topology_id_fails_the_build(tmp_path: Path) -> None:
    index = tmp_path / "index.csv"
    _write_index(
        index,
        [
            _row("001", "CHEMBL1_0", "CCO", 3),
            _row("001", "CHEMBL1_0", "CCO", 3),
            _row("001", "CHEMBL2_0", "CCC", 3),
        ],
    )
    with pytest.raises(ManifestBuildError, match="duplicate"):
        scan_index(index, n_primary=1)


def test_flipper_originals_stay_distinct_when_canonical_smiles_match(tmp_path: Path) -> None:
    canonical = "CN1C=C(Br)N([O-])N1"
    index = tmp_path / "index.csv"
    _write_index(
        index,
        [
            ("013", "CHEMBL2071152_0", "C[N@]1C=C([N@](N1)[O-])Br", canonical, 8, 0, 1),
            ("013", "CHEMBL2071152_0", "C[N@]1C=C([N@@](N1)[O-])Br", canonical, 8, 0, 1),
        ],
    )
    scan = scan_index(index, n_primary=2)
    assert scan["n_eligible"] == 2
    identities = {record.topology_id for _score, record in scan["primary"]}
    assert len(identities) == 2
    assert all(canonical not in identity.split("|", 2)[2] for identity in identities)


def test_wide_schema_repeat_and_malformed_row_are_counted(tmp_path: Path) -> None:
    index = tmp_path / "index.csv"
    wide = ",".join(
        [
            "001",
            "1",
            "CHEMBL1_0",
            "10",
            "CCO",
            "CCO",
            "CCO",
            "3",
            "1",
            "5",
            "a.smi",
            "a.sdf",
            "True",
            "zarr",
            "True",
            "True",
            "ok",
            "",
        ]
    )
    index.write_text(
        HEADER + "001,CHEMBL1_0,CCO,CCO,3,1,5\n" + wide + "\n" + "broken,row\n",
        encoding="utf-8",
    )
    scan = scan_index(index, n_primary=1)
    assert scan["n_rows"] == 3
    assert scan["n_eligible"] == 1
    assert scan["schema_counts"] == {"eighteen_column": 1, "malformed": 1, "seven_column": 1}
    assert scan["exclusion_counts"]["alternate_schema_duplicate"] == 1
    assert scan["exclusion_counts"]["malformed_index_row"] == 1
    assert scan["malformed_line_numbers"] == [4]
    assert len(scan["primary"]) == 1


def test_unseen_wide_row_remains_a_candidate(tmp_path: Path) -> None:
    index = tmp_path / "index.csv"
    wide = ",".join(
        [
            "002",
            "2",
            "CHEMBL2_0",
            "11",
            "CCC",
            "CCC",
            "CCC",
            "3",
            "0",
            "1",
            "b.smi",
            "b.sdf",
            "True",
            "zarr",
            "True",
            "True",
            "ok",
            "",
        ]
    )
    index.write_text(HEADER + wide + "\n", encoding="utf-8")
    scan = scan_index(index, n_primary=1)
    assert scan["n_eligible"] == 1
    assert "alternate_schema_duplicate" not in scan["exclusion_counts"]
    _score, record = scan["primary"][0]
    assert record.topology_id == topology_id("002", "CHEMBL2_0", "CCC")
    assert record.mol_id == "CHEMBL2_0"


def test_explicit_hydrogen_is_not_a_heavy_atom_mismatch(tmp_path: Path) -> None:
    from rdkit import Chem

    smiles = r"[H]/N=C\1/NC(=O)CS1"
    mol = Chem.MolFromSmiles(smiles)
    index = tmp_path / "index.csv"
    _write_index(index, [("011", "CHEMBL2234650_1", smiles, smiles, 7, 0, 1)])
    scan = scan_index(index, n_primary=1)
    assert scan["n_eligible"] == 1
    assert "heavy_atom_count_mismatch" not in scan["exclusion_counts"]
    _score, record = scan["primary"][0]
    assert record.heavy_atom_count == 7
    assert record.prompt_atom_count == mol.GetNumAtoms() == 8
    assert record.total_atom_count == Chem.AddHs(mol).GetNumAtoms()


def test_bracket_declared_hydrogen_is_included_in_loqi_atom_count(tmp_path: Path) -> None:
    from rdkit import Chem

    smiles = "c1cc[nH]c1"
    mol = Chem.MolFromSmiles(smiles)
    index = tmp_path / "index.csv"
    _write_index(index, [("009", "CHEMBL1_0", smiles, smiles, 5, 0, 1)])
    scan = scan_index(index, n_primary=1)
    _score, record = scan["primary"][0]
    assert record.prompt_atom_count == 5
    assert record.total_atom_count == Chem.AddHs(mol).GetNumAtoms() == 10


def test_frozen_manifest_round_trips_through_the_attempt_schema(tmp_path: Path) -> None:
    from rdkit import Chem

    frozen = Path(__file__).resolve().parents[1] / "data/pilot/chembl34_v1"
    checked = validate_manifest(frozen / "manifest_primary.csv", expect_n=1000)
    assert checked["sha256"] == "beb14a4b1905a1c6642b38fab2afb7be1dba2304d74834371ec19d34d10bad6e"
    rows = load_manifest(frozen / "manifest_primary.csv")
    assert all(row["generator_prompt_smiles"] == row["original_topology_smiles"] for row in rows)
    assert all(int(row["prompt_atom_count"]) >= int(row["heavy_atom_count"]) for row in rows)
    assert all(
        int(row["total_atom_count"])
        == Chem.AddHs(Chem.MolFromSmiles(row["generator_prompt_smiles"])).GetNumAtoms()
        for row in rows
    )
    smoke = load_manifest(frozen / "manifest_smoke.csv")
    assert {
        "smoke:rigid",
        "smoke:flexible",
        "smoke:charged",
        "smoke:large",
        "smoke:ring_rich",
    } <= {row["cohort"] for row in smoke}
    primary_ids = {row["topology_id"] for row in rows}
    stress = load_manifest(frozen / "manifest_stress.csv")
    assert primary_ids.isdisjoint({row["topology_id"] for row in stress})
    sample = smoke[:2]
    specs = plan_attempts(sample, method="qwen_1p7b_fsq", n_attempts=3)
    assert [spec.attempt_index for spec in specs] == [0, 1, 2, 0, 1, 2]
    assert specs[0].prompt_atom_count == int(sample[0]["prompt_atom_count"])

    def generate(planned):
        results = []
        for spec in planned:
            if spec.attempt_index == 1:
                results.append(
                    AttemptResult(
                        spec,
                        AttemptStatus.GENERATOR_EXCEPTION,
                        AttemptDetail.EXCEPTION,
                        None,
                        "boom",
                    )
                )
                continue
            coords = np.zeros((spec.prompt_atom_count, 3), dtype=np.float32)
            coords[0, 0] = float(spec.attempt_index)
            results.append(AttemptResult(spec, AttemptStatus.SUCCESS, AttemptDetail.NONE, coords))
        return results

    path = run_shard(
        sample,
        method="qwen_1p7b_fsq",
        n_attempts=3,
        generate=generate,
        output_dir=tmp_path,
        shard_id="shard_00000",
        run_id="frozen-manifest-check",
        config={"post_generation_minimization": False},
    )
    assert path is not None
    meta, records, coords = read_binary_shard(path)
    assert meta["config"]["post_generation_minimization"] is False
    assert list(records["status"]) == [0, 1, 0, 0, 1, 0]
    assert list(records["attempt_index"]) == [0, 1, 2, 0, 1, 2]
    assert coords.shape[1] == 3


def test_missing_stable_id_fails_the_build(tmp_path: Path) -> None:
    index = tmp_path / "index.csv"
    _write_index(index, [_row("001", "CHEMBL1_0", "CCO", 3), ("001", "", "C", "C", 1, 0, 1)])
    with pytest.raises(ManifestBuildError, match="missing a stable topology id"):
        scan_index(index, n_primary=1)


def _policy_path(name: str) -> Path:
    return Path(__file__).resolve().parents[1] / "src/casf_benchmark/config" / name


def test_tier_policy_boundaries_and_promotion_rules() -> None:
    policy = load_budget_policy(_policy_path("budget_policy_tiered_v1.yaml"))

    def tier(heavy: int, rotors: int, macrocycle: int = 0) -> str:
        return policy.assign(
            {
                "topology_id": f"{heavy}-{rotors}-{macrocycle}",
                "heavy_atom_count": heavy,
                "rotatable_bond_count": rotors,
                "macrocycle": macrocycle,
            }
        ).name

    assert tier(20, 3) == "small_simple"
    assert tier(21, 3) == "medium"
    assert tier(20, 4) == "medium"
    assert tier(35, 8) == "medium"
    assert tier(36, 0) == "large_flexible"
    assert tier(5, 9) == "large_flexible"
    assert tier(5, 0, 1) == "large_flexible"


@pytest.mark.parametrize(
    "replacement,match",
    [
        ("total_attempts: 256", "total_attempts: -4"),
        ("qwen_attempts: 192", "qwen_attempts: 191"),
        ("operator: gt, value: 35", "operator: gt, value: 20"),
    ],
)
def test_invalid_budget_policies_are_rejected(
    tmp_path: Path, replacement: str, match: str
) -> None:
    source = _policy_path("budget_policy_tiered_v1.yaml").read_text(encoding="utf-8")
    path = tmp_path / "invalid.yaml"
    path.write_text(source.replace(replacement, match, 1), encoding="utf-8")
    with pytest.raises(BudgetPolicyError):
        load_budget_policy(path)


def test_policy_hash_and_materialized_workload_are_stable(tmp_path: Path) -> None:
    frozen = Path(__file__).resolve().parents[1] / "data/pilot/chembl34_v1/manifest_smoke.csv"
    policy_path = _policy_path("budget_policy_tiered_v1.yaml")
    policy = load_budget_policy(policy_path)
    assert policy.sha256 == hashlib.sha256(policy_path.read_bytes()).hexdigest()
    workload = tmp_path / "workload.csv"
    summary_path = tmp_path / "summary.json"
    summary = materialize_workload(
        frozen, policy_path, workload, summary_path=summary_path
    )
    rows = load_workload(workload)
    assert len(rows) == 10
    assert {row["budget_policy_sha256"] for row in rows} == {policy.sha256}
    assert summary["totals"]["qwen_attempts"] == sum(
        int(row["qwen_attempts"]) for row in rows
    )
    checked = validate_workload(
        workload, policy_path=policy_path, source_manifest_path=frozen
    )
    assert checked["workload_sha256"] == hashlib.sha256(workload.read_bytes()).hexdigest()


def test_variable_attempt_counts_and_fixed_override_keep_seed_identity() -> None:
    rows = [
        {
            "topology_id": "mol-a",
            "generator_prompt_smiles": "CCO",
            "heavy_atom_count": "3",
            "total_atom_count": "9",
            "prompt_atom_count": "3",
            "rotatable_bond_count": "1",
            "qwen_attempts": "2",
            "loqi_attempts": "1",
        },
        {
            "topology_id": "mol-b",
            "generator_prompt_smiles": "CCC",
            "heavy_atom_count": "3",
            "total_atom_count": "11",
            "prompt_atom_count": "3",
            "rotatable_bond_count": "1",
            "qwen_attempts": "3",
            "loqi_attempts": "1",
        },
    ]
    variable = plan_attempts(rows, method="qwen_1p7b_fsq")
    assert [spec.attempt_index for spec in variable] == [0, 1, 0, 1, 2]
    fixed = plan_attempts(rows, method="qwen_1p7b_fsq", n_attempts=1)
    assert [spec.attempt_index for spec in fixed] == [0, 0]
    assert fixed[0].seed == variable[0].seed
    assert fixed[1].seed == variable[2].seed
