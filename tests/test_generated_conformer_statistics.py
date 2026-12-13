from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from casf_benchmark.validation.generated_conformers import load_profile, profile_sha256
from casf_benchmark.validation.generated_conformer_statistics import (
    load_statistics_config,
    write_statistics,
)


def test_statistics_include_strata_and_paired_generator_differences(tmp_path: Path) -> None:
    profile = load_profile()
    validation_hash = profile_sha256(profile)
    rows = []
    definitions = [
        ("loqi", "a", 96, 10, 8),
        ("qwen_1p7b_fsq", "a", 96, 9, 6),
        ("loqi", "b", 160, 10, 0),
        ("qwen_1p7b_fsq", "b", 160, 8, 2),
    ]
    for generator, ligand_id, atoms, succeeded, valid in definitions:
        row = {
            "run_id": "run",
            "method": generator,
            "validation_profile": profile["profile_name"],
            "validation_profile_sha256": validation_hash,
            "topology_id": ligand_id,
            "attempts": 10,
            "generation_succeeded": succeeded,
            "structural_valid": valid,
            "any_structural_valid": bool(valid),
            "validator_error_rows": 0,
            "total_atom_count": atoms,
            "heavy_atom_count": atoms // 2,
            "rotatable_bond_count": 5,
            "generation_tier": "fixed",
            "generation_success_fraction": succeeded / 10,
            "structural_valid_fraction_of_successful": valid / succeeded,
            "structural_valid_fraction_of_attempts": valid / 10,
        }
        for check in profile["primary_composite"]:
            row[f"{check}_pass"] = valid
            row[f"{check}_available"] = succeeded
        rows.append(row)

    validation_root = tmp_path / "validation"
    (validation_root / "summary").mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(validation_root / "summary" / "per_molecule.parquet")
    config = load_statistics_config()
    config["bootstrap"]["replicates"] = 20
    config_path = tmp_path / "stats.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    release = tmp_path / "release.staging"

    summary = write_statistics(
        validation_root,
        release,
        statistics_config_path=config_path,
    )
    destination = release / "statistics" / f"{profile['profile_name']}-{validation_hash}"
    paired = pd.read_parquet(destination / "paired_generator_summary.parquet")
    strata = pd.read_parquet(destination / "stratum_summary.parquet")

    assert summary["unique_ligands"] == 2
    assert summary["paired_comparison"]["eligible_pairs"] == 2
    assert paired["ligand_id"].tolist() == ["a", "b"]
    assert set(
        strata.loc[strata["dimension"].eq("total_atom_gt_128"), "stratum"]
    ) == {"<=128", ">128"}
    assert (destination / "checksums.sha256").is_file()
