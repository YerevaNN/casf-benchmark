from __future__ import annotations

from pathlib import Path

import pandas as pd

from casf_benchmark.validation.generated_conformers import load_profile
from casf_benchmark.validation.validity_sensitivity import analyze_sensitivity


def test_sensitivity_uses_exact_check_intersections_and_counts_coverage(
    tmp_path: Path,
) -> None:
    checks = list(load_profile()["primary_composite"])
    rows = []
    for topology_id, atoms, centers, failures in [
        ("a", 128, 10, [set(), {"tetrahedral_chirality"}]),
        ("b", 151, 22, [{"bond_angles"}, {"double_bond_stereochemistry"}]),
    ]:
        for attempt_index, failed in enumerate(failures):
            row = {
                "topology_id": topology_id,
                "attempt_index": attempt_index,
                "total_atom_count": atoms,
                "specified_tetrahedral_centers": centers,
            }
            row.update({check: check not in failed for check in checks})
            rows.append(row)

    result = tmp_path / "results" / "part.parquet"
    result.parent.mkdir()
    pd.DataFrame(rows).to_parquet(result, index=False)

    summary = analyze_sensitivity([result])
    overall = summary["overall"]
    assert overall["attempts"] == 4
    assert overall["composites"]["strict"]["conformers_passing"] == 1
    assert overall["composites"]["without_tetrahedral_chirality"][
        "conformers_passing"
    ] == 2
    assert overall["composites"]["without_stereochemistry"][
        "conformers_passing"
    ] == 3
    assert overall["composites"]["identity_only"]["conformers_passing"] == 4
    assert overall["composites"]["strict"]["molecules_covered"] == 1
    assert overall["composites"]["without_stereochemistry"][
        "molecules_covered"
    ] == 2

    atom_strata = {
        row["stratum"]: row for row in summary["strata"]["total_atom_count"]
    }
    assert set(atom_strata) == {"<=128", ">=151"}
    assert atom_strata[">=151"]["composites"]["strict"][
        "conformers_passing"
    ] == 0
