"""Report structural-validity sensitivity to stereochemistry checks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .generated_conformers import CONFIG_PATH, load_profile, profile_sha256


IDENTITY_CHECKS = (
    "coordinate_finite",
    "file_loads",
    "reference_loads",
    "sanitisation",
    "inchi_convertible",
    "all_atoms_connected",
    "no_radicals",
    "molecular_formula",
    "bonds",
)
STEREOCHEMISTRY_CHECKS = (
    "tetrahedral_chirality",
    "double_bond_stereochemistry",
)
ATOM_BIN_EDGES = (-np.inf, 128, 140, 141, 150, np.inf)
ATOM_BIN_LABELS = ("<=128", "129-140", "141", "142-150", ">=151")
STEREOCENTER_BIN_EDGES = (-np.inf, 0, 2, 5, 10, 20, np.inf)
STEREOCENTER_BIN_LABELS = ("0", "1-2", "3-5", "6-10", "11-20", ">=21")


def _composites(primary_checks: list[str]) -> dict[str, list[str]]:
    missing_identity = sorted(set(IDENTITY_CHECKS).difference(primary_checks))
    missing_stereo = sorted(set(STEREOCHEMISTRY_CHECKS).difference(primary_checks))
    if missing_identity or missing_stereo:
        raise ValueError(
            "Validation profile lacks sensitivity-analysis checks: "
            f"identity={missing_identity}, stereochemistry={missing_stereo}"
        )
    return {
        "strict": primary_checks,
        "without_tetrahedral_chirality": [
            check for check in primary_checks if check != "tetrahedral_chirality"
        ],
        "without_stereochemistry": [
            check for check in primary_checks if check not in STEREOCHEMISTRY_CHECKS
        ],
        "identity_only": list(IDENTITY_CHECKS),
    }


def _summarize_group(group: pd.DataFrame, composite_names: Iterable[str]) -> dict:
    attempts = int(group["attempts"].sum())
    summary: dict[str, object] = {
        "molecules": int(len(group)),
        "attempts": attempts,
        "composites": {},
    }
    composites = summary["composites"]
    assert isinstance(composites, dict)
    for name in composite_names:
        passing = int(group[name].sum())
        covered = int(group[name].gt(0).sum())
        composites[name] = {
            "conformers_passing": passing,
            "conformer_pass_rate": passing / attempts if attempts else None,
            "molecules_covered": covered,
            "molecule_coverage": covered / len(group) if len(group) else None,
        }
    return summary


def analyze_sensitivity(
    result_files: Iterable[Path],
    *,
    profile_path: Path = CONFIG_PATH,
) -> dict:
    """Aggregate exact composite intersections without loading all rows at once."""
    files = sorted(Path(path) for path in result_files)
    if not files:
        raise ValueError("No validation result Parquet files were provided")

    profile = load_profile(profile_path)
    primary_checks = list(profile["primary_composite"])
    composites = _composites(primary_checks)
    required = [
        "topology_id",
        "total_atom_count",
        "specified_tetrahedral_centers",
        *primary_checks,
    ]
    molecule_parts: list[pd.DataFrame] = []
    for path in files:
        frame = pd.read_parquet(path, columns=required)
        reduced = frame[
            ["topology_id", "total_atom_count", "specified_tetrahedral_centers"]
        ].copy()
        reduced["attempts"] = 1
        for name, checks in composites.items():
            # Missing or indeterminate check values are failures, matching the
            # primary validation policy.
            reduced[name] = frame[checks].eq(True).all(axis=1).astype("int64")  # noqa: E712
        molecule_parts.append(
            reduced.groupby("topology_id", sort=False, observed=True)
            .agg(
                total_atom_count=("total_atom_count", "first"),
                specified_tetrahedral_centers=("specified_tetrahedral_centers", "first"),
                attempts=("attempts", "sum"),
                **{name: (name, "sum") for name in composites},
            )
            .reset_index()
        )

    molecules = pd.concat(molecule_parts, ignore_index=True)
    molecules = (
        molecules.groupby("topology_id", sort=False, observed=True)
        .agg(
            total_atom_count=("total_atom_count", "first"),
            specified_tetrahedral_centers=("specified_tetrahedral_centers", "first"),
            attempts=("attempts", "sum"),
            **{name: (name, "sum") for name in composites},
        )
        .reset_index()
    )

    molecules["atom_bin"] = pd.cut(
        molecules["total_atom_count"],
        bins=ATOM_BIN_EDGES,
        labels=ATOM_BIN_LABELS,
        include_lowest=True,
    )
    molecules["stereocenter_bin"] = pd.cut(
        molecules["specified_tetrahedral_centers"],
        bins=STEREOCENTER_BIN_EDGES,
        labels=STEREOCENTER_BIN_LABELS,
        include_lowest=True,
    )

    def strata(dimension: str) -> list[dict]:
        rows: list[dict] = []
        for value, group in molecules.groupby(dimension, observed=True, sort=False):
            rows.append(
                {
                    "stratum": str(value),
                    **_summarize_group(group, composites),
                }
            )
        return rows

    return {
        "validation_profile": profile["profile_name"],
        "validation_profile_sha256": profile_sha256(profile),
        "result_files": len(files),
        "overall": _summarize_group(molecules, composites),
        "strata": {
            "total_atom_count": strata("atom_bin"),
            "specified_tetrahedral_centers": strata("stereocenter_bin"),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_root", type=Path)
    parser.add_argument("--profile", type=Path, default=CONFIG_PATH)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    summary = analyze_sensitivity(
        args.results_root.glob("*.parquet"),
        profile_path=args.profile,
    )
    payload = json.dumps(summary, indent=2, sort_keys=True) + "\n"
    if args.output is None:
        print(payload, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        temporary.write_text(payload, encoding="utf-8")
        temporary.replace(args.output)


if __name__ == "__main__":
    main()
