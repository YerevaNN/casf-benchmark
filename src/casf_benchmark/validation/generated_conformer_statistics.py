"""Create deterministic molecule-level statistics for a validation release."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import yaml

from .generated_conformers import CONFIG_PATH, atomic_json, atomic_parquet, load_profile, profile_sha256
from .normalize_generated_dataset import sha256_file


STATISTICS_CONFIG_PATH = (
    Path(__file__).resolve().parents[1]
    / "config"
    / "generated_conformer_statistics_v1.yaml"
)


def load_statistics_config(path: Path = STATISTICS_CONFIG_PATH) -> dict[str, Any]:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("schema_version") != 1:
        raise ValueError(f"Unsupported statistics configuration: {path}")
    bootstrap = config.get("bootstrap", {})
    if int(bootstrap.get("replicates", 0)) < 1:
        raise ValueError("bootstrap.replicates must be positive")
    confidence = float(bootstrap.get("confidence_level", 0))
    if not 0 < confidence < 1:
        raise ValueError("bootstrap.confidence_level must be between zero and one")
    return config


def statistics_config_sha256(config: dict[str, Any]) -> str:
    payload = json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _ratio(numerator: int | float, denominator: int | float) -> float:
    return float(numerator / denominator) if denominator else np.nan


def _percentile_interval(
    values: Iterable[float],
    *,
    rng: np.random.Generator,
    replicates: int,
    confidence_level: float,
) -> tuple[float, float]:
    observed = np.asarray(list(values), dtype=np.float64)
    observed = observed[np.isfinite(observed)]
    if len(observed) == 0:
        return np.nan, np.nan
    estimates = np.empty(replicates, dtype=np.float64)
    for index in range(replicates):
        sample = rng.integers(0, len(observed), size=len(observed))
        estimates[index] = observed[sample].mean()
    tail = (1.0 - confidence_level) / 2.0
    return tuple(np.quantile(estimates, [tail, 1.0 - tail]).tolist())


def _aggregate(group: pd.DataFrame) -> dict[str, Any]:
    attempts = int(group["attempts"].sum())
    succeeded = int(group["generation_succeeded"].sum())
    valid = int(group["structural_valid"].sum())
    covered = int(group["any_structural_valid"].sum())
    return {
        "molecule_ensembles": len(group),
        "unique_ligands": int(group["ligand_id"].nunique()),
        "requested_attempts": attempts,
        "successful_generations": succeeded,
        "failed_generations": attempts - succeeded,
        "structurally_valid_conformers": valid,
        "validator_error_rows": int(group["validator_error_rows"].sum()),
        "molecules_with_any_valid": covered,
        "molecules_with_zero_valid": len(group) - covered,
        "generation_success_rate": _ratio(succeeded, attempts),
        "conditional_structural_validity": _ratio(valid, succeeded),
        "end_to_end_valid_yield": _ratio(valid, attempts),
        "molecule_coverage": _ratio(covered, len(group)),
        "zero_valid_rate": _ratio(len(group) - covered, len(group)),
    }


def _bin_labels(boundaries: list[int]) -> list[str]:
    labels: list[str] = []
    previous: int | None = None
    for boundary in boundaries:
        labels.append(f"<={boundary}" if previous is None else f"{previous + 1}-{boundary}")
        previous = boundary
    labels.append(f">{boundaries[-1]}")
    return labels


def _bin_values(values: pd.Series, boundaries: list[int]) -> pd.Series:
    return pd.cut(
        values,
        bins=[-np.inf, *boundaries, np.inf],
        labels=_bin_labels(boundaries),
        include_lowest=True,
        ordered=True,
    ).astype("string")


def _stratum_summary(molecules: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    working = molecules.copy()
    bins = config["bins"]
    dimensions: dict[str, pd.Series] = {
        "all": pd.Series("all", index=working.index, dtype="string"),
        "total_atom_count": _bin_values(working["total_atom_count"], bins["total_atom_count"]),
        "total_atom_gt_128": pd.Series(
            np.where(working["total_atom_count"] > 128, ">128", "<=128"),
            index=working.index,
            dtype="string",
        ),
        "heavy_atom_count": _bin_values(working["heavy_atom_count"], bins["heavy_atom_count"]),
        "rotatable_bond_count": _bin_values(
            working["rotatable_bond_count"], bins["rotatable_bond_count"]
        ),
        "requested_conformer_budget": working["attempts"].astype("string"),
        "generation_tier": working["generation_tier"].fillna("").replace("", "unspecified").astype("string"),
    }
    rows: list[dict[str, Any]] = []
    minimum = int(config["minimum_molecules_for_inference"])
    for dimension, strata in dimensions.items():
        working["_stratum"] = strata
        generator_groups = list(working.groupby("generator", sort=True, observed=True))
        generator_groups.append(("__all__", working))
        for generator, generator_frame in generator_groups:
            for stratum, group in generator_frame.groupby("_stratum", sort=True, observed=True):
                row = {
                    "dimension": dimension,
                    "stratum": str(stratum),
                    "generator": str(generator),
                    **_aggregate(group),
                }
                row["inference_supported"] = row["molecule_ensembles"] >= minimum
                rows.append(row)
    return pd.DataFrame(rows).sort_values(
        ["dimension", "generator", "stratum"]
    ).reset_index(drop=True)


def _check_summary(molecules: pd.DataFrame, checks: list[str]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    groups = list(molecules.groupby("generator", sort=True, observed=True))
    groups.append(("__all__", molecules))
    for generator, group in groups:
        eligible = int(group["generation_succeeded"].sum())
        for check in checks:
            passed = int(group[f"{check}_pass"].sum())
            available = int(group[f"{check}_available"].sum())
            rows.append(
                {
                    "generator": str(generator),
                    "check": check,
                    "eligible": eligible,
                    "pass": passed,
                    "fail": available - passed,
                    "missing": eligible - available,
                    "pass_rate": _ratio(passed, eligible),
                }
            )
    return pd.DataFrame(rows)


def _paired_summary(
    molecules: pd.DataFrame,
    config: dict[str, Any],
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    pair = config["paired_comparison"]
    left_name = str(pair["left_generator"])
    right_name = str(pair["right_generator"])
    key = ["ligand_id", "attempts"]
    metrics = {
        "generation_success_fraction": "generation_success_fraction",
        "conditional_structural_validity": "structural_valid_fraction_of_successful",
        "end_to_end_valid_yield": "structural_valid_fraction_of_attempts",
        "valid_conformer_count": "structural_valid",
    }
    selected = molecules[molecules["generator"].isin([left_name, right_name])]
    if selected.duplicated(["generator", *key]).any():
        raise RuntimeError("Paired generator keys are not unique")
    left = selected[selected["generator"].eq(left_name)][[*key, *metrics.values()]]
    right = selected[selected["generator"].eq(right_name)][[*key, *metrics.values()]]
    paired = left.merge(right, on=key, how="inner", suffixes=("_left", "_right"))
    paired.insert(0, "left_generator", left_name)
    paired.insert(1, "right_generator", right_name)
    for output, source in metrics.items():
        paired[f"{output}_difference"] = paired[f"{source}_left"] - paired[f"{source}_right"]

    bootstrap = config["bootstrap"]
    aggregate: dict[str, Any] = {
        "left_generator": left_name,
        "right_generator": right_name,
        "eligible_pairs": len(paired),
        "metrics": {},
    }
    for output in metrics:
        differences = paired[f"{output}_difference"].to_numpy(dtype=float)
        finite = differences[np.isfinite(differences)]
        low, high = _percentile_interval(
            finite,
            rng=rng,
            replicates=int(bootstrap["replicates"]),
            confidence_level=float(bootstrap["confidence_level"]),
        )
        aggregate["metrics"][output] = {
            "eligible_pairs": int(len(finite)),
            "mean_difference": float(finite.mean()) if len(finite) else None,
            "median_difference": float(np.median(finite)) if len(finite) else None,
            "left_wins": int(np.count_nonzero(finite > 0)),
            "ties": int(np.count_nonzero(finite == 0)),
            "right_wins": int(np.count_nonzero(finite < 0)),
            "mean_difference_ci_low": None if np.isnan(low) else low,
            "mean_difference_ci_high": None if np.isnan(high) else high,
        }
    return paired.sort_values(key).reset_index(drop=True), aggregate


def _generator_summary(
    molecules: pd.DataFrame,
    config: dict[str, Any],
    rng: np.random.Generator,
) -> dict[str, Any]:
    bootstrap = config["bootstrap"]
    result: dict[str, Any] = {}
    groups = list(molecules.groupby("generator", sort=True, observed=True))
    groups.append(("__all__", molecules))
    metrics = {
        "mean_generation_success_fraction": "generation_success_fraction",
        "mean_conditional_structural_validity": "structural_valid_fraction_of_successful",
        "mean_end_to_end_valid_yield": "structural_valid_fraction_of_attempts",
        "molecule_coverage": "any_structural_valid",
        "zero_valid_rate": "zero_valid",
    }
    for generator, group in groups:
        entry: dict[str, Any] = _aggregate(group)
        entry["molecule_level"] = {}
        for output, column in metrics.items():
            values = group[column].astype(float).to_numpy()
            finite = values[np.isfinite(values)]
            low, high = _percentile_interval(
                finite,
                rng=rng,
                replicates=int(bootstrap["replicates"]),
                confidence_level=float(bootstrap["confidence_level"]),
            )
            entry["molecule_level"][output] = {
                "mean": float(finite.mean()) if len(finite) else None,
                "ci_low": None if np.isnan(low) else low,
                "ci_high": None if np.isnan(high) else high,
                "molecules": int(len(finite)),
            }
        result[str(generator)] = entry
    return result


def write_statistics(
    validation_root: Path,
    release_staging_root: Path,
    profile_path: Path = CONFIG_PATH,
    statistics_config_path: Path = STATISTICS_CONFIG_PATH,
) -> dict[str, Any]:
    profile = load_profile(profile_path)
    validation_hash = profile_sha256(profile)
    config = load_statistics_config(statistics_config_path)
    config_hash = statistics_config_sha256(config)
    source = validation_root / "summary" / "per_molecule.parquet"
    molecules = pd.read_parquet(source)
    if molecules.empty:
        raise RuntimeError("Cannot summarize an empty validation dataset")
    observed_profiles = set(molecules["validation_profile_sha256"].unique())
    if observed_profiles != {validation_hash}:
        raise RuntimeError(f"Mixed or unexpected validation profiles: {observed_profiles}")
    molecules = molecules.rename(columns={"method": "generator", "topology_id": "ligand_id"})
    if molecules.duplicated(["run_id", "generator", "ligand_id", "attempts"]).any():
        raise RuntimeError("Duplicate molecule-level statistical keys")
    molecules["zero_valid"] = ~molecules["any_structural_valid"]
    molecules = molecules.sort_values(
        ["run_id", "generator", "ligand_id", "attempts"]
    ).reset_index(drop=True)

    destination = (
        release_staging_root
        / "statistics"
        / f"{profile['profile_name']}-{validation_hash}"
    )
    destination.mkdir(parents=True, exist_ok=True)
    checks = list(profile["primary_composite"])
    check_summary = _check_summary(molecules, checks)
    stratum_summary = _stratum_summary(molecules, config)
    rng = np.random.default_rng(int(config["bootstrap"]["seed"]))
    paired, paired_aggregate = _paired_summary(molecules, config, rng)
    generator_summary = _generator_summary(molecules, config, rng)

    paths = {
        "molecule_summary": destination / "molecule_summary.parquet",
        "check_summary": destination / "check_summary.parquet",
        "stratum_summary": destination / "stratum_summary.parquet",
        "paired_generator_summary": destination / "paired_generator_summary.parquet",
    }
    atomic_parquet(molecules, paths["molecule_summary"])
    atomic_parquet(check_summary, paths["check_summary"])
    atomic_parquet(stratum_summary, paths["stratum_summary"])
    atomic_parquet(paired, paths["paired_generator_summary"])
    summary = {
        "state": "complete",
        "validation_profile": profile["profile_name"],
        "validation_profile_sha256": validation_hash,
        "statistics_profile": config["profile_name"],
        "statistics_config_sha256": config_hash,
        "unique_ligands": int(molecules["ligand_id"].nunique()),
        "molecule_ensembles": len(molecules),
        "generators": generator_summary,
        "paired_comparison": paired_aggregate,
    }
    atomic_json(destination / "dataset_summary.json", summary)
    receipt = {
        "state": "complete",
        "validation_profile_sha256": validation_hash,
        "statistics_config_sha256": config_hash,
        "bootstrap_seed": int(config["bootstrap"]["seed"]),
        "bootstrap_replicates": int(config["bootstrap"]["replicates"]),
        "source": str(source),
        "source_sha256": sha256_file(source),
        "rows": {name: len(pd.read_parquet(path)) for name, path in paths.items()},
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    atomic_json(destination / "receipt.json", receipt)
    checksum_files = sorted(
        path for path in destination.iterdir()
        if path.is_file() and path.name != "checksums.sha256"
    )
    (destination / "checksums.sha256").write_text(
        "\n".join(f"{sha256_file(path)}  {path.name}" for path in checksum_files) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, sort_keys=True), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-root", required=True, type=Path)
    parser.add_argument("--release-staging-root", required=True, type=Path)
    parser.add_argument("--profile", type=Path, default=CONFIG_PATH)
    parser.add_argument("--statistics-config", type=Path, default=STATISTICS_CONFIG_PATH)
    args = parser.parse_args()
    write_statistics(
        args.validation_root.resolve(),
        args.release_staging_root.resolve(),
        args.profile.resolve(),
        args.statistics_config.resolve(),
    )


if __name__ == "__main__":
    main()
