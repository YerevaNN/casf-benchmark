"""Describe how many candidates retain recovery within rotatable-bond bins."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from rdkit import rdBase

from casf_benchmark.cli.analyze_conformer_budget_policy import (
    build_pool_audit,
    canonical_descriptors,
    exact_hit_curve,
)


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = REPO_ROOT / "src/casf_benchmark/config/conformer_budget_retention.yaml"


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def selected_cache_digest(
    ligand_ids: Sequence[str], cache_root: Path, sources: dict[str, str]
) -> str:
    digest = hashlib.sha256()
    for ligand_id in ligand_ids:
        for source in sources.values():
            path = cache_root / source / f"{ligand_id}.csv"
            digest.update(f"{source}/{ligand_id}.csv\0".encode())
            digest.update((sha256(path) if path.is_file() else "MISSING").encode())
    return digest.hexdigest()


def minimum_budget_for_retention(expected_recovered: np.ndarray, target: float) -> int | None:
    """Smallest K retaining target times the recovery obtained at the full pool."""
    expected_recovered = np.asarray(expected_recovered, dtype=float)
    if expected_recovered.ndim != 1 or not len(expected_recovered):
        raise ValueError("expected recovery must be a nonempty vector")
    if not 0 < target <= 1:
        raise ValueError("retention target must be in (0, 1]")
    baseline = expected_recovered[-1]
    if baseline <= 0:
        return None
    passing = np.flatnonzero(expected_recovered >= target * baseline - 1e-12)
    return int(passing[0]) if len(passing) else None


def _markdown_table(
    frame: pd.DataFrame,
    columns: Sequence[str],
    formats: dict[str, str] | None = None,
) -> str:
    formats = formats or {}
    data = frame.loc[:, columns].copy()
    for column, spec in formats.items():
        data[column] = data[column].map(
            lambda value: spec.format(value) if pd.notna(value) else ""
        )
    data = data.astype(object).where(pd.notna(data), "")
    header = "| " + " | ".join(columns) + " |"
    rule = "| " + " | ".join(["---"] * len(columns)) + " |"
    body = [
        "| " + " | ".join(map(str, row)) + " |"
        for row in data.itertuples(index=False, name=None)
    ]
    return "\n".join([header, rule, *body])


def save_figure(fig: plt.Figure, stem: Path) -> None:
    fig.savefig(stem.with_suffix(".png"), dpi=240, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def make_figures(
    output: Path,
    exact_minima: pd.DataFrame,
    exact_curves: pd.DataFrame,
    band_curves: pd.DataFrame,
) -> None:
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    colors = {"qwen": "#2471a3", "loqi": "#c0392b"}

    thresholds = sorted(exact_minima["threshold_angstrom"].unique())
    targets = sorted(exact_minima["retention_target"].unique())
    for target in targets:
        target_minima = exact_minima[exact_minima["retention_target"].eq(target)]
        fig, axes = plt.subplots(1, len(thresholds), figsize=(17, 4.8), sharey=True)
        for axis, threshold in zip(axes, thresholds, strict=True):
            subset = target_minima[target_minima["threshold_angstrom"].eq(threshold)]
            labels = (
                subset.drop_duplicates("rb_bin")
                .sort_values("bin_order")["rb_bin"]
                .tolist()
            )
            positions = np.arange(len(labels))
            for source in ("qwen", "loqi"):
                rows = subset[subset["source"].eq(source)].set_index("rb_bin").loc[labels]
                axis.plot(
                    positions,
                    pd.to_numeric(rows["minimum_budget"], errors="coerce").to_numpy(
                        dtype=float, na_value=np.nan
                    ),
                    marker="o",
                    color=colors[source],
                    label=source.upper(),
                )
            axis.set_title(f"{threshold:.2f} Å")
            axis.set_xticks(positions, labels, rotation=45)
            axis.set_xlabel("Exact strict rotatable bonds")
            axis.set_ylim(0, 1025)
        target_percent = int(100 * target)
        axes[0].set_ylabel(f"Minimum candidates for {target_percent}% retention")
        axes[-1].legend(frameon=False)
        save_figure(
            fig,
            figures / f"minimum_budget_by_exact_rotatable_bonds_k{target_percent}",
        )

    band_labels = (
        band_curves.drop_duplicates("band").sort_values("band_order")["band"].tolist()
    )
    for threshold in thresholds:
        threshold_bands = band_curves[
            band_curves["threshold_angstrom"].eq(threshold)
        ]
        fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0), sharex=True, sharey=True)
        for axis, band in zip(axes.flat, band_labels, strict=True):
            subset = threshold_bands[threshold_bands["band"].eq(band)]
            for source in ("qwen", "loqi"):
                rows = subset[subset["source"].eq(source)]
                axis.plot(
                    rows["budget"],
                    rows["retention"],
                    color=colors[source],
                    label=source.upper(),
                )
            for target, style in zip(targets, ("--", ":", "-."), strict=True):
                axis.axhline(target, color="#666666", ls=style, lw=1)
            axis.set_title(f"RB {band}")
            axis.set_ylim(0, 1.02)
        for axis in axes[-1]:
            axis.set_xlabel("Candidates per ligand and source")
        for axis in axes[:, 0]:
            axis.set_ylabel("Retention versus 1,000")
        axes[0, 0].legend(frameon=False)
        threshold_slug = str(threshold).replace(".", "p")
        save_figure(fig, figures / f"retention_curves_{threshold_slug}")

    baseline = exact_curves[exact_curves["budget"].eq(1000)]
    fig, axes = plt.subplots(1, len(thresholds), figsize=(15, 4.6), sharey=True)
    for axis, threshold in zip(axes, thresholds, strict=True):
        subset = baseline[baseline["threshold_angstrom"].eq(threshold)]
        labels = subset.drop_duplicates("rb_bin").sort_values("bin_order")["rb_bin"].tolist()
        positions = np.arange(len(labels))
        for source in ("qwen", "loqi"):
            rows = subset[subset["source"].eq(source)].set_index("rb_bin").loc[labels]
            axis.plot(
                positions,
                rows["recovery_fraction"],
                marker="o",
                color=colors[source],
                label=source.upper(),
            )
        axis.set_title(f"{threshold:.2f} Å")
        axis.set_xticks(positions, labels, rotation=45)
        axis.set_xlabel("Strict rotatable bonds")
        axis.set_ylim(0, 1.02)
    axes[0].set_ylabel("Fraction recovered with all 1,000 candidates")
    axes[-1].legend(frameon=False)
    save_figure(fig, figures / "full_pool_recovery_by_rotatable_bonds")


def run(config_path: Path) -> Path:
    config = yaml.safe_load(config_path.read_text())
    output = resolve_path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    (output / "tables").mkdir(exist_ok=True)

    cohort_manifest = resolve_path(config["inputs"]["cohort_manifest"])
    cohort_provenance_path = resolve_path(config["inputs"]["cohort_provenance"])
    cohort_provenance = json.loads(cohort_provenance_path.read_text())
    manifest = pd.read_csv(cohort_manifest)
    selected = manifest[manifest["selected"].astype(str).str.lower().eq("true")].copy()
    if len(selected) != 1044 or selected["casf_heavy_isomeric_smiles"].nunique() != 1044:
        raise ValueError("Frozen cohort must contain 1,044 unique selected ligands")
    if cohort_provenance.get("selection_version") != config["selection_version"]:
        raise ValueError("Frozen cohort selection version does not match the configuration")

    slots = int(config["candidate_pool"]["slots_per_ligand_and_source"])
    thresholds = [float(value) for value in config["recovery"]["thresholds_angstrom"]]
    targets = [float(value) for value in config["recovery"]["retention_targets"]]
    checkpoints = [int(value) for value in config["recovery"]["checkpoint_budgets"]]
    range_config = config["rotatable_bond_bins"]["candidate_ranges"]
    bands = list(range_config["ranges"])

    descriptors = canonical_descriptors(selected)
    descriptors["rb_bin"] = descriptors["rotatable_bonds_strict"].map(
        lambda value: str(int(value))
    )
    for band in bands:
        maximum = band["maximum"] if band["maximum"] is not None else math.inf
        mask = descriptors["rotatable_bonds_strict"].between(int(band["minimum"]), maximum)
        descriptors.loc[mask, "display_band"] = str(band["label"])
    if descriptors["display_band"].isna().any():
        raise ValueError("Display bands do not cover every observed rotatable-bond count")
    descriptors.to_csv(output / "tables/casf_ligand_descriptors.csv", index=False)

    sources = {
        "qwen": str(config["inputs"]["qwen_source"]),
        "loqi": str(config["inputs"]["loqi_source"]),
    }
    cache_root = resolve_path(config["inputs"]["rmsd_cache_root"])
    audit = build_pool_audit(
        descriptors,
        cache_root=cache_root,
        sources=sources,
        thresholds=thresholds,
        slots=slots,
    )
    audit.to_csv(output / "tables/candidate_pool_audit.csv", index=False)
    data = descriptors.merge(
        audit.drop(columns=["rotatable_bonds_strict"]), on="ligand_id", validate="one_to_one"
    )

    rb_labels = [
        str(value) for value in sorted(descriptors["rotatable_bonds_strict"].unique())
    ]
    bin_order = {label: index for index, label in enumerate(rb_labels)}
    band_order = {str(band["label"]): index for index, band in enumerate(bands)}
    curves: dict[tuple[float, str], np.ndarray] = {}
    exact_curve_rows: list[dict[str, object]] = []
    exact_minimum_rows: list[dict[str, object]] = []
    hit_rows: list[dict[str, object]] = []
    band_curve_rows: list[dict[str, object]] = []
    band_minimum_rows: list[dict[str, object]] = []

    for threshold in thresholds:
        threshold_label = str(threshold).replace(".", "p")
        for source in sources:
            hits = data[f"{source}_hits_{threshold_label}"].to_numpy(dtype=int)
            curve = exact_hit_curve(slots, hits, slots)
            curves[(threshold, source)] = curve
            for label in rb_labels:
                mask = data["rb_bin"].eq(label).to_numpy()
                expected = curve[mask].sum(axis=0)
                baseline = float(expected[-1])
                hit_values = hits[mask]
                full_pool_recovered = int(np.count_nonzero(hit_values))
                hit_rows.append(
                    {
                        "threshold_angstrom": threshold,
                        "source": source,
                        "rb_bin": label,
                        "bin_order": bin_order[label],
                        "ligands": int(mask.sum()),
                        "ligands_with_hit_at_1000": int(np.count_nonzero(hit_values)),
                        "mean_hit_slots": float(hit_values.mean()),
                        "median_hit_slots": float(np.median(hit_values)),
                    }
                )
                for budget in range(1, slots + 1):
                    exact_curve_rows.append(
                        {
                            "threshold_angstrom": threshold,
                            "source": source,
                            "rb_bin": label,
                            "bin_order": bin_order[label],
                            "ligands": int(mask.sum()),
                            "budget": budget,
                            "expected_recovered": float(expected[budget]),
                            "recovery_fraction": float(expected[budget] / mask.sum()),
                            "retention": float(expected[budget] / baseline) if baseline else np.nan,
                        }
                    )
                for target in targets:
                    exact_minimum_rows.append(
                        {
                            "threshold_angstrom": threshold,
                            "source": source,
                            "rb_bin": label,
                            "bin_order": bin_order[label],
                            "ligands": int(mask.sum()),
                            "recovered_at_1000": full_pool_recovered,
                            "full_pool_recovery_fraction": baseline / mask.sum(),
                            "retention_target": target,
                            "minimum_budget": minimum_budget_for_retention(expected, target),
                        }
                    )

            for band in bands:
                label = str(band["label"])
                mask = data["display_band"].eq(label).to_numpy()
                expected = curve[mask].sum(axis=0)
                baseline = float(expected[-1])
                full_pool_recovered = int(np.count_nonzero(hits[mask]))
                for budget in range(1, slots + 1):
                    band_curve_rows.append(
                        {
                            "threshold_angstrom": threshold,
                            "source": source,
                            "band": label,
                            "band_order": band_order[label],
                            "ligands": int(mask.sum()),
                            "budget": budget,
                            "expected_recovered": float(expected[budget]),
                            "recovered_at_1000": full_pool_recovered,
                            "retention": float(expected[budget] / baseline) if baseline else np.nan,
                        }
                    )
                for target in targets:
                    band_minimum_rows.append(
                        {
                            "threshold_angstrom": threshold,
                            "source": source,
                            "band": label,
                            "band_order": band_order[label],
                            "ligands": int(mask.sum()),
                            "recovered_at_1000": full_pool_recovered,
                            "retention_target": target,
                            "pooled_minimum_budget": minimum_budget_for_retention(expected, target),
                        }
                    )

    exact_curves = pd.DataFrame(exact_curve_rows)
    exact_minima = pd.DataFrame(exact_minimum_rows)
    hit_summary = pd.DataFrame(hit_rows)
    band_curves = pd.DataFrame(band_curve_rows)
    band_minima = pd.DataFrame(band_minimum_rows)
    exact_minima["minimum_budget"] = pd.array(
        exact_minima["minimum_budget"], dtype="Int64"
    )
    band_minima["pooled_minimum_budget"] = pd.array(
        band_minima["pooled_minimum_budget"], dtype="Int64"
    )

    checkpoint_table = exact_curves[exact_curves["budget"].isin(checkpoints)].copy()
    checkpoint_table.to_csv(output / "tables/recovery_at_checkpoint_budgets.csv", index=False)
    exact_curves.to_csv(output / "tables/retention_curves_by_exact_rb.csv", index=False)
    exact_minima.to_csv(output / "tables/minimum_budget_by_exact_rb.csv", index=False)
    hit_summary.to_csv(output / "tables/hit_counts_by_exact_rb.csv", index=False)
    band_curves.to_csv(output / "tables/retention_curves_by_band.csv", index=False)
    band_minima.to_csv(output / "tables/minimum_budget_by_band.csv", index=False)

    band_display = band_minima.pivot(
        index=[
            "threshold_angstrom",
            "band",
            "band_order",
            "source",
            "ligands",
            "recovered_at_1000",
        ],
        columns="retention_target",
        values="pooled_minimum_budget",
    ).reset_index()
    band_display = band_display.rename(
        columns={0.9: "K90", 0.95: "K95", 0.99: "K99"}
    ).sort_values(["source", "threshold_angstrom", "band_order"])

    exact_display = exact_minima.pivot(
        index=[
            "threshold_angstrom",
            "rb_bin",
            "bin_order",
            "ligands",
            "recovered_at_1000",
            "source",
        ],
        columns="retention_target",
        values="minimum_budget",
    ).reset_index()
    exact_display = exact_display.rename(
        columns={0.9: "K90", 0.95: "K95", 0.99: "K99"}
    ).sort_values(["source", "threshold_angstrom", "bin_order"])
    make_figures(output, exact_minima, exact_curves, band_curves)

    source_names = {
        "qwen": "Qwen (`qwen_1p7b_fsq_bigdata_step47023_fixed`)",
        "loqi": "LoQI (`loqi_raw_fixed`)",
    }
    exact_sections: list[str] = []
    range_sections: list[str] = []
    table_columns = ["rb_bin", "ligands", "recovered_at_1000", "K90", "K95", "K99"]
    range_columns = ["band", "ligands", "recovered_at_1000", "K90", "K95", "K99"]
    for source in ("qwen", "loqi"):
        exact_sections.append(f"## Exact results — {source_names[source]}\n")
        range_sections.append(f"### {source_names[source]}\n")
        for threshold in thresholds:
            exact_subset = exact_display[
                exact_display["source"].eq(source)
                & exact_display["threshold_angstrom"].eq(threshold)
            ]
            exact_sections.append(
                f"### RMSD ≤ {threshold:.2f} Å\n\n"
                + _markdown_table(exact_subset, table_columns)
                + "\n"
            )
            range_subset = band_display[
                band_display["source"].eq(source)
                & band_display["threshold_angstrom"].eq(threshold)
            ]
            range_sections.append(
                f"#### RMSD ≤ {threshold:.2f} Å\n\n"
                + _markdown_table(range_subset, range_columns)
                + "\n"
            )
    exact_sections_text = "\n".join(exact_sections)
    range_sections_text = "\n".join(range_sections)

    report = f"""# Conformer-budget retention by rotatable-bond count

## Question

For each strict rotatable-bond bin, how many candidates are needed to retain a chosen fraction of the ligands recovered when all 1,000 candidates from that source are used?

This is a descriptive analysis on the frozen 1,044-ligand CASF cohort. It does not select a final rule, combine generators, force budgets to increase, round candidate budgets, pool the high-rotatable-bond tail, or choose an RMSD threshold. Every observed exact strict rotatable-bond count is reported first.

## What is counted

A ligand is recovered when at least one valid candidate is within the specified RMSD threshold of its selected CASF crystal pose. Invalid and missing candidates remain non-hit slots. For a budget `K`, recovery is the expected number of ligands recovered by a random `K`-candidate subset of each 1,000-slot source pool. The exact finite-pool expectation is used, so repeated random simulations are unnecessary.

For ligand `i`, let `h_i` be the number of its 1,000 candidate slots that pass the RMSD threshold. Its probability of recovery after selecting `K` candidates without replacement is:

```text
P_i(recovered at K) = 1 - choose(1,000 - h_i, K) / choose(1,000, K)
```

The expected number recovered in a bin is the sum of this probability over the ligands in that bin. **`recovered_at_1000` is the exact number of ligands in that row that have at least one hit among that generator's 1,000 candidates.** It is not a conformer count, a percentage, or a combination of generators. The per-ligand `h_i` values used in this calculation are in `tables/candidate_pool_audit.csv`; they are not averaged across Qwen and LoQI.

Retention is calculated relative to the same bin's recovery with all 1,000 candidates:

```text
retention(K) = expected ligands recovered at K / ligands recovered at 1,000
```

Absolute full-pool recovery is always reported beside retention because retaining 90% of a weak baseline is not strong absolute performance.

Qwen (`qwen_1p7b_fsq_bigdata_step47023_fixed`) and LoQI (`loqi_raw_fixed`) are evaluated separately. Every reported candidate count is the computed integer minimum for that generator; no cross-generator maximum or average is used. `K90`, `K95`, and `K99` are the smallest candidate counts retaining 90%, 95%, and 99% of that row's `recovered_at_1000` count. An empty K value means the generator recovered zero ligands at 1,000, so retention is undefined.

The three RMSD definitions—0.50, 0.75, and 1.00 Å—are shown independently. None is designated primary.

{exact_sections_text}

## Exploratory range summaries — not selected

The ranges 0–3, 4–6, 7–9, and 10+ were **not inferred from these data**. They came from the user-proposed illustrative grouping, converted to non-overlapping integer ranges so that no ligand is counted twice. They are retained only as a secondary view for evaluating whether such grouping is sensible. They are not a recommendation or final policy.

Each range calculation pools all ligands in that range and finds the range-level K directly. It is not an average of the exact-bin K values.

{range_sections_text}

## Interpretation

- No final budget rule is selected here. The tables show the raw source-specific inputs needed to choose one.
- Exact RB counts are the primary evidence. Any range should be chosen only after inspecting their behavior and sample sizes.
- The exploratory range tables pool ligands within each range; they do not average exact-bin budgets.
- High-flexibility bins have fewer ligands and much lower absolute full-pool recovery, so their estimated minimum counts are less stable.
- The calculation describes a uniformly random `K`-candidate subset of the 1,000-candidate cache. It does not establish that the first `K` candidates generated have the same behavior. Generation-order quality must be analyzed separately if the intended procedure keeps the first `K`.
- CASF supplies one selected crystal pose per ligand. This measures single-reference recovery, not complete conformational coverage.

## Reproduction

Run `python -m casf_benchmark.cli.analyze_conformer_budget_retention --config src/casf_benchmark/config/conformer_budget_retention.yaml`. Machine-readable exact-bin curves, checkpoint tables, band summaries, figures, the frozen configuration, and input/output hashes are stored beside this report.
"""
    (output / "REPORT.md").write_text(report)

    input_hashes = {
        "source_config": sha256(config_path),
        "cohort_manifest": sha256(cohort_manifest),
        "cohort_provenance": sha256(cohort_provenance_path),
        "selected_rmsd_cache_digest": selected_cache_digest(
            descriptors["ligand_id"].astype(str).tolist(), cache_root, sources
        ),
    }
    frozen_config = dict(config)
    frozen_config["input_hashes"] = input_hashes
    (output / "frozen_config.yaml").write_text(
        yaml.safe_dump(frozen_config, sort_keys=False, allow_unicode=True)
    )
    output_hashes = {
        str(path.relative_to(output)): sha256(path)
        for path in sorted(output.rglob("*"))
        if path.is_file() and path.name != "run_status.json"
    }
    status = {
        "status": "complete",
        "analysis_version": config["analysis_version"],
        "selection_version": config["selection_version"],
        "rdkit_version": rdBase.rdkitVersion,
        "thresholds_angstrom": thresholds,
        "retention_targets": targets,
        "selected_rule": None,
        "selected_threshold_angstrom": None,
        "selected_rb_ranges": None,
        "candidate_range_status": range_config["status"],
        "source_combination": "none",
        "rounding": "none",
        "monotonic_adjustment": "none",
        "input_hashes": input_hashes,
        "output_hashes": output_hashes,
    }
    (output / "run_status.json").write_text(json.dumps(status, indent=2, sort_keys=True) + "\n")
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    output = run(args.config.resolve())
    print(json.dumps({"status": "complete", "output_dir": str(output)}, indent=2))


if __name__ == "__main__":
    main()
