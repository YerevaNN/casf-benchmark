#!/usr/bin/env python3
"""Test sensitivity of the CASF stopping rule to the ligand coverage target."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = (
    REPO_ROOT / "data/results/casf_geometric_saturation_parameter_sensitivity_v1"
)


def smallest_sustained_budget(
    budgets: np.ndarray, values: np.ndarray, *, target: float, comparison: str
) -> int | None:
    if comparison == "at_most":
        passes = values <= target
    elif comparison == "at_least":
        passes = values >= target
    else:
        raise ValueError(f"Unknown comparison: {comparison}")
    qualifying = [
        int(budgets[index])
        for index in range(len(budgets))
        if np.all(passes[index:])
    ]
    return min(qualifying) if qualifying else None


def calculate_rules(
    per_ligand: pd.DataFrame,
    *,
    coverage_targets: tuple[float, ...],
    novelty_cutoff: float,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for rotors, frame in per_ligand.groupby("rotatable_bonds_strict", sort=True):
        grouped = frame.groupby("budget_attempts", sort=True)[
            "new_states_per_100_attempts"
        ]
        budgets = np.array(sorted(frame["budget_attempts"].unique()), dtype=int)
        ligands = int(frame["ligand_id"].nunique())
        for coverage in coverage_targets:
            percentile_values = np.array(
                [grouped.get_group(budget).quantile(coverage) for budget in budgets]
            )
            passing_fractions = np.array(
                [
                    (grouped.get_group(budget) <= novelty_cutoff).mean()
                    for budget in budgets
                ]
            )
            percentile_budget = smallest_sustained_budget(
                budgets,
                percentile_values,
                target=novelty_cutoff,
                comparison="at_most",
            )
            coverage_budget = smallest_sustained_budget(
                budgets,
                passing_fractions,
                target=coverage,
                comparison="at_least",
            )
            for method, budget in (
                ("interpolated_percentile", percentile_budget),
                ("direct_ligand_coverage", coverage_budget),
            ):
                rows.append(
                    {
                        "rotatable_bonds_strict": int(rotors),
                        "ligands": ligands,
                        "coverage_target": coverage,
                        "method": method,
                        "maximum_new_states_per_100_attempts": novelty_cutoff,
                        "smallest_tested_sustained_budget": (
                            budget if budget is not None else pd.NA
                        ),
                    }
                )
    return pd.DataFrame(rows)


def calculate_workload(rules: pd.DataFrame, *, production_cap: int) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (method, coverage), frame in rules.groupby(
        ["method", "coverage_target"], sort=True
    ):
        budgets = (
            frame["smallest_tested_sustained_budget"]
            .astype("Float64")
            .fillna(float(production_cap))
            .to_numpy(dtype=float)
        )
        attempts = int((budgets * frame["ligands"].to_numpy(dtype=int)).sum())
        baseline = int(production_cap * frame["ligands"].sum())
        rows.append(
            {
                "method": method,
                "coverage_target": coverage,
                "production_cap": production_cap,
                "total_generation_attempts": attempts,
                "reduction_vs_cap_for_every_ligand": 1.0 - attempts / baseline,
            }
        )
    return pd.DataFrame(rows)


def plot_rules(rules: pd.DataFrame, output: Path) -> None:
    targets = sorted(rules["coverage_target"].unique())
    methods = ["interpolated_percentile", "direct_ligand_coverage"]
    titles = ["Interpolated percentile", "Direct fraction of ligands passing"]
    figure, axes = plt.subplots(
        1, 2, figsize=(17, 9), sharey=True, constrained_layout=True
    )
    image = None
    for axis, method, title in zip(axes, methods, titles):
        frame = rules[rules["method"].eq(method)].copy()
        matrix = frame.pivot(
            index="rotatable_bonds_strict",
            columns="coverage_target",
            values="smallest_tested_sustained_budget",
        ).reindex(columns=targets)
        counts = (
            frame[["rotatable_bonds_strict", "ligands"]]
            .drop_duplicates()
            .set_index("rotatable_bonds_strict")["ligands"]
            .reindex(matrix.index)
        )
        values = matrix.astype("Float64").to_numpy(dtype=float, na_value=np.nan)
        masked = np.ma.masked_invalid(np.log10(values))
        colormap = plt.get_cmap("viridis_r").copy()
        colormap.set_bad("#d9d9d9")
        image = axis.imshow(masked, aspect="auto", cmap=colormap, vmin=1, vmax=3)
        axis.set_xticks(
            range(len(targets)), labels=[f"{100 * target:g}%" for target in targets]
        )
        axis.set_yticks(
            range(len(matrix.index)),
            labels=[
                f"{rotors} (n={int(counts.loc[rotors])})" for rotors in matrix.index
            ],
        )
        axis.set_xlabel("Ligand coverage target")
        axis.set_title(title, weight="bold")
        for row in range(values.shape[0]):
            for column in range(values.shape[1]):
                value = values[row, column]
                label = ">1,000" if np.isnan(value) else f"{int(value):,}"
                color = "#222222" if np.isnan(value) or value < 350 else "white"
                axis.text(
                    column,
                    row,
                    label,
                    ha="center",
                    va="center",
                    fontsize=8,
                    weight="bold",
                    color=color,
                )
    axes[0].set_ylabel("Exact strict rotatable bonds")
    figure.suptitle(
        "Sensitivity of the 0.75 Å, five-new-states-per-100 rule "
        "to ligand coverage\nGray = criterion not reached by 1,000",
        fontsize=17,
        weight="bold",
    )
    colorbar = figure.colorbar(image, ax=axes, fraction=0.025, pad=0.025)
    colorbar.set_ticks(np.log10([10, 20, 50, 100, 200, 500, 1000]))
    colorbar.set_ticklabels(["10", "20", "50", "100", "200", "500", "1,000"])
    colorbar.set_label("Smallest tested sustained budget")
    figure.savefig(output, dpi=240, bbox_inches="tight")
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_RESULTS / "tables/per_ligand_parameter_sensitivity.csv",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--threshold", type=float, default=0.75)
    parser.add_argument("--window", type=int, default=100)
    parser.add_argument("--novelty-cutoff", type=float, default=5.0)
    parser.add_argument(
        "--coverage-targets",
        type=float,
        nargs="+",
        default=[0.50, 0.75, 0.80, 0.90, 0.95],
    )
    parser.add_argument("--production-cap", type=int, default=1000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    per_ligand = pd.read_csv(args.input)
    selected = per_ligand[
        per_ligand["threshold_angstrom"].eq(args.threshold)
        & per_ligand["lookahead_attempts"].eq(args.window)
    ].copy()
    if selected.empty:
        raise ValueError("No rows match the requested threshold and look-ahead window")
    targets = tuple(sorted(set(args.coverage_targets)))
    if any(target <= 0 or target > 1 for target in targets):
        raise ValueError("Coverage targets must be in (0, 1]")

    rules = calculate_rules(
        selected,
        coverage_targets=targets,
        novelty_cutoff=args.novelty_cutoff,
    )
    workload = calculate_workload(rules, production_cap=args.production_cap)
    tables = args.output_dir / "tables"
    figures = args.output_dir / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    rules.to_csv(tables / "coverage_sensitivity_rules.csv", index=False)
    workload.to_csv(tables / "coverage_sensitivity_workload.csv", index=False)
    plot_rules(rules, figures / "coverage_sensitivity_heatmap.png")
    print(f"Wrote coverage sensitivity results to {args.output_dir}")


if __name__ == "__main__":
    main()
