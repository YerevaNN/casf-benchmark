#!/usr/bin/env python3
"""Build meeting-ready figures and tables for CASF saturation-budget analysis."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = REPO_ROOT / "data/results/casf_geometric_saturation_v2"
THRESHOLD_LABELS = {0.5: "0.50 Å", 0.75: "0.75 Å", 1.0: "1.00 Å"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    return parser.parse_args()


def primary_exact_rules(rules: pd.DataFrame) -> pd.DataFrame:
    return rules[
        rules["summary_statistic"].eq("75th_percentile_ligand")
        & rules["maximum_new_states_per_next_100"].eq(5.0)
    ].copy()


def write_meeting_tables(results_dir: Path, exact: pd.DataFrame) -> None:
    output = results_dir / "tables"
    pivot = exact.pivot(
        index=["rotatable_bonds_strict", "ligands"],
        columns="threshold_angstrom",
        values="smallest_tested_sustained_budget",
    ).reset_index()
    pivot.columns = [
        "strict_rotatable_bonds",
        "ligands",
        "budget_0p50_angstrom",
        "budget_0p75_angstrom",
        "budget_1p00_angstrom",
    ]
    for column in pivot.columns[2:]:
        pivot[column] = pivot[column].map(
            lambda value: ">1000" if pd.isna(value) else str(int(value))
        )
    pivot.to_csv(output / "meeting_exact_stopping_budgets.csv", index=False)

    merged = pd.read_csv(output / "merged_budget_rules.csv", dtype={"rotatable_bond_range": str})
    middle = merged[merged["threshold_angstrom"].eq(0.75)].copy()
    middle.insert(
        3,
        "exact_bond_evidence",
        ["0: 10; 1: 10; 2: 10", "3: 150", "4: 800", "5-17: >1000"],
    )
    middle["percent_ligands_at_most_5_new_states"] = (
        100.0 * middle["fraction_ligands_at_most_5_new_states"]
    )
    middle.to_csv(output / "meeting_0p75_tier_derivation.csv", index=False)


def plot_method_schematic(output: Path) -> None:
    figure, axis = plt.subplots(figsize=(16, 5.5))
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.axis("off")
    axis.set_title(
        "How a conformer budget was selected",
        fontsize=22,
        weight="bold",
        pad=20,
    )

    boxes = [
        (
            0.03,
            "1. Generate K attempts\nfor every ligand",
            "K = 10, 20, …, 1,000",
            "#dbeafe",
        ),
        (
            0.28,
            "2. Identify geometric states",
            "New state = ≥ 0.75 Å from\nevery earlier representative",
            "#e0e7ff",
        ),
        (
            0.53,
            "3. Examine the next\n100 attempts",
            "Count how many genuinely\nnew states are added",
            "#fef3c7",
        ),
        (
            0.78,
            "4. Choose the stopping budget",
            "75th percentile ≤ 5 new states\nand stays ≤ 5 at larger K",
            "#dcfce7",
        ),
    ]
    width = 0.19
    height = 0.43
    for x, heading, detail, color in boxes:
        patch = FancyBboxPatch(
            (x, 0.38),
            width,
            height,
            boxstyle="round,pad=0.015,rounding_size=0.02",
            facecolor=color,
            edgecolor="#334155",
            linewidth=1.8,
        )
        axis.add_patch(patch)
        axis.text(
            x + width / 2,
            0.68,
            heading,
            ha="center",
            va="center",
            fontsize=14,
            weight="bold",
        )
        axis.text(
            x + width / 2,
            0.49,
            detail,
            ha="center",
            va="center",
            fontsize=11,
            color="#334155",
        )

    for start in (0.22, 0.47, 0.72):
        axis.add_patch(
            FancyArrowPatch(
                (start, 0.595),
                (start + 0.055, 0.595),
                arrowstyle="-|>",
                mutation_scale=22,
                linewidth=2,
                color="#475569",
            )
        )

    axis.text(
        0.5,
        0.18,
        "Run this calculation separately for each exact rotatable-bond count first.",
        ha="center",
        fontsize=15,
        weight="bold",
        color="#17365d",
    )
    axis.text(
        0.5,
        0.09,
        "Only then merge neighboring counts that show the same budget regime.",
        ha="center",
        fontsize=14,
        color="#334155",
    )
    figure.savefig(output, dpi=240, bbox_inches="tight")
    plt.close(figure)


def plot_exact_budget_heatmap(
    exact: pd.DataFrame, output: Path
) -> None:
    budgets = exact.pivot(
        index="rotatable_bonds_strict",
        columns="threshold_angstrom",
        values="smallest_tested_sustained_budget",
    ).sort_index()
    counts = (
        exact[["rotatable_bonds_strict", "ligands"]]
        .drop_duplicates()
        .set_index("rotatable_bonds_strict")["ligands"]
        .reindex(budgets.index)
    )
    values = budgets.to_numpy(dtype=float)
    log_values = np.log10(values)
    masked = np.ma.masked_invalid(log_values)

    colormap = plt.get_cmap("viridis_r").copy()
    colormap.set_bad("#d9d9d9")
    figure, axis = plt.subplots(figsize=(8.2, 9.4), constrained_layout=True)
    image = axis.imshow(masked, aspect="auto", cmap=colormap, vmin=1, vmax=3)

    axis.set_xticks(
        range(len(budgets.columns)),
        labels=[THRESHOLD_LABELS[float(value)] for value in budgets.columns],
        fontsize=12,
    )
    axis.set_yticks(
        range(len(budgets.index)),
        labels=[
            f"{rotors}  (n={int(counts.loc[rotors])})" for rotors in budgets.index
        ],
        fontsize=10,
    )
    axis.set_xlabel(
        "RMSD threshold used to define a new geometric state\n"
        "Gray = stopping criterion not reached by 1,000 attempts",
        fontsize=12,
        labelpad=12,
    )
    axis.set_ylabel("Exact strict rotatable bonds", fontsize=12)
    axis.set_title(
        "Exact stopping budgets before any bond-count merging\n"
        "Criterion: 75th percentile ≤ 5 new states in the next 100 attempts",
        fontsize=15,
        weight="bold",
        pad=15,
    )

    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            value = values[row, column]
            label = ">1,000" if np.isnan(value) else f"{int(value):,}"
            text_color = "#222222" if np.isnan(value) or value < 350 else "white"
            axis.text(
                column,
                row,
                label,
                ha="center",
                va="center",
                fontsize=10,
                weight="bold",
                color=text_color,
            )

    colorbar = figure.colorbar(image, ax=axis, fraction=0.055, pad=0.04)
    colorbar.set_ticks(np.log10([10, 20, 50, 100, 200, 500, 1000]))
    colorbar.set_ticklabels(["10", "20", "50", "100", "200", "500", "1,000"])
    colorbar.set_label("Smallest tested sustained budget", fontsize=11)
    figure.savefig(output, dpi=240, bbox_inches="tight")
    plt.close(figure)


def plot_middle_threshold_heatmap(
    summary: pd.DataFrame, exact: pd.DataFrame, output: Path
) -> None:
    threshold = 0.75
    frame = summary[summary["threshold_angstrom"].eq(threshold)]
    matrix = frame.pivot(
        index="rotatable_bonds_strict",
        columns="budget_attempts",
        values="new_states_next_100_p75",
    ).sort_index()
    counts = (
        frame[["rotatable_bonds_strict", "ligands"]]
        .drop_duplicates()
        .set_index("rotatable_bonds_strict")["ligands"]
        .reindex(matrix.index)
    )

    colormap = plt.get_cmap("RdYlGn_r").copy()
    normalization = mcolors.TwoSlopeNorm(vmin=0, vcenter=5, vmax=60)
    figure, axis = plt.subplots(figsize=(16, 8.8), constrained_layout=True)
    image = axis.imshow(
        matrix.to_numpy(),
        aspect="auto",
        origin="lower",
        cmap=colormap,
        norm=normalization,
    )
    axis.set_xticks(
        range(len(matrix.columns)),
        labels=[str(value) for value in matrix.columns],
        rotation=90,
        fontsize=8,
    )
    axis.set_yticks(
        range(len(matrix.index)),
        labels=[
            f"{rotors} (n={int(counts.loc[rotors])})" for rotors in matrix.index
        ],
        fontsize=9,
    )
    axis.set_xlabel("Attempts generated before examining the next 100", fontsize=12)
    axis.set_ylabel("Exact strict rotatable-bond count", fontsize=12)
    axis.set_title(
        "How the 0.75 Å budgets were selected\n"
        "75th-percentile new geometric states found in the next 100 attempts\n"
        "○ first sustained pass;  × not reached by 1,000",
        fontsize=16,
        weight="bold",
        pad=16,
    )

    exact_middle = exact[exact["threshold_angstrom"].eq(threshold)].set_index(
        "rotatable_bonds_strict"
    )
    budget_positions = {int(value): index for index, value in enumerate(matrix.columns)}
    row_positions = {int(value): index for index, value in enumerate(matrix.index)}
    for rotors, row in exact_middle.iterrows():
        budget = row["smallest_tested_sustained_budget"]
        y = row_positions[int(rotors)]
        if pd.isna(budget):
            axis.scatter(
                budget_positions[1000],
                y,
                marker="X",
                s=95,
                facecolor="white",
                edgecolor="black",
                linewidth=1.2,
                zorder=3,
            )
        else:
            axis.scatter(
                budget_positions[int(budget)],
                y,
                marker="o",
                s=85,
                facecolor="white",
                edgecolor="black",
                linewidth=1.2,
                zorder=3,
            )

    colorbar = figure.colorbar(image, ax=axis, fraction=0.025, pad=0.025)
    colorbar.set_label("75th percentile: new states in next 100", fontsize=11)
    colorbar.ax.axhline(5, color="black", linewidth=2)
    figure.savefig(output, dpi=240, bbox_inches="tight")
    plt.close(figure)


def plot_middle_tier_table(merged: pd.DataFrame, output: Path) -> None:
    middle = merged[merged["threshold_angstrom"].eq(0.75)].copy()
    evidence = ["0: 10; 1: 10; 2: 10", "3: 150", "4: 800", "5–17: >1,000"]
    status = ["criterion met", "criterion met", "criterion met", "cap; not saturated"]
    rows: list[list[str]] = []
    for source, exact_text, interpretation in zip(
        middle.itertuples(index=False), evidence, status
    ):
        rows.append(
            [
                source.rotatable_bond_range.replace("-", "–"),
                f"{source.ligands:,}",
                exact_text,
                f"{source.budget_attempts:,}",
                f"{source.median_new_states_next_100:g}",
                f"{source.p75_new_states_next_100:g}",
                f"{source.ligands_at_most_5_new_states}/{source.ligands}",
                interpretation,
            ]
        )

    columns = [
        "Rotatable\nbonds",
        "Ligands",
        "Exact-count evidence",
        "Tier\nbudget",
        "Median\nnew states",
        "75th pct.\nnew states",
        "Ligands\n≤ 5",
        "Interpretation",
    ]
    figure, axis = plt.subplots(figsize=(17, 4.8))
    axis.axis("off")
    table = axis.table(
        cellText=rows,
        colLabels=columns,
        cellLoc="center",
        colLoc="center",
        loc="center",
        colWidths=[0.09, 0.075, 0.22, 0.08, 0.1, 0.1, 0.1, 0.17],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 2.4)
    for column in range(len(columns)):
        header = table[(0, column)]
        header.set_facecolor("#17365d")
        header.set_text_props(color="white", weight="bold")
    for row in range(1, len(rows) + 1):
        background = "#fce8e6" if row == len(rows) else ("#eaf2f8" if row % 2 else "white")
        for column in range(len(columns)):
            cell = table[(row, column)]
            cell.set_facecolor(background)
            cell.set_edgecolor("#b7c9dd")
        if row == len(rows):
            table[(row, len(columns) - 1)].set_text_props(color="#a61b1b", weight="bold")
    axis.set_title(
        "0.75 Å production tiers derived from exact rotatable-bond counts",
        fontsize=18,
        weight="bold",
        pad=18,
    )
    figure.text(
        0.5,
        0.04,
        "New-state statistics refer to the next 100 attempts after the tier budget.",
        ha="center",
        fontsize=11,
        color="#444444",
    )
    figure.savefig(output, dpi=240, bbox_inches="tight")
    plt.close(figure)


def plot_workload_comparison(output: Path) -> None:
    labels = ["1,000 for every ligand", "0.50 Å rule", "0.75 Å rule", "1.00 Å rule"]
    attempts = np.asarray([1_044_000, 724_785, 521_830, 339_760])
    colors = ["#6b7280", "#b45309", "#2563eb", "#047857"]
    baseline = attempts[0]

    figure, axis = plt.subplots(figsize=(11.5, 5.8), constrained_layout=True)
    positions = np.arange(len(labels))
    bars = axis.barh(positions, attempts, color=colors, height=0.62)
    axis.set_yticks(positions, labels=labels, fontsize=11)
    axis.invert_yaxis()
    axis.set_xlabel(
        "Total generation attempts for the 1,044-ligand CASF cohort\n"
        "Groups that did not meet the criterion remain at the 1,000-attempt cap"
    )
    axis.set_title(
        "Generation cost of the three threshold-dependent rules",
        fontsize=16,
        weight="bold",
        pad=14,
    )
    axis.set_xlim(0, 1_200_000)
    axis.xaxis.set_major_formatter(lambda value, _: f"{int(value):,}")
    axis.grid(axis="x", alpha=0.25)
    axis.set_axisbelow(True)

    for index, (bar, value) in enumerate(zip(bars, attempts)):
        reduction = 100.0 * (baseline - value) / baseline
        label = f"{value:,}" if index == 0 else f"{value:,}  (−{reduction:.2f}%)"
        axis.text(
            value + 18_000,
            bar.get_y() + bar.get_height() / 2,
            label,
            va="center",
            fontsize=11,
            weight="bold",
        )
    figure.savefig(output, dpi=240, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    args = parse_args()
    tables = args.results_dir / "tables"
    figures = args.results_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    summary = pd.read_csv(tables / "novelty_by_rotatable_bond.csv")
    rules = pd.read_csv(tables / "budget_rules_by_rotatable_bond.csv")
    merged = pd.read_csv(tables / "merged_budget_rules.csv", dtype={"rotatable_bond_range": str})
    exact = primary_exact_rules(rules)

    write_meeting_tables(args.results_dir, exact)
    plot_method_schematic(figures / "meeting_00_budget_method.png")
    plot_exact_budget_heatmap(exact, figures / "meeting_01_exact_stopping_budgets.png")
    plot_middle_threshold_heatmap(
        summary, exact, figures / "meeting_02_0p75_budget_derivation.png"
    )
    plot_middle_tier_table(merged, figures / "meeting_03_0p75_tier_table.png")
    plot_workload_comparison(figures / "meeting_04_workload_comparison.png")
    print(f"Wrote meeting figures and tables under {args.results_dir}")


if __name__ == "__main__":
    main()
