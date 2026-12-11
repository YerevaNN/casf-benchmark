#!/usr/bin/env python3
"""Test sensitivity of CASF saturation budgets to window and novelty cutoff."""

from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors

from analyze_casf_geometric_saturation import (
    DEFAULT_LOQI_ROOT,
    DEFAULT_MANIFEST,
    DEFAULT_QWEN_ROOT,
    attempted_slots,
    load_sdf,
    mixture_stream,
    online_novelty,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = (
    REPO_ROOT / "data/results/casf_geometric_saturation_parameter_sensitivity_v1"
)


@dataclass(frozen=True)
class Task:
    ligand_id: str
    rotatable_bonds: int
    qwen_path: str
    loqi_path: str
    budgets: tuple[int, ...]
    windows: tuple[int, ...]
    threshold: float
    seed: int


def analyze_task(task: Task) -> list[dict[str, object]]:
    qwen_molecules = load_sdf(Path(task.qwen_path))
    loqi_molecules = load_sdf(Path(task.loqi_path))
    qwen_slots = attempted_slots(
        qwen_molecules, ligand_id=task.ligand_id, source="qwen", seed=task.seed
    )
    loqi_slots = attempted_slots(
        loqi_molecules, ligand_id=task.ligand_id, source="loqi", seed=task.seed
    )
    required = max(task.budgets) + max(task.windows)
    stream_length = 4 * math.ceil(required / 4)
    stream, _ = mixture_stream(
        qwen_slots,
        loqi_slots,
        length=stream_length,
        ligand_id=task.ligand_id,
        seed=task.seed,
    )
    valid, novel = online_novelty(stream, task.threshold)

    rows: list[dict[str, object]] = []
    for window in task.windows:
        for budget in task.budgets:
            stop = budget + window
            next_valid = int(valid[budget:stop].sum())
            next_states = int(novel[budget:stop].sum())
            rows.append(
                {
                    "ligand_id": task.ligand_id,
                    "rotatable_bonds_strict": task.rotatable_bonds,
                    "threshold_angstrom": task.threshold,
                    "budget_attempts": budget,
                    "lookahead_attempts": window,
                    "lookahead_valid_conformers": next_valid,
                    "new_states_in_lookahead": next_states,
                    "new_states_per_100_attempts": 100.0 * next_states / window,
                    "new_states_per_100_valid": (
                        100.0 * next_states / next_valid if next_valid else math.nan
                    ),
                }
            )
    return rows


def summarize(per_ligand: pd.DataFrame) -> pd.DataFrame:
    keys = [
        "threshold_angstrom",
        "lookahead_attempts",
        "rotatable_bonds_strict",
        "budget_attempts",
    ]
    rows: list[dict[str, object]] = []
    for key, frame in per_ligand.groupby(keys, sort=True):
        threshold, window, rotors, budget = key
        rate = frame["new_states_per_100_attempts"]
        rows.append(
            {
                "threshold_angstrom": threshold,
                "lookahead_attempts": window,
                "rotatable_bonds_strict": rotors,
                "budget_attempts": budget,
                "ligands": len(frame),
                "new_states_rate_mean": rate.mean(),
                "new_states_rate_median": rate.median(),
                "new_states_rate_p75": rate.quantile(0.75),
            }
        )
    return pd.DataFrame(rows)


def sustained_rules(summary: pd.DataFrame, cutoffs: tuple[float, ...]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (threshold, window, rotors), frame in summary.groupby(
        ["threshold_angstrom", "lookahead_attempts", "rotatable_bonds_strict"],
        sort=True,
    ):
        frame = frame.sort_values("budget_attempts", kind="stable")
        budgets = frame["budget_attempts"].to_numpy(dtype=int)
        values = frame["new_states_rate_p75"].to_numpy(dtype=float)
        for cutoff in cutoffs:
            qualifying = [
                int(budgets[index])
                for index in range(len(budgets))
                if np.all(values[index:] <= cutoff)
            ]
            rows.append(
                {
                    "threshold_angstrom": threshold,
                    "lookahead_attempts": int(window),
                    "rotatable_bonds_strict": int(rotors),
                    "ligands": int(frame["ligands"].iloc[0]),
                    "maximum_new_states_per_100_attempts": cutoff,
                    "smallest_tested_sustained_budget": (
                        min(qualifying) if qualifying else pd.NA
                    ),
                }
            )
    return pd.DataFrame(rows)


def plot_rule_heatmap(rules: pd.DataFrame, output: Path) -> None:
    rules = rules.copy()
    rules["setting"] = rules.apply(
        lambda row: (
            f"{int(row.lookahead_attempts)} attempts\n"
            f"{row.maximum_new_states_per_100_attempts:g}% cutoff"
        ),
        axis=1,
    )
    settings = [
        f"{window} attempts\n{cutoff:g}% cutoff"
        for window in sorted(rules["lookahead_attempts"].unique())
        for cutoff in sorted(rules["maximum_new_states_per_100_attempts"].unique())
    ]
    matrix = rules.pivot(
        index="rotatable_bonds_strict",
        columns="setting",
        values="smallest_tested_sustained_budget",
    ).reindex(columns=settings)
    counts = (
        rules[["rotatable_bonds_strict", "ligands"]]
        .drop_duplicates()
        .set_index("rotatable_bonds_strict")["ligands"]
        .reindex(matrix.index)
    )
    values = matrix.astype("Float64").to_numpy(dtype=float, na_value=np.nan)
    masked = np.ma.masked_invalid(np.log10(values))
    colormap = plt.get_cmap("viridis_r").copy()
    colormap.set_bad("#d9d9d9")

    figure, axis = plt.subplots(figsize=(16, 9), constrained_layout=True)
    image = axis.imshow(masked, aspect="auto", cmap=colormap, vmin=1, vmax=3)
    axis.set_xticks(range(len(settings)), labels=settings, fontsize=9)
    axis.set_yticks(
        range(len(matrix.index)),
        labels=[f"{value} (n={int(counts.loc[value])})" for value in matrix.index],
        fontsize=9,
    )
    axis.set_xlabel("Look-ahead window and allowable novelty rate", fontsize=12)
    axis.set_ylabel("Exact strict rotatable bonds", fontsize=12)
    axis.set_title(
        "Sensitivity of the 0.75 Å stopping budget to the two heuristic parameters\n"
        "75th-percentile novelty rate; gray = not reached by 1,000",
        fontsize=16,
        weight="bold",
        pad=14,
    )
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
    colorbar = figure.colorbar(image, ax=axis, fraction=0.025, pad=0.025)
    colorbar.set_ticks(np.log10([10, 20, 50, 100, 200, 500, 1000]))
    colorbar.set_ticklabels(["10", "20", "50", "100", "200", "500", "1,000"])
    colorbar.set_label("Smallest tested sustained budget")
    figure.savefig(output, dpi=240, bbox_inches="tight")
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--qwen-root", type=Path, default=DEFAULT_QWEN_ROOT)
    parser.add_argument("--loqi-root", type=Path, default=DEFAULT_LOQI_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--threshold", type=float, default=0.75)
    parser.add_argument("--windows", type=int, nargs="+", default=[50, 100, 200])
    parser.add_argument("--cutoffs", type=float, nargs="+", default=[2.5, 5.0, 10.0])
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20261125)
    parser.add_argument(
        "--budgets",
        type=int,
        nargs="+",
        default=[
            10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 125, 150, 175, 200,
            250, 300, 350, 400, 450, 500, 600, 700, 800, 900, 1000,
        ],
    )
    parser.add_argument("--limit", type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    budgets = tuple(sorted(set(args.budgets)))
    windows = tuple(sorted(set(args.windows)))
    cutoffs = tuple(sorted(set(args.cutoffs)))
    required = max(budgets) + max(windows)
    stream_length = 4 * math.ceil(required / 4)
    if 3 * stream_length // 4 > 1000 or stream_length // 4 > 1000:
        raise ValueError("Requested analysis exceeds the available source slots")

    manifest = pd.read_csv(args.manifest)
    selected = manifest[manifest["selected"].astype(bool)].copy()
    selected = selected.sort_values("ligand_id", kind="stable")
    if args.limit is not None:
        selected = selected.head(args.limit)

    tasks: list[Task] = []
    for row in selected.itertuples(index=False):
        molecule = Chem.MolFromSmiles(str(row.casf_heavy_isomeric_smiles))
        if molecule is None:
            raise ValueError(f"Could not parse canonical SMILES for {row.ligand_id}")
        tasks.append(
            Task(
                ligand_id=str(row.ligand_id),
                rotatable_bonds=int(
                    rdMolDescriptors.CalcNumRotatableBonds(molecule, strict=True)
                ),
                qwen_path=str(args.qwen_root / f"{row.ligand_id}.sdf"),
                loqi_path=str(args.loqi_root / f"{row.ligand_id}.sdf"),
                budgets=budgets,
                windows=windows,
                threshold=args.threshold,
                seed=args.seed,
            )
        )

    tables = args.output_dir / "tables"
    figures = args.output_dir / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    started = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(analyze_task, task): task.ligand_id for task in tasks}
        for completed, future in enumerate(as_completed(futures), start=1):
            ligand_id = futures[future]
            try:
                rows.extend(future.result())
            except Exception as error:
                raise RuntimeError(f"Analysis failed for {ligand_id}") from error
            if completed == 1 or completed % 25 == 0 or completed == len(tasks):
                print(
                    f"Completed {completed}/{len(tasks)} ligands "
                    f"in {time.monotonic() - started:.1f} s",
                    flush=True,
                )

    per_ligand = pd.DataFrame(rows).sort_values(
        [
            "lookahead_attempts",
            "rotatable_bonds_strict",
            "ligand_id",
            "budget_attempts",
        ],
        kind="stable",
    )
    summary = summarize(per_ligand)
    rules = sustained_rules(summary, cutoffs)
    per_ligand.to_csv(tables / "per_ligand_parameter_sensitivity.csv", index=False)
    summary.to_csv(tables / "parameter_sensitivity_summary.csv", index=False)
    rules.to_csv(tables / "parameter_sensitivity_rules.csv", index=False)
    plot_rule_heatmap(rules, figures / "parameter_sensitivity_heatmap.png")
    metadata = {
        "analysis": "casf-geometric-saturation-parameter-sensitivity-v1",
        "selected_ligands": len(tasks),
        "threshold_angstrom": args.threshold,
        "lookahead_windows": windows,
        "maximum_new_states_per_100_attempts": cutoffs,
        "budgets": budgets,
        "seed": args.seed,
        "workers": args.workers,
        "rdkit_version": rdBase.rdkitVersion,
        "elapsed_seconds": time.monotonic() - started,
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote results to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
