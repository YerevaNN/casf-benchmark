#!/usr/bin/env python3
"""Compare geometric saturation for Qwen, LoQI, and a 90:10 mixture."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import ScalarFormatter
from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors

from analyze_casf_geometric_saturation import (
    DEFAULT_LOQI_ROOT,
    DEFAULT_MANIFEST,
    DEFAULT_QWEN_ROOT,
    attempted_slots,
    load_sdf,
    online_novelty,
    stable_seed,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = REPO_ROOT / "data/results/casf_geometric_saturation_source_policies_v1"
DEFAULT_BUDGETS = (
    10,
    20,
    30,
    40,
    50,
    60,
    70,
    80,
    90,
    100,
    125,
    150,
    175,
    200,
    250,
    300,
    350,
    400,
    450,
    500,
    600,
    700,
    800,
    900,
    1000,
)


@dataclass(frozen=True)
class Policy:
    key: str
    label: str
    qwen_per_block: int
    loqi_per_block: int

    @property
    def block_size(self) -> int:
        return self.qwen_per_block + self.loqi_per_block


POLICIES = (
    Policy("qwen_only", "Qwen only", 1, 0),
    Policy("loqi_only", "LoQI only", 0, 1),
    Policy("qwen90_loqi10", "90% Qwen + 10% LoQI", 9, 1),
)


@dataclass(frozen=True)
class Task:
    ligand_id: str
    rotatable_bonds: int
    heavy_atoms: int
    qwen_path: str
    loqi_path: str
    budgets: tuple[int, ...]
    threshold: float
    next_batch: int
    seed: int


def policy_capacity(policy: Policy, source_slots: int = 1000) -> int:
    if policy.qwen_per_block == 0:
        return source_slots
    if policy.loqi_per_block == 0:
        return source_slots
    complete_blocks = min(
        source_slots // policy.qwen_per_block,
        source_slots // policy.loqi_per_block,
    )
    return complete_blocks * policy.block_size


def build_policy_stream(
    policy: Policy,
    qwen: Sequence[Chem.Mol | None],
    loqi: Sequence[Chem.Mol | None],
    *,
    length: int,
    ligand_id: str,
    seed: int,
) -> tuple[list[Chem.Mol | None], list[str]]:
    """Build an exact block-ratio stream for one source policy."""
    if length > policy_capacity(policy, min(len(qwen), len(loqi))):
        raise ValueError(f"{policy.key} cannot supply {length} attempted slots")
    if policy.key == "qwen_only":
        return list(qwen[:length]), ["qwen"] * length
    if policy.key == "loqi_only":
        return list(loqi[:length]), ["loqi"] * length
    if length % policy.block_size:
        raise ValueError(
            f"{policy.key} stream length must be divisible by {policy.block_size}"
        )

    stream: list[Chem.Mol | None] = []
    sources: list[str] = []
    rng = random.Random(stable_seed(seed, ligand_id, policy.key, "source-interleave"))
    for block in range(length // policy.block_size):
        qwen_start = block * policy.qwen_per_block
        loqi_start = block * policy.loqi_per_block
        items = [
            (qwen[qwen_start + offset], "qwen")
            for offset in range(policy.qwen_per_block)
        ]
        items.extend(
            (loqi[loqi_start + offset], "loqi")
            for offset in range(policy.loqi_per_block)
        )
        rng.shuffle(items)
        for molecule, source in items:
            stream.append(molecule)
            sources.append(source)
    return stream, sources


def analyze_task(task: Task) -> list[dict[str, object]]:
    qwen_molecules = load_sdf(Path(task.qwen_path))
    loqi_molecules = load_sdf(Path(task.loqi_path))
    qwen_slots = attempted_slots(
        qwen_molecules, ligand_id=task.ligand_id, source="qwen", seed=task.seed
    )
    loqi_slots = attempted_slots(
        loqi_molecules, ligand_id=task.ligand_id, source="loqi", seed=task.seed
    )

    rows: list[dict[str, object]] = []
    for policy in POLICIES:
        capacity = policy_capacity(policy)
        budgets = tuple(
            budget
            for budget in task.budgets
            if budget + task.next_batch <= capacity
        )
        required = max(budgets) + task.next_batch
        if required % policy.block_size:
            required = policy.block_size * math.ceil(required / policy.block_size)
        stream, sources = build_policy_stream(
            policy,
            qwen_slots,
            loqi_slots,
            length=required,
            ligand_id=task.ligand_id,
            seed=task.seed,
        )
        source_array = np.asarray(sources)
        valid, novel = online_novelty(stream, task.threshold)
        cumulative_valid = np.cumsum(valid)
        cumulative_novel = np.cumsum(novel)
        for budget in budgets:
            stop = budget + task.next_batch
            next_valid = int(valid[budget:stop].sum())
            next_states = int(novel[budget:stop].sum())
            rows.append(
                {
                    "ligand_id": task.ligand_id,
                    "rotatable_bonds_strict": task.rotatable_bonds,
                    "heavy_atoms": task.heavy_atoms,
                    "policy": policy.key,
                    "policy_label": policy.label,
                    "threshold_angstrom": task.threshold,
                    "budget_attempts": budget,
                    "qwen_attempts": int(
                        np.count_nonzero(source_array[:budget] == "qwen")
                    ),
                    "loqi_attempts": int(
                        np.count_nonzero(source_array[:budget] == "loqi")
                    ),
                    "selected_valid_conformers": int(cumulative_valid[budget - 1]),
                    "selected_geometric_states": int(cumulative_novel[budget - 1]),
                    "next_batch_attempts": task.next_batch,
                    "next_batch_valid_conformers": next_valid,
                    "new_states_in_next_batch": next_states,
                    "new_states_per_100_attempts": (
                        100.0 * next_states / task.next_batch
                    ),
                    "qwen_pool_pb_passing": len(qwen_molecules),
                    "loqi_pool_pb_passing": len(loqi_molecules),
                    "maximum_tested_budget": max(budgets),
                }
            )
    return rows


def summarize(per_ligand: pd.DataFrame, novelty_cutoff: float) -> pd.DataFrame:
    keys = ["policy", "policy_label", "rotatable_bonds_strict", "budget_attempts"]
    rows: list[dict[str, object]] = []
    for key, frame in per_ligand.groupby(keys, sort=True):
        policy, label, rotors, budget = key
        values = frame["new_states_per_100_attempts"]
        rows.append(
            {
                "policy": policy,
                "policy_label": label,
                "rotatable_bonds_strict": int(rotors),
                "budget_attempts": int(budget),
                "ligands": int(frame["ligand_id"].nunique()),
                "new_states_mean": values.mean(),
                "new_states_median": values.median(),
                "new_states_p75": values.quantile(0.75),
                "fraction_ligands_at_most_cutoff": (values <= novelty_cutoff).mean(),
                "maximum_tested_budget": int(frame["maximum_tested_budget"].iloc[0]),
            }
        )
    return pd.DataFrame(rows)


def coverage_rules(
    summary: pd.DataFrame, coverage_targets: tuple[float, ...]
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (policy, label, rotors), frame in summary.groupby(
        ["policy", "policy_label", "rotatable_bonds_strict"], sort=True
    ):
        frame = frame.sort_values("budget_attempts", kind="stable")
        budgets = frame["budget_attempts"].to_numpy(dtype=int)
        fractions = frame["fraction_ligands_at_most_cutoff"].to_numpy(dtype=float)
        for target in coverage_targets:
            qualifying = [
                int(budgets[index])
                for index in range(len(budgets))
                if np.all(fractions[index:] >= target)
            ]
            rows.append(
                {
                    "policy": policy,
                    "policy_label": label,
                    "rotatable_bonds_strict": int(rotors),
                    "ligands": int(frame["ligands"].iloc[0]),
                    "coverage_target": target,
                    "smallest_tested_sustained_budget": (
                        min(qualifying) if qualifying else pd.NA
                    ),
                    "maximum_tested_budget": int(
                        frame["maximum_tested_budget"].iloc[0]
                    ),
                }
            )
    return pd.DataFrame(rows)


def workload_summary(
    rules: pd.DataFrame, *, production_cap: int
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (policy, label, target), frame in rules.groupby(
        ["policy", "policy_label", "coverage_target"], sort=True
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
                "policy": policy,
                "policy_label": label,
                "coverage_target": target,
                "production_cap_for_unresolved_groups": production_cap,
                "total_generation_attempts": attempts,
                "reduction_vs_cap_for_every_ligand": 1.0 - attempts / baseline,
            }
        )
    return pd.DataFrame(rows)


def state_yield_summary(
    per_ligand: pd.DataFrame, *, common_budget: int, novelty_cutoff: float
) -> pd.DataFrame:
    """Summarize how many geometric states each policy retained at one budget."""
    selected = per_ligand[per_ligand["budget_attempts"].eq(common_budget)]
    rows: list[dict[str, object]] = []
    for (policy, label, rotors), frame in selected.groupby(
        ["policy", "policy_label", "rotatable_bonds_strict"], sort=True
    ):
        states = frame["selected_geometric_states"]
        rows.append(
            {
                "policy": policy,
                "policy_label": label,
                "budget_attempts": common_budget,
                "rotatable_bonds_strict": int(rotors),
                "ligands": int(frame["ligand_id"].nunique()),
                "geometric_states_mean": states.mean(),
                "geometric_states_median": states.median(),
                "geometric_states_p75": states.quantile(0.75),
                "valid_conformers_mean": frame[
                    "selected_valid_conformers"
                ].mean(),
                "new_states_in_next_100_mean": frame[
                    "new_states_per_100_attempts"
                ].mean(),
                "fraction_ligands_at_most_cutoff": (
                    frame["new_states_per_100_attempts"] <= novelty_cutoff
                ).mean(),
            }
        )
    return pd.DataFrame(rows)


def state_retention_summary(
    per_ligand: pd.DataFrame, *, common_budget: int
) -> pd.DataFrame:
    """Compare the mixed and LoQI state counts with Qwen for the same ligands."""
    selected = per_ligand[per_ligand["budget_attempts"].eq(common_budget)]
    wide = selected.pivot(
        index=["ligand_id", "rotatable_bonds_strict"],
        columns="policy",
        values="selected_geometric_states",
    ).reset_index()
    qwen_states = wide["qwen_only"].replace(0, np.nan)
    wide["mix_over_qwen"] = wide["qwen90_loqi10"] / qwen_states
    wide["loqi_over_qwen"] = wide["loqi_only"] / qwen_states

    rows: list[dict[str, object]] = []
    groups: list[tuple[str, object, pd.DataFrame]] = [
        ("all", pd.NA, wide)
    ]
    groups.extend(
        ("exact_rotatable_bonds", int(rotors), frame)
        for rotors, frame in wide.groupby("rotatable_bonds_strict", sort=True)
    )
    for scope, rotors, frame in groups:
        mix_ratio = frame["mix_over_qwen"].dropna()
        loqi_ratio = frame["loqi_over_qwen"].dropna()
        rows.append(
            {
                "scope": scope,
                "rotatable_bonds_strict": rotors,
                "budget_attempts": common_budget,
                "ligands": int(frame["ligand_id"].nunique()),
                "mix_over_qwen_mean": mix_ratio.mean(),
                "mix_over_qwen_p25": mix_ratio.quantile(0.25),
                "mix_over_qwen_median": mix_ratio.median(),
                "mix_over_qwen_p75": mix_ratio.quantile(0.75),
                "loqi_over_qwen_mean": loqi_ratio.mean(),
                "loqi_over_qwen_median": loqi_ratio.median(),
                "mix_more_states_than_qwen": int(
                    (frame["qwen90_loqi10"] > frame["qwen_only"]).sum()
                ),
                "mix_same_states_as_qwen": int(
                    (frame["qwen90_loqi10"] == frame["qwen_only"]).sum()
                ),
                "mix_fewer_states_than_qwen": int(
                    (frame["qwen90_loqi10"] < frame["qwen_only"]).sum()
                ),
            }
        )
    return pd.DataFrame(rows)


def plot_central_rules(rules: pd.DataFrame, output: Path) -> None:
    central = rules[rules["coverage_target"].eq(0.75)].copy()
    policy_order = [policy.key for policy in POLICIES]
    labels = [policy.label for policy in POLICIES]
    matrix = central.pivot(
        index="rotatable_bonds_strict",
        columns="policy",
        values="smallest_tested_sustained_budget",
    ).reindex(columns=policy_order)
    counts = (
        central[["rotatable_bonds_strict", "ligands"]]
        .drop_duplicates()
        .set_index("rotatable_bonds_strict")["ligands"]
        .reindex(matrix.index)
    )
    maximums = central.groupby("policy")["maximum_tested_budget"].first().to_dict()
    values = matrix.astype("Float64").to_numpy(dtype=float, na_value=np.nan)
    masked = np.ma.masked_invalid(np.log10(values))
    colormap = plt.get_cmap("viridis_r").copy()
    colormap.set_bad("#d9d9d9")
    figure, axis = plt.subplots(figsize=(10, 9), constrained_layout=True)
    image = axis.imshow(masked, aspect="auto", cmap=colormap, vmin=1, vmax=3)
    axis.set_xticks(range(len(labels)), labels=labels)
    axis.set_yticks(
        range(len(matrix.index)),
        labels=[f"{rb} (n={int(counts.loc[rb])})" for rb in matrix.index],
    )
    axis.set_xlabel("Generation policy")
    axis.set_ylabel("Exact strict rotatable bonds")
    axis.set_title(
        "0.75 Å source-policy stopping budgets\n"
        "At least 75% of ligands add ≤5 states in the next 100 attempts",
        fontsize=15,
        weight="bold",
    )
    for row in range(values.shape[0]):
        for column, policy in enumerate(policy_order):
            value = values[row, column]
            label = (
                f">{maximums[policy]:,}" if np.isnan(value) else f"{int(value):,}"
            )
            color = "#222222" if np.isnan(value) or value < 350 else "white"
            axis.text(
                column,
                row,
                label,
                ha="center",
                va="center",
                fontsize=9,
                weight="bold",
                color=color,
            )
    colorbar = figure.colorbar(image, ax=axis, fraction=0.04, pad=0.04)
    colorbar.set_ticks(np.log10([10, 20, 50, 100, 200, 500, 1000]))
    colorbar.set_ticklabels(["10", "20", "50", "100", "200", "500", "1,000"])
    colorbar.set_label("Smallest tested sustained budget")
    figure.savefig(output, dpi=240, bbox_inches="tight")
    plt.close(figure)


def plot_passing_curves(summary: pd.DataFrame, output: Path) -> None:
    selected_bonds = [0, 1, 2, 3, 4, 5]
    colors = {
        "qwen_only": "#0072B2",
        "loqi_only": "#D55E00",
        "qwen90_loqi10": "#009E73",
    }
    figure, axes = plt.subplots(2, 3, figsize=(15, 9), sharex=True, sharey=True)
    for axis, rotors in zip(axes.flat, selected_bonds):
        frame = summary[summary["rotatable_bonds_strict"].eq(rotors)]
        if frame.empty:
            axis.set_title(f"{rotors} rotatable bonds (n=0)", weight="bold")
            axis.set_visible(False)
            continue
        for policy in POLICIES:
            policy_frame = frame[frame["policy"].eq(policy.key)].sort_values(
                "budget_attempts"
            )
            axis.plot(
                policy_frame["budget_attempts"],
                100 * policy_frame["fraction_ligands_at_most_cutoff"],
                marker="o",
                markersize=3,
                linewidth=2,
                label=policy.label,
                color=colors[policy.key],
            )
        axis.axhline(75, color="#555555", linestyle="--", linewidth=1.2)
        ligands = int(frame["ligands"].iloc[0])
        axis.set_title(f"{rotors} rotatable bonds (n={ligands})", weight="bold")
        axis.grid(alpha=0.2)
    for axis in axes[-1]:
        axis.set_xlabel("Generation budget")
    for axis in axes[:, 0]:
        axis.set_ylabel("Ligands with ≤5 new states (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper center", ncol=3)
    figure.suptitle(
        "Fraction of ligands passing the marginal-novelty rule",
        fontsize=17,
        weight="bold",
    )
    figure.savefig(output, dpi=240, bbox_inches="tight")
    plt.close(figure)


def plot_state_yield(state_yield: pd.DataFrame, output: Path) -> None:
    """Plot retained geometric states at the largest shared source budget."""
    colors = {
        "qwen_only": "#0072B2",
        "loqi_only": "#D55E00",
        "qwen90_loqi10": "#009E73",
    }
    common_budget = int(state_yield["budget_attempts"].iloc[0])
    figure, axis = plt.subplots(figsize=(9, 5.5), constrained_layout=True)
    for policy in POLICIES:
        frame = state_yield[
            state_yield["policy"].eq(policy.key)
            & state_yield["rotatable_bonds_strict"].le(9)
        ].sort_values("rotatable_bonds_strict")
        axis.plot(
            frame["rotatable_bonds_strict"],
            frame["geometric_states_median"],
            marker="o",
            linewidth=2.4,
            label=policy.label,
            color=colors[policy.key],
        )
    axis.set_yscale("log")
    axis.set_xticks(range(10))
    axis.set_yticks([1, 2, 5, 10, 20, 50, 100, 200, 500])
    axis.get_yaxis().set_major_formatter(ScalarFormatter())
    axis.set_xlabel("Exact strict rotatable bonds")
    axis.set_ylabel("Median accepted geometric states")
    axis.set_title(
        f"Geometric-state yield after {common_budget} generation attempts",
        fontsize=15,
        weight="bold",
    )
    axis.grid(alpha=0.2, which="both")
    axis.legend()
    figure.savefig(output, dpi=240, bbox_inches="tight")
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--qwen-root", type=Path, default=DEFAULT_QWEN_ROOT)
    parser.add_argument("--loqi-root", type=Path, default=DEFAULT_LOQI_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--threshold", type=float, default=0.75)
    parser.add_argument("--next-batch", type=int, default=100)
    parser.add_argument("--novelty-cutoff", type=float, default=5.0)
    parser.add_argument(
        "--coverage-targets",
        type=float,
        nargs="+",
        default=[0.50, 0.75, 0.80, 0.90, 0.95],
    )
    parser.add_argument("--budgets", type=int, nargs="+", default=DEFAULT_BUDGETS)
    parser.add_argument("--production-cap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261125)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--limit", type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    budgets = tuple(sorted(set(args.budgets)))
    targets = tuple(sorted(set(args.coverage_targets)))
    if any(target <= 0 or target > 1 for target in targets):
        raise ValueError("Coverage targets must be in (0, 1]")
    if 0.75 not in targets:
        raise ValueError("The central 75% coverage target must be included")
    for policy in POLICIES:
        if not any(
            budget + args.next_batch <= policy_capacity(policy) for budget in budgets
        ):
            raise ValueError(f"No tested budget is available for {policy.key}")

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
                heavy_atoms=int(molecule.GetNumHeavyAtoms()),
                qwen_path=str(args.qwen_root / f"{row.ligand_id}.sdf"),
                loqi_path=str(args.loqi_root / f"{row.ligand_id}.sdf"),
                budgets=budgets,
                threshold=args.threshold,
                next_batch=args.next_batch,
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
        ["policy", "rotatable_bonds_strict", "ligand_id", "budget_attempts"],
        kind="stable",
    )
    summary = summarize(per_ligand, args.novelty_cutoff)
    rules = coverage_rules(summary, targets)
    workload = workload_summary(rules, production_cap=args.production_cap)
    common_budget = int(
        per_ligand.groupby("policy")["maximum_tested_budget"].first().min()
    )
    state_yield = state_yield_summary(
        per_ligand,
        common_budget=common_budget,
        novelty_cutoff=args.novelty_cutoff,
    )
    state_retention = state_retention_summary(
        per_ligand, common_budget=common_budget
    )
    per_ligand.to_csv(tables / "per_ligand_source_policy.csv", index=False)
    summary.to_csv(tables / "source_policy_summary.csv", index=False)
    rules.to_csv(tables / "source_policy_coverage_rules.csv", index=False)
    workload.to_csv(tables / "source_policy_workload.csv", index=False)
    state_yield.to_csv(
        tables / f"source_policy_state_yield_at_{common_budget}.csv", index=False
    )
    state_retention.to_csv(
        tables / f"source_policy_retention_at_{common_budget}.csv", index=False
    )
    plot_central_rules(rules, figures / "source_policy_stopping_budgets.png")
    plot_passing_curves(summary, figures / "source_policy_passing_curves.png")
    plot_state_yield(
        state_yield,
        figures / f"source_policy_state_yield_at_{common_budget}.png",
    )

    metadata = {
        "analysis": "casf-geometric-saturation-source-policies-v1",
        "selected_ligands": len(tasks),
        "threshold_angstrom": args.threshold,
        "next_batch_attempts": args.next_batch,
        "maximum_new_states_per_100_attempts": args.novelty_cutoff,
        "coverage_targets": targets,
        "central_coverage_target": 0.75,
        "common_budget_for_state_yield_comparison": common_budget,
        "policies": [
            {
                "key": policy.key,
                "label": policy.label,
                "qwen_fraction": policy.qwen_per_block / policy.block_size,
                "loqi_fraction": policy.loqi_per_block / policy.block_size,
                "stream_capacity": policy_capacity(policy),
                "maximum_available_budget_with_lookahead": (
                    policy_capacity(policy) - args.next_batch
                ),
                "maximum_tested_budget": max(
                    budget
                    for budget in budgets
                    if budget + args.next_batch <= policy_capacity(policy)
                ),
            }
            for policy in POLICIES
        ],
        "budgets_requested": budgets,
        "production_cap_for_unresolved_groups": args.production_cap,
        "seed": args.seed,
        "workers": args.workers,
        "rdkit_version": rdBase.rdkitVersion,
        "qwen_root": str(args.qwen_root),
        "loqi_root": str(args.loqi_root),
        "manifest": str(args.manifest),
        "elapsed_seconds": time.monotonic() - started,
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote results to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
