#!/usr/bin/env python3
"""Estimate geometric novelty saturation from the existing CASF reference pools.

The analysis uses the selected 1,044-ligand CASF reference set and a deterministic
75:25 Qwen:LoQI stream.  For each ligand, PB-passing conformers are randomly
placed into their original 1,000 attempted slots, the two source streams are
interleaved at 75:25, and conformers are assigned online to the nearest earlier
greedy RMSD representative.  At each tested budget, the primary result is the
number of new geometric states discovered in the following batch of attempts.

This is intentionally an observed-pool heuristic.  It does not claim coverage of
all physically accessible conformational space.
"""

from __future__ import annotations

import argparse
import hashlib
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
from rdkit import Chem, rdBase
from rdkit.Chem import rdMolAlign, rdMolDescriptors


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = REPO_ROOT / "data/mapping/casf16_ref_dedup_selection_v1.csv"
DEFAULT_QWEN_ROOT = Path(
    "/mnt/weka/vtarasov/outputs/casf_benchmark_runs/"
    "qwen_1p7b_fsq_bigdata_step47023_ref/generation/"
    "qwen_1p7b_fsq_bigdata_step47023_fixed"
)
DEFAULT_LOQI_ROOT = Path(
    "/mnt/weka/mbedrosian/codex_dir/loqi/generations/"
    "casf16_ref_loqi_1k/generation/loqi_raw_fixed"
)
DEFAULT_OUTPUT = REPO_ROOT / "data/results/casf_geometric_saturation_v2"


@dataclass(frozen=True)
class Task:
    ligand_id: str
    smiles: str
    rotatable_bonds: int
    heavy_atoms: int
    qwen_path: str
    loqi_path: str
    budgets: tuple[int, ...]
    thresholds: tuple[float, ...]
    next_batch: int
    seed: int


def stable_seed(seed: int, *parts: object) -> int:
    payload = "|".join([str(seed), *map(str, parts)])
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:8], "little")


def load_sdf(path: Path) -> list[Chem.Mol]:
    if not path.is_file():
        raise FileNotFoundError(path)
    molecules: list[Chem.Mol] = []
    failed: list[int] = []
    for index, molecule in enumerate(Chem.SDMolSupplier(str(path), removeHs=True)):
        if molecule is None:
            failed.append(index)
        else:
            molecules.append(molecule)
    if failed:
        raise ValueError(f"Failed to parse SDF records {failed[:5]} in {path}")
    if len(molecules) > 1000:
        raise ValueError(f"Expected at most 1,000 conformers in {path}, found {len(molecules)}")
    return molecules


def rmsd(probe: Chem.Mol, reference: Chem.Mol) -> float:
    """Symmetry-aware heavy-atom RMSD without mutating the stored probe."""
    if probe.GetNumAtoms() != reference.GetNumAtoms():
        return math.inf
    try:
        return float(rdMolAlign.GetBestRMS(Chem.Mol(probe), reference, prbId=0, refId=0))
    except Exception:
        atom_map = [(index, index) for index in range(probe.GetNumAtoms())]
        try:
            return float(
                rdMolAlign.AlignMol(
                    Chem.Mol(probe),
                    reference,
                    prbCid=0,
                    refCid=0,
                    atomMap=atom_map,
                )
            )
        except Exception:
            return math.inf


def attempted_slots(
    molecules: Sequence[Chem.Mol], *, ligand_id: str, source: str, seed: int
) -> list[Chem.Mol | None]:
    """Randomly place PB-passing conformers among the 1,000 attempted slots."""
    slots: list[Chem.Mol | None] = [*molecules, *([None] * (1000 - len(molecules)))]
    random.Random(stable_seed(seed, ligand_id, source, "attempted-slots")).shuffle(slots)
    return slots


def mixture_stream(
    qwen: Sequence[Chem.Mol | None],
    loqi: Sequence[Chem.Mol | None],
    *,
    length: int,
    ligand_id: str,
    seed: int,
) -> tuple[list[Chem.Mol | None], list[str]]:
    """Build a 3:1 source stream, shuffling source order within every block."""
    if length % 4:
        raise ValueError("The stream length must be divisible by four for an exact 75:25 mix")
    qwen_needed = 3 * length // 4
    loqi_needed = length // 4
    if qwen_needed > len(qwen) or loqi_needed > len(loqi):
        raise ValueError("Requested stream exceeds the 1,000 attempted slots per source")
    stream: list[Chem.Mol | None] = []
    sources: list[str] = []
    rng = random.Random(stable_seed(seed, ligand_id, "source-interleave"))
    for block in range(length // 4):
        items = [
            (qwen[3 * block], "qwen"),
            (qwen[3 * block + 1], "qwen"),
            (qwen[3 * block + 2], "qwen"),
            (loqi[block], "loqi"),
        ]
        rng.shuffle(items)
        for molecule, source in items:
            stream.append(molecule)
            sources.append(source)
    return stream, sources


def online_novelty(molecules: Sequence[Chem.Mol | None], threshold: float) -> tuple[np.ndarray, np.ndarray]:
    centers: list[Chem.Mol] = []
    valid = np.zeros(len(molecules), dtype=np.int8)
    novel = np.zeros(len(molecules), dtype=np.int8)
    for index, molecule in enumerate(molecules):
        if molecule is None:
            continue
        valid[index] = 1
        is_novel = True
        for center in centers:
            if rmsd(molecule, center) < threshold:
                is_novel = False
                break
        if is_novel:
            centers.append(molecule)
            novel[index] = 1
    return valid, novel


def analyze_task(task: Task) -> list[dict[str, object]]:
    started = time.monotonic()
    qwen_molecules = load_sdf(Path(task.qwen_path))
    loqi_molecules = load_sdf(Path(task.loqi_path))
    qwen_slots = attempted_slots(
        qwen_molecules, ligand_id=task.ligand_id, source="qwen", seed=task.seed
    )
    loqi_slots = attempted_slots(
        loqi_molecules, ligand_id=task.ligand_id, source="loqi", seed=task.seed
    )
    stream_length = max(task.budgets) + task.next_batch
    stream, sources = mixture_stream(
        qwen_slots,
        loqi_slots,
        length=stream_length,
        ligand_id=task.ligand_id,
        seed=task.seed,
    )
    source_array = np.asarray(sources)
    rows: list[dict[str, object]] = []
    for threshold in task.thresholds:
        valid, novel = online_novelty(stream, threshold)
        cumulative_valid = np.cumsum(valid)
        cumulative_novel = np.cumsum(novel)
        for budget in task.budgets:
            stop = budget + task.next_batch
            selected_valid = int(cumulative_valid[budget - 1])
            selected_states = int(cumulative_novel[budget - 1])
            next_valid = int(valid[budget:stop].sum())
            next_states = int(novel[budget:stop].sum())
            rows.append(
                {
                    "ligand_id": task.ligand_id,
                    "rotatable_bonds_strict": task.rotatable_bonds,
                    "heavy_atoms": task.heavy_atoms,
                    "threshold_angstrom": threshold,
                    "budget_attempts": budget,
                    "qwen_attempts": int(np.count_nonzero(source_array[:budget] == "qwen")),
                    "loqi_attempts": int(np.count_nonzero(source_array[:budget] == "loqi")),
                    "selected_valid_conformers": selected_valid,
                    "selected_geometric_states": selected_states,
                    "next_batch_attempts": task.next_batch,
                    "next_batch_valid_conformers": next_valid,
                    "new_states_in_next_batch": next_states,
                    "new_states_per_100_attempts": 100.0 * next_states / task.next_batch,
                    "new_states_per_100_valid": (
                        100.0 * next_states / next_valid if next_valid else math.nan
                    ),
                    "qwen_pool_pb_passing": len(qwen_molecules),
                    "loqi_pool_pb_passing": len(loqi_molecules),
                }
            )
    elapsed = time.monotonic() - started
    for row in rows:
        row["worker_elapsed_seconds"] = elapsed
    return rows


def summarize(per_ligand: pd.DataFrame) -> pd.DataFrame:
    keys = ["threshold_angstrom", "rotatable_bonds_strict", "budget_attempts"]
    rows: list[dict[str, object]] = []
    for key, frame in per_ligand.groupby(keys, sort=True):
        threshold, rotors, budget = key
        novelty = frame["new_states_per_100_attempts"]
        valid_novelty = frame["new_states_per_100_valid"]
        rows.append(
            {
                "threshold_angstrom": threshold,
                "rotatable_bonds_strict": rotors,
                "budget_attempts": budget,
                "ligands": len(frame),
                "selected_valid_mean": frame["selected_valid_conformers"].mean(),
                "selected_states_mean": frame["selected_geometric_states"].mean(),
                "selected_states_median": frame["selected_geometric_states"].median(),
                "selected_states_p25": frame["selected_geometric_states"].quantile(0.25),
                "selected_states_p75": frame["selected_geometric_states"].quantile(0.75),
                "new_states_next_100_mean": novelty.mean(),
                "new_states_next_100_median": novelty.median(),
                "new_states_next_100_p25": novelty.quantile(0.25),
                "new_states_next_100_p75": novelty.quantile(0.75),
                "new_states_per_100_valid_mean": valid_novelty.mean(),
                "new_states_per_100_valid_median": valid_novelty.median(),
                "fraction_ligands_at_most_1_new_state": float((novelty <= 1).mean()),
                "fraction_ligands_at_most_5_new_states": float((novelty <= 5).mean()),
                "fraction_ligands_at_most_10_new_states": float((novelty <= 10).mean()),
            }
        )
    return pd.DataFrame(rows)


def sustained_budget_rules(summary: pd.DataFrame) -> pd.DataFrame:
    """Report unsmoothed budgets whose observed statistic stays below a cutoff."""
    rows: list[dict[str, object]] = []
    statistics = {
        "median_ligand": "new_states_next_100_median",
        "75th_percentile_ligand": "new_states_next_100_p75",
    }
    for (threshold, rotors), frame in summary.groupby(
        ["threshold_angstrom", "rotatable_bonds_strict"], sort=True
    ):
        frame = frame.sort_values("budget_attempts", kind="stable")
        for label, column in statistics.items():
            values = frame[column].to_numpy(dtype=float)
            budgets = frame["budget_attempts"].to_numpy(dtype=int)
            for cutoff in (1.0, 5.0, 10.0):
                qualifying = [
                    int(budgets[index])
                    for index in range(len(budgets))
                    if np.all(values[index:] <= cutoff)
                ]
                rows.append(
                    {
                        "threshold_angstrom": threshold,
                        "rotatable_bonds_strict": rotors,
                        "ligands": int(frame["ligands"].iloc[0]),
                        "summary_statistic": label,
                        "maximum_new_states_per_next_100": cutoff,
                        "smallest_tested_sustained_budget": (
                            min(qualifying) if qualifying else pd.NA
                        ),
                    }
                )
    return pd.DataFrame(rows)


def plot_heatmaps(summary: pd.DataFrame, output: Path) -> None:
    thresholds = sorted(summary["threshold_angstrom"].unique())
    figure, axes = plt.subplots(
        1,
        len(thresholds),
        figsize=(7.2 * len(thresholds), 6.2),
        constrained_layout=True,
        squeeze=False,
    )
    for axis, threshold in zip(axes[0], thresholds):
        frame = summary[summary["threshold_angstrom"].eq(threshold)]
        matrix = frame.pivot(
            index="rotatable_bonds_strict",
            columns="budget_attempts",
            values="new_states_next_100_median",
        ).sort_index()
        image = axis.imshow(matrix.to_numpy(), aspect="auto", origin="lower", cmap="viridis")
        axis.set_xticks(
            range(len(matrix.columns)),
            labels=[str(value) for value in matrix.columns],
            rotation=90,
            fontsize=8,
        )
        axis.set_yticks(range(len(matrix.index)), labels=[str(value) for value in matrix.index])
        axis.set_xlabel("Conformers attempted before the next batch")
        axis.set_ylabel("Strict rotatable bonds")
        axis.set_title(
            f"{threshold:g} Å: median new geometric states\nin the next 100 attempts"
        )
        figure.colorbar(image, ax=axis, label="New geometric states")
    figure.savefig(output, dpi=220)
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--qwen-root", type=Path, default=DEFAULT_QWEN_ROOT)
    parser.add_argument("--loqi-root", type=Path, default=DEFAULT_LOQI_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20261125)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--budgets",
        type=int,
        nargs="+",
        default=[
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
        ],
    )
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0.5, 0.75, 1.0])
    parser.add_argument("--next-batch", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    budgets = tuple(sorted(set(args.budgets)))
    thresholds = tuple(sorted(set(args.thresholds)))
    stream_length = max(budgets) + args.next_batch
    if stream_length % 4:
        raise ValueError("maximum budget + next batch must be divisible by four")
    if 3 * stream_length // 4 > 1000 or stream_length // 4 > 1000:
        raise ValueError("The requested analysis exceeds the available source slots")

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
                smiles=str(row.casf_heavy_isomeric_smiles),
                rotatable_bonds=int(
                    rdMolDescriptors.CalcNumRotatableBonds(molecule, strict=True)
                ),
                heavy_atoms=int(molecule.GetNumHeavyAtoms()),
                qwen_path=str(args.qwen_root / f"{row.ligand_id}.sdf"),
                loqi_path=str(args.loqi_root / f"{row.ligand_id}.sdf"),
                budgets=budgets,
                thresholds=thresholds,
                next_batch=args.next_batch,
                seed=args.seed,
            )
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "figures").mkdir(exist_ok=True)
    (args.output_dir / "tables").mkdir(exist_ok=True)
    all_rows: list[dict[str, object]] = []
    started = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(analyze_task, task): task.ligand_id for task in tasks}
        for completed, future in enumerate(as_completed(futures), start=1):
            ligand_id = futures[future]
            try:
                all_rows.extend(future.result())
            except Exception as error:
                raise RuntimeError(f"Analysis failed for {ligand_id}") from error
            if completed == 1 or completed % 25 == 0 or completed == len(tasks):
                print(
                    f"Completed {completed}/{len(tasks)} ligands "
                    f"in {time.monotonic() - started:.1f} s",
                    flush=True,
                )

    per_ligand = pd.DataFrame(all_rows).sort_values(
        ["threshold_angstrom", "rotatable_bonds_strict", "ligand_id", "budget_attempts"],
        kind="stable",
    )
    summary = summarize(per_ligand)
    rules = sustained_budget_rules(summary)
    per_ligand.to_csv(args.output_dir / "tables/per_ligand_novelty.csv", index=False)
    summary.to_csv(args.output_dir / "tables/novelty_by_rotatable_bond.csv", index=False)
    rules.to_csv(args.output_dir / "tables/budget_rules_by_rotatable_bond.csv", index=False)
    plot_heatmaps(summary, args.output_dir / "figures/novelty_heatmap.png")

    metadata = {
        "analysis": "casf-geometric-saturation-v2",
        "interpretation": "Observed-pool proxy; not complete physical conformational space",
        "selected_ligands": len(tasks),
        "mixture": {"qwen_fraction": 0.75, "loqi_fraction": 0.25},
        "budgets": budgets,
        "next_batch_attempts": args.next_batch,
        "thresholds_angstrom": thresholds,
        "seed": args.seed,
        "workers": args.workers,
        "rdkit_version": rdBase.rdkitVersion,
        "rotatable_bond_definition": "rdMolDescriptors.CalcNumRotatableBonds(strict=True)",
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
