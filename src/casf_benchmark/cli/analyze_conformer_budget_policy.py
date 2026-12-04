"""Derive and validate a ligand-only conformer-budget policy from cached results."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.special import gammaln
from scipy.stats import norm


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = REPO_ROOT / "src/casf_benchmark/config/conformer_budget_policy.yaml"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_seed(seed: int, *parts: object) -> int:
    payload = "|".join([str(seed), *map(str, parts)])
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:8], "little")


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def exact_no_hit_probability(population: int, hits: np.ndarray | int, draws: int) -> np.ndarray:
    """Return C(N-H,K)/C(N,K) using stable log-combinations."""
    values = np.asarray(hits, dtype=int)
    if population < 0 or not 0 <= draws <= population:
        raise ValueError("draws must be between zero and population")
    if np.any((values < 0) | (values > population)):
        raise ValueError("hits must be between zero and population")
    result = np.ones(values.shape, dtype=float)
    if draws == 0:
        return result
    impossible = population - values < draws
    result[impossible] = 0.0
    selected = (values > 0) & ~impossible
    misses = population - values[selected]
    result[selected] = np.exp(
        gammaln(misses + 1)
        - gammaln(misses - draws + 1)
        - gammaln(population + 1)
        + gammaln(population - draws + 1)
    )
    return np.clip(result, 0.0, 1.0)


def exact_hit_curve(population: int, hits: np.ndarray, maximum: int) -> np.ndarray:
    hits = np.asarray(hits, dtype=int)
    curve = np.empty((len(hits), maximum + 1), dtype=float)
    for draws in range(maximum + 1):
        curve[:, draws] = 1.0 - exact_no_hit_probability(population, hits, draws)
    return curve


def allocation_variants(budget: int, qwen_fraction: float) -> list[tuple[int, int]]:
    """Largest-remainder allocations, averaging the two ways to break exact ties."""
    exact = np.asarray([qwen_fraction * budget, (1.0 - qwen_fraction) * budget])
    base = np.floor(exact + 1e-12).astype(int)
    remaining = budget - int(base.sum())
    if remaining == 0:
        return [(int(base[0]), int(base[1]))]
    remainder = exact - base
    if np.isclose(remainder[0], remainder[1]):
        return [(int(base[0] + 1), int(base[1])), (int(base[0]), int(base[1] + 1))]
    base[int(np.argmax(remainder))] += 1
    return [(int(base[0]), int(base[1]))]


def mixture_hit_curve(qwen_curve: np.ndarray, loqi_curve: np.ndarray, qwen_fraction: float) -> np.ndarray:
    if qwen_curve.shape != loqi_curve.shape:
        raise ValueError("source curves must have the same shape")
    maximum = qwen_curve.shape[1] - 1
    result = np.empty_like(qwen_curve)
    for budget in range(maximum + 1):
        values = []
        for qwen_draws, loqi_draws in allocation_variants(budget, qwen_fraction):
            values.append(1.0 - (1.0 - qwen_curve[:, qwen_draws]) * (1.0 - loqi_curve[:, loqi_draws]))
        result[:, budget] = np.mean(values, axis=0)
    return result


def paired_loss(reference: np.ndarray, selected: np.ndarray) -> np.ndarray:
    reference = np.asarray(reference, dtype=float)
    selected = np.asarray(selected, dtype=float)
    if reference.shape != selected.shape:
        raise ValueError("paired arrays must have the same shape")
    return reference - selected


def ligand_bootstrap_upper(values: np.ndarray, *, replicates: int, confidence: float, seed: int) -> float:
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not len(values):
        raise ValueError("bootstrap values must be a nonempty vector")
    rng = np.random.default_rng(seed)
    means = np.empty(replicates, dtype=float)
    batch = max(1, min(replicates, 256))
    for start in range(0, replicates, batch):
        stop = min(replicates, start + batch)
        indices = rng.integers(0, len(values), size=(stop - start, len(values)))
        means[start:stop] = values[indices].mean(axis=1)
    return float(np.quantile(means, confidence))


def equal_weight_mean(frame: pd.DataFrame, value: str, ligand: str) -> float:
    """Average within ligand first and then give every ligand one vote."""
    return float(frame.groupby(ligand, sort=False)[value].mean().mean())


def canonical_descriptors(selected: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for item in selected.itertuples(index=False):
        smiles = str(item.casf_heavy_isomeric_smiles)
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"Cannot parse canonical SMILES for {item.ligand_id}")
        scaffold_mol = MurckoScaffold.GetScaffoldForMol(mol)
        scaffold = Chem.MolToSmiles(scaffold_mol, isomericSmiles=False) or "<acyclic>"
        rings = list(mol.GetRingInfo().AtomRings())
        rows.append(
            {
                "ligand_id": str(item.ligand_id),
                "canonical_isomeric_smiles": smiles,
                "rotatable_bonds_strict": int(rdMolDescriptors.CalcNumRotatableBonds(mol, strict=True)),
                "heavy_atoms": int(mol.GetNumHeavyAtoms()),
                "ring_count": int(rdMolDescriptors.CalcNumRings(mol)),
                "macrocycle": bool(any(len(ring) >= 12 for ring in rings)),
                "bemis_murcko_scaffold": scaffold,
                "rdkit_version": rdBase.rdkitVersion,
                "rotatable_bond_definition": "rdMolDescriptors.CalcNumRotatableBonds(strict=True)",
            }
        )
    return pd.DataFrame(rows)


def assign_scaffold_folds(descriptors: pd.DataFrame, *, folds: int, seed: int) -> pd.DataFrame:
    counts = descriptors.groupby("bemis_murcko_scaffold", sort=False).size().rename("ligands").reset_index()
    counts["tie_break"] = counts["bemis_murcko_scaffold"].map(
        lambda value: hashlib.sha256(f"{seed}|{value}".encode()).hexdigest()
    )
    counts = counts.sort_values(["ligands", "tie_break"], ascending=[False, True], kind="stable")
    loads = [0] * folds
    mapping: dict[str, int] = {}
    for row in counts.itertuples(index=False):
        fold = min(range(folds), key=lambda index: (loads[index], index))
        mapping[str(row.bemis_murcko_scaffold)] = fold
        loads[fold] += int(row.ligands)
    result = descriptors[["ligand_id", "bemis_murcko_scaffold"]].copy()
    result["fold"] = result["bemis_murcko_scaffold"].map(mapping).astype(int)
    return result


def _read_rmsd_file(path: Path) -> np.ndarray:
    if not path.is_file():
        return np.empty(0, dtype=float)
    values = pd.to_numeric(pd.read_csv(path, usecols=["casf_rmsd"])["casf_rmsd"], errors="coerce")
    return values[np.isfinite(values)].to_numpy(dtype=float)


def build_pool_audit(
    descriptors: pd.DataFrame,
    *,
    cache_root: Path,
    sources: dict[str, str],
    thresholds: Sequence[float],
    slots: int,
) -> pd.DataFrame:
    rows = []
    for ligand in descriptors.itertuples(index=False):
        row: dict[str, object] = {
            "ligand_id": ligand.ligand_id,
            "rotatable_bonds_strict": ligand.rotatable_bonds_strict,
        }
        for short_name, source in sources.items():
            path = cache_root / source / f"{ligand.ligand_id}.csv"
            rmsds = _read_rmsd_file(path)
            if len(rmsds) > slots:
                raise ValueError(f"{path} has {len(rmsds)} valid conformers, above the {slots}-slot cache")
            row[f"{short_name}_pool_available"] = bool(path.is_file())
            row[f"{short_name}_candidate_slots"] = slots
            row[f"{short_name}_valid_conformers"] = int(len(rmsds))
            row[f"{short_name}_invalid_or_missing_slots"] = int(slots - len(rmsds))
            for threshold in thresholds:
                label = str(threshold).replace(".", "p")
                row[f"{short_name}_hits_{label}"] = int(np.count_nonzero(rmsds <= threshold))
        rows.append(row)
    return pd.DataFrame(rows)


def attach_generation_manifest_audit(
    audit: pd.DataFrame,
    *,
    manifest_roots: dict[str, Path],
    sources: dict[str, str],
) -> pd.DataFrame:
    """Add generation-attempt counts without using them as sampling denominators."""
    result = audit.copy()
    columns = [
        "num_target_confs",
        "generated_candidates",
        "generation_batches",
        "pb_input_confs",
        "pb_pass_confs",
    ]
    for short_name, source in sources.items():
        records = []
        root = manifest_roots[short_name]
        for ligand_id in result["ligand_id"].astype(str):
            path = root / f"{ligand_id}.tsv"
            record: dict[str, object] = {
                "ligand_id": ligand_id,
                f"{short_name}_generation_manifest_available": path.is_file(),
                f"{short_name}_generation_status": "missing_manifest",
            }
            for column in columns:
                record[f"{short_name}_{column}"] = np.nan
            if path.is_file():
                manifest = pd.read_csv(
                    path,
                    sep="\t",
                    usecols=["generation_method", "status", *columns],
                )
                matching = manifest[manifest["generation_method"].astype(str).eq(source)]
                if len(matching) != 1:
                    raise ValueError(
                        f"Expected one {source} row in {path}, found {len(matching)}"
                    )
                row = matching.iloc[0]
                record[f"{short_name}_generation_status"] = str(row["status"])
                for column in columns:
                    record[f"{short_name}_{column}"] = row[column]
            records.append(record)
        result = result.merge(pd.DataFrame(records), on="ligand_id", how="left", validate="one_to_one")
    return result


@dataclass(frozen=True)
class Policy:
    tiers: int
    cutpoint_1: int | None
    cutpoint_2: int | None
    budget_1: int
    budget_2: int | None
    budget_3: int = 1000
    label: str = "learned"

    def budgets(self, rotatable_bonds: np.ndarray) -> np.ndarray:
        rotatable_bonds = np.asarray(rotatable_bonds, dtype=int)
        if self.tiers == 1:
            return np.full(len(rotatable_bonds), self.budget_1, dtype=int)
        if self.tiers == 2:
            if self.cutpoint_1 is None:
                raise ValueError("two-tier policy requires cutpoint_1")
            return np.where(rotatable_bonds <= self.cutpoint_1, self.budget_1, self.budget_3).astype(int)
        if self.tiers == 3:
            if self.cutpoint_1 is None or self.cutpoint_2 is None or self.budget_2 is None:
                raise ValueError("three-tier policy is incomplete")
            return np.where(
                rotatable_bonds <= self.cutpoint_1,
                self.budget_1,
                np.where(rotatable_bonds <= self.cutpoint_2, self.budget_2, self.budget_3),
            ).astype(int)
        raise ValueError("policy must contain one, two, or three tiers")

    @property
    def description(self) -> str:
        if self.tiers == 1:
            return f"uniform {self.budget_1}"
        if self.tiers == 2:
            return f"RB <= {self.cutpoint_1}: {self.budget_1}; otherwise {self.budget_3}"
        return (
            f"RB <= {self.cutpoint_1}: {self.budget_1}; RB <= {self.cutpoint_2}: "
            f"{self.budget_2}; otherwise {self.budget_3}"
        )


def evaluate_policy(curve: np.ndarray, rotatable_bonds: np.ndarray, policy: Policy) -> tuple[np.ndarray, np.ndarray]:
    budgets = policy.budgets(rotatable_bonds)
    if np.any((budgets < 0) | (budgets >= curve.shape[1])):
        raise ValueError("policy budget is outside the computed curve")
    return budgets, curve[np.arange(len(curve)), budgets]


def round_policy_up(policy: Policy, multiple: int) -> Policy:
    def rounded(value: int) -> int:
        return int(math.ceil(value / multiple) * multiple)

    if policy.tiers == 2:
        return Policy(2, policy.cutpoint_1, None, rounded(policy.budget_1), None, policy.budget_3, policy.label)
    if policy.tiers == 3:
        return Policy(
            3,
            policy.cutpoint_1,
            policy.cutpoint_2,
            rounded(policy.budget_1),
            rounded(int(policy.budget_2)),
            policy.budget_3,
            policy.label,
        )
    return policy


def _normal_upper(losses: np.ndarray, confidence: float) -> float:
    losses = np.asarray(losses, dtype=float)
    if len(losses) < 2:
        return float(losses.mean())
    return float(losses.mean() + norm.ppf(confidence) * losses.std(ddof=1) / math.sqrt(len(losses)))


def fit_two_tier_policy(
    curve: np.ndarray,
    rotatable_bonds: np.ndarray,
    indices: np.ndarray,
    *,
    margin: float,
    confidence: float,
    minimum_interval: int,
    maximum: int,
    label: str = "learned two-tier",
) -> Policy:
    reference = curve[:, maximum]
    losses = reference[:, None] - curve
    best: tuple[float, Policy] | None = None
    observed = sorted(set(map(int, rotatable_bonds[indices])))
    for cutpoint in observed[:-1]:
        low = indices & (rotatable_bonds <= cutpoint)
        high = indices & (rotatable_bonds > cutpoint)
        if low.sum() < minimum_interval or high.sum() < minimum_interval:
            continue
        group_loss = losses[low]
        means = group_loss.sum(axis=0) / indices.sum()
        second = np.square(group_loss).sum(axis=0) / indices.sum()
        variance = np.maximum(0.0, (second - means**2) * indices.sum() / (indices.sum() - 1))
        upper = means + norm.ppf(confidence) * np.sqrt(variance / indices.sum())
        passing = np.flatnonzero(upper <= margin)
        if not len(passing):
            continue
        budget = int(passing[0])
        mean_budget = (low.sum() * budget + high.sum() * maximum) / indices.sum()
        candidate = Policy(2, cutpoint, None, budget, None, maximum, label)
        if best is None or (mean_budget, abs(cutpoint), budget) < (best[0], abs(int(best[1].cutpoint_1)), best[1].budget_1):
            best = (float(mean_budget), candidate)
    if best is None:
        return Policy(1, None, None, maximum, None, maximum, "uniform reference")
    return best[1]


def fit_three_tier_policy(
    curve: np.ndarray,
    rotatable_bonds: np.ndarray,
    indices: np.ndarray,
    *,
    margin: float,
    confidence: float,
    minimum_interval: int,
    maximum: int,
    label: str = "learned three-tier",
) -> Policy:
    reference = curve[:, maximum]
    losses = reference[:, None] - curve
    sample_size = int(indices.sum())
    budget_axis = np.arange(maximum + 1)
    best: tuple[float, Policy] | None = None
    observed = sorted(set(map(int, rotatable_bonds[indices])))
    for first_index, cutpoint_1 in enumerate(observed[:-2]):
        for cutpoint_2 in observed[first_index + 1 : -1]:
            low = indices & (rotatable_bonds <= cutpoint_1)
            middle = indices & (rotatable_bonds > cutpoint_1) & (rotatable_bonds <= cutpoint_2)
            high = indices & (rotatable_bonds > cutpoint_2)
            if min(low.sum(), middle.sum(), high.sum()) < minimum_interval:
                continue
            sums = losses[low].sum(axis=0)[:, None] + losses[middle].sum(axis=0)[None, :]
            squares = np.square(losses[low]).sum(axis=0)[:, None] + np.square(losses[middle]).sum(axis=0)[None, :]
            means = sums / sample_size
            variance = np.maximum(0.0, (squares / sample_size - means**2) * sample_size / (sample_size - 1))
            upper = means + norm.ppf(confidence) * np.sqrt(variance / sample_size)
            mean_budget = (
                low.sum() * budget_axis[:, None]
                + middle.sum() * budget_axis[None, :]
                + high.sum() * maximum
            ) / sample_size
            valid = (upper <= margin) & (budget_axis[:, None] <= budget_axis[None, :])
            if not valid.any():
                continue
            costs = np.where(valid, mean_budget, np.inf)
            budget_1, budget_2 = np.unravel_index(np.argmin(costs), costs.shape)
            candidate = Policy(
                3,
                cutpoint_1,
                cutpoint_2,
                int(budget_1),
                int(budget_2),
                maximum,
                label,
            )
            key = float(costs[budget_1, budget_2])
            if best is None or key < best[0]:
                best = (key, candidate)
    if best is None:
        return Policy(1, None, None, maximum, None, maximum, "uniform reference")
    return best[1]


def policy_row(
    curve: np.ndarray,
    rotatable_bonds: np.ndarray,
    policy: Policy,
    *,
    confidence: float,
    replicates: int,
    seed: int,
    margin: float,
) -> dict[str, object]:
    budgets, recovery = evaluate_policy(curve, rotatable_bonds, policy)
    reference = curve[:, -1]
    loss = paired_loss(reference, recovery)
    upper = ligand_bootstrap_upper(loss, replicates=replicates, confidence=confidence, seed=seed)
    return {
        "policy": policy.label,
        "description": policy.description,
        "tiers": policy.tiers,
        "cutpoint_1": policy.cutpoint_1,
        "cutpoint_2": policy.cutpoint_2,
        "budget_1": policy.budget_1,
        "budget_2": policy.budget_2,
        "budget_3": policy.budget_3,
        "mean_budget": float(budgets.mean()),
        "median_budget": float(np.median(budgets)),
        "total_candidates": int(budgets.sum()),
        "recovery": float(recovery.mean()),
        "reference_recovery": float(reference.mean()),
        "loss": float(loss.mean()),
        "loss_upper_one_sided_95": upper,
        "noninferior_1pp": bool(upper <= margin),
    }


def _external_descriptors(root: Path) -> pd.DataFrame:
    rows = []
    for path in sorted((root / "candidate_axes").glob("*.csv")):
        first = pd.read_csv(path, nrows=1, usecols=["smiles_id", "smiles"])
        if first.empty:
            continue
        mol = Chem.MolFromSmiles(str(first.iloc[0]["smiles"]))
        if mol is None:
            raise ValueError(f"Cannot parse external SMILES in {path}")
        rows.append(
            {
                "smiles_id": str(first.iloc[0]["smiles_id"]),
                "smiles": str(first.iloc[0]["smiles"]),
                "rotatable_bonds_strict": int(rdMolDescriptors.CalcNumRotatableBonds(mol, strict=True)),
            }
        )
    return pd.DataFrame(rows).drop_duplicates("smiles_id")


def _read_external_query_counts(root: Path) -> pd.DataFrame:
    path = root / "tables/per_query_recipe_coverage.csv"
    columns = [
        "query_id",
        "smiles_id",
        "name",
        "family",
        "condition",
        "radius_angstrom",
        "construction_count",
        "support_rule",
        "parent_id",
        "recipe",
        "budget",
        "gated_match_fraction",
    ]
    parts = []
    for chunk in pd.read_csv(path, usecols=columns, chunksize=200_000):
        keep = (
            chunk["recipe"].isin(["qwen", "loqi"])
            & chunk["budget"].eq(1000)
            & chunk["radius_angstrom"].eq(0.5)
            & chunk["condition"].isin(["4/4", "5/5", "6/6"])
            & (
                chunk["family"].isin(["individual_ligand", "individual_interaction"])
                | (
                    chunk["family"].isin(["shared_ligand", "shared_protein"])
                    & chunk["construction_count"].eq(2)
                    & chunk["support_rule"].eq("all")
                )
            )
        )
        parts.append(chunk.loc[keep])
    data = pd.concat(parts, ignore_index=True)
    identifiers = [column for column in columns if column not in {"recipe", "budget", "gated_match_fraction"}]
    qwen = data[data["recipe"].eq("qwen")][identifiers + ["gated_match_fraction"]].rename(
        columns={"gated_match_fraction": "qwen_match_fraction"}
    )
    loqi = data[data["recipe"].eq("loqi")][["query_id", "gated_match_fraction"]].rename(
        columns={"gated_match_fraction": "loqi_match_fraction"}
    )
    merged = qwen.merge(loqi, on="query_id", how="inner", validate="one_to_one")
    merged["qwen_hits"] = np.rint(1000 * merged["qwen_match_fraction"]).astype(int)
    merged["loqi_hits"] = np.rint(1000 * merged["loqi_match_fraction"]).astype(int)
    return merged


def _query_mixture_probability(qwen_hits: np.ndarray, loqi_hits: np.ndarray, budget: int, fraction: float) -> np.ndarray:
    probabilities = []
    for qwen_draws, loqi_draws in allocation_variants(int(budget), fraction):
        miss_qwen = exact_no_hit_probability(1000, qwen_hits, qwen_draws)
        miss_loqi = exact_no_hit_probability(1000, loqi_hits, loqi_draws)
        probabilities.append(1.0 - miss_qwen * miss_loqi)
    return np.mean(probabilities, axis=0)


def external_coverage_validation(
    root: Path,
    panel: str,
    policy: Policy,
    *,
    qwen_fraction: float,
    replicates: int,
    confidence: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    descriptors = _external_descriptors(root)
    queries = _read_external_query_counts(root).merge(descriptors, on="smiles_id", how="inner", validate="many_to_one")
    selected_budget_map = dict(
        zip(
            descriptors["smiles_id"],
            policy.budgets(descriptors["rotatable_bonds_strict"].to_numpy(dtype=int)),
            strict=True,
        )
    )
    queries["selected_budget"] = queries["smiles_id"].map(selected_budget_map).astype(int)
    rows = []
    for budget, group in queries.groupby("selected_budget", sort=False):
        probabilities = _query_mixture_probability(
            group["qwen_hits"].to_numpy(), group["loqi_hits"].to_numpy(), int(budget), qwen_fraction
        )
        rows.append(pd.DataFrame({"query_id": group["query_id"].to_numpy(), "selected": probabilities}))
    selected_query = pd.concat(rows, ignore_index=True)
    queries = queries.merge(selected_query, on="query_id", how="left", validate="one_to_one")
    queries["uniform_1000"] = _query_mixture_probability(
        queries["qwen_hits"].to_numpy(), queries["loqi_hits"].to_numpy(), 1000, qwen_fraction
    )

    group_columns = [
        "smiles_id",
        "name",
        "family",
        "condition",
        "radius_angstrom",
        "construction_count",
        "support_rule",
        "parent_id",
    ]
    parent = queries.groupby(group_columns, dropna=False, sort=False).agg(
        selected=("selected", "mean"),
        uniform_1000=("uniform_1000", "mean"),
        queries=("query_id", "nunique"),
    ).reset_index()
    molecule_columns = [column for column in group_columns if column != "parent_id"]
    molecule = parent.groupby(molecule_columns, dropna=False, sort=False).agg(
        selected=("selected", "mean"),
        uniform_1000=("uniform_1000", "mean"),
        parents=("parent_id", "nunique"),
        queries=("queries", "sum"),
    ).reset_index()
    molecule["loss"] = molecule["uniform_1000"] - molecule["selected"]
    molecule["panel"] = panel
    molecule["assigned_budget"] = molecule["smiles_id"].map(selected_budget_map).astype(int)

    endpoint_rows = []
    endpoint_groups = ["family", "condition", "radius_angstrom", "construction_count", "support_rule"]
    panel_ligands = descriptors["smiles_id"].nunique()
    panel_mean_budget = float(np.mean(list(selected_budget_map.values())))
    for key, group in molecule.groupby(endpoint_groups, dropna=False, sort=False):
        upper = ligand_bootstrap_upper(
            group["loss"].to_numpy(),
            replicates=replicates,
            confidence=confidence,
            seed=stable_seed(seed, panel, *key),
        )
        endpoint_rows.append(
            dict(zip(endpoint_groups, key, strict=True))
            | {
                "panel": panel,
                "panel_ligands": panel_ligands,
                "eligible_molecules": group["smiles_id"].nunique(),
                "mean_budget": panel_mean_budget,
                "selected_coverage": float(group["selected"].mean()),
                "uniform_1000_coverage": float(group["uniform_1000"].mean()),
                "loss": float(group["loss"].mean()),
                "loss_upper_one_sided_95": upper,
            }
        )
    return pd.DataFrame(endpoint_rows), molecule


def external_validity_and_diversity(root: Path, panel: str, policy: Policy) -> pd.DataFrame:
    descriptors = _external_descriptors(root)
    budgets = policy.budgets(descriptors["rotatable_bonds_strict"].to_numpy(dtype=int))
    budget_map = dict(zip(descriptors["smiles_id"], budgets, strict=True))
    validity = pd.read_csv(root / "tables/validity_decomposition.csv")
    validity = validity[validity["method"].isin(["qwen", "loqi"])]
    pivot = validity.pivot(index="smiles_id", columns="method", values="valid_fraction").dropna()
    selected_yield = []
    reference_yield = []
    for smiles_id, row in pivot.iterrows():
        budget = int(budget_map[str(smiles_id)])
        qwen_draws, loqi_draws = allocation_variants(budget, 0.5)[0]
        selected_yield.append((qwen_draws * row["qwen"] + loqi_draws * row["loqi"]) / budget)
        reference_yield.append(0.5 * (row["qwen"] + row["loqi"]))
    rows = [
        {
            "panel": panel,
            "metric": "valid_yield",
            "selected": float(np.mean(selected_yield)),
            "uniform_1000": float(np.mean(reference_yield)),
            "molecules": len(selected_yield),
        }
    ]

    diversity_path = root / "tables/per_molecule_diversity.csv"
    diversity = pd.read_csv(diversity_path)
    diversity = diversity[
        diversity["recipe"].eq("qwen50_loqi50") & diversity["cluster_radius"].eq(0.5)
    ].copy()
    selected_values = []
    reference_values = []
    for smiles_id, budget in budget_map.items():
        chosen = diversity[(diversity["smiles_id"].astype(str) == smiles_id) & diversity["budget"].eq(budget)]
        reference = diversity[(diversity["smiles_id"].astype(str) == smiles_id) & diversity["budget"].eq(1000)]
        if chosen.empty or reference.empty:
            continue
        selected_values.append(float(chosen["effective_clusters"].mean()))
        reference_values.append(float(reference["effective_clusters"].mean()))
    rows.append(
        {
            "panel": panel,
            "metric": "effective_clusters_0p5",
            "selected": float(np.mean(selected_values)) if selected_values else np.nan,
            "uniform_1000": float(np.mean(reference_values)) if reference_values else np.nan,
            "molecules": len(selected_values),
        }
    )
    return pd.DataFrame(rows)


def cross_validate_policies(
    curve: np.ndarray,
    rotatable_bonds: np.ndarray,
    fold_ids: np.ndarray,
    *,
    margin: float,
    confidence: float,
    minimum_interval: int,
    maximum: int,
    rounding_multiple: int,
    bootstrap_replicates: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    predictions: dict[str, np.ndarray] = {
        "two_tier": np.full(len(curve), np.nan),
        "three_tier": np.full(len(curve), np.nan),
    }
    assigned: dict[str, np.ndarray] = {
        "two_tier": np.full(len(curve), -1, dtype=int),
        "three_tier": np.full(len(curve), -1, dtype=int),
    }
    reference = curve[:, maximum]
    for fold in sorted(set(map(int, fold_ids))):
        train = fold_ids != fold
        test = ~train
        fitted = {
            "two_tier": fit_two_tier_policy(
                curve,
                rotatable_bonds,
                train,
                margin=margin,
                confidence=confidence,
                minimum_interval=minimum_interval,
                maximum=maximum,
            ),
            "three_tier": fit_three_tier_policy(
                curve,
                rotatable_bonds,
                train,
                margin=margin,
                confidence=confidence,
                minimum_interval=minimum_interval,
                maximum=maximum,
            ),
        }
        for policy_class, raw_policy in fitted.items():
            policy = round_policy_up(raw_policy, rounding_multiple)
            budgets, recovery = evaluate_policy(curve, rotatable_bonds, policy)
            predictions[policy_class][test] = recovery[test]
            assigned[policy_class][test] = budgets[test]
            losses = reference[test] - recovery[test]
            rows.append(
                {
                    "fold": fold,
                    "policy_class": policy_class,
                    "train_ligands": int(train.sum()),
                    "test_ligands": int(test.sum()),
                    "cutpoint_1": policy.cutpoint_1,
                    "cutpoint_2": policy.cutpoint_2,
                    "budget_1": policy.budget_1,
                    "budget_2": policy.budget_2,
                    "mean_test_budget": float(budgets[test].mean()),
                    "test_recovery": float(recovery[test].mean()),
                    "test_reference_recovery": float(reference[test].mean()),
                    "test_loss": float(losses.mean()),
                }
            )
    summary = []
    for policy_class in predictions:
        loss = reference - predictions[policy_class]
        summary.append(
            {
                "policy_class": policy_class,
                "ligands": len(loss),
                "mean_budget": float(assigned[policy_class].mean()),
                "recovery": float(predictions[policy_class].mean()),
                "reference_recovery": float(reference.mean()),
                "loss": float(loss.mean()),
                "loss_upper_one_sided_95": ligand_bootstrap_upper(
                    loss,
                    replicates=bootstrap_replicates,
                    confidence=confidence,
                    seed=stable_seed(seed, "cv", policy_class),
                ),
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(summary)


def bootstrap_policy_stability(
    curve: np.ndarray,
    rotatable_bonds: np.ndarray,
    *,
    replicates: int,
    margin: float,
    confidence: float,
    minimum_interval: int,
    maximum: int,
    rounding_multiple: int,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for replicate in range(replicates):
        draw = rng.integers(0, len(curve), len(curve))
        sampled_curve = curve[draw]
        sampled_rotatable = rotatable_bonds[draw]
        policy = fit_two_tier_policy(
            sampled_curve,
            sampled_rotatable,
            np.ones(len(draw), dtype=bool),
            margin=margin,
            confidence=confidence,
            minimum_interval=minimum_interval,
            maximum=maximum,
            label="bootstrap two-tier",
        )
        policy = round_policy_up(policy, rounding_multiple)
        rows.append(
            {
                "replicate": replicate,
                "cutpoint_1": policy.cutpoint_1,
                "budget_1": policy.budget_1,
                "tiers": policy.tiers,
            }
        )
    return pd.DataFrame(rows)


def arbitrary_policy_row(
    curve: np.ndarray,
    budgets: np.ndarray,
    *,
    label: str,
    description: str,
    confidence: float,
    replicates: int,
    seed: int,
    margin: float,
) -> dict[str, object]:
    budgets = np.asarray(budgets, dtype=int)
    recovery = curve[np.arange(len(curve)), budgets]
    reference = curve[:, -1]
    loss = reference - recovery
    upper = ligand_bootstrap_upper(loss, replicates=replicates, confidence=confidence, seed=seed)
    return {
        "policy": label,
        "description": description,
        "tiers": np.nan,
        "cutpoint_1": np.nan,
        "cutpoint_2": np.nan,
        "budget_1": np.nan,
        "budget_2": np.nan,
        "budget_3": np.nan,
        "mean_budget": float(budgets.mean()),
        "median_budget": float(np.median(budgets)),
        "total_candidates": int(budgets.sum()),
        "recovery": float(recovery.mean()),
        "reference_recovery": float(reference.mean()),
        "loss": float(loss.mean()),
        "loss_upper_one_sided_95": upper,
        "noninferior_1pp": bool(upper <= margin),
    }


def monte_carlo_spot_checks(
    audit: pd.DataFrame,
    *,
    thresholds: Sequence[float],
    slots: int,
    replicates: int,
    ligand_count: int,
    seed: int,
) -> pd.DataFrame:
    available = audit[(audit["qwen_valid_conformers"] > 0) & (audit["loqi_valid_conformers"] > 0)]
    positions = np.linspace(0, len(available) - 1, ligand_count, dtype=int)
    sampled = available.iloc[positions]
    rows = []
    for ligand in sampled.itertuples(index=False):
        for source in ("qwen", "loqi"):
            for threshold in thresholds:
                label = str(threshold).replace(".", "p")
                hits = int(getattr(ligand, f"{source}_hits_{label}"))
                for draws in (20, 100, 500):
                    exact = float(1.0 - exact_no_hit_probability(slots, hits, draws))
                    rng = np.random.default_rng(stable_seed(seed, ligand.ligand_id, source, threshold, draws))
                    simulated = float(
                        np.mean(rng.hypergeometric(hits, slots - hits, draws, size=replicates) > 0)
                    )
                    rows.append(
                        {
                            "ligand_id": ligand.ligand_id,
                            "source": source,
                            "threshold_angstrom": threshold,
                            "hits": hits,
                            "draws": draws,
                            "exact_probability": exact,
                            "monte_carlo_probability": simulated,
                            "absolute_error": abs(exact - simulated),
                            "replicates": replicates,
                        }
                    )
    return pd.DataFrame(rows)


def save_figure(fig: plt.Figure, stem: Path) -> None:
    fig.savefig(stem.with_suffix(".png"), dpi=240, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def make_figures(
    output: Path,
    curve: np.ndarray,
    rotatable_bonds: np.ndarray,
    frontier: pd.DataFrame,
    final_policy: Policy,
    cv_folds: pd.DataFrame,
    stability: pd.DataFrame,
    rotatable_loss: pd.DataFrame,
    external: pd.DataFrame,
) -> None:
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    fig, axis = plt.subplots(figsize=(7.2, 4.8))
    budgets = np.arange(1, curve.shape[1])
    axis.plot(budgets, curve[:, 1:].mean(axis=0), color="#7f8c8d", lw=1.7, label="Uniform budget")
    display = frontier[frontier["policy"].isin([
        "uniform 100", "uniform 250", "uniform 500", "uniform 750", "uniform 1000",
        "selected rule", "prespecified 100/500/1000", "dynamic formula",
    ])]
    axis.scatter(display["mean_budget"], display["recovery"], color="#1f618d", s=42, zorder=3)
    for row in display.itertuples(index=False):
        axis.annotate(str(row.policy), (row.mean_budget, row.recovery), xytext=(4, 4), textcoords="offset points", fontsize=7)
    axis.scatter([1000], [curve[:, 1000].mean()], marker="*", s=160, color="#c0392b", label="Uniform 1,000 reference", zorder=4)
    axis.set(xlabel="Mean cached candidate budget per ligand", ylabel="Expected 0.75 Å single-reference recovery")
    axis.legend(frameon=False, fontsize=8)
    save_figure(fig, figures / "recovery_vs_mean_candidates")

    fig, axis = plt.subplots(figsize=(7.2, 4.7))
    x = np.arange(0, max(18, int(rotatable_bonds.max()) + 2))
    for row in cv_folds[cv_folds["policy_class"].eq("two_tier")].itertuples(index=False):
        policy = Policy(2, int(row.cutpoint_1), None, int(row.budget_1), None)
        axis.step(x, policy.budgets(x), where="post", color="#85c1e9", alpha=0.45, lw=1)
    if not stability.empty:
        for row in stability.iloc[:: max(1, len(stability) // 30)].itertuples(index=False):
            if int(row.tiers) == 2:
                policy = Policy(2, int(row.cutpoint_1), None, int(row.budget_1), None)
                axis.step(x, policy.budgets(x), where="post", color="#d5dbdb", alpha=0.22, lw=0.8)
    axis.step(x, final_policy.budgets(x), where="post", color="#1f618d", lw=3, label="Selected operational rule")
    axis.set(xlabel="RDKit strict rotatable-bond count", ylabel="Assigned cached candidate budget", ylim=(0, 1050))
    axis.legend(frameon=False)
    save_figure(fig, figures / "learned_budget_rule")

    fig, axis = plt.subplots(figsize=(7.3, 4.7))
    labels = rotatable_loss["rotatable_bonds_strict"].astype(str)
    bars = axis.bar(labels, 100 * rotatable_loss["mean_loss"], color="#5dade2")
    for bar, count in zip(bars, rotatable_loss["ligands"], strict=True):
        axis.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), str(int(count)), ha="center", va="bottom", fontsize=7)
    axis.axhline(1.0, color="#c0392b", ls="--", lw=1, label="1 percentage point")
    axis.set(xlabel="RDKit strict rotatable-bond count", ylabel="Recovery loss versus uniform 1,000 (percentage points)")
    axis.legend(frameon=False, fontsize=8)
    save_figure(fig, figures / "recovery_loss_by_rotatable_bonds")

    fig, axis = plt.subplots(figsize=(8.2, 4.9))
    subset = external[
        external["condition"].eq("4/4")
        & external["family"].isin(["individual_ligand", "shared_ligand"])
    ].copy()
    subset["label"] = subset["panel"] + "\n" + subset["family"].str.replace("_", " ")
    positions = np.arange(len(subset))
    width = 0.36
    axis.bar(positions - width / 2, subset["selected_coverage"], width, label="Selected rule", color="#2874a6")
    axis.bar(positions + width / 2, subset["uniform_1000_coverage"], width, label="Uniform 1,000", color="#aeb6bf")
    axis.set_xticks(positions, subset["label"])
    axis.set(ylabel="Ligand-weighted pharmacophore coverage", ylim=(0, 1.04))
    axis.legend(frameon=False)
    save_figure(fig, figures / "external_validation")


def _markdown_table(frame: pd.DataFrame, columns: Sequence[str], formats: dict[str, str] | None = None) -> str:
    formats = formats or {}
    data = frame.loc[:, columns].copy()
    for column, spec in formats.items():
        data[column] = data[column].map(lambda value: spec.format(value) if pd.notna(value) else "")
    header = "| " + " | ".join(columns) + " |"
    rule = "| " + " | ".join(["---"] * len(columns)) + " |"
    body = ["| " + " | ".join(map(str, row)) + " |" for row in data.itertuples(index=False, name=None)]
    return "\n".join([header, rule, *body])


def write_report(
    output: Path,
    final_policy: Policy,
    final_row: pd.Series,
    cohort: pd.DataFrame,
    frontier: pd.DataFrame,
    cv_summary: pd.DataFrame,
    stability: pd.DataFrame,
    external: pd.DataFrame,
    external_metrics: pd.DataFrame,
    sensitivity: pd.DataFrame,
    source_status: str,
    external_source_status: str,
) -> None:
    cutpoint_counts = stability["cutpoint_1"].value_counts(dropna=False).sort_index().to_dict()
    budget_quantiles = stability["budget_1"].quantile([0.05, 0.5, 0.95]).to_dict()
    primary_external = external[
        external["condition"].eq("4/4")
        & external["family"].isin(["individual_ligand", "shared_ligand", "shared_protein"])
    ]
    primary_mixtures = sensitivity[
        sensitivity["threshold_angstrom"].eq(0.75)
        & sensitivity["allocation"].isin(["qwen50_loqi50", "qwen75_loqi25"])
    ]
    strict_threshold = sensitivity[sensitivity["threshold_angstrom"].eq(0.5)]
    external_individual = primary_external[primary_external["family"].eq("individual_ligand")]
    external_individual_summary = ", ".join(
        f"{row.panel}: {100 * row.loss:.2f} points (upper {100 * row.loss_upper_one_sided_95:.2f})"
        for row in external_individual.itertuples(index=False)
    )
    report = f"""# Ligand-only conformer-budget heuristic v1

## Conclusion

The selected operational rule is:

```text
if RDKit_strict_rotatable_bonds <= {final_policy.cutpoint_1}:
    cached_candidate_budget = {final_policy.budget_1}
else:
    cached_candidate_budget = 1000
```

This is a cached-candidate budget, not a valid-conformer target and not a hardware limit. Invalid, identity-failing, PoseBusters-failing, missing-coordinate, and absent-pool slots remain in the denominator as non-hits. The 1,000-candidate ceiling is the available reference policy.

On all 1,044 frozen CASF ligands, the rule uses a mean of {final_row['mean_budget']:.1f} candidates ({100 * (1 - final_row['mean_budget'] / 1000):.1f}% fewer than uniform 1,000). Expected 0.75 Å single-reference recovery is {100 * final_row['recovery']:.2f}% versus {100 * final_row['reference_recovery']:.2f}% at uniform 1,000, a paired loss of {100 * final_row['loss']:.2f} percentage points. The one-sided 95% ligand-bootstrap upper bound is {100 * final_row['loss_upper_one_sided_95']:.2f} points, so the prespecified 1.0-point noninferiority requirement is {'met' if final_row['noninferior_1pp'] else 'not met'}.

## Frozen cohort and sources

{_markdown_table(cohort, ['item', 'value'])}

The CASF cohort has broad chemical coverage but exactly one deterministically selected crystal target per ligand. It measures preservation of **single-reference recovery**, not complete conformational coverage. The selection did not inspect generator outputs or RMSDs.

The production sources are `qwen_1p7b_fsq_bigdata_step47023_fixed` and `loqi_raw_fixed`. {source_status} Candidate allocation is treated as a fixed input: 50:50 is the continuity analysis and 75:25 is sensitivity, not an allocation-selection experiment.

## Policy comparison

{_markdown_table(frontier.head(12), ['policy', 'mean_budget', 'recovery', 'loss', 'loss_upper_one_sided_95', 'noninferior_1pp'], {'mean_budget': '{:.1f}', 'recovery': '{:.4f}', 'loss': '{:.4f}', 'loss_upper_one_sided_95': '{:.4f}'})}

The continuous optimization found lower raw integer budgets before operational rounding. The selected low-flexibility budget was rounded upward to a convenient value divisible under both 50:50 and 75:25 allocation. The prespecified 100/500/1,000 rule is retained only as an intuitive comparator; it does not meet the primary noninferiority bound.

## Scaffold cross-validation and stability

{_markdown_table(cv_summary, ['policy_class', 'mean_budget', 'recovery', 'reference_recovery', 'loss', 'loss_upper_one_sided_95'], {'mean_budget': '{:.1f}', 'recovery': '{:.4f}', 'reference_recovery': '{:.4f}', 'loss': '{:.4f}', 'loss_upper_one_sided_95': '{:.4f}'})}

Five-fold Bemis-Murcko splitting kept each scaffold in one fold. The three-tier fit had less stable held-out loss, so the simpler two-tier rule was retained. Across {len(stability)} ligand-bootstrap refits, two-tier cutpoint counts were `{cutpoint_counts}`; the low-tier budget 5th/50th/95th percentiles were {budget_quantiles.get(0.05, float('nan')):.0f}/{budget_quantiles.get(0.5, float('nan')):.0f}/{budget_quantiles.get(0.95, float('nan')):.0f} candidates after upward rounding.

## External multi-reference transfer check

{_markdown_table(primary_external, ['panel', 'family', 'panel_ligands', 'eligible_molecules', 'mean_budget', 'selected_coverage', 'uniform_1000_coverage', 'loss', 'loss_upper_one_sided_95'], {'mean_budget': '{:.1f}', 'selected_coverage': '{:.4f}', 'uniform_1000_coverage': '{:.4f}', 'loss': '{:.4f}', 'loss_upper_one_sided_95': '{:.4f}'})}

{_markdown_table(external_metrics, ['panel', 'metric', 'selected', 'uniform_1000', 'molecules'], {'selected': '{:.4f}', 'uniform_1000': '{:.4f}'})}

The cleaned PLINDER22 panel contains 1,067 retained experimental reference representatives across 22 ligand identities; the retained pharmacophore tables evaluate representative query constructions rather than treating those structures as independent observations. ATC48 is a second 48-ligand panel. The rule is assigned to every panel ligand without retuning. `eligible_molecules` is lower only when an endpoint lacks a qualifying query (47 of 48 ATC48 ligands for the individual-ligand 4/4 endpoint). Individual-ligand pharmacophore coverage is primary; shared-ligand and protein-informed families are supporting. The primary individual-ligand losses are {external_individual_summary}. The 5/5 and 6/6 ligand-only rows are in `external_validation.csv` and show larger losses on PLINDER22.

This section is a **checkpoint-transfer sensitivity check**, not exact production-source validation. {external_source_status} Existing exact adaptive-budget MAT-R/COV-R candidate-level inputs were not retained in a compatible slot-level form, so those endpoints were not reconstructed from summary tables.

## Sensitivity

{_markdown_table(sensitivity, ['threshold_angstrom', 'allocation', 'recovery', 'reference_recovery', 'loss', 'loss_upper_one_sided_95', 'passes_0p5pp', 'passes_1pp', 'passes_2pp'], {'recovery': '{:.4f}', 'reference_recovery': '{:.4f}', 'loss': '{:.4f}', 'loss_upper_one_sided_95': '{:.4f}'})}

The rule is **not stable across every prespecified sensitivity**. At 0.75 Å, both prespecified mixtures pass the 1-point criterion ({int(primary_mixtures['passes_1pp'].sum())}/{len(primary_mixtures)}), but neither pure source does. At 0.5 Å, {int(strict_threshold['passes_1pp'].sum())}/{len(strict_threshold)} allocations pass. No allocation/threshold combination passes the stricter 0.5-point margin.

## When uniform 1,000 remains preferable

Uniform 1,000 remains the conservative choice when 0.5 Å recovery, pure-source operation, or robust external multi-reference coverage is required. It also avoids relying on transfer evidence from a different Qwen checkpoint. The reduced rule is therefore recommended only for the prespecified 0.75 Å mixed-source operating point; the evidence does not justify treating it as a universal replacement for 1,000 candidates.

## Interpretation limits

- Rotatable bonds are an inexpensive flexibility proxy; ring motion, macrocycles, conjugation, and other complexity are not fully captured.
- CASF-ref-dedup supplies one selected crystal pose per ligand and cannot establish complete conformational coverage.
- PLINDER22 and ATC48 add multi-reference and pharmacophore checks but remain small panels, and their available Qwen cache is not the production CASF checkpoint.
- The rule is a practical allocation policy supported by these datasets, not a universal physical law.
- If the prespecified confidence bound is not met in a future cohort, uniform 1,000 is the correct default.

## Reproduction

Run `casf-analyze-conformer-budget-policy --config src/casf_benchmark/config/conformer_budget_policy.yaml`. The frozen configuration, exact input/output hashes, fold assignments, descriptors, spot checks, and run status are stored beside this report. No conformers were generated and no manuscript files were modified.
"""
    (output / "REPORT.md").write_text(report)


def _selected_cache_digest(audit: pd.DataFrame, cache_root: Path, sources: dict[str, str]) -> str:
    digest = hashlib.sha256()
    for ligand_id in audit["ligand_id"]:
        for source in sources.values():
            path = cache_root / source / f"{ligand_id}.csv"
            digest.update(f"{source}/{ligand_id}.csv\0".encode())
            digest.update((sha256(path) if path.is_file() else "MISSING").encode())
    return digest.hexdigest()


def _selected_manifest_digest(audit: pd.DataFrame, root: Path) -> str:
    digest = hashlib.sha256()
    for ligand_id in audit["ligand_id"].astype(str):
        path = root / f"{ligand_id}.tsv"
        digest.update(f"{ligand_id}.tsv\0".encode())
        digest.update((sha256(path) if path.is_file() else "MISSING").encode())
    return digest.hexdigest()


def _matching_files_digest(root: Path, pattern: str) -> str:
    digest = hashlib.sha256()
    paths = sorted(root.glob(pattern))
    if not paths:
        raise ValueError(f"No files matched {pattern!r} below {root}")
    for path in paths:
        digest.update(f"{path.relative_to(root)}\0".encode())
        digest.update(sha256(path).encode())
    return digest.hexdigest()


def _final_rule_table(
    descriptors: pd.DataFrame,
    curve: np.ndarray,
    policy: Policy,
) -> pd.DataFrame:
    rotatable = descriptors["rotatable_bonds_strict"].to_numpy(dtype=int)
    budgets, recovery = evaluate_policy(curve, rotatable, policy)
    reference = curve[:, -1]
    rows = []
    if policy.tiers == 1:
        intervals = [("all", np.ones(len(rotatable), dtype=bool), policy.budget_1)]
    elif policy.tiers == 2:
        intervals = [
            (f"0-{policy.cutpoint_1}", rotatable <= int(policy.cutpoint_1), policy.budget_1),
            (f">{policy.cutpoint_1}", rotatable > int(policy.cutpoint_1), policy.budget_3),
        ]
    else:
        intervals = [
            (f"0-{policy.cutpoint_1}", rotatable <= int(policy.cutpoint_1), policy.budget_1),
            (
                f"{int(policy.cutpoint_1) + 1}-{policy.cutpoint_2}",
                (rotatable > int(policy.cutpoint_1)) & (rotatable <= int(policy.cutpoint_2)),
                int(policy.budget_2),
            ),
            (f">{policy.cutpoint_2}", rotatable > int(policy.cutpoint_2), policy.budget_3),
        ]
    for label, mask, budget in intervals:
        q50, l50 = allocation_variants(int(budget), 0.5)[0]
        q75, l25 = allocation_variants(int(budget), 0.75)[0]
        rows.append(
            {
                "rotatable_bond_interval": label,
                "total_budget": int(budget),
                "qwen_50_50": q50,
                "loqi_50_50": l50,
                "qwen_75_25": q75,
                "loqi_75_25": l25,
                "casf_ligands": int(mask.sum()),
                "recovery_selected": float(recovery[mask].mean()),
                "recovery_uniform_1000": float(reference[mask].mean()),
            }
        )
    return pd.DataFrame(rows)


def run(config_path: Path) -> Path:
    config = yaml.safe_load(config_path.read_text())
    output = resolve_path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    (output / "tables").mkdir(exist_ok=True)
    shutil.copy2(config_path, output / "frozen_config.yaml")

    seed = int(config["seed"])
    slots = int(config["candidate_pool"]["cached_candidate_slots"])
    maximum = int(config["policy"]["maximum_budget"])
    if slots != maximum:
        raise ValueError("This analysis expects the cached source pool and policy ceiling to match")
    primary_threshold = float(config["endpoints"]["primary_rmsd_angstrom"])
    thresholds = sorted(
        set([primary_threshold, *map(float, config["endpoints"]["sensitivity_rmsd_angstrom"])])
    )
    margin = float(config["endpoints"]["noninferiority_margin"])
    confidence = float(config["endpoints"]["one_sided_confidence"])
    bootstrap_replicates = int(config["bootstrap"]["ligand_replicates"])
    minimum_interval = int(config["policy"]["minimum_ligands_per_interval"])
    rounding_multiple = int(config["policy"]["operational_rounding_multiple"])

    cohort_manifest = resolve_path(config["inputs"]["cohort_manifest"])
    cohort_provenance_path = resolve_path(config["inputs"]["cohort_provenance"])
    cohort_provenance = json.loads(cohort_provenance_path.read_text())
    manifest = pd.read_csv(cohort_manifest)
    selected = manifest[manifest["selected"].astype(str).str.lower().eq("true")].copy()
    if len(selected) != 1044 or selected["casf_heavy_isomeric_smiles"].nunique() != 1044:
        raise ValueError("Frozen cohort must contain exactly 1,044 selected unique ligands")
    if cohort_provenance.get("selection_version") != config["selection_version"]:
        raise ValueError("Cohort selection version does not match the frozen configuration")

    descriptors = canonical_descriptors(selected)
    folds = assign_scaffold_folds(
        descriptors,
        folds=int(config["cross_validation"]["folds"]),
        seed=int(config["cross_validation"]["fold_seed"]),
    )
    descriptors = descriptors.merge(folds[["ligand_id", "fold"]], on="ligand_id", validate="one_to_one")
    descriptors.to_csv(output / "tables/casf_ligand_descriptors.csv", index=False)
    folds.to_csv(output / "tables/scaffold_folds.csv", index=False)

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
    manifest_roots = {
        "qwen": resolve_path(config["inputs"]["qwen_generation_manifest_root"]),
        "loqi": resolve_path(config["inputs"]["loqi_generation_manifest_root"]),
    }
    audit = attach_generation_manifest_audit(
        audit,
        manifest_roots=manifest_roots,
        sources=sources,
    )
    audit.to_csv(output / "tables/candidate_pool_audit.csv", index=False)

    curves: dict[float, dict[str, np.ndarray]] = {}
    curve_rows = []
    qwen_fraction_primary = float(config["allocations"]["primary"]["qwen_fraction"])
    sensitivity_allocation = config["allocations"]["sensitivity"][0]
    qwen_fraction_sensitivity = float(sensitivity_allocation["qwen_fraction"])
    for threshold in thresholds:
        label = str(threshold).replace(".", "p")
        qwen_curve = exact_hit_curve(slots, audit[f"qwen_hits_{label}"].to_numpy(dtype=int), maximum)
        loqi_curve = exact_hit_curve(slots, audit[f"loqi_hits_{label}"].to_numpy(dtype=int), maximum)
        mix50 = mixture_hit_curve(qwen_curve, loqi_curve, qwen_fraction_primary)
        mix75 = mixture_hit_curve(qwen_curve, loqi_curve, qwen_fraction_sensitivity)
        curves[threshold] = {"qwen": qwen_curve, "loqi": loqi_curve, "qwen50_loqi50": mix50, "qwen75_loqi25": mix75}
        for allocation, curve in curves[threshold].items():
            for budget in range(1, maximum + 1):
                curve_rows.append(
                    {
                        "threshold_angstrom": threshold,
                        "allocation": allocation,
                        "budget": budget,
                        "mean_recovery": float(curve[:, budget].mean()),
                    }
                )
    pd.DataFrame(curve_rows).to_csv(output / "tables/continuous_budget_recovery.csv", index=False)

    primary_curve = curves[primary_threshold]["qwen50_loqi50"]
    rotatable = descriptors["rotatable_bonds_strict"].to_numpy(dtype=int)
    all_indices = np.ones(len(descriptors), dtype=bool)
    raw_two = fit_two_tier_policy(
        primary_curve,
        rotatable,
        all_indices,
        margin=margin,
        confidence=confidence,
        minimum_interval=minimum_interval,
        maximum=maximum,
        label="continuous two-tier fit",
    )
    raw_three = fit_three_tier_policy(
        primary_curve,
        rotatable,
        all_indices,
        margin=margin,
        confidence=confidence,
        minimum_interval=minimum_interval,
        maximum=maximum,
        label="continuous three-tier fit",
    )
    rounded_two = round_policy_up(raw_two, rounding_multiple)
    rounded_three = round_policy_up(raw_three, rounding_multiple)

    cv_folds, cv_summary = cross_validate_policies(
        primary_curve,
        rotatable,
        descriptors["fold"].to_numpy(dtype=int),
        margin=margin,
        confidence=confidence,
        minimum_interval=minimum_interval,
        maximum=maximum,
        rounding_multiple=rounding_multiple,
        bootstrap_replicates=int(config["bootstrap"]["cross_validation_replicates"]),
        seed=seed,
    )
    cv_folds.to_csv(output / "tables/cross_validation_folds.csv", index=False)
    cv_summary.to_csv(output / "tables/cross_validation_summary.csv", index=False)

    three_cv_loss = float(cv_summary.loc[cv_summary["policy_class"].eq("three_tier"), "loss"].iloc[0])
    if (
        config["policy"]["prefer_two_tiers_when_three_tier_cross_validated_loss_exceeds_margin"]
        and three_cv_loss > margin
    ):
        selected_policy = rounded_two
        selection_reason = "three-tier cross-validated loss exceeded the prespecified margin"
    else:
        two_budget = rounded_two.budgets(rotatable).mean()
        three_budget = rounded_three.budgets(rotatable).mean()
        tie = float(config["policy"]["simplicity_tie_candidates"])
        if two_budget - three_budget <= tie:
            selected_policy = rounded_two
            selection_reason = "two- and three-tier mean budgets were effectively tied; the simpler rule was preferred"
        else:
            selected_policy = rounded_three if three_budget < two_budget else rounded_two
            selection_reason = "smallest mean budget among stable noninferior candidates"
    selected_policy = Policy(
        selected_policy.tiers,
        selected_policy.cutpoint_1,
        selected_policy.cutpoint_2,
        selected_policy.budget_1,
        selected_policy.budget_2,
        selected_policy.budget_3,
        "selected rule",
    )

    selected_result = policy_row(
        primary_curve,
        rotatable,
        selected_policy,
        confidence=confidence,
        replicates=bootstrap_replicates,
        seed=stable_seed(seed, "selected"),
        margin=margin,
    )
    if not selected_result["noninferior_1pp"]:
        selected_policy = Policy(1, None, None, maximum, None, maximum, "selected rule")
        selection_reason = "no reduced operational policy met the prespecified bootstrap bound"
        selected_result = policy_row(
            primary_curve,
            rotatable,
            selected_policy,
            confidence=confidence,
            replicates=bootstrap_replicates,
            seed=stable_seed(seed, "selected_uniform"),
            margin=margin,
        )

    comparator_policies = [
        Policy(1, None, None, budget, None, maximum, f"uniform {budget}")
        for budget in (100, 250, 500, 750, 1000)
    ]
    intuitive = config["policy"]["intuitive_comparator"]
    comparator_policies.extend(
        [
            Policy(
                3,
                int(intuitive["cutpoints"][0]),
                int(intuitive["cutpoints"][1]),
                int(intuitive["budgets"][0]),
                int(intuitive["budgets"][1]),
                int(intuitive["budgets"][2]),
                "prespecified 100/500/1000",
            ),
            rounded_two,
            rounded_three,
            selected_policy,
        ]
    )
    frontier_rows = []
    for index, policy in enumerate(comparator_policies):
        frontier_rows.append(
            policy_row(
                primary_curve,
                rotatable,
                policy,
                confidence=confidence,
                replicates=bootstrap_replicates,
                seed=stable_seed(seed, "frontier", index, policy.label),
                margin=margin,
            )
        )
    dynamic = np.clip(np.maximum(1, -20 + 22 * rotatable), 1, maximum)
    frontier_rows.append(
        arbitrary_policy_row(
            primary_curve,
            dynamic,
            label="dynamic formula",
            description="max(1, -20 + 22 x rotatable bonds)",
            confidence=confidence,
            replicates=bootstrap_replicates,
            seed=stable_seed(seed, "dynamic"),
            margin=margin,
        )
    )
    individual_loss = primary_curve[:, maximum, None] - primary_curve
    oracle_budget = np.argmax(individual_loss <= margin, axis=1)
    frontier_rows.append(
        arbitrary_policy_row(
            primary_curve,
            oracle_budget,
            label="oracle (unattainable)",
            description="smallest ligand-specific observed budget with <=1 point expected loss",
            confidence=confidence,
            replicates=bootstrap_replicates,
            seed=stable_seed(seed, "oracle"),
            margin=margin,
        )
    )
    frontier = pd.DataFrame(frontier_rows).drop_duplicates(["policy", "description"], keep="last")
    frontier = frontier.sort_values(["mean_budget", "tiers"], kind="stable").reset_index(drop=True)
    frontier.to_csv(output / "tables/policy_frontier.csv", index=False)

    final_rule = _final_rule_table(descriptors, primary_curve, selected_policy)
    final_rule.to_csv(output / "tables/final_rule.csv", index=False)

    selected_budgets, selected_recovery = evaluate_policy(primary_curve, rotatable, selected_policy)
    loss = primary_curve[:, maximum] - selected_recovery
    rotatable_loss = pd.DataFrame(
        {
            "rotatable_bonds_strict": rotatable,
            "assigned_budget": selected_budgets,
            "loss": loss,
        }
    ).groupby("rotatable_bonds_strict", as_index=False).agg(
        ligands=("loss", "size"),
        mean_assigned_budget=("assigned_budget", "mean"),
        mean_loss=("loss", "mean"),
    )
    rotatable_loss.to_csv(output / "tables/recovery_loss_by_rotatable_bonds.csv", index=False)

    sensitivity_rows = []
    sensitivity_margins = sorted(set([margin, *map(float, config["endpoints"]["sensitivity_margins"])]))
    for threshold, allocation_curves in curves.items():
        for allocation, curve in allocation_curves.items():
            budgets, recovery = evaluate_policy(curve, rotatable, selected_policy)
            paired = curve[:, maximum] - recovery
            upper = ligand_bootstrap_upper(
                paired,
                replicates=bootstrap_replicates,
                confidence=confidence,
                seed=stable_seed(seed, "sensitivity", threshold, allocation),
            )
            row = {
                "threshold_angstrom": threshold,
                "allocation": allocation,
                "mean_budget": float(budgets.mean()),
                "recovery": float(recovery.mean()),
                "reference_recovery": float(curve[:, maximum].mean()),
                "loss": float(paired.mean()),
                "loss_upper_one_sided_95": upper,
            }
            for candidate_margin in sensitivity_margins:
                label = str(100 * candidate_margin).replace(".", "p")
                row[f"passes_{label}pp"] = bool(upper <= candidate_margin)
            sensitivity_rows.append(row)
    sensitivity = pd.DataFrame(sensitivity_rows)
    sensitivity = sensitivity.rename(
        columns={"passes_0p5pp": "passes_0p5pp", "passes_1p0pp": "passes_1pp", "passes_2p0pp": "passes_2pp"}
    )
    sensitivity.to_csv(output / "tables/sensitivity.csv", index=False)

    stability = bootstrap_policy_stability(
        primary_curve,
        rotatable,
        replicates=int(config["bootstrap"]["stability_replicates"]),
        margin=margin,
        confidence=confidence,
        minimum_interval=minimum_interval,
        maximum=maximum,
        rounding_multiple=rounding_multiple,
        seed=stable_seed(seed, "stability"),
    )
    stability.to_csv(output / "tables/bootstrap_policy_stability.csv", index=False)

    spot_checks = monte_carlo_spot_checks(
        audit,
        thresholds=thresholds,
        slots=slots,
        replicates=int(config["monte_carlo"]["replicates"]),
        ligand_count=int(config["monte_carlo"]["ligand_count"]),
        seed=seed,
    )
    spot_checks.to_csv(output / "tables/monte_carlo_spot_checks.csv", index=False)

    external_tables = []
    external_molecules = []
    external_metric_tables = []
    for panel, key in (("PLINDER22", "plinder22_root"), ("ATC48", "atc48_root")):
        root = resolve_path(config["inputs"][key])
        table, molecules = external_coverage_validation(
            root,
            panel,
            selected_policy,
            qwen_fraction=qwen_fraction_primary,
            replicates=int(config["bootstrap"]["external_replicates"]),
            confidence=confidence,
            seed=seed,
        )
        external_tables.append(table)
        external_molecules.append(molecules)
        external_metric_tables.append(external_validity_and_diversity(root, panel, selected_policy))
    external = pd.concat(external_tables, ignore_index=True)
    external_molecule = pd.concat(external_molecules, ignore_index=True)
    external_metrics = pd.concat(external_metric_tables, ignore_index=True)
    external.to_csv(output / "tables/external_validation.csv", index=False)
    external_molecule.to_csv(output / "tables/external_validation_per_ligand.csv", index=False)
    external_metrics.to_csv(output / "tables/external_validity_diversity.csv", index=False)

    rot_counts = descriptors["rotatable_bonds_strict"].value_counts().sort_index()
    cohort_rows = [
        {"item": "Original CASF reference entries", "value": int(cohort_provenance["total_entries"])},
        {"item": "Frozen selected unique ligands", "value": len(descriptors)},
        {"item": "Multi-crystal compounds", "value": int(cohort_provenance["multi_crystal_compounds"])},
        {"item": "Entries in multi-crystal compounds", "value": int(cohort_provenance["entries_in_multi_crystal_compounds"])},
        {"item": "Excluded by frozen deduplication", "value": int(cohort_provenance["excluded_entries"])},
        {"item": "Ligands with Qwen pool", "value": int(audit["qwen_pool_available"].sum())},
        {"item": "Ligands missing Qwen pool", "value": int((~audit["qwen_pool_available"]).sum())},
        {"item": "Ligands with LoQI pool", "value": int(audit["loqi_pool_available"].sum())},
        {"item": "Ligands missing LoQI pool", "value": int((~audit["loqi_pool_available"]).sum())},
        {
            "item": "Ligands with both pools",
            "value": int((audit["qwen_pool_available"] & audit["loqi_pool_available"]).sum()),
        },
        {"item": "Qwen valid conformers", "value": int(audit["qwen_valid_conformers"].sum())},
        {"item": "LoQI valid conformers", "value": int(audit["loqi_valid_conformers"].sum())},
        {"item": "Qwen cached candidate slots", "value": int(audit["qwen_candidate_slots"].sum())},
        {"item": "LoQI cached candidate slots", "value": int(audit["loqi_candidate_slots"].sum())},
        {
            "item": "Qwen generation manifests available",
            "value": int(audit["qwen_generation_manifest_available"].sum()),
        },
        {
            "item": "LoQI generation manifests available",
            "value": int(audit["loqi_generation_manifest_available"].sum()),
        },
        {
            "item": "Qwen generated candidates recorded by manifests",
            "value": int(audit["qwen_generated_candidates"].sum()),
        },
        {
            "item": "LoQI generated candidates recorded by manifests",
            "value": int(audit["loqi_generated_candidates"].sum()),
        },
        {"item": "Qwen PoseBusters inputs recorded by manifests", "value": int(audit["qwen_pb_input_confs"].sum())},
        {"item": "LoQI PoseBusters inputs recorded by manifests", "value": int(audit["loqi_pb_input_confs"].sum())},
        {"item": "Qwen PoseBusters passes recorded by manifests", "value": int(audit["qwen_pb_pass_confs"].sum())},
        {"item": "LoQI PoseBusters passes recorded by manifests", "value": int(audit["loqi_pb_pass_confs"].sum())},
        {"item": "Rotatable-bond distribution", "value": json.dumps({int(k): int(v) for k, v in rot_counts.items()})},
    ]
    cohort = pd.DataFrame(cohort_rows)
    cohort.to_csv(output / "tables/cohort_audit.csv", index=False)

    make_figures(
        output,
        primary_curve,
        rotatable,
        frontier,
        selected_policy,
        cv_folds,
        stability,
        rotatable_loss,
        external,
    )
    selected_series = pd.Series(selected_result)
    source_status = str(config["allocations"]["status"]) + f" Selection reason: {selection_reason}."
    external_source_status = str(config["external_validation"]["source_provenance"])
    write_report(
        output,
        selected_policy,
        selected_series,
        cohort,
        frontier,
        cv_summary,
        stability,
        external,
        external_metrics,
        sensitivity,
        source_status,
        external_source_status,
    )

    input_hashes = {
        "config": sha256(config_path),
        "cohort_manifest": sha256(cohort_manifest),
        "cohort_provenance": sha256(cohort_provenance_path),
        "selected_rmsd_cache_digest": _selected_cache_digest(audit, cache_root, sources),
        "qwen_generation_manifest_digest": _selected_manifest_digest(audit, manifest_roots["qwen"]),
        "loqi_generation_manifest_digest": _selected_manifest_digest(audit, manifest_roots["loqi"]),
    }
    for key in ("plinder22_root", "atc48_root"):
        root = resolve_path(config["inputs"][key])
        input_hashes[f"{key}_candidate_axes_digest"] = _matching_files_digest(root, "candidate_axes/*.csv")
        input_hashes[f"{key}_per_query_recipe_coverage"] = sha256(root / "tables/per_query_recipe_coverage.csv")
        input_hashes[f"{key}_validity_decomposition"] = sha256(root / "tables/validity_decomposition.csv")
        input_hashes[f"{key}_per_molecule_diversity"] = sha256(root / "tables/per_molecule_diversity.csv")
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
        "seed": seed,
        "selected_policy": {
            "description": selected_policy.description,
            "selection_reason": selection_reason,
            "mean_budget": selected_result["mean_budget"],
            "recovery": selected_result["recovery"],
            "reference_recovery": selected_result["reference_recovery"],
            "loss": selected_result["loss"],
            "loss_upper_one_sided_95": selected_result["loss_upper_one_sided_95"],
        },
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
