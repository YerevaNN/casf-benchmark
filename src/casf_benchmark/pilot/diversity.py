"""Nested-prefix diversity for raw conformer sets and Qwen/LoQI mixtures.

Prefixes are attempt indices, not a refilled success count. A missing or
failed attempt contributes no coordinates and is not replaced.
"""

from __future__ import annotations

import numpy as np

from casf_benchmark.pilot.qc import heavy_coords, kabsch_rmsd, parse_torsions

PREFIXES = (1, 5, 10, 25, 50, 100, 250, 500, 750, 1000)
MIXTURES = (
    (1000, 0),
    (750, 250),
    (500, 500),
    (250, 750),
    (0, 1000),
)
RMSD_THRESHOLDS = (0.5, 1.0, 1.5, 2.0)


def _circular_diff(left: float, right: float) -> float:
    delta = abs(left - right) % 360.0
    return min(delta, 360.0 - delta)


def torsion_deviation(
    left: np.ndarray,
    right: np.ndarray,
    torsions: list[tuple[int, int, int, int]],
) -> float | None:
    if not torsions:
        return None
    from casf_benchmark.pilot.qc import _dihedral

    deltas = []
    for torsion in torsions:
        a = _dihedral(left, torsion)
        b = _dihedral(right, torsion)
        if not np.isfinite(a) or not np.isfinite(b):
            continue
        deltas.append(_circular_diff(a, b))
    if not deltas:
        return None
    return float(np.mean(deltas))


def greedy_clusters(coords: list[np.ndarray], threshold: float) -> int:
    centers: list[np.ndarray] = []
    for coords_i in coords:
        if all(kabsch_rmsd(coords_i, center) > threshold for center in centers):
            centers.append(coords_i)
    return len(centers)


def prefix_coords(
    by_attempt: dict[int, np.ndarray | None],
    k: int,
    heavy_atom_count: int,
) -> list[np.ndarray]:
    selected = []
    for attempt_index in range(k):
        coords = by_attempt.get(attempt_index)
        if coords is None:
            continue
        heavy = heavy_coords(coords, heavy_atom_count)
        if heavy.shape[0] == heavy_atom_count and np.isfinite(heavy).all():
            selected.append(heavy)
    return selected


def summarize_pool(
    coords: list[np.ndarray],
    torsions: list[tuple[int, int, int, int]],
    *,
    pair_sample: int = 64,
    rng: np.random.Generator | None = None,
) -> dict[str, float | int | None]:
    """Sampled pairwise diversity and greedy cluster counts."""
    generator = rng or np.random.default_rng(0)
    n = len(coords)
    if n == 0:
        return {
            "n_conformers": 0,
            "mean_pairwise_rmsd": None,
            "mean_torsion_deviation": None,
            **{f"clusters_rmsd_{threshold:g}": 0 for threshold in RMSD_THRESHOLDS},
        }
    if n == 1:
        pair_rmsd = None
        pair_torsion = None
    else:
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        if len(pairs) > pair_sample:
            choice = generator.choice(len(pairs), size=pair_sample, replace=False)
            pairs = [pairs[int(index)] for index in choice]
        rmsds = [kabsch_rmsd(coords[i], coords[j]) for i, j in pairs]
        tors = [
            torsion_deviation(coords[i], coords[j], torsions)
            for i, j in pairs
        ]
        tors = [value for value in tors if value is not None]
        pair_rmsd = float(np.mean(rmsds))
        pair_torsion = float(np.mean(tors)) if tors else None
    # Cluster the prefix itself when it is small, otherwise a deterministic
    # 80-conformer subsample so the pilot can finish on one CPU.
    cluster_pool = coords
    if len(coords) > 80:
        pick = np.linspace(0, len(coords) - 1, 80, dtype=int)
        cluster_pool = [coords[int(index)] for index in pick]
    summary: dict[str, float | int | None] = {
        "n_conformers": n,
        "mean_pairwise_rmsd": pair_rmsd,
        "mean_torsion_deviation": pair_torsion,
    }
    for threshold in RMSD_THRESHOLDS:
        summary[f"clusters_rmsd_{threshold:g}"] = greedy_clusters(cluster_pool, threshold)
    return summary


def mixture_pool(
    qwen: dict[int, np.ndarray | None],
    loqi: dict[int, np.ndarray | None],
    qwen_k: int,
    loqi_k: int,
    heavy_atom_count: int,
) -> list[np.ndarray]:
    return prefix_coords(qwen, qwen_k, heavy_atom_count) + prefix_coords(
        loqi, loqi_k, heavy_atom_count
    )


def cross_method_overlap(
    qwen_coords: list[np.ndarray],
    loqi_coords: list[np.ndarray],
    threshold: float,
    *,
    max_pairs: int = 200,
) -> dict[str, float | None]:
    if not qwen_coords or not loqi_coords:
        return {"fraction_qwen_within_threshold_of_loqi": None, "pairs_compared": 0}
    hits = 0
    compared = 0
    for index, left in enumerate(qwen_coords[:max_pairs]):
        right = loqi_coords[index % len(loqi_coords)]
        compared += 1
        if kabsch_rmsd(left, right) <= threshold:
            hits += 1
    return {
        "fraction_qwen_within_threshold_of_loqi": hits / compared,
        "pairs_compared": compared,
        "threshold": threshold,
    }
