"""Equal-budget diversity on a stratified subset of fixed source ensembles."""

import argparse
import json
import math
import multiprocessing
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from rdkit import Chem
from rdkit.Chem import TorsionFingerprints, rdMolAlign
from rdkit.ML.Cluster import Butina

from .combine_generations import QWEN
from .release_properties import _write_json
from .sample_generations import _checked, _export_rows


def _select(mols, source, seed, ordinary, large, controls):
    if not source["ligand_id"].equals(mols["ligand_id"]):
        raise ValueError("Population order differs")
    rng = np.random.default_rng(seed)
    available = np.minimum(mols["qwen_valid"].to_numpy(), mols["loqi_valid"].to_numpy())
    big = mols["total_atom_count"].to_numpy() >= 128
    rotors = mols["strict_rotatable_bonds"].to_numpy()
    ok = mols["templates_match_parent"].to_numpy()
    selected = []
    for label, mask, k, count in [
        ("main_lt128", ~big, 50, ordinary),
        ("main_ge128", big, 50, large),
        ("control_10", source["loqi_attempts"].to_numpy() == 10, 10, controls),
        ("control_1", source["loqi_attempts"].to_numpy() == 1, 1, controls),
    ]:
        eligible = ok & mask & (available >= k)
        pop = int(eligible.sum())
        if not count:
            continue
        if pop < count:
            raise ValueError(f"Too few eligible parents for {label}")
        # Proportional allocation with deterministic rounding across flexibility bins.
        groups = np.digitize(rotors, [3, 4, 5, 10, 20, 40])
        sizes = np.bincount(groups[eligible], minlength=7)
        targets = np.diff(np.r_[0, np.rint(np.cumsum(sizes) * count / pop).astype(int)])
        for b, n in enumerate(targets):
            if n:
                candidates = np.flatnonzero(eligible & (groups == b))
                for i in rng.choice(candidates, n, replace=False):
                    selected.append(
                        {
                            "ligand_id": mols["ligand_id"][int(i)].as_py(),
                            "stratum": label,
                            "rotatable_bonds": int(rotors[i]),
                            "total_atoms": int(
                                mols["total_atom_count"][int(i)].as_py()
                            ),
                            "k": k,
                            "bin_population": len(candidates),
                            "bin_sample": int(n),
                            "qwen": source["qwen_shard_id"][int(i)].as_py(),
                            "loqi": source["loqi_shard_id"][int(i)].as_py(),
                        }
                    )
    if len({r["ligand_id"] for r in selected}) != len(selected):
        raise ValueError("Panel contains duplicate ligands")
    return selected


def _read_selected(task):
    root, row, requests = task
    data = _checked(root / row["attempts_file"], row["sha256"])
    pf = pq.ParquetFile(pa.BufferReader(data))
    t = pf.read(columns=["ligand_id", "structural_valid"], use_threads=False)
    wanted = pa.array(list(requests))
    idx = pc.index_in(t["ligand_id"], value_set=wanted)
    mask = pc.and_(idx.is_valid(), t["structural_valid"])
    positions = np.flatnonzero(mask.to_numpy())
    codes = idx.take(positions).to_numpy()
    picks = []
    for j, (k, seed) in enumerate(requests.values()):
        choices = positions[codes == j]
        picks.extend(np.random.default_rng(seed).choice(choices, k, replace=False))
    rows = _export_rows(pf, row, np.sort(picks))
    result = {}
    xyz = rows["xyz"].chunk(0)
    values = xyz.values.values.to_numpy().reshape(-1, 3)
    offsets = xyz.offsets.to_numpy()
    codes = pc.dictionary_encode(rows["ligand_id"]).combine_chunks().indices.to_numpy()
    bounds = np.r_[0, np.flatnonzero(codes[1:] != codes[:-1]) + 1, len(codes)]
    for i in range(len(bounds) - 1):
        a, b = int(bounds[i]), int(bounds[i + 1])
        lid = rows["ligand_id"][a].as_py()
        if b - a != requests[lid][0] or lid in result:
            raise ValueError("Unexpected panel size")
        result[lid] = (
            rows["mol_block"][a].as_py(),
            values[offsets[a] : offsets[b]].reshape(b - a, -1, 3).copy(),
            rows["attempt_id"].slice(a, b - a).to_pylist(),
        )
    return row["generator"], result


def _heavy(block, coords):
    mol = Chem.MolFromMolBlock(block, removeHs=False)
    mol.RemoveAllConformers()
    for xyz in coords:
        c = Chem.Conformer(len(xyz))
        c.Set3D(True)
        c.SetPositions(xyz.astype(np.float64))
        mol.AddConformer(c, assignId=True)
    return Chem.RemoveAllHs(mol)


def expected_clusters(clusters, k, q_draw, l_draw):
    """Expected occupied pooled clusters under independent draws without replacement."""

    def miss(n, m):
        return math.comb(k - n, m) / math.comb(k, m)

    return sum(1.0 - miss(q, q_draw) * miss(l, l_draw) for q, l in clusters)


def _metrics(item):
    meta, q, l = item
    k = meta["k"]
    result = {**meta, "qwen_attempts": q[2], "loqi_attempts": l[2], "status": "ok"}
    mol = _heavy(q[0], q[1])
    second = _heavy(l[0], l[1])
    mapping = second.GetSubstructMatch(mol, useChirality=True)
    if not mapping or len(mapping) != second.GetNumAtoms():
        result["status"] = "map_failed"
        return result, []
    ordered = Chem.RenumberAtoms(second, mapping)
    for conf in ordered.GetConformers():
        mol.AddConformer(Chem.Conformer(conf), assignId=True)
    sym = len(mol.GetSubstructMatches(mol, uniquify=False, maxMatches=1025))
    result["possible_symmetry_cap"] = sym > 1024
    lower = rdMolAlign.GetAllConformerBestRMS(
        mol, numThreads=1, maxMatches=1024 if sym >= 256 else 256
    )
    if not np.isfinite(lower).all():
        raise ValueError("Nonfinite RMSD")
    i, j = np.tril_indices(2 * k, -1)
    matrix = np.zeros((2 * k, 2 * k))
    matrix[i, j] = lower
    matrix[j, i] = lower
    cross = matrix[:k, k:]
    result["qwen_to_loqi_mean_nearest_A"] = float(cross.min(axis=1).mean())
    result["loqi_to_qwen_mean_nearest_A"] = float(cross.min(axis=0).mean())
    result["tfd_status"] = "no_torsions"
    try:
        if any(TorsionFingerprints.CalculateTorsionLists(mol)):
            tfd = np.asarray(TorsionFingerprints.GetTFDMatrix(mol, useWeights=False))
            if not np.isfinite(tfd).all():
                raise ValueError("Undefined TFD")
            result["cross_tfd"] = float(tfd[(i >= k) & (j < k)].mean())
            if k > 1:
                result["qwen_tfd"] = float(tfd[i < k].mean())
                result["loqi_tfd"] = float(tfd[j >= k].mean())
            result["tfd_status"] = "ok"
    except (RuntimeError, ValueError, IndexError, ZeroDivisionError):
        result["tfd_status"] = "undefined"
    rows = []
    for cutoff in (0.5, 1.0, 1.5):
        r = {
            "ligand_id": meta["ligand_id"],
            "stratum": meta["stratum"],
            "threshold_A": cutoff,
            "qwen_covered_by_loqi": float((cross.min(axis=1) <= cutoff).mean()),
            "loqi_covered_by_qwen": float((cross.min(axis=0) <= cutoff).mean()),
        }
        if k > 1:
            clusters = Butina.ClusterData(
                lower, 2 * k, cutoff, isDistData=True, reordering=True
            )
            sizes = [
                (sum(t < k for t in group), sum(t >= k for t in group))
                for group in clusters
            ]
            r.update(
                shared=sum(a > 0 and b > 0 for a, b in sizes),
                qwen_only=sum(b == 0 for a, b in sizes),
                loqi_only=sum(a == 0 for a, b in sizes),
            )
            for method, sub in (("qwen", matrix[:k, :k]), ("loqi", matrix[k:, k:])):
                n = len(
                    Butina.ClusterData(
                        sub[np.tril_indices(k, -1)],
                        k,
                        cutoff,
                        isDistData=True,
                        reordering=True,
                    )
                )
                r[method + "_clusters"] = n
                r[method + "_redundancy"] = 1 - n / k
            for budget in (10, 20, 50):
                if budget <= k:
                    for name, nq in [
                        ("qwen", budget),
                        ("loqi", 0),
                        ("mixture", budget // 2),
                    ]:
                        r[f"expected_{name}_{budget}"] = expected_clusters(
                            sizes, k, nq, budget - nq
                        )
        rows.append(r)
    return result, rows


def _intervals(metrics, rows, seed):
    """Molecule bootstrap by size, rotor bin and cutoff. Keep singleton controls separate."""
    by_id = {r["ligand_id"]: r for r in metrics}
    groups = defaultdict(list)
    for row in rows:
        parent = by_id[row["ligand_id"]]
        if parent["possible_symmetry_cap"]:
            continue
        rotor_bin = int(np.digitize(parent["rotatable_bonds"], [3, 4, 5, 10, 20, 40]))
        groups[row["stratum"], rotor_bin, row["threshold_A"]].append(row)
    rng = np.random.default_rng(seed)
    output = []
    for (stratum, bin_id, cutoff), records in sorted(groups.items()):
        names = sorted(set(records[0]) - {"ligand_id", "stratum", "threshold_A"})
        values = np.asarray([[r[k] for k in names] for r in records], dtype=np.float64)
        n = len(values)
        mean = values.mean(axis=0)
        if n >= 20:
            weights = rng.multinomial(n, np.full(n, 1 / n), size=2000)
            low, high = np.quantile(weights @ values / n, [0.025, 0.975], axis=0)
        for j, name in enumerate(names):
            output.append(
                {
                    "stratum": stratum,
                    "rotors_min": [0, 3, 4, 5, 10, 20, 40][bin_id],
                    "threshold_A": cutoff,
                    "metric": name,
                    "molecules": n,
                    "mean": mean[j],
                    "ci_low": low[j] if n >= 20 else None,
                    "ci_high": high[j] if n >= 20 else None,
                }
            )
    return output


def _save(items, path):
    columns = sorted({k for r in items for k in r})
    table = pa.table({k: [r.get(k) for r in items] for k in columns})
    pq.write_table(table, path, compression="zstd")
    if not pq.read_table(path).equals(table):
        raise ValueError(f"Readback failed for {path}")


def run(args):
    if not (args.output / "COMPLETE").exists():
        raise ValueError("Incomplete properties")
    dest = args.output / "panel"
    dest.mkdir(exist_ok=True)
    root = Path(json.loads((args.output / "config.json").read_text())["root"])
    mols = pq.read_table(
        args.output / "molecules.parquet",
        columns=[
            "ligand_id",
            "strict_rotatable_bonds",
            "total_atom_count",
            "templates_match_parent",
            "qwen_valid",
            "loqi_valid",
        ],
    )
    source = pq.read_table(root / "molecules.parquet")
    shards = {
        r["shard_id"]: r for r in pq.read_table(root / "shards.parquet").to_pylist()
    }
    panel = _select(mols, source, args.seed, args.ordinary, args.large, args.controls)
    tasks = defaultdict(dict)
    for i, case in enumerate(panel):
        for j, g in enumerate(("qwen", "loqi")):
            tasks[case[g]][case["ligand_id"]] = (case["k"], [args.seed, i, j])
    pools = {QWEN: {}, "loqi": {}}
    with multiprocessing.get_context("spawn").Pool(
        args.workers, initializer=pa.set_cpu_count, initargs=(1,)
    ) as pool:
        for gen, group in pool.imap_unordered(
            _read_selected, ((root, shards[key], req) for key, req in tasks.items())
        ):
            pools[gen].update(group)
        print("Selected valid pairs", len(panel), flush=True)
        inputs = (
            (r, pools[QWEN][r["ligand_id"]], pools["loqi"][r["ligand_id"]])
            for r in panel
        )
        results = list(pool.imap(_metrics, inputs, chunksize=2))
    metrics = [r for r, _ in results]
    rows = [r for _, group in results for r in group]
    _save(metrics, dest / "paired_panel.parquet")
    _save(rows, dest / "cluster_summary.parquet")
    _save(_intervals(metrics, rows, args.seed), dest / "intervals.parquet")
    _write_json(
        dest / "dataset.json",
        {
            "seed": args.seed,
            "strata": Counter(r["stratum"] for r in metrics),
            "status": Counter(r["status"] for r in metrics),
            "tfd": Counter(r.get("tfd_status") for r in metrics),
            "possible_symmetry_cap": sum(
                r.get("possible_symmetry_cap", False) for r in metrics
            ),
        },
    )
    (dest / "COMPLETE").touch()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    for key, value in {
        "seed": 20261216,
        "ordinary": 9750,
        "large": 250,
        "controls": 1000,
        "workers": 16,
    }.items():
        parser.add_argument("--" + key, type=int, default=value)
    run(parser.parse_args())
