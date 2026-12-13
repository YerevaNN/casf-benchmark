#!/usr/bin/env python3
"""Full-ensemble pass: every generated conformer placed in the shared MDS landscape.

An exact pairwise RMSD matrix over ~6,700 conformers per molecule is ~22M pairs
(~1 hour per molecule), so this uses Landmark MDS instead:

  1. Build an exact embedding from a landmark set (70 per source, ~490 points):
     full pairwise RMSD -> classical MDS -> greedy 0.75 A clustering.
  2. Project every remaining conformer into that same space using only its
     distances to the landmarks (de Silva & Tenenbaum out-of-sample extension,
     verified to reproduce landmark coordinates to ~1e-15).

Those landmark distances also give, for free and exactly over the full 1000
conformers, each method's nearest-ground-truth distance -- so off-manifold share
is no longer estimated from a 120-conformer sample.

RDKit's GetBestRMS holds the GIL (threads measured 3x SLOWER), so molecules are
fanned out across processes instead.
"""
from __future__ import annotations

import csv
import itertools
import json
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

import numpy as np

REPO = Path("/mnt/weka/vtarasov/code/casf-benchmark")
sys.path.insert(0, str(REPO / "src"))
from casf_benchmark.analysis import metrics as M  # noqa: E402
from rdkit.Chem import rdMolDescriptors  # noqa: E402

GT_PICKLE = Path("/mnt/weka/vtarasov/druglike_smi.pickle")
OTS = Path("/mnt/weka/mbedrosian/codex_dir/druglike_off_the_shelf/gen_results")
_HERE = Path(__file__).resolve().parent
BUILD = Path(os.environ.get("LANDSCAPE_BUILD", _HERE.parent / "build"))
BUILD.mkdir(parents=True, exist_ok=True)
OUT_JSON = BUILD / "real_diversity_data.json"

METHODS = {
    "qwen": {"display": "Qwen 1.7B FSQ",
             "dir": Path("/mnt/weka/vtarasov/outputs/outputs/gen_results/"
                         "20260901_144405_qw1700_fsq_bigdata_step-47023-hf_druglike"),
             "csv_sub": "eval_20260908_093046/rmsd_matrix.csv"},
    "loqi": {"display": "LoQI", "dir": OTS / "loqi_druglike",
             "csv_sub": "eval_covmat_075/rmsd_matrix.csv"},
    "flowr": {"display": "FlowR",
              "dir": Path("/mnt/weka/vtarasov/code/flowr_root/gen_results/flowr_druglike"),
              "csv_sub": "eval_covmat_075/rmsd_matrix.csv"},
    "nextmol": {"display": "NExT-Mol DMT-L", "dir": OTS / "nextmol_dmt_l_druglike",
                "csv_sub": "eval_covmat_075/rmsd_matrix.csv"},
    "torsional": {"display": "Torsional Diffusion", "dir": OTS / "torsional_diffusion_druglike",
                  "csv_sub": "eval_covmat_075/rmsd_matrix.csv"},
    "mcf": {"display": "MCF drugs-L", "dir": OTS / "mcf_drugs_l_druglike",
            "csv_sub": "eval_covmat_075/rmsd_matrix.csv"},
    # second Qwen: the stereo-filtered variant, so every molecule gets one
    # prompt's worth of conformers like the other methods
    "qwen600": {"display": "Qwen 0.6B Binned",
                "dir": Path("/mnt/weka/vtarasov/outputs/outputs/gen_results/"
                            "20261026_001527_qw600_casf_dedup_binned_pm12_"
                            "step-64000-hf_druglike_one_prompt"),
                "csv_sub": "eval_covmat_075/rmsd_matrix.csv"},
    # v2 pretraining runs; no Bortezomib, so the shared
    # molecule set drops to 22
    "qwen_v2_b06": {"display": "Qwen v2 0.6B Binned",
               "dir": Path(
                   "/mnt/weka/mbedrosian/pharma_generation_analysis/v2_binned_pm12_step66057/gen_results/qwen_0p6b_v2_binned_pm12_step66057_plinder"),
               "csv_sub": "eval_covmat_075/rmsd_matrix.csv"},
    "qwen_v2_b17": {"display": "Qwen v2 1.7B Binned",
               "dir": Path(
                   "/mnt/weka/mbedrosian/pharma_generation_analysis/v2_1p7b_binned_pm12_step66057/gen_results/qwen_1p7b_v2_binned_pm12_step66057_plinder"),
               "csv_sub": "eval_covmat_075/rmsd_matrix.csv"},
    "qwen_v2_f06": {"display": "Qwen v2 0.6B FSQ",
               "dir": Path(
                   "/mnt/weka/mbedrosian/pharma_generation_analysis/v2_fsq_step41054_corrected/gen_results/qwen_0p6b_v2_fsq_step41054_plinder"),
               "csv_sub": "eval_covmat_075/rmsd_matrix.csv"},
    "qwen_v2_c17": {"display": "Qwen v2 1.7B CoordToken",
               "dir": Path(
                   "/mnt/weka/mbedrosian/pharma_generation_analysis/v2_1p7b_coordtoken_step41054/gen_results/qwen_1p7b_v2_coordtoken_step41054_plinder"),
               "csv_sub": "eval_covmat_075/rmsd_matrix.csv"},
}
METHOD_KEYS = list(METHODS)

CLUSTER_THRESHOLD = 0.75
POOL_CAP = 70    # landmarks per source -> ~490-point exact embedding
METRIC_CAP = 120  # diversity sampling, matches metrics.PAIRWISE_SAMPLE_CAP
WORKERS = 23

LEAD_SMILES = [
    "CCCCC[C@H](CC(=O)NO)C(=O)N[C@H](C(=O)N1CCC[C@H]1CO)C(C)C",
    "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1",
    "CC(C)Cn1c(=O)n(C)c(=O)c2nc[nH]c21",
]

GENS: dict = {}
GT: dict = {}
CSVS: dict = {}


# The v2 run directories belong to another user and are not writable, so their
# COV/MAT outputs were written to a local mirror keyed by catalog label.
EVAL_MIRROR = Path("/mnt/weka/vtarasov/code/casf-benchmark/data/results/druglike_v2_evals")
MIRROR_LABEL = {
    "qwen_v2_b06": "qwen_0p6b_v2_binned_pm12_step66057",
    "qwen_v2_b17": "qwen_1p7b_v2_binned_pm12_step66057",
    "qwen_v2_f06": "qwen_0p6b_v2_fsq_step41054",
    "qwen_v2_c17": "qwen_1p7b_v2_coordtoken_step41054",
}


def eval_csv(key, run_dir):
    """The run's COV/MAT CSV: its own eval directory, else the local mirror."""
    candidates = sorted(Path(run_dir).glob("eval_*"))
    for candidate in reversed(candidates):
        path = candidate / "rmsd_matrix.csv"
        if path.exists():
            return path
    if key in MIRROR_LABEL:
        mirrored = EVAL_MIRROR / MIRROR_LABEL[key] / "rmsd_matrix.csv"
        if mirrored.exists():
            return mirrored
    raise FileNotFoundError(f"no COV/MAT CSV for {key} under {run_dir}")


def load_csv(path: Path) -> dict:
    with path.open() as fh:
        return {row["geom_smiles"]: row for row in csv.DictReader(fh)}


def formula(mol) -> str:
    try:
        return rdMolDescriptors.CalcMolFormula(mol)
    except Exception:
        return "?"


def landmark_basis(D: np.ndarray, k: int):
    """Classical MDS on the landmark matrix, returning the projection basis."""
    n = D.shape[0]
    D2 = D ** 2
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ D2 @ J
    B = (B + B.T) / 2
    vals, vecs = np.linalg.eigh(B)
    order = np.argsort(vals)[::-1][:k]
    lam = np.clip(vals[order], 1e-9, None)
    V = vecs[:, order]
    variance = float(np.clip(vals, 0, None)[np.argsort(vals)[::-1][:k]].sum() /
                     np.clip(vals, 0, None).sum())
    return V, lam, D2.mean(axis=0), variance


def greedy_cluster_from_matrix(D: np.ndarray, threshold: float) -> tuple[list[int], list[int]]:
    assignments, centers = [], []
    for i in range(D.shape[0]):
        if not centers:
            centers.append(i); assignments.append(0); continue
        dists = [D[i, c] for c in centers]
        near = int(np.argmin(dists))
        if dists[near] < threshold:
            assignments.append(near)
        else:
            centers.append(i); assignments.append(len(centers) - 1)
    return assignments, centers


def build_distance_matrix(mols: list) -> np.ndarray:
    n = len(mols)
    D = np.zeros((n, n))
    bad = 0
    for i, j in itertools.combinations(range(n), 2):
        v = M.best_aligned_rmsd(mols[i], mols[j])
        if not np.isfinite(v):
            bad += 1; v = -1.0
        D[i, j] = D[j, i] = v
    if bad:
        D[D < 0] = (D[D >= 0].max() if (D >= 0).any() else 1.0) * 5.0
    return D


def analyze(smiles: str):
    t0 = time.time()
    gt_all = GT[smiles]["confs"]

    # ---- landmarks: exact embedding + clustering -------------------------
    landmarks = list(M.sample_mols(gt_all, cap=POOL_CAP))
    land_src = ["gt"] * len(landmarks)
    for key in METHOD_KEYS:
        c = M.sample_mols(GENS[key][smiles], cap=POOL_CAP)
        landmarks += c
        land_src += [key] * len(c)

    D = build_distance_matrix(landmarks)
    V, lam, d2mean, variance2d = landmark_basis(D, 3)
    _, _, _, variance_1_2 = landmark_basis(D, 2)
    assignments, _ = greedy_cluster_from_matrix(D, CLUSTER_THRESHOLD)
    n_clusters = max(assignments) + 1
    gt_land_idx = np.array([i for i, s in enumerate(land_src) if s == "gt"])
    basis = (V / np.sqrt(lam)).T

    # ---- project every conformer -----------------------------------------
    full = [("gt", m) for m in gt_all]
    for key in METHOD_KEYS:
        full += [(key, m) for m in GENS[key][smiles]]

    src_codes, cluster_ids, xs, ys, zs = [], [], [], [], []
    source_index = {"gt": 0, **{k: i + 1 for i, k in enumerate(METHOD_KEYS)}}
    off_within = {k: 0 for k in METHOD_KEYS}
    off_total = {k: 0 for k in METHOD_KEYS}
    nn_gt = {k: [] for k in METHOD_KEYS}

    for src, mol in full:
        d = np.array([M.best_aligned_rmsd(mol, L) for L in landmarks], dtype=float)
        finite = np.isfinite(d)
        if not finite.all():
            d[~finite] = (d[finite].max() if finite.any() else 1.0) * 5.0
        xyz = 0.5 * (basis @ (d2mean - d ** 2))
        near = int(np.argmin(d))
        src_codes.append(source_index[src])
        cluster_ids.append(assignments[near] if d[near] < CLUSTER_THRESHOLD else -1)
        xs.append(round(float(xyz[0]), 2))
        ys.append(round(float(xyz[1]), 2))
        zs.append(round(float(xyz[2]), 2))
        if src != "gt":
            gmin = float(d[gt_land_idx].min())
            nn_gt[src].append(gmin)
            off_total[src] += 1
            if gmin < CLUSTER_THRESHOLD:
                off_within[src] += 1

    clusters = []
    by_cluster: dict = {}
    for i, c in enumerate(assignments):
        by_cluster.setdefault(c, []).append(i)
    coords_land = np.array([0.5 * (basis @ (d2mean - D[i] ** 2)) for i in range(len(landmarks))])
    for cid in range(n_clusters):
        members = by_cluster.get(cid, [])
        counts = {"gt": 0, **{k: 0 for k in METHOD_KEYS}}
        for i in members:
            counts[land_src[i]] += 1
        pts = coords_land[members]
        clusters.append({
            "id": cid, "size": len(members), "counts": counts,
            "singleton": len(members) == 1,
            "x2": round(float(pts[:, 0].mean()), 3),
            "y2": round(float(pts[:, 1].mean()), 3),
            "z3": round(float(pts[:, 2].mean()), 3),
        })

    rep = gt_all[0]
    record = {
        "smiles": smiles,
        "formula": formula(rep),
        "num_heavy_atoms": rep.GetNumAtoms(),
        "n_gt": len(gt_all),
        "n_clusters": n_clusters,
        "n_landmarks": len(landmarks),
        "variance_2d": round(variance_1_2, 4),
        "variance_3d": round(variance2d, 4),
        "sources": ["gt"] + METHOD_KEYS,
        "counts_by_source": {"gt": len(gt_all),
                             **{k: len(GENS[k][smiles]) for k in METHOD_KEYS}},
        "pts": {"s": src_codes, "c": cluster_ids, "x": xs, "y": ys, "z": zs},
        "clusters": clusters,
    }

    # ---- per-method summary ----------------------------------------------
    gt_sample = M.sample_mols(gt_all, cap=METRIC_CAP)
    gt_div = M.pairwise_rmsd_stats(gt_sample, cap=METRIC_CAP)["pairwise_mean"]
    rows = [{
        "smiles": smiles, "formula": record["formula"],
        "num_heavy_atoms": record["num_heavy_atoms"], "model": "gt",
        "coverage": 1.0, "diversity_raw": gt_div, "diversity_onmanifold": gt_div,
        "offmanifold_share": 0.0, "n": len(gt_all),
    }]
    for key in METHOD_KEYS:
        mols = GENS[key][smiles]
        sample = M.sample_mols(mols, cap=METRIC_CAP)
        raw = M.pairwise_rmsd_stats(sample, cap=METRIC_CAP)["pairwise_mean"]
        # on-manifold subset, using each sampled conformer's true nearest-GT distance
        idx = {id(m): i for i, m in enumerate(mols)}
        on = [m for m in sample
              if id(m) in idx and idx[id(m)] < len(nn_gt[key])
              and nn_gt[key][idx[id(m)]] < CLUSTER_THRESHOLD]
        on_div = (M.pairwise_rmsd_stats(on, cap=METRIC_CAP)["pairwise_mean"]
                  if len(on) >= 2 else float("nan"))
        rows.append({
            "smiles": smiles, "formula": record["formula"],
            "num_heavy_atoms": record["num_heavy_atoms"], "model": key,
            "coverage": float(CSVS[key][smiles]["cov_r_075"]),
            "diversity_raw": raw, "diversity_onmanifold": on_div,
            "offmanifold_share": 1.0 - (off_within[key] / off_total[key] if off_total[key] else float("nan")),
            "nn_gt_median": round(float(np.median(nn_gt[key])), 3) if nn_gt[key] else None,
            "n": len(mols),
        })

    print(f"  {record['formula']:16s} {len(full):5d} conformers, {n_clusters:4d} clusters, "
          f"2D var {variance_1_2:.0%}, {time.time()-t0:.0f}s", flush=True)
    return record, rows


def main():
    global GENS, GT, CSVS
    print("loading...", flush=True)
    GT = pickle.load(GT_PICKLE.open("rb"))
    for key, spec in METHODS.items():
        GENS[key] = pickle.load((spec["dir"] / "generation_results.pickle").open("rb"))
        CSVS[key] = load_csv(eval_csv(key, spec["dir"]))
    common = [s for s in GT if all(s in GENS[k] and s in CSVS[k] for k in METHOD_KEYS)]
    leads = [s for s in LEAD_SMILES if s in common]
    ordered = leads + [s for s in common if s not in leads]
    print(f"{len(ordered)} molecules x {len(METHOD_KEYS)} methods, {WORKERS} processes", flush=True)

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        results = list(ex.map(analyze, ordered))
    print(f"done in {time.time()-t0:.0f}s", flush=True)

    molecules, summary = [], []
    for i, (rec, rows) in enumerate(results):
        rec["id"] = f"m{i}"
        molecules.append(rec)
        summary += rows

    out = {
        "cluster_threshold": CLUSTER_THRESHOLD,
        "cap": METRIC_CAP,
        "pool_cap": POOL_CAP,
        "full_ensemble": True,
        "n_molecules_total": len(molecules),
        "method_keys": METHOD_KEYS,
        "method_display": {k: v["display"] for k, v in METHODS.items()},
        "molecules": molecules,
        "summary": summary,
    }
    with OUT_JSON.open("w") as fh:
        json.dump(out, fh, separators=(",", ":"))
    print(f"wrote {OUT_JSON} ({OUT_JSON.stat().st_size/1024/1024:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
