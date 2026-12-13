#!/usr/bin/env python3
"""Re-fit both MDS frames and the clustering on the deduplicated reference set.

The deduplicated view first reused the full set's coordinates, on the argument
that one shared frame makes the two reference sets directly comparable. That is
true but it is not accurate: three displayed quantities are built FROM the
reference conformers and so should move when the reference set changes.

  pooled frame   its landmark set is 70 per source, and the "gt" 70 were sampled
                 from the full ensemble -- re-sampled here from the kept
                 references only, which changes the basis and every projection.
  n_clusters     greedy 0.75 A clustering runs over that same landmark set.
  gt frame       the basis IS the reference conformers; re-fitted outright.

Everything else was already exact: nn_ref was recomputed against the kept
references in dedup_refs.py, and cov-r / AMR-R subset from stored per-reference
distances.

Stores dedup.pts / dedup.gt_pts as bare x/y arrays, index-aligned with mol.pts,
so the page switches frames by swapping arrays. Filtered-out references are
still projected -- they hold their slot in the arrays and the page skips them.
"""
from __future__ import annotations

import itertools, json, pickle, random, sys, time
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

import numpy as np

REPO = Path("/mnt/weka/vtarasov/code/casf-benchmark")
sys.path.insert(0, str(REPO / "src"))
from rdkit import RDLogger  # noqa: E402
from rdkit.Chem import rdMolAlign  # noqa: E402

from casf_benchmark.analysis import metrics as M  # noqa: E402

RDLogger.DisableLog("rdApp.*")

GT_PICKLE = Path("/mnt/weka/vtarasov/druglike_smi.pickle")
OTS = Path("/mnt/weka/mbedrosian/codex_dir/druglike_off_the_shelf/gen_results")
_HERE = Path(__file__).resolve().parent
BUILD = Path(os.environ.get("LANDSCAPE_BUILD", _HERE.parent / "build"))
BUILD.mkdir(parents=True, exist_ok=True)
JF = BUILD / "real_diversity_data.json"

METHODS = {
    "qwen":      Path("/mnt/weka/vtarasov/outputs/outputs/gen_results/"
                      "20260901_144405_qw1700_fsq_bigdata_step-47023-hf_druglike"),
    "loqi":      OTS / "loqi_druglike",
    "flowr":     Path("/mnt/weka/vtarasov/code/flowr_root/gen_results/flowr_druglike"),
    "nextmol":   OTS / "nextmol_dmt_l_druglike",
    "torsional": OTS / "torsional_diffusion_druglike",
    "mcf":       OTS / "mcf_drugs_l_druglike",
    # second Qwen: the stereo-filtered variant, so every molecule gets one
    # prompt's worth of conformers like the other methods
    "qwen600":   Path("/mnt/weka/vtarasov/outputs/outputs/gen_results/"
                      "20261026_001527_qw600_casf_dedup_binned_pm12_"
                      "step-64000-hf_druglike_one_prompt"),
    # v2 pretraining runs; no Bortezomib, so the shared
    # molecule set drops to 22
    "qwen_v2_b06": Path(
        "/mnt/weka/mbedrosian/pharma_generation_analysis/v2_binned_pm12_step66057/gen_results/qwen_0p6b_v2_binned_pm12_step66057_plinder"),
    "qwen_v2_b17": Path(
        "/mnt/weka/mbedrosian/pharma_generation_analysis/v2_1p7b_binned_pm12_step66057/gen_results/qwen_1p7b_v2_binned_pm12_step66057_plinder"),
    "qwen_v2_f06": Path(
        "/mnt/weka/mbedrosian/pharma_generation_analysis/v2_fsq_step41054_corrected/gen_results/qwen_0p6b_v2_fsq_step41054_plinder"),
    "qwen_v2_c17": Path(
        "/mnt/weka/mbedrosian/pharma_generation_analysis/v2_1p7b_coordtoken_step41054/gen_results/qwen_1p7b_v2_coordtoken_step41054_plinder"),
}
METHOD_KEYS = list(METHODS)

CLUSTER_THRESHOLD = 0.75
POOL_CAP = 70            # landmarks per source, as in real_diversity_full.py
GT_LANDMARK_CAP = 150    # as in gt_frame.py
WORKERS = 22

GENS: dict = {}
GT: dict = {}
KEEP: dict = {}


def rmsd(a, b) -> float:
    """GetBestRMS on pre-stripped mols; metrics.best_aligned_rmsd re-strips both
    arguments every call, which dominates at ~3M calls per molecule."""
    if a.GetNumAtoms() != b.GetNumAtoms():
        return float("nan")
    try:
        return float(rdMolAlign.GetBestRMS(a, b, prbId=0, refId=0))
    except Exception:
        return float("nan")


def sample_indices(n: int, cap: int) -> list[int]:
    """metrics.sample_mols' selection, over positions."""
    if n <= cap:
        return list(range(n))
    return sorted(random.Random(M.RANDOM_SEED).sample(range(n), cap))


def distance_matrix(mols: list) -> np.ndarray:
    n = len(mols)
    D = np.zeros((n, n))
    bad = 0
    for i, j in itertools.combinations(range(n), 2):
        v = rmsd(mols[i], mols[j])
        if not np.isfinite(v):
            bad += 1; v = -1.0
        D[i, j] = D[j, i] = v
    if bad:
        D[D < 0] = (D[D >= 0].max() if (D >= 0).any() else 1.0) * 5.0
    return D


def landmark_basis(D: np.ndarray, k: int):
    n = D.shape[0]
    D2 = D ** 2
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ D2 @ J
    vals, vecs = np.linalg.eigh((B + B.T) / 2)
    order = np.argsort(vals)[::-1]
    pos = np.clip(vals, 0, None)
    top = order[:k]
    var = float(pos[top].sum() / pos.sum()) if pos.sum() > 0 else 0.0
    return vecs[:, top], np.clip(vals[top], 1e-9, None), D2.mean(axis=0), var


def greedy_clusters(D: np.ndarray, threshold: float) -> int:
    centers = []
    for i in range(D.shape[0]):
        if not centers:
            centers.append(i); continue
        d = [D[i, c] for c in centers]
        if d[int(np.argmin(d))] >= threshold:
            centers.append(i)
    return len(centers)


def projector(V, lam, d2mean):
    basis = (V / np.sqrt(lam)).T

    def project(d: np.ndarray) -> np.ndarray:
        finite = np.isfinite(d)
        if not finite.all():
            d = d.copy()
            d[~finite] = (d[finite].max() if finite.any() else 1.0) * 5.0
        return 0.5 * (basis @ (d2mean - d ** 2))
    return project


def work(smiles: str):
    t0 = time.time()
    gt_all = [M.mol_no_h(m) for m in GT[smiles]["confs"]]
    gens = {k: [M.mol_no_h(m) for m in GENS[k][smiles]] for k in METHOD_KEYS}
    gt_kept = [gt_all[i] for i in KEEP[smiles]]

    # every conformer, in the order mol.pts was built in -- references first
    # (filtered-out ones included, to hold their slot), then each method
    full = list(gt_all)
    for k in METHOD_KEYS:
        full += gens[k]

    # ---- pooled frame: 70 landmarks per source, "gt" drawn from the kept set --
    land = [gt_kept[i] for i in sample_indices(len(gt_kept), POOL_CAP)]
    for k in METHOD_KEYS:
        land += [gens[k][i] for i in sample_indices(len(gens[k]), POOL_CAP)]
    D = distance_matrix(land)
    V, lam, d2m, _ = landmark_basis(D, 3)
    var2 = landmark_basis(D, 2)[3]
    n_clusters = greedy_clusters(D, CLUSTER_THRESHOLD)
    proj = projector(V, lam, d2m)

    px, py = [], []
    for m in full:
        p = proj(np.array([rmsd(m, L) for L in land], dtype=float))
        px.append(round(float(p[0]), 2)); py.append(round(float(p[1]), 2))

    # ---- ground-truth frame: basis from the kept references alone ------------
    sel = sample_indices(len(gt_kept), GT_LANDMARK_CAP)
    sub = [gt_kept[i] for i in sel]
    Dg = distance_matrix(sub)
    Vg, lamg, d2mg, _ = landmark_basis(Dg, 3)
    gvar2 = landmark_basis(Dg, 2)[3]
    projg = projector(Vg, lamg, d2mg)

    gx, gy = [], []
    for m in full:
        p = projg(np.array([rmsd(m, L) for L in sub], dtype=float))
        gx.append(round(float(p[0]), 2)); gy.append(round(float(p[1]), 2))

    print(f"  {smiles[:26]:28s} {len(land):3d}+{len(sub):3d} landmarks, {len(full):5d} placed, "
          f"{n_clusters:4d} clusters, var {var2:.0%}/{gvar2:.0%}, {time.time()-t0:4.0f}s", flush=True)
    return smiles, {"pts": {"x": px, "y": py}, "gt_pts": {"x": gx, "y": gy},
                    "variance_2d": round(var2, 4), "gt_variance_2d": round(gvar2, 4),
                    "n_clusters": n_clusters, "n_landmarks": len(land)}


def main():
    global GENS, GT, KEEP
    GT = pickle.load(GT_PICKLE.open("rb"))
    for k, d in METHODS.items():
        GENS[k] = pickle.load((d / "generation_results.pickle").open("rb"))
    data = json.loads(JF.read_text())

    todo = []
    for mol in data["molecules"]:
        if mol.get("dedup"):
            KEEP[mol["smiles"]] = mol["dedup"]["ref_idx"]
            todo.append(mol["smiles"])
    print(f"re-fitting {len(todo)} molecules on their deduplicated reference sets", flush=True)

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        out = dict(ex.map(work, todo))
    print(f"done in {time.time()-t0:.0f}s\n", flush=True)

    shifts = []
    for mol in data["molecules"]:
        r = out.get(mol["smiles"])
        if not r:
            continue
        assert len(r["pts"]["x"]) == len(mol["pts"]["s"]), mol["formula"]
        mol["dedup"].update(r)
        label = mol.get("name") or mol.get("ccd") or mol.get("formula", "?")
        shifts.append((label, mol["n_clusters"], r["n_clusters"],
                       mol["variance_2d"], r["variance_2d"],
                       mol["gt_variance_2d"], r["gt_variance_2d"]))

    print(f"{'molecule':20s} {'clusters':>16s} {'pooled var2d':>16s} {'gt var2d':>16s}")
    for nm, c0, c1, v0, v1, g0, g1 in shifts:
        print(f"{nm[:20]:20s} {c0:6d} ->{c1:6d}   {v0:6.0%} ->{v1:6.0%}     {g0:6.0%} ->{g1:6.0%}")

    data["dedup_frames_note"] = (
        "dedup.pts / dedup.gt_pts: both MDS frames re-fitted on the deduplicated "
        "reference set (pooled landmarks re-sampled from the kept references; the "
        "ground-truth basis rebuilt from them). Bare x/y, index-aligned with pts.")
    JF.write_text(json.dumps(data, separators=(",", ":")))
    print(f"\nwrote {JF} ({JF.stat().st_size/1024/1024:.1f} MB)")


if __name__ == "__main__":
    main()
