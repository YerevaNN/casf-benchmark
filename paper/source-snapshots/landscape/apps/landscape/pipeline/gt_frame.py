#!/usr/bin/env python3
"""A second embedding per molecule, anchored on the reference set.

The existing coordinates come from a landmark set pooled over all 7 sources, so
ground truth contributes only 5-14% of it and the axes end up explaining the
generated conformers' (much larger) variance. This builds the complementary
frame: classical MDS on the REFERENCE conformers alone, then every generated
conformer projected into it by the same Landmark-MDS extension.

Reading it: the axes are now "the molecule's real conformational space". The
reference cloud fills the frame and methods sprawl outside it, which is the
honest geometry for the question "did they stay on the manifold".

Caveat recorded with the data: a conformer far outside the reference manifold is
an extrapolation from it, so its position is less trustworthy the further out it
sits -- exactly the opposite of the pooled frame's bias.
"""
from __future__ import annotations

import json, pickle, sys, time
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
GT_LANDMARK_CAP = 150     # bounds the GTxGT matrix; most molecules are under it anyway
WORKERS = 23

GENS: dict = {}
GT: dict = {}


def rmsd(a, b) -> float:
    """GetBestRMS on pre-stripped mols. metrics.best_aligned_rmsd re-strips both
    arguments on every call, which at ~900k calls per molecule dominates the run."""
    if a.GetNumAtoms() != b.GetNumAtoms():
        return float("nan")
    try:
        return float(rdMolAlign.GetBestRMS(a, b, prbId=0, refId=0))
    except Exception:
        return float("nan")


def mds_basis(D: np.ndarray, k: int):
    n = D.shape[0]
    D2 = D ** 2
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ D2 @ J
    B = (B + B.T) / 2
    vals, vecs = np.linalg.eigh(B)
    order = np.argsort(vals)[::-1]
    pos = np.clip(vals, 0, None)
    lam = np.clip(vals[order[:k]], 1e-9, None)
    V = vecs[:, order[:k]]
    var2 = float(pos[order[:2]].sum() / pos.sum()) if pos.sum() > 0 else 0.0
    return V, lam, D2.mean(axis=0), var2


def frame_for_molecule(smiles: str):
    t0 = time.time()
    refs_all = [M.mol_no_h(m) for m in GT[smiles]["confs"]]
    refs = M.sample_mols(refs_all, cap=GT_LANDMARK_CAP)
    L = len(refs)

    D = np.zeros((L, L))
    for i in range(L):
        for j in range(i + 1, L):
            v = rmsd(refs[i], refs[j])
            D[i, j] = D[j, i] = v if np.isfinite(v) else 0.0
    V, lam, d2mean, var2 = mds_basis(D, 3)
    basis = (V / np.sqrt(lam)).T

    def project(d):
        finite = np.isfinite(d)
        if not finite.all():
            d = d.copy()
            d[~finite] = (d[finite].max() if finite.any() else 1.0) * 5.0
        return 0.5 * (basis @ (d2mean - d ** 2))

    # reference conformers: ALL of them, projected through the same basis so the
    # landmark subset and the rest live in one frame
    xs, ys, zs, codes = [], [], [], []
    for m in refs_all:
        p = project(np.array([rmsd(m, r) for r in refs], dtype=float))
        xs.append(round(float(p[0]), 2)); ys.append(round(float(p[1]), 2))
        zs.append(round(float(p[2]), 2)); codes.append(0)

    for ci, key in enumerate(METHOD_KEYS, start=1):
        for m in map(M.mol_no_h, GENS[key][smiles]):
            p = project(np.array([rmsd(m, r) for r in refs], dtype=float))
            xs.append(round(float(p[0]), 2)); ys.append(round(float(p[1]), 2))
            zs.append(round(float(p[2]), 2)); codes.append(ci)

    print(f"  {smiles[:26]:28s} {L:4d} ref landmarks, {len(xs):5d} placed, "
          f"2D var {var2:.0%}, {time.time()-t0:4.0f}s", flush=True)
    return smiles, {"s": codes, "x": xs, "y": ys, "z": zs}, var2, L


def main():
    global GENS, GT
    GT = pickle.load(GT_PICKLE.open("rb"))
    for k, d in METHODS.items():
        GENS[k] = pickle.load((d / "generation_results.pickle").open("rb"))
    data = json.loads(JF.read_text())
    order = [m["smiles"] for m in data["molecules"]]
    print(f"{len(order)} molecules, {WORKERS} processes", flush=True)

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        results = {s: (p, v, L) for s, p, v, L in ex.map(frame_for_molecule, order)}
    print(f"done in {time.time()-t0:.0f}s", flush=True)

    for mol in data["molecules"]:
        pts, var2, L = results[mol["smiles"]]
        assert len(pts["s"]) == len(mol["pts"]["s"]), mol["formula"]
        mol["gt_pts"] = pts
        mol["gt_variance_2d"] = round(var2, 4)
        mol["gt_landmarks"] = L
    data["gt_frame_note"] = ("gt_pts: classical MDS on the reference conformers alone, all other "
                             "conformers projected into that frame; index-aligned with pts")
    JF.write_text(json.dumps(data, separators=(",", ":")))
    print(f"wrote {JF} ({JF.stat().st_size/1024/1024:.1f} MB)")


if __name__ == "__main__":
    main()
