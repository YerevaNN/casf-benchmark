#!/usr/bin/env python3
"""A second reference set: the 0.05 A deduplicated PLINDER split.

/mnt/weka/mbedrosian/data/plinder/cleaned/split_by_molecule_dedup_0.05_anchor_triplet
holds one SDF per CCD code. Each record carries `reference_index`, which indexes
straight into GT[smiles]["confs"], and every record is a
`is_cluster_representative_rmsd0.05_symmetric` representative. Verified: the
conformer at each index matches the original to 1e-4 A (SDF coordinate rounding),
and sum(cluster_size) == n_gt for 20 of 22 molecules.

So the reference side needs NO new geometry -- it is an index subset, and the
coordinates already on the map are reused unchanged, which is what makes the two
reference sets directly comparable on one identical frame.

What does have to be recomputed is the PRECISION side. nn_ref (per generated
conformer, min RMSD to any reference) can only rise when references are removed,
and it is not derivable from the stored minimum. It is cheap, though: the
reference set shrinks by ~60%, so this run is smaller than the original one.

Recomputed exactly here:   nn_ref -> cov-p, AMR-P, the off-manifold gradient
Subset exactly from stored: nn_gen -> cov-r, AMR-R, the grey reference dots

Also reports, as a diagnostic, how far the ground-truth-anchored MDS basis would
move if it were re-fit on the deduplicated set, since the view keeps the original.
"""
from __future__ import annotations

import json, pickle, random, sys, time
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

import numpy as np

REPO = Path("/mnt/weka/vtarasov/code/casf-benchmark")
sys.path.insert(0, str(REPO / "src"))
from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem import rdMolAlign  # noqa: E402

from casf_benchmark.analysis import metrics as M  # noqa: E402
from distances import store_distance  # noqa: E402

RDLogger.DisableLog("rdApp.*")

SDF_DIR = Path("/mnt/weka/mbedrosian/data/plinder/cleaned/"
               "split_by_molecule_dedup_0.05_anchor_triplet")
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
THRESHOLD = 0.75
GT_LANDMARK_CAP = 150
WORKERS = 22

GENS: dict = {}
GT: dict = {}
KEEP: dict = {}


def sample_indices(n: int, cap: int) -> list[int]:
    """metrics.sample_mols' selection, expressed over positions so that the worker
    and the diagnostic below provably pick the same landmarks."""
    if n <= cap:
        return list(range(n))
    return sorted(random.Random(M.RANDOM_SEED).sample(range(n), cap))


def rmsd(a, b) -> float:
    if a.GetNumAtoms() != b.GetNumAtoms():
        return float("nan")
    try:
        return float(rdMolAlign.GetBestRMS(a, b, prbId=0, refId=0))
    except Exception:
        return float("nan")


def ccd_for(mol: dict, gt_row: dict) -> str:
    """The molecule's CCD code.

    Taken from the record when it carries one, otherwise derived from the
    ground-truth row by majority vote -- real_diversity_full.py does not write a
    `ccd` field, so depending on it makes this stage fail on a fresh rebuild.
    """
    if mol.get("ccd"):
        return str(mol["ccd"])
    codes = [c for c in (gt_row.get("ccds") or []) if c]
    return max(set(codes), key=codes.count) if codes else ""


def name_for(mol: dict, gt_row: dict) -> str:
    if mol.get("name"):
        return str(mol["name"])
    names = [n for n in (gt_row.get("names") or []) if n]
    return max(set(names), key=names.count) if names else mol.get("formula", "?")


def read_keep(ccd: str) -> list[int]:
    path = SDF_DIR / f"{ccd}.sdf"
    if not path.exists():
        return []
    idx = []
    for m in Chem.SDMolSupplier(str(path), removeHs=False):
        if m is not None and m.HasProp("reference_index"):
            idx.append(int(m.GetProp("reference_index")))
    return sorted(set(idx))


def mds_coords(D: np.ndarray, k: int = 2) -> np.ndarray:
    n = D.shape[0]
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ (D ** 2) @ J
    vals, vecs = np.linalg.eigh((B + B.T) / 2)
    order = np.argsort(vals)[::-1][:k]
    return vecs[:, order] * np.sqrt(np.clip(vals[order], 0, None))


def procrustes_disparity(A: np.ndarray, B: np.ndarray) -> float:
    """Residual after optimal translation/scale/rotation, in [0,1]. 0 = identical shape."""
    A = A - A.mean(0); B = B - B.mean(0)
    na, nb = np.linalg.norm(A), np.linalg.norm(B)
    if na == 0 or nb == 0:
        return float("nan")
    A, B = A / na, B / nb
    s = np.linalg.svd(A.T @ B, compute_uv=False).sum()
    return float(max(0.0, 1.0 - s ** 2))


def work(smiles: str):
    t0 = time.time()
    keep = KEEP[smiles]
    refs = [M.mol_no_h(GT[smiles]["confs"][i]) for i in keep]

    nn = {}
    for key in METHOD_KEYS:
        dists = []
        for g in map(M.mol_no_h, GENS[key][smiles]):
            best = np.inf
            for r in refs:
                v = rmsd(g, r)
                if np.isfinite(v) and v < best:
                    best = v
            dists.append(store_distance(best))
        nn[key] = dists

    # diagnostic: would the GT-anchored basis move if re-fit on this subset?
    sel = sample_indices(len(refs), GT_LANDMARK_CAP)
    L = len(sel)
    D = np.zeros((L, L))
    for i in range(L):
        for j in range(i + 1, L):
            v = rmsd(refs[sel[i]], refs[sel[j]])
            D[i, j] = D[j, i] = v if np.isfinite(v) else 0.0
    refit = mds_coords(D, 2)

    n = sum(len(v) for v in nn.values())
    print(f"  {smiles[:26]:28s} {len(refs):4d}/{len(GT[smiles]['confs']):4d} refs x {n:5d} gen "
          f"in {time.time()-t0:4.0f}s", flush=True)
    return smiles, nn, refit


def main():
    global GENS, GT, KEEP
    GT = pickle.load(GT_PICKLE.open("rb"))
    for k, d in METHODS.items():
        GENS[k] = pickle.load((d / "generation_results.pickle").open("rb"))
    data = json.loads(JF.read_text())

    covered = []
    labels = {}
    for mol in data["molecules"]:
        row = GT.get(mol["smiles"], {})
        ccd = ccd_for(mol, row)
        labels[mol["smiles"]] = (ccd, name_for(mol, row))
        keep = read_keep(ccd) if ccd else []
        if keep:
            KEEP[mol["smiles"]] = keep
            covered.append(mol["smiles"])
    missing = [labels[m["smiles"]][0] for m in data["molecules"]
               if m["smiles"] not in KEEP]
    print(f"{len(covered)}/{len(data['molecules'])} molecules in the split; "
          f"no SDF for {missing}", flush=True)

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        out = {s: (nn, refit) for s, nn, refit in ex.map(work, covered)}
    print(f"done in {time.time()-t0:.0f}s\n", flush=True)

    rise, disp = [], []
    for mol in data["molecules"]:
        s = mol["smiles"]
        if s not in out:
            mol["dedup"] = None
            continue
        nn, refit = out[s]
        keep = KEEP[s]

        # how much did removing references push each generated conformer away?
        for k in METHOD_KEYS:
            for a, b in zip(mol["nn_ref"][k], nn[k]):
                if a is not None and b is not None:
                    rise.append(b - a)

        # would the GT-anchored basis move? (the view keeps the original, so this
        # number is the justification for that, not a correction to it)
        # gt_pts is index-aligned with pts, whose first n_gt entries are the
        # references in GT order -- so keep[] indexes it directly
        gp = mol["gt_pts"]
        orig = np.array([[gp["x"][i], gp["y"][i]] for i in keep])
        sel = sample_indices(len(keep), GT_LANDMARK_CAP)
        d = procrustes_disparity(orig[sel], refit)
        disp.append((labels[s][1] or labels[s][0], d))

        summ = {}
        for k in METHOD_KEYS:
            ng = [mol["nn_gen"][k][i] for i in keep]          # exact subset
            ng = [v for v in ng if v is not None]
            nr = [v for v in nn[k] if v is not None]           # recomputed exactly
            summ[k] = {
                "coverage": round(sum(1 for v in ng if v < THRESHOLD)/len(ng), 4) if ng else None,
                "amr_r": round(float(np.mean(ng)), 3) if ng else None,
                "cov_p": round(sum(1 for v in nr if v < THRESHOLD)/len(nr), 4) if nr else None,
                "amr_p": round(float(np.mean(nr)), 3) if nr else None,
            }
        mol["dedup"] = {"ref_idx": keep, "n_ref": len(keep), "nn_ref": nn, "summary": summ}

    rise = np.array(rise)
    print(f"nn_ref rise after dropping references: median {np.median(rise):.4f} Å, "
          f"p99 {np.percentile(rise,99):.4f} Å, max {rise.max():.4f} Å, "
          f"share >0.05 Å {100*np.mean(rise>0.05):.2f}%")
    print("  (bounded by the 0.05 Å dedup threshold via the triangle inequality, "
          "except where a reference was dropped outright)")
    dd = [d for _, d in disp]
    print(f"\nGT-frame basis if re-fit on the deduplicated set — Procrustes disparity:")
    print(f"  median {np.median(dd):.4f}  max {max(dd):.4f} "
          f"({max(disp, key=lambda t: t[1])[0]})")
    for nm, d in sorted(disp, key=lambda t: -t[1])[:5]:
        print(f"    {nm:20s} {d:.4f}")

    data["dedup_note"] = (
        "dedup: the 0.05 A deduplicated PLINDER split "
        f"({SDF_DIR.name}). ref_idx indexes GT confs; coordinates are reused "
        "unchanged so both reference sets share one frame. nn_ref recomputed "
        "exactly against the kept references; cov-r/AMR-R subset from nn_gen.")
    JF.write_text(json.dumps(data, separators=(",", ":")))
    print(f"\nwrote {JF} ({JF.stat().st_size/1024/1024:.1f} MB)")


if __name__ == "__main__":
    main()
