#!/usr/bin/env python3
"""Per-conformer distance to the nearest reference conformer, full reference set.

For every generated conformer: min RMSD over ALL ground-truth conformers for that
molecule (not the landmark subset). Two uses:

  1. Colour each dot in the landscape by how far off-manifold it is.
  2. Self-check: the share with min-distance >= 0.75 A must reproduce 1 - cov_p_075
     from each run's existing eval CSV. If it doesn't, something is wrong.

Conformer order matches GENS[method][smiles], which is the order the landscape's
point arrays were built in, so the two line up index-for-index.
"""
from __future__ import annotations

import csv, json, pickle, sys, time
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

import numpy as np

REPO = Path("/mnt/weka/vtarasov/code/casf-benchmark")
sys.path.insert(0, str(REPO / "src"))
from casf_benchmark.analysis import metrics as M  # noqa: E402
from distances import store_distance  # noqa: E402

from eval_csv import load_eval_csvs  # noqa: E402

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
WORKERS = 23

GENS: dict = {}
GT: dict = {}


def nearest_for_molecule(smiles: str):
    t0 = time.time()
    refs = [M.mol_no_h(m) for m in GT[smiles]["confs"]]
    out = {}
    for key in METHOD_KEYS:
        gen = GENS[key][smiles]
        dists = []
        for g in gen:
            gh = M.mol_no_h(g)
            best = np.inf
            for r in refs:
                v = M.best_aligned_rmsd(gh, r)
                if np.isfinite(v) and v < best:
                    best = v
            dists.append(store_distance(best))
        out[key] = dists
    n = sum(len(v) for v in out.values())
    print(f"  {smiles[:28]:30s} {len(refs):4d} refs x {n:5d} gen in {time.time()-t0:5.0f}s", flush=True)
    return smiles, out


def main():
    global GENS, GT
    GT = pickle.load(GT_PICKLE.open("rb"))
    for k, d in METHODS.items():
        GENS[k] = pickle.load((d / "generation_results.pickle").open("rb"))
    data = json.loads(JF.read_text())
    order = [m["smiles"] for m in data["molecules"]]
    # Resolve the self-check CSVs first: a bad path here used to surface only
    # after the 24-minute pass and threw all of it away.
    csvs = load_eval_csvs(METHODS)
    print(f"{len(order)} molecules, {WORKERS} processes", flush=True)

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        results = dict(ex.map(nearest_for_molecule, order))
    print(f"done in {time.time()-t0:.0f}s", flush=True)

    # attach, and verify against the canonical cov_p_075
    worst = 0.0
    for mol in data["molecules"]:
        nn = results[mol["smiles"]]
        mol["nn_ref"] = nn
        for k in METHOD_KEYS:
            vals = [v for v in nn[k] if v is not None]
            mine = sum(1 for v in vals if v < THRESHOLD) / len(vals)
            canon = float(csvs[k][mol["smiles"]]["cov_p_075"])
            worst = max(worst, abs(mine - canon))
    print(f"self-check: max |derived cov-p - csv cov_p_075| = {worst:.4f}")
    # printing alone let a 0.12 disagreement pass for a clean run once
    assert worst < 0.01, f"derived cov-p disagrees with the canonical CSV by {worst:.4f}"

    data["nn_ref_note"] = ("per generated conformer, min RMSD to any reference conformer "
                           "(full reference set); index-aligned with that source's points")
    JF.write_text(json.dumps(data, separators=(",", ":")))
    print(f"wrote {JF} ({JF.stat().st_size/1024/1024:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
