#!/usr/bin/env python3
"""Reverse direction: per REFERENCE conformer, distance to the nearest generated one.

nearest_reference.py reduced the ref x gen matrix along one axis (per generated
conformer -> nearest reference). This reduces the other axis, per method, giving
each reference conformer its nearest-generated distance.

Two self-checks fall out, since these are exactly the quantities the benchmark
already aggregates:
    mean(nn_gen[m])            == mat_r   (AMR-R)
    mean(nn_gen[m] < 0.75)     == cov_r_075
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


def reverse_for_molecule(smiles: str):
    t0 = time.time()
    refs = [M.mol_no_h(m) for m in GT[smiles]["confs"]]
    out = {}
    for key in METHOD_KEYS:
        gen = [M.mol_no_h(g) for g in GENS[key][smiles]]
        best = []
        for r in refs:
            lo = np.inf
            for g in gen:
                v = M.best_aligned_rmsd(g, r)
                if np.isfinite(v) and v < lo:
                    lo = v
            best.append(store_distance(lo))
        out[key] = best
    print(f"  {smiles[:28]:30s} {len(refs):4d} refs in {time.time()-t0:5.0f}s", flush=True)
    return smiles, out


def main():
    global GENS, GT
    GT = pickle.load(GT_PICKLE.open("rb"))
    for k, d in METHODS.items():
        GENS[k] = pickle.load((d / "generation_results.pickle").open("rb"))
    data = json.loads(JF.read_text())
    order = [m["smiles"] for m in data["molecules"]]
    # Resolve the self-check CSVs before the pool, not after it.
    csvs = load_eval_csvs(METHODS)
    print(f"{len(order)} molecules, {WORKERS} processes", flush=True)

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        results = dict(ex.map(reverse_for_molecule, order))
    print(f"done in {time.time()-t0:.0f}s", flush=True)

    worst_amr = worst_cov = 0.0
    for mol in data["molecules"]:
        nn = results[mol["smiles"]]
        mol["nn_gen"] = nn
        for k in METHOD_KEYS:
            vals = [v for v in nn[k] if v is not None]
            amr = sum(vals) / len(vals)
            cov = sum(1 for v in vals if v < THRESHOLD) / len(vals)
            row = csvs[k][mol["smiles"]]
            worst_amr = max(worst_amr, abs(amr - float(row["mat_r"])))
            worst_cov = max(worst_cov, abs(cov - float(row["cov_r_075"])))
    print(f"self-check: max |derived AMR-R - mat_r|   = {worst_amr:.4f}")
    print(f"self-check: max |derived cov-r - cov_r_075| = {worst_cov:.4f}")
    assert worst_amr < 0.005, f"derived AMR-R disagrees by {worst_amr:.4f}"
    assert worst_cov < 0.005, f"derived cov-r disagrees by {worst_cov:.4f}"

    data["nn_gen_note"] = ("per reference conformer, min RMSD to any generated conformer of that "
                           "method; index-aligned with the ground-truth points")
    JF.write_text(json.dumps(data, separators=(",", ":")))
    print(f"wrote {JF} ({JF.stat().st_size/1024/1024:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
