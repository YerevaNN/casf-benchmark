#!/usr/bin/env python3
"""Attach the canonical per-molecule COV/MAT metrics to the summary rows.

real_diversity_full.py fills in `coverage` (COV-R) but not COV-P, AMR-R or
AMR-P, so on a fresh rebuild the facet captions read "cov-p — AMR-R — Å". All
four live in each run's eval CSV; they are copied verbatim rather than
recomputed, so the panels and the benchmark scoreboard agree by construction.

Column mapping: cov_r_075 -> coverage, cov_p_075 -> cov_p, mat_r -> amr_r,
mat_p -> amr_p, plus cmat_r / cmat_p where the run's eval emitted them.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

OTS = Path("/mnt/weka/mbedrosian/codex_dir/druglike_off_the_shelf/gen_results")
QWEN = Path("/mnt/weka/vtarasov/outputs/outputs/gen_results")
_HERE = Path(__file__).resolve().parent
BUILD = Path(os.environ.get("LANDSCAPE_BUILD", _HERE.parent / "build"))
BUILD.mkdir(parents=True, exist_ok=True)
JF = BUILD / "real_diversity_data.json"

RUNS = {
    "qwen": QWEN / "20260901_144405_qw1700_fsq_bigdata_step-47023-hf_druglike",
    "loqi": OTS / "loqi_druglike",
    "flowr": Path("/mnt/weka/vtarasov/code/flowr_root/gen_results/flowr_druglike"),
    "nextmol": OTS / "nextmol_dmt_l_druglike",
    "torsional": OTS / "torsional_diffusion_druglike",
    "mcf": OTS / "mcf_drugs_l_druglike",
    "qwen600": QWEN / ("20261026_001527_qw600_casf_dedup_binned_pm12_"
                       "step-64000-hf_druglike_one_prompt"),
    "qwen_v2_b06": Path(
        "/mnt/weka/mbedrosian/pharma_generation_analysis/v2_binned_pm12_step66057/gen_results/qwen_0p6b_v2_binned_pm12_step66057_plinder"),
    "qwen_v2_b17": Path(
        "/mnt/weka/mbedrosian/pharma_generation_analysis/v2_1p7b_binned_pm12_step66057/gen_results/qwen_1p7b_v2_binned_pm12_step66057_plinder"),
    "qwen_v2_f06": Path(
        "/mnt/weka/mbedrosian/pharma_generation_analysis/v2_fsq_step41054_corrected/gen_results/qwen_0p6b_v2_fsq_step41054_plinder"),
    "qwen_v2_c17": Path(
        "/mnt/weka/mbedrosian/pharma_generation_analysis/v2_1p7b_coordtoken_step41054/gen_results/qwen_1p7b_v2_coordtoken_step41054_plinder"),
}
FIELDS = {"coverage": "cov_r_075", "cov_p": "cov_p_075",
          "amr_r": "mat_r", "amr_p": "mat_p",
          "camr_r": "cmat_r", "camr_p": "cmat_p"}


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


def main() -> None:
    tables: dict[str, dict[str, dict]] = {}
    for key, run_dir in RUNS.items():
        path = eval_csv(key, run_dir)
        with path.open() as handle:
            tables[key] = {row["geom_smiles"]: row for row in csv.DictReader(handle)}
        print(f"  {key:10s} {len(tables[key]):2d} molecules from {path.parent.name}")

    data = json.loads(JF.read_text())
    filled = {key: 0 for key in RUNS}
    missing = []
    for row in data["summary"]:
        key = row["model"]
        if key not in tables:
            continue
        source = tables[key].get(row["smiles"])
        if source is None:
            missing.append((key, row["smiles"][:28]))
            continue
        for target, column in FIELDS.items():
            raw = source.get(column)
            if raw not in (None, ""):
                row[target] = round(float(raw), 4)
        filled[key] += 1

    JF.write_text(json.dumps(data, separators=(",", ":")))
    print("\nrows filled:", ", ".join(f"{k} {v}" for k, v in filled.items()))
    if missing:
        print("no eval row for:", missing[:5])
    sample = next(r for r in data["summary"] if r["model"] == "qwen600")
    print("sample qwen600 row:",
          {k: sample.get(k) for k in ("coverage", "cov_p", "amr_r", "amr_p", "camr_r")})
    print(f"wrote {JF} ({JF.stat().st_size/1024/1024:.1f} MB)")


if __name__ == "__main__":
    main()
