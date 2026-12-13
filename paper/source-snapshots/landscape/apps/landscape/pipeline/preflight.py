#!/usr/bin/env python3
"""Check every input the remaining stages open, before any of them computes.

Each stage declares its own METHODS dict; a key that disagrees between stages,
or a run directory without a generation pickle or a COV/MAT CSV, is a crash 25
minutes into a pass. Catch it in two seconds instead.
"""
import importlib, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from eval_csv import eval_csv_path

STAGES = ["nearest_reference", "nearest_generated", "gt_frame", "dedup_refs",
          "dedup_frames", "attach_names", "attach_metrics"]
NEEDS_CSV = {"nearest_reference", "nearest_generated", "attach_metrics"}

bad = []
keysets = {}
for name in STAGES:
    mod = importlib.import_module(name)
    methods = getattr(mod, "METHODS", None) or getattr(mod, "RUNS", None)
    if methods is None:
        print(f"{name:20s} no METHODS (json-only stage)")
        continue
    keysets[name] = tuple(methods)
    for key, run_dir in methods.items():
        pkl = Path(run_dir) / "generation_results.pickle"
        if not pkl.exists():
            bad.append(f"{name}/{key}: no {pkl}")
        if name in NEEDS_CSV:
            try:
                eval_csv_path(key, run_dir)
            except FileNotFoundError as exc:
                bad.append(f"{name}/{key}: {exc}")
    print(f"{name:20s} {len(methods)} runs ok")

ref = None
for name, keys in keysets.items():
    if ref is None:
        ref = (name, keys)
    elif keys != ref[1]:
        bad.append(f"{name} method keys differ from {ref[0]}: "
                   f"{set(keys) ^ set(ref[1])}")

for extra in [Path("/mnt/weka/vtarasov/druglike_smi.pickle"),
              Path("/mnt/weka/mbedrosian/data/plinder/cleaned/"
                   "split_by_molecule_dedup_0.05_anchor_triplet")]:
    if not extra.exists():
        bad.append(f"missing {extra}")

if bad:
    print("\nPREFLIGHT FAILED:")
    for b in bad:
        print("  " + b)
    raise SystemExit(1)
print("\npreflight ok")
