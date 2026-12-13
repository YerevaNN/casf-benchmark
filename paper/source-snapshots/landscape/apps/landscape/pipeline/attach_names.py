#!/usr/bin/env python3
"""Attach each molecule's common name and CCD code to the landscape dataset.

real_diversity_full.py identifies molecules by SMILES and formula only, but the
page titles every panel, picker row and readout with a name ("Actinonin", not
"C19H35N3O5"), and the deduplicated-reference split is keyed by CCD code. Both
live in the ground-truth pickle, one value per reference conformer, so each is
taken by majority vote over that molecule's conformers.

Runs last: every pipeline stage rewrites the whole JSON, so fields added earlier
would survive, but adding them at the end keeps the dependency obvious.
"""
from __future__ import annotations

import json
import pickle
from collections import Counter
import os
from pathlib import Path

GT_PICKLE = Path("/mnt/weka/vtarasov/druglike_smi.pickle")
_HERE = Path(__file__).resolve().parent
BUILD = Path(os.environ.get("LANDSCAPE_BUILD", _HERE.parent / "build"))
BUILD.mkdir(parents=True, exist_ok=True)
JF = BUILD / "real_diversity_data.json"


def majority(values) -> str | None:
    usable = [v for v in (values or []) if v]
    return Counter(usable).most_common(1)[0][0] if usable else None


# FSQ and CoordToken name the same tokenizer in this project's notation, so the
# runs are labelled uniformly rather than by whichever word each label carried.
# Applied here because real_diversity_full.py writes method_display at the start
# of the pipeline, long before this runs.
DISPLAY_NAMES = {
    "qwen": "Qwen 1.7B FSQ",
    "qwen600": "Qwen 0.6B Binned",
    "qwen_v2_b06": "Qwen v2 0.6B Binned",
    "qwen_v2_b17": "Qwen v2 1.7B Binned",
    "qwen_v2_f06": "Qwen v2 0.6B FSQ",
    "qwen_v2_c17": "Qwen v2 1.7B FSQ",
}


def main() -> None:
    gt = pickle.load(GT_PICKLE.open("rb"))
    data = json.loads(JF.read_text())
    named = coded = 0
    for mol in data["molecules"]:
        row = gt.get(mol["smiles"]) or {}
        name = majority(row.get("names"))
        ccd = majority(row.get("ccds"))
        if name:
            mol["name"] = name
            named += 1
        if ccd:
            mol["ccd"] = ccd
            coded += 1
    renamed = 0
    for key, name in DISPLAY_NAMES.items():
        if key in data.get("method_display", {}) and data["method_display"][key] != name:
            data["method_display"][key] = name
            renamed += 1
    print(f"display names normalised: {renamed}")

    JF.write_text(json.dumps(data, separators=(",", ":")))
    total = len(data["molecules"])
    print(f"names {named}/{total}, ccds {coded}/{total}")
    print("sample:", ", ".join(
        f"{m.get('name')} ({m.get('ccd')})" for m in data["molecules"][:5]))
    print(f"wrote {JF} ({JF.stat().st_size / 1024 / 1024:.1f} MB)")


if __name__ == "__main__":
    main()
