#!/usr/bin/env python3
"""Per-molecule structure depiction + physchem descriptors for the picker card.

Adds to each molecule record:
  svg      2D depiction, transparent background, bond colour swapped to
           currentColor so it follows the page theme (heteroatom colours kept)
  mw       molecular weight
  rotb     rotatable bonds
  logp     Crippen (Wildman-Crippen) estimate
  logs     ESOL / Delaney estimate -- a model, not a measurement
"""
from __future__ import annotations

import json, re, sys
import os
from pathlib import Path

REPO = Path("/mnt/weka/vtarasov/code/casf-benchmark")
sys.path.insert(0, str(REPO / "src"))
from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem import Crippen, Descriptors, rdDepictor, rdMolDescriptors  # noqa: E402
from rdkit.Chem.Draw import rdMolDraw2D  # noqa: E402

RDLogger.DisableLog("rdApp.*")
_HERE = Path(__file__).resolve().parent
BUILD = Path(os.environ.get("LANDSCAPE_BUILD", _HERE.parent / "build"))
BUILD.mkdir(parents=True, exist_ok=True)
JF = BUILD / "real_diversity_data.json"

W, H = 280, 190


def esol(mol) -> float:
    """Delaney's ESOL: logS from four cheap descriptors."""
    mw = Descriptors.MolWt(mol)
    logp = Crippen.MolLogP(mol)
    rb = Descriptors.NumRotatableBonds(mol)
    heavy = mol.GetNumHeavyAtoms()
    aromatic = sum(1 for a in mol.GetAtoms() if a.GetIsAromatic())
    ap = (aromatic / heavy) if heavy else 0.0
    return 0.16 - 0.63 * logp - 0.0062 * mw + 0.066 * rb - 0.74 * ap


def depiction(mol) -> str:
    m = Chem.Mol(mol)
    rdDepictor.Compute2DCoords(m)
    rdDepictor.StraightenDepiction(m)
    drawer = rdMolDraw2D.MolDraw2DSVG(W, H)
    opts = drawer.drawOptions()
    opts.clearBackground = False          # transparent: the card supplies the ground
    opts.bondLineWidth = 1
    opts.multipleBondOffset = 0.14
    opts.padding = 0.08
    opts.minFontSize = 10
    opts.maxFontSize = 13
    rdMolDraw2D.PrepareAndDrawMolecule(drawer, m)
    drawer.FinishDrawing()
    svg = drawer.GetDrawingText()
    svg = re.sub(r"<\?xml[^>]*\?>\s*", "", svg)
    svg = re.sub(r"<!DOCTYPE[^>]*>\s*", "", svg)
    # carbon skeleton is drawn pure black; hand it to CSS so it works in dark mode,
    # while N/O/S/halogen colours stay as RDKit assigned them
    svg = svg.replace("#000000", "currentColor").replace("#000", "currentColor")
    svg = re.sub(r"\s+", " ", svg).strip()
    return svg


def main():
    data = json.loads(JF.read_text())
    ok = 0
    for rec in data["molecules"]:
        mol = Chem.MolFromSmiles(rec["smiles"])
        if mol is None:
            rec["card"] = None
            continue
        rec["card"] = {
            "svg": depiction(mol),
            "mw": round(Descriptors.MolWt(mol), 1),
            "rotb": int(Descriptors.NumRotatableBonds(mol)),
            "logp": round(Crippen.MolLogP(mol), 2),
            "logs": round(esol(mol), 2),
            "formula": rdMolDescriptors.CalcMolFormula(mol),
            "hba": int(rdMolDescriptors.CalcNumHBA(mol)),
            "hbd": int(rdMolDescriptors.CalcNumHBD(mol)),
            "tpsa": round(rdMolDescriptors.CalcTPSA(mol), 1),
        }
        ok += 1
    data["card_note"] = ("logP = Crippen estimate; logS = ESOL (Delaney) estimate, "
                         "both computed, not measured")
    JF.write_text(json.dumps(data, separators=(",", ":")))
    svg_kb = sum(len(r["card"]["svg"]) for r in data["molecules"] if r.get("card")) / 1024
    print(f"cards built for {ok}/{len(data['molecules'])} molecules; svg total {svg_kb:.0f} KB")
    print(f"json now {JF.stat().st_size/1024/1024:.1f} MB")
    s = data["molecules"][0]["card"]
    print(f"sample {s['formula']}: MW {s['mw']}  rotB {s['rotb']}  logP {s['logp']}  "
          f"logS {s['logs']}  TPSA {s['tpsa']}")
    print("svg starts:", data["molecules"][0]["card"]["svg"][:90])


if __name__ == "__main__":
    main()
