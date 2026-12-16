"""Time descriptors and single-point energies on unminimized ChEMBL34 conformers."""

import argparse
import json
import multiprocessing
import platform
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import process_time as cpu

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem, rdBase
from rdkit.Chem import (
    AllChem,
    Crippen,
    Descriptors,
    Lipinski,
    TorsionFingerprints,
    rdMolAlign,
)
from rdkit.Chem import rdMolDescriptors as props
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.ML.Cluster import Butina

from casf_benchmark.validation.combine_generations import QWEN
from casf_benchmark.validation.combined_dataset import load_conformers


def _descriptors(task):
    path, indices = task
    blocks = Path(path).read_bytes().split(b"$$$$\n")
    stats = Counter()
    start = cpu()
    for i in indices:
        block = blocks[i].partition(b"M  END\n")[0] + b"M  END\n"
        mol = Chem.MolFromMolBlock(block.decode(), removeHs=True)
        if mol is None:
            stats["parse_failed"] += 1
            continue
        Descriptors.MolWt(mol)
        Crippen.MolLogP(mol)
        props.CalcTPSA(mol)
        Lipinski.NumHDonors(mol)
        Lipinski.NumHAcceptors(mol)
        props.CalcNumRotatableBonds(mol, strict=True)
        props.CalcNumRings(mol)
        props.CalcFractionCSP3(mol)
        MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
        stats["n"] += 1
    stats["descriptor_s"] += cpu() - start
    return stats


def _measure_row(row, stats):
    stats["n"] += 1
    begin = cpu()
    mol = Chem.MolFromMolBlock(row["mol_block"], removeHs=False)
    if mol is None:
        stats["parse_failed"] += 1
        return
    conf = mol.GetConformer()
    conf.Set3D(True)
    conf.SetPositions(np.asarray(row["xyz"], dtype=np.float64))
    heavy = Chem.RemoveHs(mol)
    stats["prepare_s"] += cpu() - begin
    begin = cpu()
    props.CalcRadiusOfGyration(heavy)
    props.CalcPMI1(heavy)
    props.CalcPMI2(heavy)
    props.CalcPMI3(heavy)
    props.CalcNPR1(heavy)
    props.CalcNPR2(heavy)
    stats["shape_s"] += cpu() - begin
    begin = cpu()
    # Match common_protocol's single point at the generated heavy-atom positions.
    prepared = Chem.AddHs(heavy, addCoords=True)
    xyz = heavy.GetConformer().GetPositions()
    if not np.array_equal(prepared.GetConformer().GetPositions()[: len(xyz)], xyz):
        raise ValueError("Hydrogen placement changed the input coordinates")
    params = AllChem.MMFFGetMoleculeProperties(prepared, mmffVariant="MMFF94s")
    if params is None:
        stats["missing_parameters"] += 1
        stats["single_s"] += cpu() - begin
        return
    field = AllChem.MMFFGetMoleculeForceField(
        prepared, params, nonBondedThresh=100.0, ignoreInterfragInteractions=True
    )
    field.Initialize()
    energy = field.CalcEnergy()
    stats["single_s"] += cpu() - begin
    if not np.isfinite(energy):
        stats["bad_energy"] += 1
        return
    stats["scored"] += 1


def _rows(task):
    path, count, extra, seed = task
    pf = pq.ParquetFile(path)
    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(pf.metadata.num_rows, count, replace=False))
    sizes = pf.read(columns=["total_atom_count"], use_threads=False)[
        "total_atom_count"
    ].to_numpy()
    large = np.setdiff1d(np.flatnonzero(sizes >= 128), indices)
    chosen = rng.choice(large, min(extra, len(large)), replace=False)
    both = np.sort(np.r_[indices, chosen])
    begin = 0
    pilot = Counter()
    stress = Counter()
    for i in range(pf.num_row_groups):
        end = begin + pf.metadata.row_group(i).num_rows
        picks = both[(both >= begin) & (both < end)]
        if len(picks):
            group = pf.read_row_group(
                i, columns=["generator", "mol_block", "xyz"], use_threads=False
            )
            for k, row in zip(
                picks, group.take(picks - begin).to_pylist(), strict=True
            ):
                stats = stress if k in chosen else pilot
                stats[row["generator"]] += 1
                _measure_row(row, stats)
        begin = end
    return pilot, stress


def _diversity(task):
    root, ligand, cap, seed, large = task
    rng = np.random.default_rng(seed)
    start = time.monotonic()
    pair = load_conformers(root, ligand, valid_only=True)
    n = min(cap, *(len(data.coordinates) for data in pair.values()))
    combined = None
    for generator in (QWEN, "loqi"):
        data = pair[generator]
        record = data.topology_path.read_bytes().split(b"$$$$\n")[data.topology_index]
        mol = Chem.MolFromMolBlock(record.decode(), removeHs=False)
        mol.RemoveAllConformers()
        for idx in rng.choice(len(data.coordinates), n, replace=False):
            conf = Chem.Conformer(mol.GetNumAtoms())
            conf.SetPositions(data.coordinates[idx].astype(np.float64))
            mol.AddConformer(conf, assignId=True)
        heavy = Chem.RemoveHs(mol)
        if combined is None:
            combined = heavy
        else:
            order = heavy.GetSubstructMatch(combined, useChirality=True)
            if not order or len(order) != heavy.GetNumAtoms():
                return {"large": large, "mapping_failed": 1}
            ordered = Chem.RenumberAtoms(heavy, order)
            for conf in ordered.GetConformers():
                combined.AddConformer(Chem.Conformer(conf), assignId=True)
    stats = {"k": n, "large": large, "load_wall_s": time.monotonic() - start}
    start = cpu()
    rms = rdMolAlign.GetAllConformerBestRMS(combined, numThreads=1, maxMatches=256)
    for cutoff in (0.5, 1.0, 1.5):
        Butina.ClusterData(rms, 2 * n, cutoff, isDistData=True, reordering=True)
    stats["rms_cluster_s"] = cpu() - start
    start = cpu()
    if any(TorsionFingerprints.CalculateTorsionLists(combined)):
        TorsionFingerprints.GetTFDMatrix(combined, useWeights=False)
    else:
        stats["no_torsions"] = 1
    stats["tfd_s"] = cpu() - start
    return stats


def run(args):
    start = time.monotonic()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    rng = np.random.default_rng(args.seed)
    parts = sorted((args.sample / "conformers").glob("*.parquet"))
    trials = [
        (parts[i], args.rows, args.extra, args.seed + int(i))
        for i in rng.choice(len(parts), args.parts, replace=False)
    ]
    mols = pq.read_table(args.root / "molecules.parquet")
    shards = {
        r["shard_id"]: r["topologies"]
        for r in pq.read_table(args.root / "shards.parquet").to_pylist()
    }
    selected = defaultdict(list)
    for r in mols.take(
        rng.choice(len(mols), args.descriptors, replace=False)
    ).to_pylist():
        selected[shards[r["qwen_shard_id"]]].append(r["qwen_topology_index"])
    paired = np.minimum(mols["qwen_valid"].to_numpy(), mols["loqi_valid"].to_numpy())
    big = mols["total_atom_count"].to_numpy() >= 128
    panel = []
    for flag, count in [(False, args.panel), (True, args.large_panel)]:
        population = np.flatnonzero((big == flag) & (paired >= args.k))
        for idx in rng.choice(population, count, replace=False):
            panel.append(
                (
                    args.root,
                    mols["ligand_id"][int(idx)].as_py(),
                    args.k,
                    args.seed + int(idx),
                    flag,
                )
            )
    result = {
        "config": vars(args),
        "rdkit": rdBase.rdkitVersion,
        "numpy": np.__version__,
        "pyarrow": pa.__version__,
        "host": platform.node(),
        "parts": [t[0].name for t in trials],
    }
    with ProcessPoolExecutor(
        args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        if trials:
            baseline, stress = zip(*pool.map(_rows, trials), strict=True)
            for label, records in [("random", baseline), ("extra_large", stress)]:
                total = sum(records, Counter())
                print(label, total, flush=True)
                result[label] = records
        if selected:
            result["descriptors"] = sum(
                pool.map(_descriptors, selected.items()), Counter()
            )
            print("descriptors", result["descriptors"], flush=True)
        if panel:
            result["panel"] = list(pool.map(_diversity, panel))
            print("diversity", len(panel), flush=True)
    result["elapsed_s"] = time.monotonic() - start
    args.output.write_text(json.dumps(result, indent=2, default=str) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "sample", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    for key, default in {
        "seed": 20261216,
        "workers": 12,
        "parts": 12,
        "rows": 256,
        "extra": 4,
        "descriptors": 4096,
        "panel": 96,
        "large_panel": 8,
        "k": 50,
    }.items():
        parser.add_argument("--" + key, type=int, default=default)
    run(parser.parse_args())
