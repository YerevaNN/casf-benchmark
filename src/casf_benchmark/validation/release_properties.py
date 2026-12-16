"""Fixed-geometry descriptors and MMFF94s single points on the combined index."""

import argparse
import json
import multiprocessing
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem, Crippen, Descriptors, Lipinski
from rdkit.Chem import rdMolDescriptors as rdmd
from rdkit.Chem.Scaffolds import MurckoScaffold

from casf_benchmark.analysis.common_protocol import ENERGY_PROTOCOL, common_energy

from .canonical_generated_dataset import _decompress_zarr_chunk
from .combine_generations import CHECKS, QWEN
from .complete_sample_coverage import _manifest
from .normalize_generated_dataset import sha256_file
from .sample_generations import _checked

KEYS = ["ligand_id", "generator", "attempt_id"]
SHAPES = {
    "radius_gyration_A": rdmd.CalcRadiusOfGyration,
    "pmi1": rdmd.CalcPMI1,
    "pmi2": rdmd.CalcPMI2,
    "pmi3": rdmd.CalcPMI3,
    "npr1": rdmd.CalcNPR1,
    "npr2": rdmd.CalcNPR2,
}
ENERGY = "mmff94s_kcal_mol"
STATUS = ["evaluated", "missing_parameters", "nonfinite_energy", "force_field_error"]


def molecule_properties(mol):
    return {
        "molecular_weight": Descriptors.MolWt(mol),
        "logp": Crippen.MolLogP(mol),
        "tpsa_A2": rdmd.CalcTPSA(mol),
        "hbd": Lipinski.NumHDonors(mol),
        "hba": Lipinski.NumHAcceptors(mol),
        "strict_rotatable_bonds": rdmd.CalcNumRotatableBonds(mol, strict=True),
        "ring_count": rdmd.CalcNumRings(mol),
        "fraction_csp3": rdmd.CalcFractionCSP3(mol),
        "heavy_atom_count": mol.GetNumHeavyAtoms(),
        "murcko_scaffold": MurckoScaffold.MurckoScaffoldSmiles(mol=mol),
    }


def _single_points(heavy):
    """Reuse the force field only within one molecule. Pass XYZ explicitly on each call."""
    prepared = Chem.AddHs(heavy, addCoords=True)
    params = AllChem.MMFFGetMoleculeProperties(
        prepared, mmffVariant=ENERGY_PROTOCOL["force_field"]
    )
    n = heavy.GetNumConformers()
    if params is None:
        return np.full(n, np.nan), np.ones(n, dtype=np.int8)
    field = AllChem.MMFFGetMoleculeForceField(
        prepared,
        params,
        nonBondedThresh=ENERGY_PROTOCOL["nonbonded_threshold"],
        ignoreInterfragInteractions=ENERGY_PROTOCOL[
            "ignore_interfragment_interactions"
        ],
    )
    if field is None:
        raise RuntimeError("MMFF setup failed")
    field.Initialize()
    energies = np.empty(n)
    for i, (orig, conf) in enumerate(
        zip(heavy.GetConformers(), prepared.GetConformers(), strict=True)
    ):
        pos = conf.GetPositions()
        if not np.array_equal(pos[: heavy.GetNumAtoms()], orig.GetPositions()):
            raise AssertionError("Hydrogen preparation moved an original atom")
        if not np.isfinite(pos).all():
            energies[i] = np.nan
            continue
        # All pair distances must be within the cutoff used to build the
        # nonbonded list. Fall back to per-conformer construction otherwise.
        if (
            np.linalg.norm(np.ptp(pos, axis=0))
            >= ENERGY_PROTOCOL["nonbonded_threshold"]
        ):
            raise ValueError("Large extent requires individual fields")
        energies[i] = field.CalcEnergy(pos.ravel().tolist())
    return energies, np.where(np.isfinite(energies), 0, 2).astype(np.int8)


def _reference(template, xyz):
    mol = Chem.Mol(template)
    mol.RemoveAllConformers()
    c = Chem.Conformer(len(xyz))
    c.Set3D(True)
    c.SetPositions(xyz.astype(np.float64))
    mol.AddConformer(c)
    try:
        result = common_energy(mol)
    except (RuntimeError, ValueError, OverflowError, AttributeError):
        return np.nan, 3
    return (np.nan if result["energy"] is None else result["energy"]), STATUS.index(
        result["status"]
    )


def ensemble(template, xyz, verify=False):
    """Compute one ligand at a time. The input XYZ contains valid attempts only."""
    if xyz.shape[1:] != (template.GetNumAtoms(), 3) or not np.isfinite(xyz).all():
        raise ValueError("Invalid XYZ or topology correspondence")
    mol = Chem.Mol(template)
    mol.RemoveAllConformers()
    for points in xyz:
        conf = Chem.Conformer(len(points))
        conf.Set3D(True)
        conf.SetPositions(points.astype(np.float64))
        mol.AddConformer(conf, assignId=True)
    heavy = Chem.RemoveHs(mol)
    shape_mol = (
        heavy
        if heavy.GetNumAtoms() == heavy.GetNumHeavyAtoms()
        else Chem.RemoveAllHs(heavy)
    )
    shape = np.array(
        [
            [
                fn(shape_mol, confId=i, useAtomicMasses=True, force=True)
                for fn in SHAPES.values()
            ]
            for i in range(len(xyz))
        ],
        dtype=np.float32,
    )
    fallback = False
    try:
        energy, status = _single_points(heavy)
    except (RuntimeError, ValueError, OverflowError):
        fallback = True
    if verify and not fallback:
        for i in sorted({0, len(xyz) // 2, len(xyz) - 1}):
            ref, code = _reference(template, xyz[i])
            if code != status[i] or (
                code == 0 and not np.isclose(ref, energy[i], atol=1e-8, rtol=1e-12)
            ):
                fallback = True
                break
    if fallback:
        values, codes = zip(
            *(_reference(template, points) for points in xyz), strict=True
        )
        energy = np.array(values)
        status = np.array(codes, dtype=np.int8)
    return shape, energy, status, fallback


def _coordinates(path, hashes):
    def read(name):
        return _checked(path / name, hashes["coordinates.zarr/" + name])

    spec = json.loads(read(".zarray"))
    length, width = spec["shape"]
    chunk = spec["chunks"][0]
    if (
        spec["dtype"] != "<f4"
        or width != 3
        or spec["zarr_format"] != 2
        or spec["chunks"][1] != 3
        or spec["order"] != "C"
        or spec["filters"]
    ):
        raise ValueError(f"Unsupported array {path}")
    coords = np.empty((length, width), dtype="<f4")
    for i, start in enumerate(range(0, length, chunk)):
        raw = _decompress_zarr_chunk(read(f"{i}.0"), spec["compressor"], chunk * 12)
        block = coords[start : start + chunk]
        block[:] = np.frombuffer(raw, dtype="<f4").reshape(chunk, 3)[: len(block)]
    coords.flags.writeable = False
    return coords


def _inputs(root, row):
    data = _checked(root / row["attempts_file"], row["sha256"])
    f = pq.ParquetFile(pa.BufferReader(data))
    fields = KEYS + [
        "coordinate_offset",
        "coordinate_count",
        "structural_valid",
        "generation_succeeded",
        "structural_validity_complete",
        *CHECKS,
    ]
    t = f.read(columns=fields, use_threads=False)
    keep = t["structural_valid"]
    if (
        len(t) != row["attempts"]
        or keep.null_count
        or pc.sum(keep).as_py() != row["valid"]
        or pc.unique(t["generator"]).to_pylist() != [row["generator"]]
    ):
        raise ValueError("Source totals do not match")
    ids = pc.dictionary_encode(t["ligand_id"]).combine_chunks()
    code = ids.indices.to_numpy()
    starts = np.flatnonzero(np.r_[True, code[1:] != code[:-1]])
    sizes = np.add.reduceat(keep.to_numpy(), starts, dtype=np.int64)
    selected = t.filter(keep)
    for key in ["generation_succeeded", "structural_validity_complete", *CHECKS]:
        if selected[key].null_count or not pc.all(selected[key]).as_py():
            raise ValueError(f"Failed source flag {key}")
    return (
        ids.take(starts).to_pylist(),
        sizes,
        selected.select(KEYS + ["coordinate_offset", "coordinate_count"]),
    )


def calculate(root, row, verify_every):
    ids, sizes, valid = _inputs(root, row)
    folder = Path(row["coordinates"]).parent
    hashes = {
        name: h
        for h, name in (
            line.split("  ", 1)
            for line in (folder / "checksums.sha256").read_text().splitlines()
        )
    }
    records = _checked(Path(row["topologies"]), hashes["topologies.sdf"]).split(
        b"$$$$\n"
    )
    if (
        len(records) != len(ids) + 1
        or records[-1].strip()
        or len(ids) != row["molecules"]
    ):
        raise ValueError("Unexpected SDF size")
    coords = _coordinates(folder / "coordinates.zarr", hashes)
    offsets = valid["coordinate_offset"].to_numpy()
    counts = valid["coordinate_count"].to_numpy()
    if (
        not len(valid)
        or np.any(counts <= 0)
        or offsets[0] < 0
        or offsets[-1] + counts[-1] > len(coords)
        or np.any(offsets[:-1] + counts[:-1] > offsets[1:])
    ):
        raise ValueError("Invalid coordinate spans")
    shape = np.empty((len(valid), len(SHAPES)), dtype=np.float32)
    energies = np.full(len(valid), np.nan)
    codes = np.full(len(valid), -1, dtype=np.int8)
    summaries = []
    start = 0
    for i, (lid, n) in enumerate(zip(ids, sizes, strict=True)):
        block, sep, tags = records[i].partition(b"M  END\n")
        match = re.search(rb">\s*<ligand_id>[^\n]*\n([^\r\n]+)", tags, re.IGNORECASE)
        if not match or match[1].decode() != lid:
            raise ValueError(f"Mismatched SDF ID {lid}")
        mol = Chem.MolFromMolBlock((block + sep).decode(), removeHs=False)
        if mol is None:
            raise ValueError(f"Unreadable template {lid}")
        template = Chem.MolToSmiles(Chem.RemoveHs(mol))
        summary = {
            "ligand_id": lid,
            "template_smiles": template,
            "valid": int(n),
            "fallback": False,
        }
        if row["generator"] == QWEN:
            ref = re.search(rb">\s*<CANONICAL_ISOMERIC_SMILES>[^\n]*\n([^\r\n]+)", tags)
            parent = Chem.MolFromSmiles(ref[1].decode()) if ref else None
            if parent is None:
                raise ValueError(f"Missing input SMILES {lid}")
            summary.update(
                parent_smiles=Chem.MolToSmiles(parent), **molecule_properties(parent)
            )
        stop = start + n
        if n:
            atoms = mol.GetNumAtoms()
            if not np.all(counts[start:stop] == atoms):
                raise ValueError(f"Atom count mismatch {lid}")
            xyz = coords[offsets[start:stop, None] + np.arange(atoms)]
            values, e, status, fallback = ensemble(
                mol, xyz, verify=(i % verify_every == 0 or i == len(ids) - 1)
            )
            shape[start:stop] = values
            energies[start:stop] = e
            codes[start:stop] = status
            summary["fallback"] = fallback
        finite = energies[start:stop][codes[start:stop] == 0]
        summary["scored"] = len(finite)
        summary["min_kcal_mol"] = float(finite.min()) if len(finite) else None
        summaries.append(summary)
        start = stop
    if (
        start != len(valid)
        or np.any(codes < 0)
        or not np.array_equal(np.isfinite(energies), codes == 0)
    ):
        raise ValueError("Inconsistent energy results")
    result = valid.select(KEYS)
    for name, values in zip(SHAPES, shape.T, strict=True):
        result = result.append_column(name, pa.array(values, mask=~np.isfinite(values)))
    result = result.append_column(ENERGY, pa.array(energies, mask=codes != 0))
    result = result.append_column("energy_status", pa.array(STATUS).take(codes))
    summary = pa.Table.from_pylist(summaries)
    return result, summary.set_column(
        summary.schema.get_field_index("min_kcal_mol"),
        "min_kcal_mol",
        summary["min_kcal_mol"].cast(pa.float64()),
    )


def _write_parquet(table, path):
    tmp = path.with_suffix(".tmp")
    pq.write_table(
        table,
        tmp,
        compression="zstd",
        compression_level=2,
        use_dictionary=["ligand_id", "generator", "energy_status"],
        use_byte_stream_split=[k for k in [*SHAPES, ENERGY] if k in table.column_names],
        row_group_size=131072,
    )
    with pq.ParquetFile(tmp) as f:
        start = 0
        for i in range(f.num_row_groups):
            restored = f.read_row_group(i, use_threads=False)
            if not restored.equals(table.slice(start, len(restored))):
                raise ValueError(f"Readback error {path}")
            start += len(restored)
        if start != len(table):
            raise ValueError("Incomplete Parquet output")
    tmp.replace(path)
    return sha256_file(path)


def _write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def _receipt(output, row):
    path = output / "receipts" / (row["shard_id"] + ".json")
    if not path.exists():
        return None
    saved = json.loads(path.read_text())
    if saved["source_sha256"] != row["sha256"] or saved["valid"] != row["valid"]:
        raise ValueError("Mismatched input receipt")
    for key, digest in saved["files"].items():
        if not (output / key).exists() or sha256_file(output / key) != digest:
            return None
    return saved


def process_shard(root, output, row, verify_every):
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    started = time.monotonic()
    previous = _receipt(output, row)
    if previous:
        return previous
    name = row["shard_id"]
    result, summary = calculate(root, row, verify_every)
    files = {}
    for subdir, table in [("conformers", result), ("ensembles", summary)]:
        rel = f"{subdir}/{name}.parquet"
        files[rel] = _write_parquet(table, output / rel)
    counts = {
        r["values"]: r["counts"]
        for r in pc.value_counts(result["energy_status"]).to_pylist()
    }
    if (
        sum(counts.values()) != row["valid"]
        or counts.get("evaluated", 0) != pc.sum(summary["scored"]).as_py()
    ):
        raise ValueError(f"Energy count error {name}")
    receipt = {
        "shard_id": name,
        "generator": row["generator"],
        "source_sha256": row["sha256"],
        "files": files,
        "valid": len(result),
        "molecules": len(summary),
        "energy": counts,
        "shape_nulls": {k: result[k].null_count for k in SHAPES},
        "reference_fallbacks": pc.sum(summary["fallback"]).as_py(),
        "seconds": round(time.monotonic() - started, 3),
    }
    _write_json(output / "receipts" / (name + ".json"), receipt)
    return receipt


def prepare(root, output, tasks, workers, verify_every):
    if min(tasks, workers, verify_every) < 1:
        raise ValueError("Task, worker and check counts must be positive")
    info, hashes = _manifest(root)
    for key in ("shards.parquet", "molecules.parquet"):
        if sha256_file(root / key) != hashes[key]:
            raise ValueError(f"Changed input {key}")
    rows = pq.read_table(root / "shards.parquet").to_pylist()
    m = pq.read_table(root / "molecules.parquet")
    if (
        len(rows) != info["shards"]
        or len(m) != info["molecules"]
        or sum(r["valid"] for r in rows) != info["valid"]
    ):
        raise ValueError("Invalid index totals")
    # Estimate pair interactions and one-off topology setup cost to distribute
    # the long, flexible ligands across the whole allocation.
    atoms = m["total_atom_count"].to_numpy().astype(np.float64)
    costs = {}
    for prefix in ("qwen", "loqi"):
        ids = pc.dictionary_encode(m[prefix + "_shard_id"]).combine_chunks()
        weight = m[prefix + "_valid"].to_numpy() * (1 + (atoms / 50) ** 2) + 65
        costs.update(
            zip(
                ids.dictionary.to_pylist(),
                np.bincount(ids.indices.to_numpy(), weights=weight),
                strict=True,
            )
        )
    lanes = [[] for _ in range(tasks)]
    totals = np.zeros(tasks)
    for row in sorted(rows, key=lambda r: -costs[r["shard_id"]]):
        i = int(totals.argmin())
        lanes[i].append(row)
        totals[i] += costs[row["shard_id"]]
    output.mkdir()
    for sub in ["logs", "conformers", "ensembles", "receipts", "tasks"]:
        (output / sub).mkdir()
    for i, group in enumerate(lanes):
        _write_json(output / "tasks" / f"{i}.json", group)
    _write_json(
        output / "config.json",
        {
            "root": str(root),
            "source_sha256": hashes["dataset.json"],
            "tasks": tasks,
            "workers": workers,
            "verify_every": verify_every,
            "rdkit": rdBase.rdkitVersion,
            "pyarrow": pa.__version__,
            "numpy": np.__version__,
            "energy": ENERGY_PROTOCOL,
            "expected_rows": info["valid"],
            "shards": len(rows),
        },
    )
    print(
        f"{len(rows)} shards, {info['valid']} rows, {len(lanes)} tasks, {workers} workers per task"
    )


def run_tasks(root, output, rows, workers, verify_every):
    failures = []
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        futures = {
            pool.submit(process_shard, root, output, r, verify_every): r["shard_id"]
            for r in rows
        }
        for f in as_completed(futures):
            error = f.exception()
            if error is None:
                r = f.result()
                print(r["shard_id"], r["valid"], r["energy"], r["seconds"], flush=True)
            else:
                print("Failed", futures[f], repr(error), flush=True)
                failures.append(futures[f])
    if failures:
        raise RuntimeError(f"Incomplete shards {failures}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "worker", "check"])
    parser.add_argument("--root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tasks", type=int, default=48)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--verify-every", type=int, default=128)
    parser.add_argument("--indices", type=int, nargs="+")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(
            args.root.resolve(),
            args.output,
            args.tasks,
            args.workers,
            args.verify_every,
        )
        return
    cfg = json.loads((args.output / "config.json").read_text())
    root = Path(cfg["root"])
    if (
        sha256_file(root / "dataset.json") != cfg["source_sha256"]
        or cfg["rdkit"] != rdBase.rdkitVersion
    ):
        raise ValueError("Source or environment changed")
    if args.command == "check":
        rows = pq.read_table(root / "shards.parquet").take(args.indices).to_pylist()
        run_tasks(root, args.output, rows, args.workers, 1)
    else:
        task = int(os.environ["SLURM_ARRAY_TASK_ID"])
        rows = json.loads((args.output / "tasks" / f"{task}.json").read_text())
        run_tasks(root, args.output, rows, cfg["workers"], cfg["verify_every"])


if __name__ == "__main__":
    main()
