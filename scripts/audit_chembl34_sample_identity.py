"""Compare stored molecular templates across generators without changing XYZ or flags."""

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from rdkit import Chem, rdBase

from casf_benchmark.validation.combine_generations import QWEN


def _smiles(block):
    mol = Chem.MolFromMolBlock(block, removeHs=False)
    if mol is None:
        return None
    return Chem.MolToSmiles(Chem.RemoveHs(mol), isomericSmiles=True)


def _templates(path):
    pa.set_cpu_count(1)
    cols = ["ligand_id", "generator", "total_atom_count", "mol_block"]
    pf = pq.ParquetFile(path)
    tables = []
    for i in range(pf.num_row_groups):
        t = pf.read_row_group(i, columns=cols, use_threads=False)
        # The sample groups attempts by ligand within each generator's shard.
        ids = pc.dictionary_encode(t["ligand_id"]).chunk(0).indices.to_numpy()
        gen = pc.dictionary_encode(t["generator"]).chunk(0).indices.to_numpy()
        changes = (ids[1:] != ids[:-1]) | (gen[1:] != gen[:-1])
        blocks = t["mol_block"].chunk(0).indices.to_numpy()
        if np.any((blocks[1:] != blocks[:-1]) & ~changes):
            raise ValueError("Multiple templates for one ligand in a shard")
        starts = np.flatnonzero(np.r_[True, changes])
        sub = t.take(starts)
        smiles = pa.array(
            [_smiles(b.as_py()) for b in sub["mol_block"]], type=pa.string()
        )
        tables.append(sub.select(cols[:-1]).append_column("smiles", smiles))
    return pa.concat_tables(tables).combine_chunks()


def _reason(qwen, loqi):
    if not qwen or not loqi:
        return "unreadable"
    plain = []
    for s in [qwen, loqi]:
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            return "unreadable"
        Chem.RemoveStereochemistry(mol)
        plain.append(Chem.MolToSmiles(mol))
    return "stereo" if plain[0] == plain[1] else "graph"


def audit(sample, output, workers):
    if output.exists():
        raise FileExistsError(output)
    meta = json.loads((sample / "dataset.json").read_text())
    paths = [sample / f["file"] for f in meta["files"]]
    print(rdBase.rdkitVersion, len(paths), "parts", flush=True)
    with ProcessPoolExecutor(
        workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        data = []
        for i, table in enumerate(pool.map(_templates, paths)):
            data.append(table)
            if (i + 1) % 32 == 0:
                print(i + 1, "parts read", flush=True)
    all_rows = pa.concat_tables(data)
    if pc.count_distinct(all_rows["ligand_id"]).as_py() != meta["molecules"]:
        raise ValueError("Incomplete ligand coverage")
    sets = []
    for gen in (QWEN, "loqi"):
        rows = all_rows.filter(pc.equal(all_rows["generator"], gen))
        if len(rows) != pc.count_distinct(rows["ligand_id"]).as_py():
            raise ValueError("Duplicate generator and ligand")
        print(gen, len(rows), "unreadable", rows["smiles"].null_count, flush=True)
        sets.append(rows)
    a, b = sets
    ids = pc.index_in(a["ligand_id"], value_set=b["ligand_id"])
    ok = ids.is_valid()
    a = a.filter(ok)
    b = b.take(ids.filter(ok))
    if not a["ligand_id"].equals(b["ligand_id"]) or not a["total_atom_count"].equals(
        b["total_atom_count"]
    ):
        raise ValueError("Ligand alignment failed")
    different = pc.fill_null(pc.not_equal(a["smiles"], b["smiles"]), True)
    print(
        "pairs",
        len(a),
        "large",
        pc.sum(pc.greater_equal(a["total_atom_count"], 128)).as_py(),
    )
    issues = a.filter(different).rename_columns(
        ["ligand_id", "generator", "total_atom_count", "qwen_smiles"]
    )
    issues = issues.drop(["generator"]).append_column(
        "loqi_smiles", b["smiles"].filter(different)
    )
    reason = pa.array(
        [
            _reason(q, l)
            for q, l in zip(
                issues["qwen_smiles"].to_pylist(),
                issues["loqi_smiles"].to_pylist(),
                strict=True,
            )
        ],
        type=pa.string(),
    )
    issues = issues.append_column("reason", reason).sort_by("ligand_id")
    print(
        "disagreements",
        len(issues),
        pc.value_counts(reason).to_pylist(),
        "large",
        pc.sum(pc.greater_equal(issues["total_atom_count"], 128)).as_py(),
        flush=True,
    )
    pq.write_table(issues, output, compression="zstd")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    audit(**vars(parser.parse_args()))
