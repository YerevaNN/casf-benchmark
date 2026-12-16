"""Add one valid source attempt per missing ligand to a portable sample."""

import argparse
import json
import multiprocessing
import shutil
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .combine_generations import CHECKS, PROFILE_HASH, QWEN
from .normalize_generated_dataset import sha256_file
from .sample_generations import _checked, _export_rows


def _manifest(path):
    hashes = {
        name: digest
        for digest, name in (
            line.split("  ", 1)
            for line in (path / "checksums.sha256").read_text().splitlines()
        )
    }
    info = json.loads(_checked(path / "dataset.json", hashes["dataset.json"]))
    if (
        not (path / "COMPLETE").exists()
        or info["state"] != "complete"
        or info["validation_profile_sha256"] != PROFILE_HASH
        or info["checks"] != CHECKS
    ):
        raise ValueError(f"Incomplete or incompatible source {path}")
    return info, hashes


def _plan_missing(molecules, observed, seed):
    """Select a zero-based rank among each ligand's valid Qwen then LoQI attempts."""
    ids = molecules["ligand_id"]
    if ids.null_count or pc.count_distinct(ids).as_py() != len(ids):
        raise ValueError("Non-unique ligand index")
    eligible = pc.greater(pc.add(molecules["qwen_valid"], molecules["loqi_valid"]), 0)
    seen = pc.is_in(ids, value_set=observed)
    if pc.sum(pc.and_(seen, eligible)).as_py() != len(observed):
        raise ValueError("Unknown or ineligible ligand in sample")
    missing = molecules.filter(pc.and_(eligible, pc.invert(seen))).sort_by("ligand_id")
    q = missing["qwen_valid"].to_numpy()
    l = missing["loqi_valid"].to_numpy()
    draw = np.random.default_rng(seed).integers(0, q + l)
    groups = defaultdict(list)
    for row, rank in zip(missing.to_pylist(), draw.tolist(), strict=True):
        use_qwen = rank < row["qwen_valid"]
        label = "qwen" if use_qwen else "loqi"
        local = rank if use_qwen else rank - row["qwen_valid"]
        groups[row[label + "_shard_id"]].append(
            (row["ligand_id"], local, row[label + "_valid"])
        )
    return missing["ligand_id"], groups


def _extract(task):
    root, row, requests = task
    data = _checked(root / row["attempts_file"], row["sha256"])
    f = pq.ParquetFile(pa.BufferReader(data))
    fields = f.read(columns=["ligand_id", "structural_valid"], use_threads=False)
    wanted = pa.array([r[0] for r in requests])
    valid = fields["structural_valid"]
    if valid.null_count or pc.sum(valid).as_py() != row["valid"]:
        raise ValueError("Changed validity flags")
    matches = pc.and_(valid, pc.is_in(fields["ligand_id"], value_set=wanted))
    pos = np.flatnonzero(matches.to_numpy())
    # Each ligand occupies one contiguous span in the verified source index.
    ids = pc.dictionary_encode(fields["ligand_id"].take(pos)).combine_chunks()
    code = ids.indices.to_numpy()
    starts = np.flatnonzero(np.r_[True, code[1:] != code[:-1]])
    size = np.diff(np.r_[starts, len(pos)])
    order = pc.index_in(wanted, value_set=ids.dictionary)
    ranks = np.array([r[1] for r in requests])
    expected = np.array([r[2] for r in requests])
    if (
        order.null_count
        or len(size) != len(requests)
        or not np.array_equal(size[order.to_numpy()], expected)
        or np.any(ranks < 0)
        or np.any(ranks >= expected)
    ):
        raise ValueError(f"Invalid source ranks in {row['shard_id']}")
    offsets = pos[starts[order.to_numpy()] + ranks]
    selected = _export_rows(f, row, np.sort(offsets))
    if (
        not selected["ligand_id"]
        .combine_chunks()
        .equals(wanted.take(np.argsort(offsets)))
    ):
        raise ValueError("Source attempt mapped to wrong ligand")
    return selected


def build(root, base, output, seed, workers):
    info, hashes = _manifest(root)
    sample, base_hashes = _manifest(base)
    plan = json.loads(_checked(base / "plan.json", base_hashes["plan.json"]))
    if plan["source_sha256"] != hashes["dataset.json"]:
        raise ValueError("Base sample is from a different index")
    if output.exists() or workers < 1:
        raise ValueError("Use a new output and positive worker count")
    stage = output.with_name(output.name + ".partial")
    stage.mkdir(exist_ok=True)
    (stage / "conformers").mkdir(exist_ok=True)

    def copy_and_scan(part):
        name = part["file"]
        if base_hashes[name] != part["sha256"]:
            raise ValueError(name)
        dest = stage / name
        if not dest.exists() or sha256_file(dest) != part["sha256"]:
            shutil.copyfile(base / name, dest)
            if sha256_file(dest) != part["sha256"]:
                raise ValueError(f"Copy mismatch in {name}")
        ids = pq.ParquetFile(dest).read(columns=["ligand_id"], use_threads=False)[
            "ligand_id"
        ]
        if ids.null_count or len(ids) != sum(part["counts"].values()):
            raise ValueError(f"Invalid rows in {name}")
        return pc.unique(ids)

    with ThreadPoolExecutor(min(6, workers)) as pool:
        seen = pc.unique(
            pa.concat_arrays(list(pool.map(copy_and_scan, sample["files"])))
        )
    for name in ("molecules.parquet", "shards.parquet"):
        if sha256_file(root / name) != hashes[name]:
            raise ValueError(f"Changed index {name}")
    molecules = pq.read_table(
        root / "molecules.parquet",
        columns=[
            "ligand_id",
            "qwen_valid",
            "loqi_valid",
            "qwen_shard_id",
            "loqi_shard_id",
        ],
    )
    missing, groups = _plan_missing(molecules, seen, seed)
    if len(missing) + len(seen) != info["molecules_with_valid_conformer"] or not len(
        missing
    ):
        raise ValueError("Inconsistent eligible population or no supplement needed")
    print(
        "Base coverage",
        len(seen),
        "missing",
        len(missing),
        "shards",
        len(groups),
        flush=True,
    )
    shards = {
        r["shard_id"]: r for r in pq.read_table(root / "shards.parquet").to_pylist()
    }
    tasks = [(root, shards[k], groups[k]) for k in sorted(groups)]
    with ProcessPoolExecutor(
        workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        supplement = pa.concat_tables(list(pool.map(_extract, tasks)))
    supplement = supplement.combine_chunks()
    if (
        not supplement["ligand_id"]
        .take(pc.sort_indices(supplement["ligand_id"]))
        .equals(missing)
    ):
        raise ValueError("Supplement must cover exactly the missing set once")
    name = f"conformers/part-{len(sample['files']):05d}.parquet"
    if name in base_hashes:
        raise ValueError("Supplement path collision")
    path = stage / name
    pq.write_table(
        supplement,
        path,
        compression="zstd",
        compression_level=4,
        use_dictionary=["ligand_id", "generator", "shard_id", "run_id", "mol_block"],
        dictionary_pagesize_limit=96 * 1024**2,
        use_byte_stream_split=["xyz.list.element.list.element"],
        # A slice of the Arrow dictionary retains every ligand's topology.
        # Keep this small supplement in one group so it is written just once.
        row_group_size=len(supplement),
    )
    restored = pq.read_table(path)
    for col in supplement.column_names:
        a, b = supplement[col], restored[col]
        if col == "mol_block":
            a, b = a.cast(pa.string()), b.cast(pa.string())
        if b.null_count or not a.equals(b):
            raise ValueError(f"Readback mismatch {col}")
    if not all(pc.all(restored[k]).as_py() for k in ["structural_valid", *CHECKS]):
        raise ValueError("Invalid supplement row")
    counts = {
        k: pc.sum(pc.equal(restored["generator"], k)).as_py() for k in (QWEN, "loqi")
    }
    sample["files"].append(
        {
            "file": name,
            "sha256": sha256_file(path),
            "counts": counts,
            "bytes": path.stat().st_size,
        }
    )
    sample["supplement"] = {
        "base": base.name,
        "base_sha256": base_hashes["dataset.json"],
        "base_molecules": len(seen),
        "file": name,
        "rows": len(missing),
        "seed": seed,
        "numpy": np.__version__,
        "rule": "For absent eligible ligand IDs sorted lexically, draw a uniform valid rank in Qwen then LoQI attempt order.",
    }
    sample["conformers"] += len(missing)
    sample["molecules"] = len(seen) + len(missing)
    sample["no_valid_conformer"] = len(molecules) - sample["molecules"]
    for g, n in counts.items():
        sample["by_generator"][g] += n
    if sum(sample["by_generator"].values()) != sample["conformers"]:
        raise ValueError("Generator count mismatch")
    (stage / "dataset.json").write_text(json.dumps(sample, indent=2) + "\n")
    shutil.copyfile(base / "plan.json", stage / "plan.json")
    note = f"""# ChEMBL34 Qwen and LoQI sample with full coverage of eligible molecules

The {sample["conformers"]:,} rows cover all {sample["molecules"]:,} molecules with at least one valid conformer.
The remaining {sample["no_valid_conformer"]:,} input molecules had no valid conformer.
There are {sample["by_generator"][QWEN]:,} Qwen rows and {sample["by_generator"]["loqi"]:,} LoQI rows.

The original {len(sample["files"]) - 1} Parquet parts are byte-identical to the 10% sample.
The extra file `{name}` adds one valid conformer for each of {len(missing):,} previously absent molecules.
Each draw was uniform across that molecule's valid attempts from both generators using seed {seed}.
Use the original parts alone for estimates requiring the original sampling proportions.
Use all files for molecule coverage. The supplemental file by itself overrepresents low-budget molecules.
`plan.json` describes the original draw and `dataset.json` records the additional draw and counts.
All coordinates retain their original float32 precision and all rows passed the same 16 recorded checks.

## Reading the files

"""
    instructions = (
        "Use the xyz triples in mol_block atom order, keeping explicit hydrogens.\n"
    )
    if (base / "README.md").is_file():
        base_text = (base / "README.md").read_text()
        if "From the extracted folder" in base_text:
            instructions = base_text[base_text.index("From the extracted folder") :]
    (stage / "README.md").write_text(note + instructions)
    sums = {r["file"]: r["sha256"] for r in sample["files"]}
    for file in ("dataset.json", "plan.json", "README.md"):
        sums[file] = sha256_file(stage / file)
    if set((stage / "conformers").iterdir()) != {
        stage / p["file"] for p in sample["files"]
    }:
        raise ValueError("Unexpected parts")
    (stage / "checksums.sha256").write_text(
        "".join(f"{sums[k]}  {k}\n" for k in sorted(sums))
    )
    (stage / "COMPLETE").touch()
    stage.rename(output)
    print("Complete", sample["molecules"], sample["conformers"], counts, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "base", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261216)
    build(**vars(parser.parse_args()))
