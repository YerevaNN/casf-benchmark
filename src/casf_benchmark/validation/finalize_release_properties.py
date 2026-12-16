"""Check and reconcile fixed-geometry properties after the Slurm array ends."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .combine_generations import PROFILE_HASH, QWEN
from .complete_sample_coverage import _manifest
from .normalize_generated_dataset import sha256_file
from .release_properties import (
    ENERGY,
    KEYS,
    SHAPES,
    _receipt,
    _write_json,
    _write_parquet,
    run_tasks,
)


def merge_summaries(index, qwen, loqi):
    """Require a one-to-one join across the full input population, including empty ensembles."""
    ids = index["ligand_id"]
    if pc.count_distinct(ids).as_py() != len(index):
        raise ValueError("Duplicate parent IDs")
    merged = index.select(["ligand_id", "total_atom_count", "qwen_valid", "loqi_valid"])
    for prefix, table in (("qwen", qwen), ("loqi", loqi)):
        order = pc.index_in(ids, value_set=table["ligand_id"])
        if len(table) != len(ids) or order.null_count:
            raise ValueError(f"Unmatched {prefix} molecular summaries")
        table = table.take(order)
        if not table["valid"].equals(index[prefix + "_valid"]):
            raise ValueError(f"Per-ligand {prefix} valid counts differ")
        if not pc.all(pc.less_equal(table["scored"], table["valid"])).as_py():
            raise ValueError("Too many energy results")
        if not pc.equal(table["scored"], 0).equals(table["min_kcal_mol"].is_null()):
            raise ValueError("Unexpected missing or nonempty minimum")
        for key in table.column_names:
            if key in ("valid", "ligand_id"):
                continue
            name = (
                prefix + "_" + key
                if key in ("template_smiles", "min_kcal_mol", "scored", "fallback")
                else key
            )
            merged = merged.append_column(name, table[key])
    comparable = pc.and_(
        pc.equal(merged["parent_smiles"], merged["qwen_template_smiles"]),
        pc.equal(merged["parent_smiles"], merged["loqi_template_smiles"]),
    )
    best = pc.min_element_wise(
        merged["qwen_min_kcal_mol"], merged["loqi_min_kcal_mol"], skip_nulls=True
    )
    merged = merged.append_column("templates_match_parent", comparable)
    merged = merged.append_column(
        "pool_min_kcal_mol", pc.if_else(comparable, best, None)
    )
    return merged.append_column("acyclic", pc.equal(merged["ring_count"], 0))


def _validated_receipts(root, output, rows, workers, verify_every):
    def read(row):
        return _receipt(output, row)

    with ThreadPoolExecutor(workers) as pool:
        receipts = list(pool.map(read, rows))
    missing = [row for row, saved in zip(rows, receipts, strict=True) if saved is None]
    if missing:
        print("Retrying absent or damaged shards", len(missing), flush=True)
        run_tasks(root, output, missing, workers, verify_every)
        receipts = [
            read(row) if item is None else item
            for row, item in zip(rows, receipts, strict=True)
        ]
    for row, saved in zip(rows, receipts, strict=True):
        name = row["shard_id"]
        if (
            not saved
            or saved["shard_id"] != name
            or saved["molecules"] != row["molecules"]
            or saved["generator"] != row["generator"]
            or sum(saved["energy"].values()) != row["valid"]
            or set(saved["files"])
            != {f"conformers/{name}.parquet", f"ensembles/{name}.parquet"}
        ):
            raise ValueError(f"Failed receipt verification for {name}")
    return receipts


def _all_ensembles(output, rows, workers):
    def read(row):
        return pq.ParquetFile(
            output / "ensembles" / (row["shard_id"] + ".parquet")
        ).read(use_threads=False)

    with ThreadPoolExecutor(workers) as pool:
        return pa.concat_tables(list(pool.map(read, rows))).combine_chunks()


def finalize(output, workers):
    config = json.loads((output / "config.json").read_text())
    root = Path(config["root"])
    info, hashes = _manifest(root)
    if config["source_sha256"] != hashes["dataset.json"]:
        raise ValueError("Changed source")
    for k in ("shards.parquet", "molecules.parquet"):
        if sha256_file(root / k) != hashes[k]:
            raise ValueError(f"Changed input {k}")
    rows = pq.read_table(root / "shards.parquet").to_pylist()
    receipts = _validated_receipts(root, output, rows, workers, config["verify_every"])
    files = {k: v for receipt in receipts for k, v in receipt["files"].items()}
    for sub in ("conformers", "ensembles"):
        if {str(p.relative_to(output)) for p in (output / sub).glob("*.parquet")} != {
            k for k in files if k.startswith(sub + "/")
        }:
            raise ValueError(f"Unexpected {sub} files")
    pa.set_cpu_count(workers)
    by_generator = {}
    tables = []
    for method in (QWEN, "loqi"):
        subset = [r for r in rows if r["generator"] == method]
        items = [r for r in receipts if r["generator"] == method]
        table = _all_ensembles(output, subset, workers)
        tables.append(table)
        counts = Counter()
        for r in items:
            counts.update(r["energy"])
        if (
            sum(counts.values()) != info["by_generator"][method]["valid"]
            or counts["evaluated"] != pc.sum(table["scored"]).as_py()
        ):
            raise ValueError(f"Unexpected totals for {method}")
        by_generator[method] = {
            "energy": dict(counts),
            "missing_shapes": {
                k: sum(r["shape_nulls"][k] for r in items) for k in SHAPES
            },
            "reference_fallbacks": sum(r["reference_fallbacks"] for r in items),
        }
    mols = merge_summaries(pq.read_table(root / "molecules.parquet"), *tables)
    if (
        len(mols) != info["molecules"]
        or sum(r["valid"] for r in receipts) != info["valid"]
    ):
        raise ValueError("Population mismatch")
    files["molecules.parquet"] = _write_parquet(mols, output / "molecules.parquet")
    mismatch = mols.filter(pc.invert(mols["templates_match_parent"]))
    review = mismatch.select(
        [
            "ligand_id",
            "total_atom_count",
            "parent_smiles",
            "qwen_template_smiles",
            "loqi_template_smiles",
        ]
    )
    files["identity_review.parquet"] = _write_parquet(
        review, output / "identity_review.parquet"
    )
    meta = {
        "state": "complete",
        "conformers": info["valid"],
        "molecules": len(mols),
        "key": KEYS,
        "validation_profile_sha256": PROFILE_HASH,
        "by_generator": by_generator,
        "template_review": len(review),
        "property_column": ENERGY,
        "protocol": config,
    }
    _write_json(output / "dataset.json", meta)
    for name in ("config.json", "dataset.json", "README.md"):
        files[name] = sha256_file(output / name)
    (output / "checksums.sha256").write_text(
        "".join(f"{files[k]}  {k}\n" for k in sorted(files))
    )
    (output / "COMPLETE").touch()
    print(json.dumps(meta, indent=2))


def sample_rows(full, keys):
    """Join a portable sample to one source shard, preserving its exact row order."""
    if (
        pc.unique(full["generator"]).to_pylist()
        != pc.unique(keys["generator"]).to_pylist()
    ):
        raise ValueError("Generator mismatch")
    encoded = pc.dictionary_encode(full["ligand_id"]).combine_chunks()
    lookup = pc.index_in(keys["ligand_id"], value_set=encoded.dictionary)
    if lookup.null_count:
        raise ValueError("Unmatched sample ligand")

    def codes(indices, attempts):
        return (
            indices.to_numpy().astype(np.uint64) << 32
        ) | attempts.to_numpy().astype(np.uint64)

    values = codes(encoded.indices, full["attempt_id"])
    wanted = codes(lookup, keys["attempt_id"])
    indices = np.searchsorted(values, wanted)
    if (
        np.any(values[1:] <= values[:-1])
        or np.any(indices >= len(values))
        or not np.array_equal(values[indices], wanted)
    ):
        raise ValueError("Unmatched or duplicate attempt keys")
    result = full.take(indices)
    if not result.select(KEYS).equals(keys.select(KEYS)):
        raise ValueError("Sample key verification failed")
    return result


def project(output, sample, workers):
    if not (output / "COMPLETE").is_file():
        raise ValueError("Full property run is incomplete")
    meta, hashes = _manifest(sample)
    dest = output / "sample"
    dest.mkdir(exist_ok=True)
    (dest / "conformers").mkdir(exist_ok=True)
    extra = meta["supplement"]["file"]

    def read(keys):
        (shard,) = pc.unique(keys["shard_id"]).to_pylist()
        table = pq.ParquetFile(output / "conformers" / (shard + ".parquet")).read(
            use_threads=False
        )
        return sample_rows(table, keys)

    def part(info):
        rel = info["file"]
        path = sample / rel
        if sha256_file(path) != hashes[rel]:
            raise ValueError(f"Changed sample part {path}")
        f = pq.ParquetFile(path)
        tables = []
        for i in range(f.num_row_groups):
            keys = f.read_row_group(i, columns=KEYS + ["shard_id"], use_threads=False)
            ids = (
                pc.dictionary_encode(keys["shard_id"])
                .combine_chunks()
                .indices.to_numpy()
            )
            cuts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, len(ids)]
            for j in range(len(cuts) - 1):
                tables.append(
                    read(keys.slice(int(cuts[j]), int(cuts[j + 1] - cuts[j])))
                )
        table = pa.concat_tables(tables)
        if len(table) != sum(info["counts"].values()):
            raise ValueError(f"Count mismatch in {rel}")
        table = table.append_column(
            "is_supplement", pa.array(np.full(len(table), rel == extra))
        )
        return rel, _write_parquet(table, dest / rel), len(table)

    with ThreadPoolExecutor(workers) as pool:
        done = list(pool.map(part, meta["files"]))
    if sum(v for _, _, v in done) != meta["conformers"]:
        raise ValueError("Incomplete sample projection")
    _write_json(
        dest / "dataset.json",
        {
            "sample": str(sample),
            "sample_sha256": hashes["dataset.json"],
            "rows": meta["conformers"],
            "key": KEYS,
            "state": "complete",
        },
    )
    (dest / "checksums.sha256").write_text(
        "".join(f"{h}  {k}\n" for k, h, _ in sorted(done))
    )
    (dest / "COMPLETE").touch()
    print("Matched sample keys", meta["conformers"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.sample:
        project(args.output, args.sample, args.workers)
    else:
        finalize(args.output, args.workers)
