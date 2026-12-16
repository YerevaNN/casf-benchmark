"""Rebuild all four candidate databases per ligand and replay the primary 6/6 screen."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from casf_benchmark.analysis.plinder22_cdpkit import (
    create_screening_database,
    screen_queries,
)
from casf_benchmark.analysis.plinder22_ligandscout import METHODS


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def screen(task):
    data, output, sid = task
    source = data / "cdpkit_plinder22_exploration_v1"
    query_file = source / "queries" / f"{sid}.jsonl"
    matrix = source / "screening" / f"{sid}.npz"
    queries = [json.loads(line) for line in query_file.read_text().splitlines()]
    chosen = [
        i
        for i, q in enumerate(queries)
        if q["family"] == "shared_ligand"
        and q["condition"] == "6/6"
        and q["radius_angstrom"] == 0.5
        and q["construction_count"] == 2
        and q["support_rule"] == "all"
    ]
    files = [
        data / "ligandscout_plinder22_v1/libraries" / m / f"{sid}.sdf" for m in METHODS
    ]
    result = {
        "smiles_id": sid,
        "queries": len(chosen),
        "comparisons": 0,
        "mismatches": 0,
        "inputs": {
            str(p.relative_to(data)): digest(p) for p in [*files, query_file, matrix]
        },
    }
    if chosen:
        database = output / f"{sid}.psd"
        create_screening_database(files, database)
        actual = screen_queries(database, [queries[i] for i in chosen])
        with np.load(matrix, allow_pickle=False) as old:
            if old["query_ids"].astype(str).tolist() != [
                q["query_id"] for q in queries
            ]:
                raise ValueError(f"Query IDs do not align for {sid}")
            expected = old["hits"][chosen]
        if actual.shape != expected.shape or actual.shape[1] != 4000:
            raise ValueError(f"Screen size changed for {sid}")
        result.update(
            comparisons=actual.size, mismatches=int((actual != expected).sum())
        )
    print(sid, result["queries"], result["mismatches"], flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    data = args.archive / "data/results"
    panel = pd.read_csv(data / "ligandscout_plinder22_v1/panel.csv")
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(
            pool.map(screen, [(data, args.output, sid) for sid in panel.smiles_id])
        )
    report = {
        k: sum(r[k] for r in rows) for k in ("queries", "comparisons", "mismatches")
    }
    report.update(methods=list(METHODS), ligands=rows)
    (args.output / "screen.json").write_text(json.dumps(report, indent=2) + "\n")
    if len(rows) != 22 or report["queries"] != 601 or report["mismatches"]:
        raise SystemExit("Unexpected coverage or candidate matches. See screen.json.")


if __name__ == "__main__":
    main()
