"""Count element changes by index in the heterogeneous pre-PB SDFs."""

import argparse
import csv
import gzip
import hashlib
from pathlib import Path

from audit_raw_pools import ROOT, coordinates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    with gzip.open(ROOT / "paper/reproduction/provenance/raw-pools.csv.gz", "rt") as f:
        rows = list(csv.DictReader(f))
    with args.output.open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["panel", "method", "molecule", "attempted", "different_element_order"]
        )
        for row in rows:
            if not int(row["raw_graph_changes"]):
                continue
            path = (
                args.archive
                / row["panel"]
                / row["method"]
                / Path(row["raw_source"]).name
            )
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != row["sha256"]:
                raise ValueError(f"Changed archive entry: {path}")
            atoms = [graph[0] for _, graph in coordinates(data)]
            changed = sum(a != atoms[0] for a in atoms)
            if changed:
                writer.writerow(
                    [row["panel"], row["method"], row["molecule"], len(atoms), changed]
                )


if __name__ == "__main__":
    main()
