"""Locate pre-PoseBusters SDFs and check both paper tiers against their coordinates."""

import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def coordinates(data):
    """Compare atom order and printed XYZ fields. Titles and SD properties can differ."""
    for record in data.split(b"$$$$\n"):
        if not record.strip():
            continue
        lines = record.split(b"\n")
        if b"V2000" not in lines[3]:
            raise ValueError("Expected V2000")
        atoms = int(lines[3][:3])
        atom_lines = lines[4 : 4 + atoms]
        bonds = int(lines[3][3:6])
        graph = (
            b"".join(line[30:34] for line in atom_lines),
            b"".join(sorted(line[:9] for line in lines[4 + atoms : 4 + atoms + bonds])),
        )
        yield b"".join(line[:30] for line in atom_lines), graph


def checked(row):
    data = Path(row["source"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != row["sha256"]:
        raise ValueError(f"Input changed: {row['source']}")
    return data


def audit(item, archive):
    (panel, method, molecule), files = item
    fixed = files["fixed", "evaluated_pool"]
    post = Path(fixed["source"])
    raw = post.parents[1] / method / post.name
    indices = [
        int(i) for i in checked(files["fixed", "attempt_indices"]).splitlines()[4:]
    ]
    if indices != list(range(len(indices))):
        raise ValueError(f"Unexpected fixed order: {post}")
    row = {
        "panel": panel,
        "method": method,
        "molecule": molecule,
        "attempted": len(indices),
        "retained": checked(fixed).count(b"$$$$"),
        "raw_source": "",
        "sha256": "",
        "size": 0,
        "raw_graph_changes": 0,
        "retained_graph_changes": 0,
        "status": "no adjacent pool",
    }
    if not raw.is_file():
        return row
    data = raw.read_bytes()
    row.update(
        raw_source=str(raw), sha256=hashlib.sha256(data).hexdigest(), size=len(data)
    )
    candidates = list(coordinates(data))
    if len(candidates) != len(indices):
        row["status"] = "source count differs"
        return row
    if archive:
        target = archive / panel / method / raw.name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as f:
            f.write(data)
        if hashlib.sha256(target.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Archive copy differs: {target}")
    row["raw_graph_changes"] = sum(g != candidates[0][1] for _, g in candidates)
    # Require an ordered subsequence with multiplicity in each saved sample.
    for tier in ("fixed", "chembl_count"):
        if (tier, "evaluated_pool") not in files:
            continue
        sampled = checked(files[tier, "attempt_indices"]).splitlines()[4:]
        source = iter(int(i) for i in sampled)
        for xyz, graph in coordinates(checked(files[tier, "evaluated_pool"])):
            match = next((i for i in source if candidates[i][0] == xyz), None)
            if match is None:
                row["status"] = f"{tier} coordinate mismatch"
                return row
            if tier == "fixed" and candidates[match][1] != graph:
                row["retained_graph_changes"] += 1
    row["status"] = "verified" if candidates else "empty"
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--archive", type=Path, help="Optional new directory for raw SDFs"
    )
    args = parser.parse_args()
    if args.archive:
        args.archive.mkdir(parents=True, exist_ok=False)
    pools = defaultdict(dict)
    with gzip.open(ROOT / "paper/reproduction/coordinate-inputs.json.gz") as f:
        for row in json.load(f):
            if row["role"] not in {"attempt_indices", "evaluated_pool"}:
                continue
            for tier in ("fixed", "chembl_count"):
                if row["method"].endswith("_" + tier):
                    key = (
                        row["panel"],
                        row["method"].removesuffix("_" + tier),
                        row["molecule"],
                    )
                    pools[key][tier, row["role"]] = row
    with ThreadPoolExecutor(6) as executor:
        rows = list(
            executor.map(partial(audit, archive=args.archive), sorted(pools.items()))
        )
    with gzip.open(args.output, "xt", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(Counter(r["status"] for r in rows))


if __name__ == "__main__":
    main()
