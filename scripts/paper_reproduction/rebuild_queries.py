"""Re-perceive PLINDER features and rebuild the complete CDPKit query grid."""

import argparse
import gzip
import json
import platform
import shutil
from collections import Counter
from importlib.metadata import version
from pathlib import Path

from casf_benchmark.cli import cdpkit_plinder22_exploration as engine

RECORDS = Path(__file__).resolve().parents[2] / "paper/reproduction/provenance"


def signature(feature):
    # A CDPL feature can enumerate its atoms, contact residues and neighbours
    # in different orders. Keep multiplicity and pair atom indices with types.
    return (
        feature["type"],
        feature["geometry"],
        feature["orientation_cleared"],
        tuple(sorted(zip(feature["atom_indices"], feature["atom_types"], strict=True))),
        tuple(sorted(feature["environment_residues"].split(", "))),
        tuple(round(v, 10) for v in feature["xyz"]),
    )


def verify_features(output):
    with gzip.open(RECORDS / "ordered-features.json.gz") as f:
        frozen = json.load(f)
    counts = Counter()
    for ref, original in frozen.items():
        # Run perception from the archived native structures without loading
        # any archived query. Preserve the fresh features for inspection.
        fresh = engine._reference_features({"output_dir": str(output)}, ref)
        for kind in ("ligand", "interaction"):
            if Counter(map(signature, fresh[kind])) != Counter(
                map(signature, original[kind])
            ):
                raise ValueError(f"Different {kind} features for {ref}")
            counts[kind] += len(original[kind])
            counts[kind + "_different_id_order"] += [
                r["feature_id"] for r in fresh[kind]
            ] != [r["feature_id"] for r in original[kind]]
    (output / "features").rename(output / "fresh_features")
    # The original subset sampling depends on feature IDs and order, including
    # the order of atoms within each feature. Freeze these inputs only after
    # the independent geometry and identity checks above have passed.
    for ref, original in frozen.items():
        engine.atomic_json_dump(output / "features" / ref / "features.json", original)
    return {"references": len(frozen), **counts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    data = args.archive.resolve() / "data/results"
    source = data / "cdpkit_plinder22_exploration_v1"
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    config = json.loads((source / "protocol.json").read_text())
    config["output_dir"] = str(output)
    config["prepared_input_root"] = str(data / "ligandscout_plinder22_v1")
    config["execution"]["rmsd_workers"] = args.workers
    for directory in ("native_inputs", "references"):
        shutil.copytree(source / directory, output / directory)
    counts = verify_features(output)
    engine.queries(config)
    actual = json.loads((output / "queries/manifest.json").read_text())
    expected = json.loads((RECORDS / "query-manifest.json").read_text())
    changes = [
        key
        for key in expected
        if actual.get(key) != expected[key]
        and not key.endswith("_implementation_sha256")
    ]
    report = {
        "features": counts,
        "python": platform.python_version(),
        "packages": {
            k: version(k)
            for k in ("cdpkit", "numpy", "pandas", "scipy", "rdkit", "gemmi")
        },
        "mismatches": changes,
        "rebuilt": actual,
    }
    (output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    if changes:
        raise SystemExit(f"Changed output fields: {changes}")


if __name__ == "__main__":
    main()
