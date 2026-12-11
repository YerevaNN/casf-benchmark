#!/usr/bin/env python3
"""Build the frozen ChEMBL3D pilot manifest from the topology index."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from casf_benchmark.pilot.manifest import scan_index, validate_manifest, write_manifests

DEFAULT_INDEX = Path(
    "/mnt/weka/mbedrosian/data/chembl3d_index/chembl3d_topology_smiles_index.csv"
)
DEFAULT_TOPOLOGY_ROOT = Path("/mnt/weka/mbedrosian/data/chembl3d/topologies")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--topology-root", type=Path, default=DEFAULT_TOPOLOGY_ROOT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-primary", type=int, default=1000)
    parser.add_argument(
        "--hash-topology-contents",
        action="store_true",
        help="SHA-256 every topology SDF that contains a selected target.",
    )
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if args.validate_only:
        summary = validate_manifest(
            args.output_dir / "manifest_primary.csv",
            expect_n=args.n_primary,
        )
        print(json.dumps(summary, indent=2, sort_keys=True))
        return
    scan = scan_index(args.index, n_primary=args.n_primary)
    summary = write_manifests(
        scan,
        args.output_dir,
        topology_root=args.topology_root,
        hash_topology_contents=args.hash_topology_contents,
    )
    validate_manifest(args.output_dir / "manifest_primary.csv", expect_n=args.n_primary)
    print(json.dumps({key: summary[key] for key in (
        "n_index_rows",
        "n_eligible",
        "n_excluded",
        "exclusion_counts",
        "n_primary",
        "n_stress",
        "n_smoke",
        "index_sha256",
        "manifest_primary_sha256",
    )}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
