"""Create a deterministic one-stereoisomer ChEMBL 34 generation index."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

from casf_benchmark.chembl_index.stereo import (
    DEFAULT_SEED_NAMESPACE,
    build_explicit_stereo_index,
)


def _git_head() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-index-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=min(os.cpu_count() or 1, 32))
    parser.add_argument("--seed-namespace", default=DEFAULT_SEED_NAMESPACE)
    parser.add_argument("--max-rounds", type=int, default=32)
    parser.add_argument("--progress-every", type=int, default=50_000)
    parser.add_argument(
        "--scratch-dir",
        type=Path,
        help="Optional node-local directory for fast disposable SQLite writes.",
    )
    args = parser.parse_args()
    summary = build_explicit_stereo_index(
        args.source_index_dir,
        args.output_dir,
        workers=args.workers,
        seed_namespace=args.seed_namespace,
        max_rounds=args.max_rounds,
        progress_every=args.progress_every,
        scratch_dir=args.scratch_dir,
        provenance={"git_commit": _git_head()},
    )
    print(
        json.dumps(
            {
                key: summary[key]
                for key in (
                    "index_version",
                    "source_unique_ligand_count",
                    "source_ambiguous_ligand_count",
                    "unique_ligand_count",
                    "stereo_resolution_collision_count",
                    "stereo_resolution_counts",
                    "generation_stereo_status_distribution",
                    "elapsed_seconds",
                )
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

