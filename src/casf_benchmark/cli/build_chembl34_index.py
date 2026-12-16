"""Build a generator-ready ChEMBL 34 parent-ligand index."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

from casf_benchmark.chembl_index import (
    build_chembl34_index,
    load_index_policy,
    load_python_list_constant,
)
from casf_benchmark.chembl_index.builder import DEFAULT_CONFIG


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
    parser.add_argument("--source-db", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--qwen-vocab-source",
        type=Path,
        required=True,
        help="Python source containing the exact FSQ VOCAB literal used by Qwen.",
    )
    parser.add_argument("--workers", type=int, default=min(os.cpu_count() or 1, 32))
    parser.add_argument("--progress-every", type=int, default=50_000)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--skip-activity-counts",
        action="store_true",
        help="Skip the activities scan; output activity_count=-1 to mark it unknown.",
    )
    args = parser.parse_args()
    policy = load_index_policy(args.config)
    qwen_vocab = load_python_list_constant(args.qwen_vocab_source)
    summary = build_chembl34_index(
        args.source_db,
        args.output_dir,
        policy=policy,
        qwen_vocab=qwen_vocab,
        workers=args.workers,
        include_activity_counts=not args.skip_activity_counts,
        limit=args.limit,
        progress_every=args.progress_every,
        provenance={
            "policy_source": str(args.config.resolve()),
            "qwen_vocab_source": str(args.qwen_vocab_source.resolve()),
            "git_commit": _git_head(),
        },
    )
    print(
        json.dumps(
            {
                key: summary[key]
                for key in (
                    "index_version",
                    "candidate_parent_count",
                    "eligible_parent_count",
                    "unique_ligand_count",
                    "deduplicated_parent_count",
                    "excluded_parent_count",
                    "exclusion_counts",
                    "elapsed_seconds",
                )
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
